"""
MAPRO Pipeline: 4-stage Multi-Agent Prompt Optimization orchestrator.

Stage 1: Initialization (prompt pools + reward model)
Stage 2: Language-based MAP Selection (belief propagation)
Stage 3: Preference-based Policy Update (multi-level feedback)
Stage 4: Termination (convergence check)
"""
import json
import logging
import random
import time
from pathlib import Path

from core.llm import LLMClient
from core.agents import Predictor, Reflector, Refiner, AgentPrompt
from core.benchmarks import BenchmarkSample, get_loader
from core.evaluation import evaluate_workflow, save_results
from core.topology import MASDAG, Workflow, ReflectBlock
from config import MAPROConfig

from mapro.initialization import MAPROInitializer
from mapro.reward_model import RewardModel
from mapro.belief_propagation import select_optimal_prompts
from mapro.policy_update import PolicyUpdater

logger = logging.getLogger(__name__)


def build_default_dag(llm: LLMClient) -> MASDAG:
    """
    Build a default multi-agent DAG for code generation / math.
    Chain topology: Predictor → Reflector → Refiner
    """
    dag = MASDAG()

    predictor = Predictor(llm)
    reflector = Reflector(llm)
    refiner = Refiner(llm)

    dag.add_node(0, predictor)
    dag.add_node(1, reflector)
    dag.add_node(2, refiner)

    dag.add_edge(0, 1)  # predictor → reflector
    dag.add_edge(1, 2)  # reflector → refiner

    return dag


def execute_dag_with_prompts(
    dag: MASDAG,
    prompts: dict[int, AgentPrompt],
    question: str,
    context: str = "",
) -> str:
    """Execute DAG with specific prompt assignment and return final output."""
    outputs = {}

    for agent_id in dag.topological_sort():
        node = dag.nodes[agent_id]
        prompt = prompts.get(agent_id, node.agent.prompt)

        # Build input from parents
        parent_outputs = []
        for pid in dag.get_parents(agent_id):
            if pid in outputs:
                parent_outputs.append(outputs[pid])

        input_text = question
        if context:
            input_text = f"{question}\n{context}"
        if parent_outputs:
            input_text += "\n\nPrevious agent outputs:\n" + "\n".join(parent_outputs)

        # Run with assigned prompt
        old_prompt = node.agent.prompt
        node.agent.prompt = prompt
        try:
            output = node.agent.run(input_text)
            outputs[agent_id] = output
        except Exception as e:
            outputs[agent_id] = ""
            logger.debug(f"Agent {agent_id} error: {e}")
        finally:
            node.agent.prompt = old_prompt

    # Return last agent's output
    last_id = dag.topological_sort()[-1]
    return outputs.get(last_id, "")


class DAGWorkflowAdapter:
    """Adapter to make a DAG+prompts behave like a Workflow for evaluation."""

    def __init__(self, dag: MASDAG, prompts: dict[int, AgentPrompt]):
        self.dag = dag
        self.prompts = prompts

    def run(self, question: str, **kwargs) -> str:
        return execute_dag_with_prompts(
            self.dag, self.prompts, question, kwargs.get("context", "")
        )


class MAPROPipeline:
    """
    Multi-Agent Prompt Optimization (MAPRO) - 4-stage optimization pipeline.
    From the paper: "MAPRO: Recasting Multi-Agent Prompt Optimization as MAP Inference"
    """

    def __init__(self, config: MAPROConfig):
        self.config = config
        self.llm = LLMClient.from_config(config.llm)
        self.optimization_trajectory = []

    def run(
        self,
        benchmark_name: str = "math",
        max_samples: int = None,
        output_dir: str = "results/mapro",
    ) -> dict:
        """Run the full MAPRO pipeline."""
        start_time = time.time()
        logger.info("=" * 60)
        logger.info("MAPRO: Multi-Agent Prompt Optimization")
        logger.info("=" * 60)

        # Load data
        loader = get_loader(
            benchmark_name,
            val_size=self.config.val_size,
            test_size=self.config.test_size,
        )
        train, val, test = loader.load(max_samples=max_samples)
        logger.info(f"Data: train={len(train)}, val={len(val)}, test={len(test)}")

        # Build default DAG
        dag = build_default_dag(self.llm)
        logger.info(f"DAG: {len(dag.nodes)} nodes, {len(dag.edges)} edges")

        # ============================================================
        # Stage 1: Initialization
        # ============================================================
        logger.info("\n" + "=" * 60)
        logger.info("Stage 1: Initialization")
        logger.info("=" * 60)

        initializer = MAPROInitializer(
            llm=self.llm,
            K=self.config.num_candidates_K,
            n_preference_demos=self.config.num_preference_demos,
            mini_batch_size=self.config.mini_batch_size,
        )

        init_data = initializer.initialize(
            dag=dag,
            train_samples=train,
            benchmark_type=benchmark_name,
        )

        prompt_pools = init_data["prompt_pools"]
        positive_demos = init_data["positive_demos"]
        negative_demos = init_data["negative_demos"]
        edge_positive_demos = init_data["edge_positive_demos"]
        edge_negative_demos = init_data["edge_negative_demos"]

        # Initialize reward model
        reward_model = RewardModel(
            llm=self.llm,
            temperature=self.config.reward_temperature,
        )

        # Initialize policy updater
        policy_updater = PolicyUpdater(llm=self.llm)

        # ============================================================
        # Iterative Optimization Loop (Stages 2-4)
        # ============================================================
        best_prompts = None
        best_score = -1.0
        scores_history = []

        for iteration in range(self.config.max_iterations):
            logger.info(f"\n{'='*60}")
            logger.info(f"Iteration {iteration + 1}/{self.config.max_iterations}")
            logger.info(f"{'='*60}")

            # ============================================================
            # Stage 2: Language-based MAP Selection
            # ============================================================
            logger.info("Stage 2: MAP Selection via Belief Propagation")

            # Pick a representative sample for reward computation
            rep_sample = random.choice(val) if val else train[0]

            # Compute agent scores
            agent_scores = reward_model.score_all_agents(
                dag=dag,
                prompt_pools=prompt_pools,
                task_input=rep_sample.question,
                expected_output=rep_sample.answer,
                positive_demos=positive_demos,
                negative_demos=negative_demos,
            )

            # Compute edge scores
            edge_scores = reward_model.score_all_edges(
                dag=dag,
                prompt_pools=prompt_pools,
                task_context=rep_sample.question,
                edge_positive_demos=edge_positive_demos,
                edge_negative_demos=edge_negative_demos,
            )

            # Run belief propagation
            assignment, selected_prompts = select_optimal_prompts(
                dag=dag,
                prompt_pools=prompt_pools,
                agent_scores=agent_scores,
                edge_scores=edge_scores,
            )

            # Evaluate selected prompts on validation set
            adapter = DAGWorkflowAdapter(dag, selected_prompts)
            val_result = evaluate_workflow(
                adapter, val, benchmark_type=benchmark_name, verbose=True
            )
            current_score = val_result["accuracy"]
            scores_history.append(current_score)

            logger.info(
                f"Iteration {iteration+1} validation score: {current_score:.4f} "
                f"(best: {best_score:.4f})"
            )

            self.optimization_trajectory.append({
                "iteration": iteration + 1,
                "val_accuracy": current_score,
                "assignment": {str(k): v for k, v in assignment.items()},
            })

            if current_score > best_score:
                best_score = current_score
                best_prompts = dict(selected_prompts)

            # ============================================================
            # Stage 3: Preference-based Policy Update
            # ============================================================
            logger.info("Stage 3: Policy Update")

            train_batch = random.sample(
                train,
                min(self.config.mini_batch_size, len(train)),
            )

            prompt_pools, positive_demos, negative_demos = policy_updater.update(
                dag=dag,
                prompt_pools=prompt_pools,
                assignment=assignment,
                selected_prompts=selected_prompts,
                train_batch=train_batch,
                agent_scores=agent_scores,
                positive_demos=positive_demos,
                negative_demos=negative_demos,
                benchmark_type=benchmark_name,
            )

            # Clear reward model cache after update
            reward_model.clear_cache()

            # ============================================================
            # Stage 4: Termination Check
            # ============================================================
            if self._check_termination(scores_history):
                logger.info(
                    f"Convergence reached at iteration {iteration + 1}. Stopping."
                )
                break

        # ============================================================
        # Final Evaluation on Test Set
        # ============================================================
        logger.info("\n" + "=" * 60)
        logger.info("Final Evaluation on Test Set")
        logger.info("=" * 60)

        if best_prompts is None:
            # Fallback to default prompts
            best_prompts = {
                aid: node.agent.prompt for aid, node in dag.nodes.items()
            }

        final_adapter = DAGWorkflowAdapter(dag, best_prompts)
        test_result = evaluate_workflow(
            final_adapter, test,
            benchmark_type=benchmark_name, verbose=True,
        )

        elapsed = time.time() - start_time
        final_results = {
            "method": "MAPRO",
            "benchmark": benchmark_name,
            "test_accuracy": test_result["accuracy"],
            "test_correct": test_result["correct"],
            "test_total": test_result["total"],
            "best_val_accuracy": best_score,
            "optimization_trajectory": self.optimization_trajectory,
            "num_iterations": len(scores_history),
            "llm_stats": self.llm.get_stats(),
            "elapsed_seconds": elapsed,
        }

        logger.info(f"\nFinal test accuracy: {test_result['accuracy']:.4f}")
        logger.info(f"Best validation accuracy: {best_score:.4f}")
        logger.info(f"Total iterations: {len(scores_history)}")
        logger.info(f"Total time: {elapsed:.1f}s")
        logger.info(f"LLM stats: {self.llm.get_stats()}")

        # Save results
        save_results(final_results, f"{output_dir}/mapro_{benchmark_name}_results.json")

        return final_results

    def _check_termination(self, scores: list[float]) -> bool:
        """
        Check convergence: stop if no improvement > tolerance in last `patience` iterations.
        ΔS_t = S(t) - S(t-1), terminate when max(ΔS_{t-T+1}, ..., ΔS_t) < ε
        """
        T = self.config.patience
        eps = self.config.tolerance

        if len(scores) < T + 1:
            return False

        recent = scores[-(T + 1):]
        deltas = [recent[i + 1] - recent[i] for i in range(len(recent) - 1)]

        if max(deltas) < eps:
            return True

        return False
