"""
MASS Pipeline: 3-stage Multi-Agent System Search orchestrator.

Stage 1: Block-level prompt optimization (warm-up)
Stage 2: Workflow topology optimization
Stage 3: Workflow-level (global) prompt optimization
"""
import json
import logging
import time
from pathlib import Path
from dataclasses import asdict

from core.llm import LLMClient
from core.agents import Predictor, Reflector, Debater, Summarizer, AgentPrompt
from core.benchmarks import BenchmarkSample, get_loader
from core.evaluation import evaluate_workflow, save_results
from core.topology import (
    ReflectBlock, DebateBlock, AggregateBlock,
    SummarizeBlock, Workflow,
)
from config import MASSConfig

from mass.prompt_optimizer import TPEPromptOptimizer
from mass.topology_search import TopologySearcher
from mass.workflow_optimizer import WorkflowPromptOptimizer

logger = logging.getLogger(__name__)


class MASSPipeline:
    """
    Multi-Agent System Search (MASS) - 3-stage optimization pipeline.
    From the paper: "Multi-Agent Design: Optimizing Agents with Better Prompts and Topologies"
    """

    def __init__(self, config: MASSConfig):
        self.config = config
        self.llm = LLMClient.from_config(config.llm)
        self.results_log = []

    def run(
        self,
        benchmark_name: str = "math",
        max_samples: int = None,
        output_dir: str = "results/mass",
    ) -> dict:
        """Run the full MASS pipeline."""
        start_time = time.time()
        logger.info("=" * 60)
        logger.info("MASS: Multi-Agent System Search")
        logger.info("=" * 60)

        # Load data
        loader = get_loader(
            benchmark_name,
            val_size=self.config.val_size,
            test_size=self.config.test_size,
        )
        train, val, test = loader.load(max_samples=max_samples)
        logger.info(f"Data: train={len(train)}, val={len(val)}, test={len(test)}")

        # ============================================================
        # Stage 1: Block-level prompt optimization
        # ============================================================
        logger.info("\n" + "=" * 60)
        logger.info("Stage 1: Block-level Prompt Optimization")
        logger.info("=" * 60)

        optimizer = TPEPromptOptimizer(
            llm=self.llm,
            n_instruction_candidates=self.config.num_instruction_candidates,
            n_exemplars=self.config.num_exemplars,
            n_rounds=self.config.optimization_rounds,
        )

        # 1a. Optimize base predictor a0*
        logger.info("Stage 1a: Optimizing base predictor...")
        base_predictor = Predictor(self.llm)
        optimized_predictor_prompt = optimizer.optimize(
            agent=base_predictor,
            val_samples=val,
            train_samples=train,
            benchmark_type=benchmark_name,
        )
        base_predictor.prompt = optimized_predictor_prompt

        # Evaluate baseline
        baseline_result = evaluate_workflow(
            base_predictor, val, benchmark_type=benchmark_name, verbose=True
        )
        baseline_score = baseline_result["accuracy"]
        logger.info(f"Baseline predictor score: {baseline_score:.4f}")
        self.results_log.append({"stage": "1a_predictor", "score": baseline_score})

        # 1b. Optimize each topology block with minimum agents
        logger.info("Stage 1b: Optimizing topology blocks...")
        block_scores = {}
        block_prompts = {"predictor": optimized_predictor_prompt}

        # Reflect block
        logger.info("  Optimizing Reflect block...")
        reflect_block = ReflectBlock(
            self.llm, n_rounds=1,
            predictor_prompt=optimized_predictor_prompt,
        )
        reflector = reflect_block.reflector
        reflector_prompt = optimizer.optimize(
            agent=reflector,
            val_samples=val,
            train_samples=train,
            benchmark_type=benchmark_name,
            task_description="Reflector agent that reviews and critiques predictions",
        )
        reflector.prompt = reflector_prompt
        block_prompts["reflect"] = reflector_prompt

        reflect_result = evaluate_workflow(
            reflect_block, val, benchmark_type=benchmark_name
        )
        block_scores["reflect"] = reflect_result["accuracy"]
        logger.info(f"  Reflect block score: {block_scores['reflect']:.4f}")

        # Debate block
        logger.info("  Optimizing Debate block...")
        debate_block = DebateBlock(
            self.llm, n_rounds=1, n_debaters=2,
            predictor_prompt=optimized_predictor_prompt,
        )
        debater = debate_block.debaters[0]
        debater_prompt = optimizer.optimize(
            agent=debater,
            val_samples=val,
            train_samples=train,
            benchmark_type=benchmark_name,
            task_description="Debater agent that examines solutions from other agents",
        )
        for d in debate_block.debaters:
            d.prompt = debater_prompt
        block_prompts["debate"] = debater_prompt

        debate_result = evaluate_workflow(
            debate_block, val, benchmark_type=benchmark_name
        )
        block_scores["debate"] = debate_result["accuracy"]
        logger.info(f"  Debate block score: {block_scores['debate']:.4f}")

        # Aggregate block (no special prompt, just uses predictor prompt)
        logger.info("  Evaluating Aggregate block...")
        agg_block = AggregateBlock(
            self.llm, n_agents=3,
            predictor_prompt=optimized_predictor_prompt,
        )
        agg_result = evaluate_workflow(
            agg_block, val, benchmark_type=benchmark_name
        )
        block_scores["aggregate"] = agg_result["accuracy"]
        logger.info(f"  Aggregate block score: {block_scores['aggregate']:.4f}")

        self.results_log.append({"stage": "1b_blocks", "scores": block_scores})

        # ============================================================
        # Stage 2: Workflow Topology Optimization
        # ============================================================
        logger.info("\n" + "=" * 60)
        logger.info("Stage 2: Workflow Topology Optimization")
        logger.info("=" * 60)

        searcher = TopologySearcher(
            llm=self.llm,
            n_topology_samples=self.config.num_topology_samples,
            eval_repeats=self.config.topology_eval_repeats,
            softmax_temperature=self.config.softmax_temperature,
            max_agents_budget=self.config.max_agents_budget,
        )

        best_topology = searcher.search(
            baseline_score=baseline_score,
            block_scores=block_scores,
            block_prompts=block_prompts,
            val_samples=val,
            benchmark_type=benchmark_name,
        )

        self.results_log.append({
            "stage": "2_topology",
            "best_blocks": best_topology.blocks,
            "score": best_topology.score,
        })

        # ============================================================
        # Stage 3: Workflow-level Prompt Optimization
        # ============================================================
        logger.info("\n" + "=" * 60)
        logger.info("Stage 3: Workflow-level Prompt Optimization")
        logger.info("=" * 60)

        workflow = best_topology.workflow
        if workflow is None:
            workflow = searcher.build_workflow(best_topology, block_prompts)

        wf_optimizer = WorkflowPromptOptimizer(
            llm=self.llm,
            n_rounds=self.config.workflow_optimization_rounds,
            n_instruction_candidates=self.config.num_instruction_candidates,
            n_exemplars=self.config.num_exemplars,
        )

        optimized_workflow = wf_optimizer.optimize(
            workflow=workflow,
            val_samples=val,
            train_samples=train,
            benchmark_type=benchmark_name,
        )

        # ============================================================
        # Final Evaluation on Test Set
        # ============================================================
        logger.info("\n" + "=" * 60)
        logger.info("Final Evaluation on Test Set")
        logger.info("=" * 60)

        test_result = evaluate_workflow(
            optimized_workflow, test,
            benchmark_type=benchmark_name, verbose=True,
        )

        elapsed = time.time() - start_time
        final_results = {
            "method": "MASS",
            "benchmark": benchmark_name,
            "test_accuracy": test_result["accuracy"],
            "test_correct": test_result["correct"],
            "test_total": test_result["total"],
            "best_topology": best_topology.blocks,
            "topology_params": best_topology.params,
            "optimization_log": self.results_log,
            "llm_stats": self.llm.get_stats(),
            "elapsed_seconds": elapsed,
        }

        logger.info(f"\nFinal test accuracy: {test_result['accuracy']:.4f}")
        logger.info(f"Total time: {elapsed:.1f}s")
        logger.info(f"LLM stats: {self.llm.get_stats()}")

        # Save results
        save_results(final_results, f"{output_dir}/mass_{benchmark_name}_results.json")

        return final_results
