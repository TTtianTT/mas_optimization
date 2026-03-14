"""
MASS Stage 3: Workflow-level prompt optimization.
Optimizes prompts for all agents in the best-found topology as an integrated entity.
"""
import logging

from core.llm import LLMClient
from core.agents import Agent, AgentPrompt
from core.benchmarks import BenchmarkSample
from core.evaluation import evaluate_workflow
from core.topology import Workflow
from mass.prompt_optimizer import TPEPromptOptimizer

logger = logging.getLogger(__name__)


class WorkflowPromptOptimizer:
    """
    MASS Stage 3: Workflow-level global prompt optimization.

    After topology is fixed, optimize all agent prompts within the
    workflow as an integrated entity, considering inter-agent dependencies.
    """

    def __init__(
        self,
        llm: LLMClient,
        n_rounds: int = 5,
        n_instruction_candidates: int = 10,
        n_exemplars: int = 3,
    ):
        self.llm = llm
        self.n_rounds = n_rounds
        self.optimizer = TPEPromptOptimizer(
            llm=llm,
            n_instruction_candidates=n_instruction_candidates,
            n_exemplars=n_exemplars,
            n_rounds=n_rounds,
        )

    def optimize(
        self,
        workflow: Workflow,
        val_samples: list[BenchmarkSample],
        train_samples: list[BenchmarkSample],
        benchmark_type: str = "math",
    ) -> Workflow:
        """
        Optimize prompts for all agents within the workflow.

        Unlike Stage 1 (block-level), this stage considers the full workflow
        context and optimizes in a round-robin fashion.
        """
        logger.info("Starting workflow-level prompt optimization (Stage 3)")

        best_score = evaluate_workflow(
            workflow, val_samples, benchmark_type=benchmark_type
        )["accuracy"]
        logger.info(f"Initial workflow score: {best_score:.4f}")

        all_agents = workflow.get_all_agents()
        logger.info(f"Optimizing {len(all_agents)} agents in the workflow")

        for round_idx in range(self.n_rounds):
            improved = False

            for agent in all_agents:
                logger.info(
                    f"  Round {round_idx+1}/{self.n_rounds}: "
                    f"Optimizing agent '{agent.name}'"
                )

                # Optimize this agent's prompt within the workflow context
                new_prompt = self.optimizer.optimize(
                    agent=agent,
                    val_samples=val_samples,
                    train_samples=train_samples,
                    benchmark_type=benchmark_type,
                    task_description=(
                        f"This agent is part of a multi-agent workflow with blocks: "
                        f"{[b.name for b in workflow.blocks]}. "
                        f"Optimize the '{agent.name}' agent's prompt."
                    ),
                )

                # Test if new prompt improves workflow performance
                old_prompt = agent.prompt
                agent.prompt = new_prompt

                new_score = evaluate_workflow(
                    workflow, val_samples, benchmark_type=benchmark_type
                )["accuracy"]

                if new_score > best_score:
                    best_score = new_score
                    improved = True
                    logger.info(
                        f"    Improved! New workflow score: {new_score:.4f}"
                    )
                else:
                    # Revert
                    agent.prompt = old_prompt
                    logger.info(
                        f"    No improvement ({new_score:.4f} <= {best_score:.4f}), "
                        f"reverting."
                    )

            if not improved:
                logger.info(
                    f"  No improvement in round {round_idx+1}, stopping early."
                )
                break

        logger.info(f"Workflow optimization complete. Final score: {best_score:.4f}")
        return workflow
