"""
MASS Stage 2: Topology Search via influence-weighted rejection sampling.
Implements the topology optimization from the MADO paper.
"""
import logging
import random
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from core.llm import LLMClient
from core.agents import AgentPrompt
from core.benchmarks import BenchmarkSample
from core.evaluation import evaluate_workflow
from core.topology import (
    TopologyBlock, AggregateBlock, ReflectBlock,
    DebateBlock, SummarizeBlock, Workflow,
)

logger = logging.getLogger(__name__)


@dataclass
class BlockConfig:
    """Configuration for a topology block."""
    block_type: str
    enabled: bool = True
    params: dict = None

    def __post_init__(self):
        if self.params is None:
            self.params = {}


@dataclass
class TopologyCandidate:
    """A candidate topology configuration discovered during search."""
    blocks: list[str]
    params: dict
    score: float = 0.0
    workflow: Optional[Workflow] = None


class TopologySearcher:
    """
    MASS Stage 2: Topology search.

    Uses influence-weighted rejection sampling to find the best
    topology configuration over a pruned search space.
    """

    def __init__(
        self,
        llm: LLMClient,
        n_topology_samples: int = 10,
        eval_repeats: int = 3,
        softmax_temperature: float = 0.05,
        max_agents_budget: int = 10,
        topology_order: list[str] = None,
    ):
        self.llm = llm
        self.n_topology_samples = n_topology_samples
        self.eval_repeats = eval_repeats
        self.softmax_temperature = softmax_temperature
        self.max_agents_budget = max_agents_budget
        self.topology_order = topology_order or [
            "summarize", "reflect", "debate", "aggregate"
        ]

    def compute_block_influences(
        self,
        block_scores: dict[str, float],
        baseline_score: float,
    ) -> dict[str, float]:
        """
        Compute incremental influence for each topology block.
        I_a = E(a*) / E(a0*), where a0 is the baseline predictor.
        """
        influences = {}
        for block_type, score in block_scores.items():
            if baseline_score > 0:
                influences[block_type] = score / baseline_score
            else:
                influences[block_type] = 1.0
        return influences

    def softmax_probabilities(
        self,
        influences: dict[str, float],
    ) -> dict[str, float]:
        """
        Compute activation probabilities via softmax over influences.
        p_a = Softmax(I_a, t=0.05)
        """
        block_types = list(influences.keys())
        values = np.array([influences[b] for b in block_types])

        # Softmax with temperature
        exp_vals = np.exp(values / self.softmax_temperature)
        probs = exp_vals / exp_vals.sum()

        return dict(zip(block_types, probs))

    def sample_topology(
        self,
        activation_probs: dict[str, float],
        block_prompts: dict[str, AgentPrompt],
    ) -> Optional[TopologyCandidate]:
        """
        Sample a topology via rejection sampling.
        Activates each block with probability p_a, then checks validity.
        """
        active_blocks = []
        params = {}

        for block_type in self.topology_order:
            if block_type not in activation_probs:
                continue
            p = activation_probs[block_type]
            u = random.random()
            if u < p:
                active_blocks.append(block_type)
                # Sample parameters
                if block_type == "aggregate":
                    params[block_type] = {"n_agents": random.choice([3, 5, 7, 9])}
                elif block_type == "reflect":
                    params[block_type] = {"n_rounds": random.choice([1, 2, 3])}
                elif block_type == "debate":
                    params[block_type] = {
                        "n_rounds": random.choice([1, 2, 3]),
                        "n_debaters": random.choice([2, 3]),
                    }
                elif block_type == "summarize":
                    params[block_type] = {}

        if not active_blocks:
            return None  # Reject: empty topology

        # Check agent budget
        total_agents = self._count_agents(active_blocks, params)
        if total_agents > self.max_agents_budget:
            return None  # Reject: exceeds budget

        return TopologyCandidate(
            blocks=active_blocks,
            params=params,
        )

    def _count_agents(self, blocks: list[str], params: dict) -> int:
        """Count total number of agents in a topology configuration."""
        count = 1  # Base predictor
        for block in blocks:
            p = params.get(block, {})
            if block == "aggregate":
                count += p.get("n_agents", 3) + 1  # predictors + aggregator
            elif block == "reflect":
                count += 2  # reflector + refiner
            elif block == "debate":
                n = p.get("n_debaters", 3)
                count += n + n + 1  # predictors + debaters + aggregator
            elif block == "summarize":
                count += 1
        return count

    def build_workflow(
        self,
        candidate: TopologyCandidate,
        block_prompts: dict[str, AgentPrompt],
    ) -> Workflow:
        """Build a Workflow from a topology candidate."""
        blocks = []

        for block_type in candidate.blocks:
            p = candidate.params.get(block_type, {})
            prompt = block_prompts.get(block_type)

            if block_type == "summarize":
                blocks.append(SummarizeBlock(
                    self.llm,
                    summarizer_prompt=prompt,
                ))
            elif block_type == "reflect":
                blocks.append(ReflectBlock(
                    self.llm,
                    n_rounds=p.get("n_rounds", 2),
                    predictor_prompt=block_prompts.get("predictor"),
                    reflector_prompt=prompt,
                ))
            elif block_type == "debate":
                blocks.append(DebateBlock(
                    self.llm,
                    n_rounds=p.get("n_rounds", 2),
                    n_debaters=p.get("n_debaters", 3),
                    predictor_prompt=block_prompts.get("predictor"),
                    debater_prompt=prompt,
                ))
            elif block_type == "aggregate":
                blocks.append(AggregateBlock(
                    self.llm,
                    n_agents=p.get("n_agents", 3),
                    predictor_prompt=block_prompts.get("predictor"),
                ))

        workflow = Workflow(blocks)
        candidate.workflow = workflow
        return workflow

    def search(
        self,
        baseline_score: float,
        block_scores: dict[str, float],
        block_prompts: dict[str, AgentPrompt],
        val_samples: list[BenchmarkSample],
        benchmark_type: str = "math",
    ) -> TopologyCandidate:
        """
        Run the topology search (Stage 2).

        Returns the best topology candidate found.
        """
        logger.info("Starting topology search...")

        # Compute influences and probabilities
        influences = self.compute_block_influences(block_scores, baseline_score)
        activation_probs = self.softmax_probabilities(influences)

        logger.info(f"Block influences: {influences}")
        logger.info(f"Activation probabilities: {activation_probs}")

        # Sample and evaluate topologies
        best_candidate = None
        best_score = -1.0

        attempts = 0
        found = 0

        while found < self.n_topology_samples and attempts < self.n_topology_samples * 10:
            attempts += 1
            candidate = self.sample_topology(activation_probs, block_prompts)
            if candidate is None:
                continue

            # Build and evaluate the workflow
            workflow = self.build_workflow(candidate, block_prompts)

            # Evaluate multiple times for stability
            scores = []
            for _ in range(self.eval_repeats):
                result = evaluate_workflow(
                    workflow, val_samples, benchmark_type=benchmark_type,
                )
                scores.append(result["accuracy"])

            avg_score = np.mean(scores)
            candidate.score = avg_score
            found += 1

            logger.info(
                f"  Topology {found}/{self.n_topology_samples}: "
                f"blocks={candidate.blocks}, params={candidate.params}, "
                f"score={avg_score:.4f}"
            )

            if avg_score > best_score:
                best_score = avg_score
                best_candidate = candidate

        if best_candidate is None:
            logger.warning("No valid topology found! Using single reflect block as default.")
            best_candidate = TopologyCandidate(
                blocks=["reflect"],
                params={"reflect": {"n_rounds": 2}},
                score=0.0,
            )
            self.build_workflow(best_candidate, block_prompts)

        logger.info(
            f"Best topology: blocks={best_candidate.blocks}, "
            f"score={best_candidate.score:.4f}"
        )
        return best_candidate
