"""
MAPRO Stage 1: Initialization.
Prompt candidate pool generation and reward model initialization.
"""
import logging
import random
from typing import Optional

from core.llm import LLMClient
from core.agents import Agent, AgentPrompt
from core.benchmarks import BenchmarkSample
from core.topology import MASDAG

logger = logging.getLogger(__name__)


MUTATION_PROMPT = """You are an expert prompt engineer. Given the following system prompt for an AI agent, generate a semantically similar but meaningfully different variant.

Original prompt:
{original_prompt}

Rules:
1. Keep the same overall intent and role
2. Change the wording, structure, or emphasis
3. You may add or remove specific instructions as long as the core purpose stays
4. The variant should be a complete, self-contained prompt

{mutation_hint}

Output ONLY the new prompt variant, nothing else:"""


NEGATIVE_MUTATION_PROMPT = """You are generating a negative example of a system prompt. Given this good prompt, create a version that is subtly worse - perhaps too vague, missing key instructions, or with misleading guidance.

Good prompt:
{original_prompt}

Output ONLY the worse variant, nothing else:"""


def generate_prompt_candidates(
    llm: LLMClient,
    base_prompt: AgentPrompt,
    K: int = 5,
) -> list[AgentPrompt]:
    """
    Generate K prompt candidates by mutating the base prompt.
    Produces semantically similar variants for the candidate pool P_i.
    """
    candidates = [base_prompt.copy()]  # Include original

    mutation_hints = [
        "Make the instructions more concise and direct.",
        "Add more detailed step-by-step guidance.",
        "Emphasize precision and correctness in the output.",
        "Focus on robustness and handling edge cases.",
        "Restructure the prompt with clearer formatting.",
    ]

    for k in range(K - 1):
        hint = mutation_hints[k % len(mutation_hints)]
        prompt_text = MUTATION_PROMPT.format(
            original_prompt=base_prompt.render(),
            mutation_hint=f"Mutation hint: {hint}",
        )
        variant = llm.generate(prompt_text, temperature=0.8)
        candidates.append(AgentPrompt(instruction=variant.strip()))

    logger.info(f"Generated {len(candidates)} prompt candidates")
    return candidates


def generate_negative_prompt(
    llm: LLMClient,
    good_prompt: AgentPrompt,
) -> AgentPrompt:
    """Generate a negative (worse) prompt variant for preference demonstrations."""
    prompt_text = NEGATIVE_MUTATION_PROMPT.format(
        original_prompt=good_prompt.render(),
    )
    variant = llm.generate(prompt_text, temperature=0.8)
    return AgentPrompt(instruction=variant.strip())


class MAPROInitializer:
    """
    MAPRO Stage 1: Initialize prompt candidate pools and preference demonstrations.
    """

    def __init__(
        self,
        llm: LLMClient,
        K: int = 5,
        n_preference_demos: int = 3,
        mini_batch_size: int = 10,
    ):
        self.llm = llm
        self.K = K
        self.n_preference_demos = n_preference_demos
        self.mini_batch_size = mini_batch_size

    def initialize(
        self,
        dag: MASDAG,
        train_samples: list[BenchmarkSample],
        benchmark_type: str = "math",
    ) -> dict:
        """
        Initialize MAPRO components.

        Returns dict with:
        - prompt_pools: {agent_id: [AgentPrompt, ...]}
        - positive_demos: {agent_id: [str, ...]}
        - negative_demos: {agent_id: [str, ...]}
        - edge_positive_demos: {(src, tgt): [str, ...]}
        - edge_negative_demos: {(src, tgt): [str, ...]}
        """
        logger.info("MAPRO Initialization: Creating prompt candidate pools...")

        # 1. Generate prompt candidate pools for each agent
        prompt_pools = {}
        for agent_id, node in dag.nodes.items():
            candidates = generate_prompt_candidates(
                self.llm,
                node.agent.prompt,
                K=self.K,
            )
            prompt_pools[agent_id] = candidates
            node.prompt_candidates = candidates
            logger.info(f"  Agent {agent_id} ({node.agent.name}): {len(candidates)} candidates")

        # 2. Collect traces from mini-batch to initialize preferences
        logger.info("MAPRO Initialization: Collecting traces for preference demonstrations...")
        mini_batch = random.sample(
            train_samples,
            min(self.mini_batch_size, len(train_samples)),
        )

        positive_demos = {aid: [] for aid in dag.nodes}
        negative_demos = {aid: [] for aid in dag.nodes}
        edge_positive_demos = {(e.source, e.target): [] for e in dag.edges}
        edge_negative_demos = {(e.source, e.target): [] for e in dag.edges}

        # Run MAS with random prompt selections to collect traces
        for sample in mini_batch:
            # Run with different random prompt assignments
            for _ in range(2):
                traces = self._run_with_random_prompts(dag, sample, prompt_pools)
                success = traces.get("success", False)

                for agent_id in dag.nodes:
                    agent_trace = traces.get(f"agent_{agent_id}", "")
                    prompt_used = traces.get(f"prompt_{agent_id}", "")
                    if success and agent_trace:
                        positive_demos[agent_id].append(prompt_used)
                    elif agent_trace:
                        negative_demos[agent_id].append(prompt_used)

                for edge in dag.edges:
                    key = (edge.source, edge.target)
                    if success:
                        handoff = traces.get(f"handoff_{edge.source}_{edge.target}", "")
                        if handoff:
                            edge_positive_demos[key].append(handoff)

        # Generate synthetic negatives if needed
        for agent_id in dag.nodes:
            while len(negative_demos[agent_id]) < self.n_preference_demos:
                if positive_demos[agent_id]:
                    base = AgentPrompt(
                        instruction=random.choice(positive_demos[agent_id])
                    )
                else:
                    base = dag.nodes[agent_id].agent.prompt
                neg = generate_negative_prompt(self.llm, base)
                negative_demos[agent_id].append(neg.instruction)

        # Truncate to limit size
        for key in positive_demos:
            positive_demos[key] = positive_demos[key][:self.n_preference_demos]
        for key in negative_demos:
            negative_demos[key] = negative_demos[key][:self.n_preference_demos]

        return {
            "prompt_pools": prompt_pools,
            "positive_demos": positive_demos,
            "negative_demos": negative_demos,
            "edge_positive_demos": edge_positive_demos,
            "edge_negative_demos": edge_negative_demos,
        }

    def _run_with_random_prompts(
        self,
        dag: MASDAG,
        sample: BenchmarkSample,
        prompt_pools: dict,
    ) -> dict:
        """Run the MAS with randomly selected prompts and collect traces."""
        traces = {}
        outputs = {}

        for agent_id in dag.topological_sort():
            node = dag.nodes[agent_id]
            candidates = prompt_pools[agent_id]

            # Random prompt selection
            selected = random.choice(candidates)
            traces[f"prompt_{agent_id}"] = selected.instruction

            # Build input from parent outputs
            parent_outputs = []
            for parent_id in dag.get_parents(agent_id):
                if parent_id in outputs:
                    parent_outputs.append(outputs[parent_id])

            input_text = sample.question
            if parent_outputs:
                input_text += "\n\nPrevious agent outputs:\n" + "\n".join(parent_outputs)

            # Run agent
            old_prompt = node.agent.prompt
            node.agent.prompt = selected
            try:
                output = node.agent.run(input_text)
                outputs[agent_id] = output
                traces[f"agent_{agent_id}"] = output

                # Record handoffs
                for parent_id in dag.get_parents(agent_id):
                    traces[f"handoff_{parent_id}_{agent_id}"] = (
                        f"From agent {parent_id}: {outputs.get(parent_id, '')[:200]}"
                    )
            except Exception as e:
                traces[f"agent_{agent_id}"] = f"ERROR: {e}"
                outputs[agent_id] = ""
            finally:
                node.agent.prompt = old_prompt

        # Simple success check: last agent produced non-empty output
        last_agent = dag.topological_sort()[-1]
        traces["success"] = bool(outputs.get(last_agent, "").strip())

        return traces
