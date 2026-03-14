"""
MAPRO: LLM-based Reward Model.
Scores agent prompts (node scores) and agent hand-offs (edge scores).
"""
import logging
import re
from typing import Optional

from core.llm import LLMClient
from core.agents import AgentPrompt

logger = logging.getLogger(__name__)


AGENT_SCORE_PROMPT = """You are a reward model evaluating how well a system prompt enables an AI agent to perform its role.

Agent Role: {role}
Agent Name: {agent_name}

=== Candidate Prompt to Evaluate ===
{candidate_prompt}

=== Task Input ===
{task_input}

=== Expected Good Response ===
{expected_output}

=== Preference Examples ===
Good prompt examples (accepted):
{positive_demos}

Bad prompt examples (rejected):
{negative_demos}

Rate the candidate prompt on a scale of 0.0 to 1.0, where:
- 1.0 = The prompt perfectly enables the agent to produce the expected output
- 0.5 = The prompt is adequate but could be improved
- 0.0 = The prompt would likely cause the agent to fail

Consider: clarity of instructions, relevance to the task, specificity, and alignment with good examples.

Output ONLY a single decimal number between 0.0 and 1.0:"""


EDGE_SCORE_PROMPT = """You are a reward model evaluating how well two agent prompts work together in a multi-agent pipeline.

=== Upstream Agent ===
Name: {source_name}
Prompt: {source_prompt}

=== Downstream Agent ===
Name: {target_name}
Prompt: {target_prompt}

=== Task Context ===
{task_context}

=== Good Hand-off Examples ===
{positive_demos}

=== Bad Hand-off Examples ===
{negative_demos}

Rate how well the upstream agent's output (given its prompt) would serve as input for the downstream agent (given its prompt).
Scale: 0.0 (incompatible/disruptive) to 1.0 (perfectly compatible).

Consider: output format compatibility, information completeness, semantic alignment.

Output ONLY a single decimal number between 0.0 and 1.0:"""


def parse_score(response: str) -> float:
    """Parse a score from LLM response, returning value in [0, 1]."""
    # Try to find a decimal number
    matches = re.findall(r"(0?\.\d+|1\.0|0|1)", response.strip())
    if matches:
        score = float(matches[0])
        return max(0.0, min(1.0, score))
    # Fallback
    try:
        score = float(response.strip())
        return max(0.0, min(1.0, score))
    except ValueError:
        logger.warning(f"Could not parse score from: {response}")
        return 0.5


class RewardModel:
    """
    LLM-based reward model for MAPRO.

    Computes:
    - Agent scores g(p_i^k): how well prompt k enables agent i
    - Edge scores g(p_i^k, p_j^l): how well the hand-off works between agents
    """

    def __init__(
        self,
        llm: LLMClient,
        temperature: float = 0.2,
    ):
        self.llm = llm
        self.temperature = temperature
        self._cache = {}

    def compute_agent_score(
        self,
        agent_id: int,
        agent_name: str,
        agent_role: str,
        candidate_prompt: AgentPrompt,
        task_input: str,
        expected_output: str,
        positive_demos: list[str],
        negative_demos: list[str],
    ) -> float:
        """
        Compute g(p_i^k): score for how well a prompt enables the agent.

        Args:
            agent_id: Agent index
            agent_name: Agent name/type
            agent_role: Agent role description
            candidate_prompt: The prompt to evaluate
            task_input: Representative task input
            expected_output: Desirable response
            positive_demos: Accepted prompt examples
            negative_demos: Rejected prompt examples

        Returns:
            Score in [0, 1]
        """
        cache_key = f"agent_{agent_id}_{hash(candidate_prompt.instruction)}"
        if cache_key in self._cache:
            return self._cache[cache_key]

        pos_text = "\n".join(f"  - {d[:200]}" for d in positive_demos[:3]) or "None"
        neg_text = "\n".join(f"  - {d[:200]}" for d in negative_demos[:3]) or "None"

        prompt = AGENT_SCORE_PROMPT.format(
            role=agent_role,
            agent_name=agent_name,
            candidate_prompt=candidate_prompt.render()[:500],
            task_input=task_input[:300],
            expected_output=expected_output[:300],
            positive_demos=pos_text,
            negative_demos=neg_text,
        )

        response = self.llm.generate(prompt, temperature=self.temperature)
        score = parse_score(response)

        self._cache[cache_key] = score
        return score

    def compute_edge_score(
        self,
        source_id: int,
        target_id: int,
        source_name: str,
        target_name: str,
        source_prompt: AgentPrompt,
        target_prompt: AgentPrompt,
        task_context: str,
        positive_demos: list[str],
        negative_demos: list[str],
    ) -> float:
        """
        Compute g(p_i^k, p_j^l): score for the hand-off quality between agents.
        """
        cache_key = f"edge_{source_id}_{target_id}_{hash(source_prompt.instruction)}_{hash(target_prompt.instruction)}"
        if cache_key in self._cache:
            return self._cache[cache_key]

        pos_text = "\n".join(f"  - {d[:200]}" for d in positive_demos[:3]) or "None"
        neg_text = "\n".join(f"  - {d[:200]}" for d in negative_demos[:3]) or "None"

        prompt = EDGE_SCORE_PROMPT.format(
            source_name=source_name,
            source_prompt=source_prompt.render()[:300],
            target_name=target_name,
            target_prompt=target_prompt.render()[:300],
            task_context=task_context[:300],
            positive_demos=pos_text,
            negative_demos=neg_text,
        )

        response = self.llm.generate(prompt, temperature=self.temperature)
        score = parse_score(response)

        self._cache[cache_key] = score
        return score

    def clear_cache(self):
        """Clear the score cache (e.g., after preference updates)."""
        self._cache.clear()

    def score_all_agents(
        self,
        dag,
        prompt_pools: dict,
        task_input: str,
        expected_output: str,
        positive_demos: dict,
        negative_demos: dict,
    ) -> dict:
        """
        Compute agent scores for all prompt candidates in the DAG.

        Returns: {agent_id: {prompt_idx: score}}
        """
        agent_scores = {}
        for agent_id, node in dag.nodes.items():
            agent_scores[agent_id] = {}
            candidates = prompt_pools[agent_id]
            for k, candidate in enumerate(candidates):
                score = self.compute_agent_score(
                    agent_id=agent_id,
                    agent_name=node.agent.name,
                    agent_role=node.agent.role,
                    candidate_prompt=candidate,
                    task_input=task_input,
                    expected_output=expected_output,
                    positive_demos=positive_demos.get(agent_id, []),
                    negative_demos=negative_demos.get(agent_id, []),
                )
                agent_scores[agent_id][k] = score
        return agent_scores

    def score_all_edges(
        self,
        dag,
        prompt_pools: dict,
        task_context: str,
        edge_positive_demos: dict,
        edge_negative_demos: dict,
    ) -> dict:
        """
        Compute edge scores for all prompt candidate pairs.

        Returns: {(src, tgt): {(src_k, tgt_l): score}}
        """
        edge_scores = {}
        for edge in dag.edges:
            key = (edge.source, edge.target)
            edge_scores[key] = {}

            src_candidates = prompt_pools[edge.source]
            tgt_candidates = prompt_pools[edge.target]

            for k, src_prompt in enumerate(src_candidates):
                for l, tgt_prompt in enumerate(tgt_candidates):
                    score = self.compute_edge_score(
                        source_id=edge.source,
                        target_id=edge.target,
                        source_name=dag.nodes[edge.source].agent.name,
                        target_name=dag.nodes[edge.target].agent.name,
                        source_prompt=src_prompt,
                        target_prompt=tgt_prompt,
                        task_context=task_context,
                        positive_demos=edge_positive_demos.get(key, []),
                        negative_demos=edge_negative_demos.get(key, []),
                    )
                    edge_scores[key][(k, l)] = score

        return edge_scores
