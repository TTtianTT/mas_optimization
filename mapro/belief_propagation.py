"""
MAPRO Stage 2: Language-based MAP Selection via Max-Product Belief Propagation.
Implements LMPBP (LLM-guided Max-Product Belief Propagation) on DAG.
"""
import logging
from typing import Optional

import numpy as np

from core.agents import AgentPrompt
from core.topology import MASDAG

logger = logging.getLogger(__name__)


class MaxProductBP:
    """
    Max-Product Belief Propagation for optimal prompt selection on a DAG.

    Given agent scores g(p_i^k) and edge scores g(p_i^k, p_j^l),
    finds the globally optimal prompt assignment P* = argmax T(P)
    where T(P) = prod g(p_i) * prod g(p_i, p_j).

    Algorithm:
    1. Leaf-to-root pass: each node sends best sub-tree score message to parent
    2. Root belief: root selects its optimal prompt
    3. Root-to-leaf backtracking: fix remaining prompts based on parent decisions
    """

    def __init__(self, dag: MASDAG, K: int):
        """
        Args:
            dag: The multi-agent system DAG
            K: Number of prompt candidates per agent
        """
        self.dag = dag
        self.K = K

    def run(
        self,
        agent_scores: dict[int, dict[int, float]],
        edge_scores: dict[tuple[int, int], dict[tuple[int, int], float]],
    ) -> dict[int, int]:
        """
        Run max-product belief propagation.

        Args:
            agent_scores: {agent_id: {prompt_idx: score}}
            edge_scores: {(src, tgt): {(src_k, tgt_l): score}}

        Returns:
            Optimal prompt assignment: {agent_id: prompt_idx}
        """
        logger.info("Running Max-Product Belief Propagation...")

        # Step 1: Leaf-to-root message passing
        messages = {}  # messages[i][j][p_j] = best score of subtree rooted at i, given parent j uses p_j
        topo_order = self.dag.topological_sort()  # root first, leaves last
        reversed_order = list(reversed(topo_order))  # leaves first

        # Track which prompt achieves the best for backtracking
        best_prompts = {}  # best_prompts[i][j][p_j] = prompt idx for i that achieves max

        for node_id in reversed_order:
            children = self.dag.get_children(node_id)
            parents = self.dag.get_parents(node_id)

            if not parents:
                # Root node - no parent message needed
                continue

            for parent_id in parents:
                # Compute message m_{node_id -> parent_id}(p_{parent_id})
                msg = {}
                best_p = {}

                for p_parent in range(self.K):
                    best_score = -float('inf')
                    best_prompt_idx = 0

                    for p_node in range(self.K):
                        # Node's own score
                        node_score = agent_scores.get(node_id, {}).get(p_node, 0.5)

                        # Edge score between parent and this node
                        edge_key = (parent_id, node_id)
                        e_score = edge_scores.get(edge_key, {}).get(
                            (p_parent, p_node), 0.5
                        )

                        # Product of messages from this node's children
                        child_product = 1.0
                        for child_id in children:
                            child_msg = messages.get(child_id, {}).get(node_id, {})
                            child_product *= child_msg.get(p_node, 0.5)

                        # Total score for this prompt choice
                        total = node_score * e_score * child_product

                        if total > best_score:
                            best_score = total
                            best_prompt_idx = p_node

                    msg[p_parent] = best_score
                    best_p[p_parent] = best_prompt_idx

                messages.setdefault(node_id, {})[parent_id] = msg
                best_prompts.setdefault(node_id, {})[parent_id] = best_p

        # Step 2: Root belief computation
        root_id = self.dag.get_root()
        root_children = self.dag.get_children(root_id)

        best_root_score = -float('inf')
        best_root_prompt = 0

        for p_root in range(self.K):
            root_score = agent_scores.get(root_id, {}).get(p_root, 0.5)

            # Product of child messages
            child_product = 1.0
            for child_id in root_children:
                child_msg = messages.get(child_id, {}).get(root_id, {})
                child_product *= child_msg.get(p_root, 0.5)

            belief = root_score * child_product

            if belief > best_root_score:
                best_root_score = belief
                best_root_prompt = p_root

        logger.info(f"Root belief: prompt_idx={best_root_prompt}, score={best_root_score:.6f}")

        # Step 3: Root-to-leaf backtracking
        assignment = {root_id: best_root_prompt}
        self._backtrack(root_id, assignment, best_prompts)

        logger.info(f"Optimal prompt assignment: {assignment}")
        return assignment

    def _backtrack(
        self,
        node_id: int,
        assignment: dict[int, int],
        best_prompts: dict,
    ):
        """Recursively backtrack from root to leaves to fix all prompt assignments."""
        for child_id in self.dag.get_children(node_id):
            p_parent = assignment[node_id]

            # Get the best prompt for child given parent's choice
            bp = best_prompts.get(child_id, {}).get(node_id, {})
            assignment[child_id] = bp.get(p_parent, 0)

            # Recurse
            self._backtrack(child_id, assignment, best_prompts)


def select_optimal_prompts(
    dag: MASDAG,
    prompt_pools: dict[int, list[AgentPrompt]],
    agent_scores: dict[int, dict[int, float]],
    edge_scores: dict[tuple[int, int], dict[tuple[int, int], float]],
) -> tuple[dict[int, int], dict[int, AgentPrompt]]:
    """
    Select the globally optimal prompt set using Max-Product BP.

    Returns:
        (assignment, prompts): prompt index assignment and the actual prompts
    """
    K = len(next(iter(prompt_pools.values())))
    bp = MaxProductBP(dag, K)
    assignment = bp.run(agent_scores, edge_scores)

    # Map assignment to actual prompts
    prompts = {}
    for agent_id, prompt_idx in assignment.items():
        pool = prompt_pools[agent_id]
        prompts[agent_id] = pool[min(prompt_idx, len(pool) - 1)]

    return assignment, prompts
