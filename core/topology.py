"""
Topology blocks and Workflow for multi-agent systems.
Blocks: AggregateBlock, ReflectBlock, DebateBlock, SummarizeBlock.
Workflow: DAG-based composition of blocks.
"""
import re
import logging
from collections import Counter
from dataclasses import dataclass, field
from typing import Optional

from core.agents import (
    Agent, AgentPrompt, Predictor, Reflector, Refiner,
    Debater, Summarizer, Aggregator, LLMClient,
)

logger = logging.getLogger(__name__)


def extract_answer(text: str) -> str:
    """Extract answer from <answer>...</answer> tags or 'Answer:' prefix."""
    # Try <answer> tags first
    match = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL)
    if match:
        return match.group(1).strip()
    # Try "Answer:" prefix
    match = re.search(r"Answer:\s*(.*?)(?:\n|$)", text, re.DOTALL)
    if match:
        return match.group(1).strip()
    # Return last line as fallback
    lines = [l.strip() for l in text.strip().split("\n") if l.strip()]
    return lines[-1] if lines else text.strip()


class TopologyBlock:
    """Base class for a topology block that orchestrates agents."""

    def __init__(self, name: str, agents: list[Agent]):
        self.name = name
        self.agents = agents

    def execute(self, question: str, context: str = "", **kwargs) -> str:
        """Execute this block and return the result."""
        raise NotImplementedError

    def get_all_agents(self) -> list[Agent]:
        return list(self.agents)


class AggregateBlock(TopologyBlock):
    """
    Multiple predictors run in parallel, then aggregate via majority vote.
    Parameterized by N_a (number of parallel agents).
    """

    def __init__(
        self,
        llm: LLMClient,
        n_agents: int = 3,
        predictor_prompt: Optional[AgentPrompt] = None,
    ):
        predictors = [
            Predictor(llm, prompt=predictor_prompt)
            for _ in range(n_agents)
        ]
        self.aggregator = Aggregator(llm)
        super().__init__("aggregate", predictors + [self.aggregator])
        self.predictors = predictors
        self.n_agents = n_agents

    def execute(self, question: str, context: str = "", **kwargs) -> str:
        # Run all predictors
        predictions = []
        for pred in self.predictors:
            input_text = f"{question}\n{context}" if context else question
            result = pred.run(input_text)
            predictions.append(extract_answer(result))

        # Rule-based majority vote
        if len(predictions) >= 3:
            counter = Counter(predictions)
            majority = counter.most_common(1)[0][0]
            return majority

        # LLM-based aggregation for small groups
        result = self.aggregator.run(question, candidates=predictions)
        return extract_answer(result)


class ReflectBlock(TopologyBlock):
    """
    Predictor + Reflector loop for iterative refinement.
    Parameterized by N_r (number of reflection rounds).
    """

    def __init__(
        self,
        llm: LLMClient,
        n_rounds: int = 2,
        predictor_prompt: Optional[AgentPrompt] = None,
        reflector_prompt: Optional[AgentPrompt] = None,
    ):
        predictor = Predictor(llm, prompt=predictor_prompt)
        reflector = Reflector(llm, prompt=reflector_prompt)
        refiner = Refiner(llm)
        super().__init__("reflect", [predictor, reflector, refiner])
        self.predictor = predictor
        self.reflector = reflector
        self.refiner = refiner
        self.n_rounds = n_rounds

    def execute(self, question: str, context: str = "", **kwargs) -> str:
        input_text = f"{question}\n{context}" if context else question

        # Initial prediction
        answer = self.predictor.run(input_text)
        current_answer = extract_answer(answer)

        for _ in range(self.n_rounds):
            # Reflect
            reflection = self.reflector.run(
                input_text,
                question=question,
                answer=current_answer,
            )

            # Check if reflector says it's correct
            if "True" in reflection and "correctness" not in reflection.lower():
                break

            # Refine
            refined = self.refiner.run(
                input_text,
                question=question,
                previous_answer=current_answer,
                reflection=reflection,
            )
            current_answer = extract_answer(refined)

        return current_answer


class DebateBlock(TopologyBlock):
    """
    Multiple agents debate over multiple rounds.
    Parameterized by N_d (number of debate rounds) and num_debaters.
    """

    def __init__(
        self,
        llm: LLMClient,
        n_rounds: int = 2,
        n_debaters: int = 3,
        predictor_prompt: Optional[AgentPrompt] = None,
        debater_prompt: Optional[AgentPrompt] = None,
    ):
        predictors = [
            Predictor(llm, prompt=predictor_prompt)
            for _ in range(n_debaters)
        ]
        debaters = [
            Debater(llm, prompt=debater_prompt)
            for _ in range(n_debaters)
        ]
        self.aggregator = Aggregator(llm)
        super().__init__("debate", predictors + debaters + [self.aggregator])
        self.predictors = predictors
        self.debaters = debaters
        self.n_rounds = n_rounds
        self.n_debaters = n_debaters

    def execute(self, question: str, context: str = "", **kwargs) -> str:
        input_text = f"{question}\n{context}" if context else question

        # Initial predictions
        solutions = []
        for pred in self.predictors:
            result = pred.run(input_text)
            solutions.append(extract_answer(result))

        # Debate rounds
        for _ in range(self.n_rounds):
            new_solutions = []
            for i, debater in enumerate(self.debaters):
                other_solutions = [s for j, s in enumerate(solutions) if j != i]
                result = debater.run(
                    input_text,
                    question=question,
                    solutions=other_solutions,
                )
                new_solutions.append(extract_answer(result))
            solutions = new_solutions

        # Final aggregation
        result = self.aggregator.run(question, candidates=solutions)
        return extract_answer(result)


class SummarizeBlock(TopologyBlock):
    """Summarizer that condenses context before the main task."""

    def __init__(
        self,
        llm: LLMClient,
        summarizer_prompt: Optional[AgentPrompt] = None,
    ):
        summarizer = Summarizer(llm, prompt=summarizer_prompt)
        super().__init__("summarize", [summarizer])
        self.summarizer = summarizer

    def execute(self, question: str, context: str = "", **kwargs) -> str:
        summary = self.summarizer.run(
            question,
            question=question,
            context=context,
        )
        return summary


class Workflow:
    """
    A workflow composes multiple topology blocks into a sequential pipeline.
    Also supports DAG-based representation for MAPRO.
    """

    def __init__(self, blocks: list[TopologyBlock], predictor_block_idx: int = -1):
        self.blocks = blocks
        self.predictor_block_idx = predictor_block_idx  # which block produces the final answer

    def execute(self, question: str, context: str = "") -> str:
        """Execute the workflow sequentially."""
        current_context = context
        result = ""

        for i, block in enumerate(self.blocks):
            if isinstance(block, SummarizeBlock):
                # Summarize modifies context for downstream blocks
                current_context = block.execute(question, context=current_context)
            else:
                result = block.execute(question, context=current_context)

        return result

    def get_all_agents(self) -> list[Agent]:
        """Get all agents across all blocks."""
        agents = []
        for block in self.blocks:
            agents.extend(block.get_all_agents())
        return agents

    def count_agents(self) -> int:
        return len(self.get_all_agents())


# ============================================================
# DAG-based MAS representation (used by MAPRO)
# ============================================================

@dataclass
class DAGNode:
    """A node in the MAS DAG, representing an agent."""
    agent_id: int
    agent: Agent
    prompt_candidates: list[AgentPrompt] = field(default_factory=list)
    selected_prompt_idx: int = 0


@dataclass
class DAGEdge:
    """A directed edge in the MAS DAG (i → j means agent i's output is agent j's input)."""
    source: int
    target: int


class MASDAG:
    """
    Directed Acyclic Graph representation of a Multi-Agent System.
    Used for MAPRO's belief propagation algorithm.
    """

    def __init__(self):
        self.nodes: dict[int, DAGNode] = {}
        self.edges: list[DAGEdge] = []
        self._children: dict[int, list[int]] = {}
        self._parents: dict[int, list[int]] = {}

    def add_node(self, agent_id: int, agent: Agent):
        self.nodes[agent_id] = DAGNode(agent_id=agent_id, agent=agent)
        self._children.setdefault(agent_id, [])
        self._parents.setdefault(agent_id, [])

    def add_edge(self, source: int, target: int):
        self.edges.append(DAGEdge(source=source, target=target))
        self._children.setdefault(source, []).append(target)
        self._parents.setdefault(target, []).append(source)

    def get_children(self, node_id: int) -> list[int]:
        return self._children.get(node_id, [])

    def get_parents(self, node_id: int) -> list[int]:
        return self._parents.get(node_id, [])

    def get_root(self) -> int:
        """Find root node (node with no parents)."""
        for node_id in self.nodes:
            if not self.get_parents(node_id):
                return node_id
        raise ValueError("No root node found in DAG")

    def get_leaves(self) -> list[int]:
        """Find leaf nodes (nodes with no children)."""
        return [nid for nid in self.nodes if not self.get_children(nid)]

    def topological_sort(self) -> list[int]:
        """Return nodes in topological order."""
        visited = set()
        order = []

        def dfs(node_id):
            if node_id in visited:
                return
            visited.add(node_id)
            for child in self.get_children(node_id):
                dfs(child)
            order.append(node_id)

        for node_id in self.nodes:
            dfs(node_id)

        return list(reversed(order))

    @classmethod
    def from_chain(cls, agents: list[Agent]) -> "MASDAG":
        """Create a simple chain DAG from a list of agents."""
        dag = cls()
        for i, agent in enumerate(agents):
            dag.add_node(i, agent)
            if i > 0:
                dag.add_edge(i - 1, i)
        return dag
