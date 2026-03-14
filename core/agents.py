"""
Agent base classes and pre-defined agent types for multi-agent systems.
Supports: Predictor, Reflector, Refiner, Debater, Summarizer, Aggregator.
"""
import logging
from dataclasses import dataclass, field
from typing import Optional
from core.llm import LLMClient

logger = logging.getLogger(__name__)


@dataclass
class AgentPrompt:
    """Encapsulates an agent's prompt components."""
    instruction: str = ""
    exemplars: list[str] = field(default_factory=list)

    def render(self) -> str:
        """Render full prompt text (instruction + exemplars)."""
        parts = []
        if self.instruction:
            parts.append(self.instruction)
        for i, ex in enumerate(self.exemplars, 1):
            parts.append(f"\n--- Example {i} ---\n{ex}")
        return "\n".join(parts)

    def copy(self) -> "AgentPrompt":
        return AgentPrompt(
            instruction=self.instruction,
            exemplars=list(self.exemplars),
        )


class Agent:
    """Base class for an LLM-based agent in a multi-agent system."""

    def __init__(
        self,
        name: str,
        role: str,
        prompt: AgentPrompt,
        llm: LLMClient,
    ):
        self.name = name
        self.role = role  # e.g. "predictor", "reflector"
        self.prompt = prompt
        self.llm = llm

    def run(self, input_text: str, **kwargs) -> str:
        """Execute agent with its prompt and given input."""
        full_prompt = self._build_prompt(input_text, **kwargs)
        response = self.llm.generate(full_prompt)
        return response

    def _build_prompt(self, input_text: str, **kwargs) -> str:
        """Construct the full prompt sent to the LLM."""
        parts = [self.prompt.render()]
        parts.append(f"\n---\n{input_text}")
        return "\n".join(parts)

    def copy_with_prompt(self, new_prompt: AgentPrompt) -> "Agent":
        """Create a copy of this agent with a different prompt."""
        return Agent(
            name=self.name,
            role=self.role,
            prompt=new_prompt,
            llm=self.llm,
        )


# ============================================================
# Pre-defined Agent Types
# ============================================================

class Predictor(Agent):
    """Primary agent that produces an answer/solution."""

    def __init__(self, llm: LLMClient, prompt: Optional[AgentPrompt] = None):
        default_prompt = AgentPrompt(
            instruction="Let's think step by step and then solve the task."
        )
        super().__init__(
            name="predictor",
            role="predictor",
            prompt=prompt or default_prompt,
            llm=llm,
        )

    def _build_prompt(self, input_text: str, **kwargs) -> str:
        parts = [self.prompt.render()]
        parts.append(f"\n---\nQuestion: {input_text}")
        parts.append("Reasoning: Let's think step by step in order to produce the answer. We ...")
        parts.append("Answer: ")
        return "\n".join(parts)


class Reflector(Agent):
    """Agent that reviews and critiques another agent's output."""

    def __init__(self, llm: LLMClient, prompt: Optional[AgentPrompt] = None):
        default_prompt = AgentPrompt(
            instruction=(
                "Please review the answer above and criticize on where might be wrong. "
                "If you are absolutely sure it is correct, output 'True' in 'correctness'."
            )
        )
        super().__init__(
            name="reflector",
            role="reflector",
            prompt=prompt or default_prompt,
            llm=llm,
        )

    def _build_prompt(self, input_text: str, **kwargs) -> str:
        question = kwargs.get("question", "")
        answer = kwargs.get("answer", "")
        parts = [self.prompt.render()]
        parts.append(f"\n---\nQuestion: {question}")
        parts.append(f"Text: {answer}")
        parts.append("Reasoning: Let's think step by step in order to produce the correctness. We ...")
        parts.append("Feedback: ")
        parts.append("Correctness: True/False indicating if answer is correct given the question.")
        return "\n".join(parts)


class Refiner(Agent):
    """Agent that re-solves a task using previous attempts and feedback."""

    def __init__(self, llm: LLMClient, prompt: Optional[AgentPrompt] = None):
        default_prompt = AgentPrompt(
            instruction=(
                "Given previous attempts and feedback, carefully consider where you could go "
                "wrong in your latest attempt. Using insights from previous attempts, try to "
                "solve the task better. Show your final answer bracketed between <answer> and </answer>."
            )
        )
        super().__init__(
            name="refiner",
            role="refiner",
            prompt=prompt or default_prompt,
            llm=llm,
        )

    def _build_prompt(self, input_text: str, **kwargs) -> str:
        question = kwargs.get("question", "")
        previous_answer = kwargs.get("previous_answer", "")
        reflection = kwargs.get("reflection", "")
        parts = [self.prompt.render()]
        parts.append(f"\n---\nQuestion: {question}")
        parts.append(f"Previous answer: {previous_answer}")
        parts.append(f"Reflection: {reflection}")
        parts.append("Thinking: ")
        parts.append("Answer: ")
        return "\n".join(parts)


class Debater(Agent):
    """Agent that debates by examining solutions from other agents."""

    def __init__(self, llm: LLMClient, prompt: Optional[AgentPrompt] = None):
        default_prompt = AgentPrompt(
            instruction=(
                "These are the solutions to the question from other agents. "
                "Examine the solutions from other agents in your rationale, "
                "finish by giving an updated answer. Show your final answer "
                "bracketed between <answer> and </answer> at the end."
            )
        )
        super().__init__(
            name="debater",
            role="debater",
            prompt=prompt or default_prompt,
            llm=llm,
        )

    def _build_prompt(self, input_text: str, **kwargs) -> str:
        question = kwargs.get("question", "")
        solutions = kwargs.get("solutions", [])
        parts = [self.prompt.render()]
        parts.append(f"\n---\nQuestion: {question}")
        solutions_text = "\n".join(f"Agent {i+1}: {s}" for i, s in enumerate(solutions))
        parts.append(f"Solutions:\n{solutions_text}")
        parts.append("Reasoning: Let's think step by step in order to examine the solutions. We ...")
        parts.append("Answer: The updated answer for the question. Do not repeat Answer:")
        return "\n".join(parts)


class Summarizer(Agent):
    """Agent that summarizes relevant context for a task."""

    def __init__(self, llm: LLMClient, prompt: Optional[AgentPrompt] = None):
        default_prompt = AgentPrompt(
            instruction=(
                "Based on the question, retrieve relevant information from context "
                "that is ONLY helpful in answering the question. Include all key information. "
                "Do not repeat context."
            )
        )
        super().__init__(
            name="summarizer",
            role="summarizer",
            prompt=prompt or default_prompt,
            llm=llm,
        )

    def _build_prompt(self, input_text: str, **kwargs) -> str:
        question = kwargs.get("question", "")
        context = kwargs.get("context", "")
        parts = [self.prompt.render()]
        parts.append(f"\n---\nQuestion: {question}")
        parts.append(f"Context: {context}")
        parts.append("Summary: Only generate the summary. Start with Summary:")
        return "\n".join(parts)


class Aggregator(Agent):
    """Agent that aggregates multiple predictions via majority vote."""

    def __init__(self, llm: LLMClient, prompt: Optional[AgentPrompt] = None):
        default_prompt = AgentPrompt(
            instruction=(
                "You are given multiple candidate answers. Select the most "
                "consistent and correct answer. Output only the final answer."
            )
        )
        super().__init__(
            name="aggregator",
            role="aggregator",
            prompt=prompt or default_prompt,
            llm=llm,
        )

    def _build_prompt(self, input_text: str, **kwargs) -> str:
        candidates = kwargs.get("candidates", [])
        parts = [self.prompt.render()]
        parts.append(f"\n---\nQuestion: {input_text}")
        for i, c in enumerate(candidates, 1):
            parts.append(f"Candidate {i}: {c}")
        parts.append("Final Answer: ")
        return "\n".join(parts)
