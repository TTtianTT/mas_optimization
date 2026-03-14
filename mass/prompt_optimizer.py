"""
MASS Stage 1 & 3: Prompt Optimization using TPE-based Bayesian approach.
Implements instruction candidate generation, exemplar bootstrapping,
and TPE-based selection (simplified MIPRO-style optimizer).
"""
import logging
import random
from typing import Optional

import numpy as np

from core.llm import LLMClient
from core.agents import Agent, AgentPrompt
from core.benchmarks import BenchmarkSample
from core.evaluation import evaluate_workflow

logger = logging.getLogger(__name__)


# ============================================================
# Instruction candidate generation
# ============================================================

INSTRUCTION_GENERATION_PROMPT = """You are an expert prompt engineer. Your task is to generate a diverse set of instruction candidates for an AI agent.

The agent's role is: {role}
The task description: {task_description}

Here is a summary of the dataset the agent will work on:
{dataset_summary}

{current_instruction_section}

Generate {n_candidates} different instruction candidates that could help the agent perform better at the task. Each instruction should be semantically different, providing different strategies, perspectives, or approaches.

Output each instruction on a separate line, prefixed with "INSTRUCTION: "
"""

EXEMPLAR_BOOTSTRAP_PROMPT = """You are given a question and a correct answer. Generate a concise few-shot exemplar showing how to solve this question step by step.

Question: {question}
Correct Answer: {answer}

Output a complete exemplar showing the reasoning process and answer:
"""


def generate_dataset_summary(
    llm: LLMClient,
    samples: list[BenchmarkSample],
    max_examples: int = 5,
) -> str:
    """Generate a summary of the dataset for prompt optimization."""
    example_texts = []
    for s in samples[:max_examples]:
        example_texts.append(f"  Q: {s.question[:200]}...\n  A: {s.answer[:100]}")

    examples_str = "\n".join(example_texts)
    prompt = (
        f"Here are {min(max_examples, len(samples))} examples from a dataset with "
        f"{len(samples)} total samples:\n{examples_str}\n\n"
        f"Provide a brief 2-3 sentence summary of what this dataset is about and "
        f"what kind of answers are expected."
    )
    return llm.generate(prompt, temperature=0.3)


def generate_instruction_candidates(
    llm: LLMClient,
    role: str,
    task_description: str,
    dataset_summary: str,
    n_candidates: int = 10,
    current_instruction: str = "",
) -> list[str]:
    """Generate diverse instruction candidates using LLM."""
    current_section = ""
    if current_instruction:
        current_section = f"The current instruction is:\n{current_instruction}\n\nGenerate DIFFERENT instructions that could potentially perform better."

    prompt = INSTRUCTION_GENERATION_PROMPT.format(
        role=role,
        task_description=task_description,
        dataset_summary=dataset_summary,
        n_candidates=n_candidates,
        current_instruction_section=current_section,
    )

    response = llm.generate(prompt, temperature=0.9)

    # Parse instructions
    candidates = []
    for line in response.split("\n"):
        line = line.strip()
        if line.startswith("INSTRUCTION:"):
            instruction = line[len("INSTRUCTION:"):].strip()
            if instruction:
                candidates.append(instruction)
        elif line and len(candidates) < n_candidates and not line.startswith("#"):
            # Fallback: treat non-empty lines as candidates
            if len(line) > 20:
                candidates.append(line)

    # Ensure we have enough candidates
    if current_instruction and current_instruction not in candidates:
        candidates.insert(0, current_instruction)

    return candidates[:n_candidates]


def bootstrap_exemplars(
    llm: LLMClient,
    agent: Agent,
    samples: list[BenchmarkSample],
    n_exemplars: int = 3,
    benchmark_type: str = "math",
) -> list[str]:
    """
    Bootstrap exemplars from the agent's own correct predictions.
    If no correct predictions, generate from ground truth.
    """
    from core.evaluation import math_accuracy, normalize_math_answer

    correct_exemplars = []

    # Try to get correct predictions from the agent
    subset = random.sample(samples, min(len(samples), n_exemplars * 3))
    for sample in subset:
        try:
            prediction = agent.run(sample.question)
            if benchmark_type == "math":
                is_correct = math_accuracy(prediction, sample.answer)
            else:
                is_correct = False  # Code evaluation is expensive, skip for bootstrapping

            if is_correct:
                exemplar = f"Question: {sample.question}\nReasoning: {prediction}\nAnswer: {sample.answer}"
                correct_exemplars.append(exemplar)
                if len(correct_exemplars) >= n_exemplars:
                    break
        except Exception as e:
            logger.debug(f"Error bootstrapping: {e}")
            continue

    # Fallback: generate exemplars from ground truth
    while len(correct_exemplars) < n_exemplars and samples:
        sample = random.choice(samples)
        prompt = EXEMPLAR_BOOTSTRAP_PROMPT.format(
            question=sample.question,
            answer=sample.answer,
        )
        exemplar = llm.generate(prompt, temperature=0.5)
        correct_exemplars.append(exemplar)

    return correct_exemplars[:n_exemplars]


# ============================================================
# TPE-based Bayesian Prompt Optimization (simplified MIPRO)
# ============================================================

class TPEPromptOptimizer:
    """
    Tree-structured Parzen Estimator for prompt optimization.
    Simplified version of MIPRO that jointly optimizes instructions and exemplars.
    """

    def __init__(
        self,
        llm: LLMClient,
        n_instruction_candidates: int = 10,
        n_exemplars: int = 3,
        n_rounds: int = 10,
    ):
        self.llm = llm
        self.n_instruction_candidates = n_instruction_candidates
        self.n_exemplars = n_exemplars
        self.n_rounds = n_rounds

    def optimize(
        self,
        agent: Agent,
        val_samples: list[BenchmarkSample],
        train_samples: list[BenchmarkSample],
        benchmark_type: str = "math",
        task_description: str = "",
    ) -> AgentPrompt:
        """
        Optimize agent prompt using TPE-based Bayesian optimization.

        1. Generate instruction candidates
        2. Bootstrap exemplars
        3. Use TPE to find best (instruction, exemplar) combination
        """
        logger.info(f"Starting TPE optimization for agent '{agent.name}' ({self.n_rounds} rounds)")

        # Generate dataset summary
        dataset_summary = generate_dataset_summary(self.llm, train_samples)

        # Generate instruction candidates
        instructions = generate_instruction_candidates(
            self.llm,
            role=agent.role,
            task_description=task_description or f"Solve {benchmark_type} problems",
            dataset_summary=dataset_summary,
            n_candidates=self.n_instruction_candidates,
            current_instruction=agent.prompt.instruction,
        )
        logger.info(f"Generated {len(instructions)} instruction candidates")

        # Bootstrap exemplars
        exemplars = bootstrap_exemplars(
            self.llm, agent, train_samples,
            n_exemplars=self.n_exemplars * 2,  # generate extra for selection
            benchmark_type=benchmark_type,
        )
        logger.info(f"Bootstrapped {len(exemplars)} exemplars")

        # TPE optimization loop
        best_score = -1.0
        best_prompt = agent.prompt.copy()
        trial_history = []

        for round_idx in range(self.n_rounds):
            # Sample instruction and exemplars based on TPE
            if round_idx < 3 or not trial_history:
                # Random exploration for first few rounds
                instr_idx = random.randrange(len(instructions))
                sel_exemplars = random.sample(
                    exemplars,
                    min(self.n_exemplars, len(exemplars)),
                )
            else:
                # TPE-guided selection based on history
                instr_idx = self._tpe_sample_instruction(
                    trial_history, len(instructions)
                )
                sel_exemplars = self._tpe_sample_exemplars(
                    trial_history, exemplars
                )

            # Create candidate prompt
            candidate_prompt = AgentPrompt(
                instruction=instructions[instr_idx],
                exemplars=sel_exemplars,
            )

            # Evaluate candidate
            test_agent = agent.copy_with_prompt(candidate_prompt)
            result = evaluate_workflow(
                test_agent,
                val_samples,
                benchmark_type=benchmark_type,
            )
            score = result["accuracy"]

            trial_history.append({
                "round": round_idx,
                "instr_idx": instr_idx,
                "exemplar_indices": [exemplars.index(e) for e in sel_exemplars if e in exemplars],
                "score": score,
            })

            if score > best_score:
                best_score = score
                best_prompt = candidate_prompt
                logger.info(f"  Round {round_idx+1}/{self.n_rounds}: New best score = {score:.4f}")
            else:
                logger.info(f"  Round {round_idx+1}/{self.n_rounds}: Score = {score:.4f} (best = {best_score:.4f})")

        logger.info(f"Optimization complete. Best score: {best_score:.4f}")
        return best_prompt

    def _tpe_sample_instruction(
        self,
        history: list[dict],
        n_instructions: int,
    ) -> int:
        """
        TPE-based instruction selection.
        Split history into good/bad by median, sample from good distribution.
        """
        if not history:
            return random.randrange(n_instructions)

        scores = [h["score"] for h in history]
        median = np.median(scores)

        # Good trials (above median)
        good_indices = [h["instr_idx"] for h in history if h["score"] >= median]
        bad_indices = [h["instr_idx"] for h in history if h["score"] < median]

        if not good_indices:
            return random.randrange(n_instructions)

        # Count frequencies in good set
        counts = np.zeros(n_instructions)
        for idx in good_indices:
            counts[idx] += 1

        # Add Laplace smoothing
        counts += 1
        probs = counts / counts.sum()

        return np.random.choice(n_instructions, p=probs)

    def _tpe_sample_exemplars(
        self,
        history: list[dict],
        exemplars: list[str],
    ) -> list[str]:
        """
        TPE-based exemplar selection.
        Favor exemplar combinations that appeared in good trials.
        """
        if not history or not exemplars:
            return random.sample(exemplars, min(self.n_exemplars, len(exemplars)))

        scores = [h["score"] for h in history]
        median = np.median(scores)

        # Good trials' exemplar indices
        good_exemplar_indices = []
        for h in history:
            if h["score"] >= median:
                good_exemplar_indices.extend(h.get("exemplar_indices", []))

        if not good_exemplar_indices:
            return random.sample(exemplars, min(self.n_exemplars, len(exemplars)))

        # Build probability over exemplar indices
        n_ex = len(exemplars)
        counts = np.zeros(n_ex)
        for idx in good_exemplar_indices:
            if idx < n_ex:
                counts[idx] += 1
        counts += 1  # Laplace smoothing
        probs = counts / counts.sum()

        # Sample exemplars based on TPE distribution
        selected = np.random.choice(
            n_ex,
            size=min(self.n_exemplars, n_ex),
            replace=False,
            p=probs,
        )
        return [exemplars[i] for i in selected]
