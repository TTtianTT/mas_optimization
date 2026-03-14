"""
Evaluation module for multi-agent workflows.
Supports: math accuracy matching, code execution pass@1.
"""
import re
import json
import logging
import subprocess
import tempfile
from pathlib import Path
from typing import Callable, Optional

from tqdm import tqdm

from core.benchmarks import BenchmarkSample
from core.topology import Workflow, TopologyBlock

logger = logging.getLogger(__name__)


def normalize_math_answer(answer: str) -> str:
    """Normalize a math answer for comparison."""
    answer = answer.strip()
    # Remove LaTeX formatting
    answer = answer.replace("\\$", "").replace("$", "")
    answer = answer.replace("\\%", "%")
    answer = answer.replace("\\text{", "").replace("}", "")
    answer = answer.replace("\\mathrm{", "").replace("\\mathbf{", "")
    answer = answer.replace("\\frac", "frac")
    answer = answer.replace("\\left", "").replace("\\right", "")
    answer = answer.replace("\\cdot", "*")
    # Normalize whitespace
    answer = " ".join(answer.split())
    answer = answer.lower().strip()
    return answer


def math_accuracy(prediction: str, ground_truth: str) -> bool:
    """Check if a math prediction matches the ground truth."""
    pred = normalize_math_answer(prediction)
    gt = normalize_math_answer(ground_truth)

    if pred == gt:
        return True

    # Try numeric comparison
    try:
        pred_num = float(pred.replace(",", ""))
        gt_num = float(gt.replace(",", ""))
        return abs(pred_num - gt_num) < 1e-6
    except (ValueError, TypeError):
        pass

    # Substring match (for cases like "The answer is 42")
    if gt in pred or pred in gt:
        return True

    return False


def code_execution_pass(code: str, test_code: str, entry_point: str, timeout: int = 10) -> bool:
    """Execute generated code with test cases and check if it passes."""
    full_code = f"{code}\n\n{test_code}\n\ncheck({entry_point})\n"

    try:
        with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
            f.write(full_code)
            f.flush()
            result = subprocess.run(
                ["python", f.name],
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            return result.returncode == 0
    except (subprocess.TimeoutExpired, Exception) as e:
        logger.debug(f"Code execution failed: {e}")
        return False


def evaluate_workflow(
    workflow_or_block,
    samples: list[BenchmarkSample],
    benchmark_type: str = "math",
    verbose: bool = False,
) -> dict:
    """
    Evaluate a workflow or topology block on a set of samples.

    Returns:
        dict with 'accuracy', 'correct', 'total', 'predictions'
    """
    correct = 0
    total = len(samples)
    predictions = []

    for sample in tqdm(samples, desc="Evaluating", disable=not verbose):
        try:
            if isinstance(workflow_or_block, Workflow):
                prediction = workflow_or_block.execute(
                    question=sample.question,
                    context=sample.context,
                )
            elif isinstance(workflow_or_block, TopologyBlock):
                prediction = workflow_or_block.execute(
                    question=sample.question,
                    context=sample.context,
                )
            else:
                # Direct agent
                prediction = workflow_or_block.run(sample.question)

            # Evaluate based on benchmark type
            if benchmark_type == "math":
                is_correct = math_accuracy(prediction, sample.answer)
            elif benchmark_type in ("humaneval", "mbpp"):
                test_code = sample.metadata.get("test", "")
                entry_point = sample.metadata.get("entry_point", "")
                full_code = sample.question + prediction
                is_correct = code_execution_pass(full_code, test_code, entry_point)
            else:
                is_correct = normalize_math_answer(prediction) == normalize_math_answer(sample.answer)

            if is_correct:
                correct += 1

            predictions.append({
                "id": sample.id,
                "prediction": prediction,
                "ground_truth": sample.answer,
                "correct": is_correct,
            })

        except Exception as e:
            logger.warning(f"Error evaluating sample {sample.id}: {e}")
            predictions.append({
                "id": sample.id,
                "prediction": "",
                "ground_truth": sample.answer,
                "correct": False,
                "error": str(e),
            })

    accuracy = correct / total if total > 0 else 0.0

    result = {
        "accuracy": accuracy,
        "correct": correct,
        "total": total,
        "predictions": predictions,
    }

    logger.info(f"Evaluation: {correct}/{total} = {accuracy:.4f}")
    return result


def save_results(results: dict, path: str):
    """Save evaluation results to a JSON file."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    logger.info(f"Results saved to {path}")
