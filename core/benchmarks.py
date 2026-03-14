"""
Benchmark data loaders for MATH and HumanEval.
Provides train/val/test splits and evaluation functions.
"""
import re
import logging
import subprocess
import tempfile
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class BenchmarkSample:
    """A single benchmark sample."""
    id: str
    question: str
    answer: str  # ground-truth
    context: str = ""  # optional context
    metadata: dict = None

    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


class BenchmarkLoader:
    """Base class for loading benchmark datasets."""

    def __init__(self, name: str, val_size: int = 50, test_size: int = 100):
        self.name = name
        self.val_size = val_size
        self.test_size = test_size

    def load(self, max_samples: Optional[int] = None) -> tuple[list[BenchmarkSample], list[BenchmarkSample], list[BenchmarkSample]]:
        """Load and return (train, val, test) splits."""
        raise NotImplementedError


class MATHLoader(BenchmarkLoader):
    """Load MATH dataset from Hugging Face."""

    def __init__(self, val_size: int = 50, test_size: int = 100):
        super().__init__("math", val_size, test_size)

    def load(self, max_samples: Optional[int] = None) -> tuple[list[BenchmarkSample], list[BenchmarkSample], list[BenchmarkSample]]:
        from datasets import load_dataset, concatenate_datasets

        # Try loading MATH dataset with fallback options
        dataset = None

        # Option 1: EleutherAI version (requires specifying subject configs)
        try:
            configs = [
                "algebra", "counting_and_probability", "geometry",
                "intermediate_algebra", "number_theory", "prealgebra", "precalculus",
            ]
            train_parts, test_parts = [], []
            for cfg in configs:
                ds = load_dataset("EleutherAI/hendrycks_math", cfg)
                if "train" in ds:
                    train_parts.append(ds["train"])
                if "test" in ds:
                    test_parts.append(ds["test"])
            train_data = concatenate_datasets(train_parts) if train_parts else []
            test_data = concatenate_datasets(test_parts) if test_parts else []
            logger.info("Loaded MATH dataset from 'EleutherAI/hendrycks_math'")
        except Exception as e1:
            logger.debug(f"EleutherAI/hendrycks_math failed: {e1}")
            # Option 2: Original hendrycks path
            try:
                ds = load_dataset("hendrycks/competition_math")
                train_data = ds.get("train", [])
                test_data = ds.get("test", [])
                logger.info("Loaded MATH dataset from 'hendrycks/competition_math'")
            except Exception as e2:
                raise RuntimeError(
                    f"Could not load MATH dataset from any source.\n"
                    f"  Error 1 (EleutherAI): {e1}\n"
                    f"  Error 2 (hendrycks): {e2}\n"
                    f"Please check your internet connection."
                )

        # Convert to samples
        train_samples = []
        for i, item in enumerate(train_data):
            if max_samples and i >= max_samples:
                break
            answer = self._extract_boxed_answer(item.get("solution", ""))
            train_samples.append(BenchmarkSample(
                id=f"math_train_{i}",
                question=item["problem"],
                answer=answer,
                metadata={"level": item.get("level", ""), "type": item.get("type", "")},
            ))

        test_samples = []
        for i, item in enumerate(test_data):
            if max_samples and i >= max_samples:
                break
            answer = self._extract_boxed_answer(item.get("solution", ""))
            test_samples.append(BenchmarkSample(
                id=f"math_test_{i}",
                question=item["problem"],
                answer=answer,
                metadata={"level": item.get("level", ""), "type": item.get("type", "")},
            ))

        # Split train into train + val
        val_split = min(self.val_size, len(train_samples) // 5)
        val_samples = train_samples[:val_split]
        train_samples = train_samples[val_split:]

        # Limit test size
        if self.test_size:
            test_samples = test_samples[:self.test_size]

        logger.info(f"MATH loaded: train={len(train_samples)}, val={len(val_samples)}, test={len(test_samples)}")
        return train_samples, val_samples, test_samples

    @staticmethod
    def _extract_boxed_answer(solution: str) -> str:
        """Extract \\boxed{...} answer from MATH solution."""
        # Find the last \\boxed{...}
        pattern = r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}"
        matches = re.findall(pattern, solution)
        if matches:
            return matches[-1]
        return solution.strip().split("\n")[-1]


class HumanEvalLoader(BenchmarkLoader):
    """Load HumanEval dataset from Hugging Face."""

    def __init__(self, val_size: int = 50, test_size: int = 100):
        super().__init__("humaneval", val_size, test_size)

    def load(self, max_samples: Optional[int] = None) -> tuple[list[BenchmarkSample], list[BenchmarkSample], list[BenchmarkSample]]:
        from datasets import load_dataset

        dataset = load_dataset("openai/openai_humaneval")
        data = dataset["test"]  # HumanEval only has test split

        all_samples = []
        for i, item in enumerate(data):
            if max_samples and i >= max_samples:
                break
            all_samples.append(BenchmarkSample(
                id=item["task_id"],
                question=item["prompt"],
                answer=item["canonical_solution"],
                context=item.get("prompt", ""),
                metadata={
                    "entry_point": item["entry_point"],
                    "test": item["test"],
                },
            ))

        # Split: first portion for optimization (train+val), rest for test
        n_opt = min(len(all_samples) * 2 // 3, 100)
        opt_samples = all_samples[:n_opt]
        test_samples = all_samples[n_opt:]

        val_split = min(self.val_size, len(opt_samples) // 3)
        val_samples = opt_samples[:val_split]
        train_samples = opt_samples[val_split:]

        if self.test_size:
            test_samples = test_samples[:self.test_size]

        logger.info(f"HumanEval loaded: train={len(train_samples)}, val={len(val_samples)}, test={len(test_samples)}")
        return train_samples, val_samples, test_samples


class MBPPLoader(BenchmarkLoader):
    """Load MBPP dataset from Hugging Face."""

    def __init__(self, val_size: int = 50, test_size: int = 100):
        super().__init__("mbpp", val_size, test_size)

    def load(self, max_samples: Optional[int] = None) -> tuple[list[BenchmarkSample], list[BenchmarkSample], list[BenchmarkSample]]:
        from datasets import load_dataset

        dataset = load_dataset("google-research-datasets/mbpp", "sanitized")

        train_data = list(dataset.get("train", []))
        test_data = list(dataset.get("test", []))

        def to_samples(data, prefix):
            samples = []
            for i, item in enumerate(data):
                if max_samples and i >= max_samples:
                    break
                test_cases = "\n".join(item.get("test_list", []))
                samples.append(BenchmarkSample(
                    id=f"{prefix}_{item.get('task_id', i)}",
                    question=item["prompt"],
                    answer=item["code"],
                    metadata={"test_list": item.get("test_list", [])},
                ))
            return samples

        train_samples = to_samples(train_data, "mbpp_train")
        test_samples = to_samples(test_data, "mbpp_test")

        val_split = min(self.val_size, len(train_samples) // 5)
        val_samples = train_samples[:val_split]
        train_samples = train_samples[val_split:]

        if self.test_size:
            test_samples = test_samples[:self.test_size]

        logger.info(f"MBPP loaded: train={len(train_samples)}, val={len(val_samples)}, test={len(test_samples)}")
        return train_samples, val_samples, test_samples


def get_loader(benchmark_name: str, **kwargs) -> BenchmarkLoader:
    """Factory function to get a benchmark loader by name."""
    loaders = {
        "math": MATHLoader,
        "humaneval": HumanEvalLoader,
        "mbpp": MBPPLoader,
    }
    if benchmark_name not in loaders:
        raise ValueError(f"Unknown benchmark: {benchmark_name}. Available: {list(loaders.keys())}")
    return loaders[benchmark_name](**kwargs)
