#!/usr/bin/env python3
"""
CLI entry point for running MASS (Multi-Agent System Search).

Usage:
    python run_mass.py --benchmark math --max_samples 20
    python run_mass.py --benchmark humaneval --model gpt-4o-mini --max_samples 10
"""
import argparse
import logging
import sys

from config import MASSConfig, LLMConfig
from mass.mass_pipeline import MASSPipeline


def main():
    parser = argparse.ArgumentParser(
        description="MASS: Multi-Agent System Search (MADO paper reproduction)"
    )
    parser.add_argument(
        "--benchmark", type=str, default="math",
        choices=["math", "humaneval", "mbpp"],
        help="Benchmark to evaluate on"
    )
    parser.add_argument(
        "--model", type=str, default="gpt-4o-mini",
        help="LLM model name"
    )
    parser.add_argument(
        "--max_samples", type=int, default=None,
        help="Maximum number of samples to use (for cost control)"
    )
    parser.add_argument(
        "--temperature", type=float, default=0.7,
        help="LLM temperature"
    )
    parser.add_argument(
        "--n_instruction_candidates", type=int, default=10,
        help="Number of instruction candidates to generate"
    )
    parser.add_argument(
        "--n_topology_samples", type=int, default=10,
        help="Number of topology samples to evaluate"
    )
    parser.add_argument(
        "--optimization_rounds", type=int, default=10,
        help="Number of TPE optimization rounds"
    )
    parser.add_argument(
        "--output_dir", type=str, default="results/mass",
        help="Directory to save results"
    )
    parser.add_argument(
        "--val_size", type=int, default=50,
        help="Validation set size"
    )
    parser.add_argument(
        "--test_size", type=int, default=100,
        help="Test set size"
    )
    parser.add_argument(
        "--dry_run", action="store_true",
        help="Quick test run with minimal samples"
    )
    parser.add_argument(
        "--verbose", action="store_true",
        help="Enable verbose logging"
    )

    args = parser.parse_args()

    # Setup logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Dry run overrides
    if args.dry_run:
        args.max_samples = 5
        args.n_instruction_candidates = 3
        args.n_topology_samples = 2
        args.optimization_rounds = 2
        args.val_size = 3
        args.test_size = 3

    # Build config
    config = MASSConfig(
        num_instruction_candidates=args.n_instruction_candidates,
        num_topology_samples=args.n_topology_samples,
        optimization_rounds=args.optimization_rounds,
        val_size=args.val_size,
        test_size=args.test_size,
        llm=LLMConfig(
            model=args.model,
            temperature=args.temperature,
        ),
    )

    # Run pipeline
    pipeline = MASSPipeline(config)
    results = pipeline.run(
        benchmark_name=args.benchmark,
        max_samples=args.max_samples,
        output_dir=args.output_dir,
    )

    print(f"\n{'='*60}")
    print(f"MASS Results on {args.benchmark}")
    print(f"{'='*60}")
    print(f"Test Accuracy: {results['test_accuracy']:.4f}")
    print(f"Best Topology: {results['best_topology']}")
    print(f"LLM Calls: {results['llm_stats']['total_calls']}")
    print(f"Total Tokens: {results['llm_stats']['total_tokens']}")
    print(f"Time: {results['elapsed_seconds']:.1f}s")


if __name__ == "__main__":
    main()
