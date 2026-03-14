#!/usr/bin/env python3
"""
CLI entry point for running MAPRO (Multi-Agent Prompt Optimization).

Usage:
    python run_mapro.py --benchmark math --max_samples 20
    python run_mapro.py --benchmark humaneval --model gpt-4o-mini --max_samples 10
"""
import argparse
import logging
import sys

from config import MAPROConfig, LLMConfig
from mapro.mapro_pipeline import MAPROPipeline


def main():
    parser = argparse.ArgumentParser(
        description="MAPRO: Multi-Agent Prompt Optimization (paper reproduction)"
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
        "--temperature", type=float, default=0.2,
        help="LLM temperature"
    )
    parser.add_argument(
        "--K", type=int, default=5,
        help="Number of prompt candidates per agent"
    )
    parser.add_argument(
        "--max_iterations", type=int, default=10,
        help="Maximum optimization iterations"
    )
    parser.add_argument(
        "--patience", type=int, default=3,
        help="Patience window for convergence"
    )
    parser.add_argument(
        "--tolerance", type=float, default=0.01,
        help="Minimum improvement threshold"
    )
    parser.add_argument(
        "--output_dir", type=str, default="results/mapro",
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
        args.K = 3
        args.max_iterations = 2
        args.patience = 1
        args.val_size = 3
        args.test_size = 3

    # Build config
    config = MAPROConfig(
        num_candidates_K=args.K,
        max_iterations=args.max_iterations,
        patience=args.patience,
        tolerance=args.tolerance,
        val_size=args.val_size,
        test_size=args.test_size,
        llm=LLMConfig(
            model=args.model,
            temperature=args.temperature,
        ),
    )

    # Run pipeline
    pipeline = MAPROPipeline(config)
    results = pipeline.run(
        benchmark_name=args.benchmark,
        max_samples=args.max_samples,
        output_dir=args.output_dir,
    )

    print(f"\n{'='*60}")
    print(f"MAPRO Results on {args.benchmark}")
    print(f"{'='*60}")
    print(f"Test Accuracy: {results['test_accuracy']:.4f}")
    print(f"Best Val Accuracy: {results['best_val_accuracy']:.4f}")
    print(f"Iterations: {results['num_iterations']}")
    print(f"LLM Calls: {results['llm_stats']['total_calls']}")
    print(f"Total Tokens: {results['llm_stats']['total_tokens']}")
    print(f"Time: {results['elapsed_seconds']:.1f}s")

    # Print optimization trajectory
    print(f"\nOptimization Trajectory:")
    for t in results['optimization_trajectory']:
        print(f"  Iter {t['iteration']}: val_acc={t['val_accuracy']:.4f}")


if __name__ == "__main__":
    main()
