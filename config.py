"""
Default hyperparameters and configuration for MASS and MAPRO.
"""
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class LLMConfig:
    """LLM API configuration."""
    model: str = "gpt-4o-mini"
    temperature: float = 0.7
    max_tokens: int = 4096
    api_key: Optional[str] = None      # defaults to OPENAI_API_KEY env var
    base_url: Optional[str] = None     # defaults to OPENAI_BASE_URL env var
    max_retries: int = 3
    retry_delay: float = 1.0


@dataclass
class MASSConfig:
    """Configuration for MASS (Multi-Agent System Search)."""
    # Stage 1: Block-level prompt optimization
    num_instruction_candidates: int = 10
    num_exemplars: int = 3
    optimization_rounds: int = 10
    # Stage 2: Topology search
    num_topology_samples: int = 10
    topology_eval_repeats: int = 3
    softmax_temperature: float = 0.05
    max_agents_budget: int = 10
    topology_order: list = field(default_factory=lambda: [
        "summarize", "reflect", "debate", "aggregate"
    ])
    # Stage 3: Workflow-level prompt optimization
    workflow_optimization_rounds: int = 5
    # General
    llm: LLMConfig = field(default_factory=LLMConfig)
    val_size: int = 50
    test_size: int = 100


@dataclass
class MAPROConfig:
    """Configuration for MAPRO (Multi-Agent Prompt Optimization)."""
    # Initialization
    num_candidates_K: int = 5
    num_preference_demos: int = 3
    mini_batch_size: int = 10
    # MAP Selection
    reward_temperature: float = 0.2
    # Policy Update
    mutation_strategy: str = "small_edit"
    # Termination
    patience: int = 3
    tolerance: float = 0.01
    max_iterations: int = 10
    # General
    llm: LLMConfig = field(default_factory=lambda: LLMConfig(temperature=0.2))
    val_size: int = 50
    test_size: int = 100
