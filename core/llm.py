"""
LLM API abstraction layer with retry logic and token tracking.
Supports any OpenAI-compatible API (OpenAI, DeepSeek, vLLM, etc.)
"""
import os
import asyncio
import logging
from typing import Optional

from openai import OpenAI, AsyncOpenAI
from tenacity import retry, stop_after_attempt, wait_exponential

logger = logging.getLogger(__name__)


class LLMClient:
    """Unified LLM client wrapping OpenAI-compatible APIs."""

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        temperature: float = 0.7,
        max_tokens: int = 4096,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        max_retries: int = 3,
    ):
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_retries = max_retries

        api_key = api_key or os.environ.get("OPENAI_API_KEY")
        base_url = base_url or os.environ.get("OPENAI_BASE_URL")

        if not api_key:
            raise ValueError(
                "LLM API key is required. Set it up via one of:\n"
                "  1. Environment variable:  export OPENAI_API_KEY='your-key'\n"
                "  2. For DeepSeek:          export OPENAI_API_KEY='your-key' OPENAI_BASE_URL='https://api.deepseek.com/v1'\n"
                "  3. Pass directly:         LLMClient(api_key='your-key')\n"
            )

        kwargs = {"api_key": api_key}
        if base_url:
            kwargs["base_url"] = base_url

        self.client = OpenAI(**kwargs)
        self.async_client = AsyncOpenAI(**kwargs)

        # Token tracking
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.total_calls = 0

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, max=30))
    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        """Generate a response from the LLM (synchronous)."""
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature or self.temperature,
            max_tokens=max_tokens or self.max_tokens,
        )

        # Track tokens
        if response.usage:
            self.total_prompt_tokens += response.usage.prompt_tokens
            self.total_completion_tokens += response.usage.completion_tokens
        self.total_calls += 1

        return response.choices[0].message.content or ""

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, max=30))
    async def agenerate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        """Generate a response from the LLM (async)."""
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        response = await self.async_client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature or self.temperature,
            max_tokens=max_tokens or self.max_tokens,
        )

        if response.usage:
            self.total_prompt_tokens += response.usage.prompt_tokens
            self.total_completion_tokens += response.usage.completion_tokens
        self.total_calls += 1

        return response.choices[0].message.content or ""

    async def batch_generate(
        self,
        prompts: list[str],
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_concurrency: int = 5,
    ) -> list[str]:
        """Generate responses for multiple prompts concurrently."""
        semaphore = asyncio.Semaphore(max_concurrency)

        async def _limited(p):
            async with semaphore:
                return await self.agenerate(p, system_prompt, temperature)

        return await asyncio.gather(*[_limited(p) for p in prompts])

    def get_stats(self) -> dict:
        return {
            "total_calls": self.total_calls,
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_completion_tokens": self.total_completion_tokens,
            "total_tokens": self.total_prompt_tokens + self.total_completion_tokens,
        }

    @classmethod
    def from_config(cls, config) -> "LLMClient":
        """Create LLMClient from a LLMConfig dataclass."""
        return cls(
            model=config.model,
            temperature=config.temperature,
            max_tokens=config.max_tokens,
            api_key=config.api_key,
            base_url=config.base_url,
            max_retries=config.max_retries,
        )
