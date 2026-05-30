from __future__ import annotations

from typing import Optional


class TokenCounter:
    """Token counting with tiktoken support, falling back to character heuristics."""

    def __init__(self, model_name: str = "deepseek-chat") -> None:
        self._model = model_name
        self._encoding = self._load_encoding()

    def _load_encoding(self):
        try:
            import tiktoken

            return tiktoken.get_encoding("cl100k_base")
        except ImportError:
            return None

    def count(self, text: str) -> int:
        """Count tokens in a text string."""
        if self._encoding:
            return len(self._encoding.encode(text))
        return max(1, len(text) // 4)

    def count_messages(self, messages: list) -> int:
        """Count total tokens across a message list."""
        total = 0
        for msg in messages:
            content = getattr(msg, "content", "")
            if isinstance(content, str):
                total += self.count(content)
            elif isinstance(content, list):
                for block in content:
                    if isinstance(block, dict):
                        text = block.get("text", "") or str(block)
                        total += self.count(text)
                    else:
                        total += self.count(str(block))
            else:
                total += self.count(str(content))
            # Add overhead per message (~4 tokens for role formatting)
            total += 4
        return total

    def get_usage(self) -> dict:
        """Return a usage summary (compatibility with external tracking)."""
        return {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}


class TokenUsageTracker:
    """Tracks cumulative token usage across an agent run."""

    def __init__(self) -> None:
        self.input_tokens = 0
        self.output_tokens = 0
        self.total_tokens = 0

    def add(self, usage: Optional[dict]) -> None:
        """Add usage from an LLM call."""
        if usage is None:
            return
        self.input_tokens += usage.get("input_tokens", 0)
        self.output_tokens += usage.get("output_tokens", 0)
        self.total_tokens += usage.get("total_tokens", 0)

    def get_usage(self) -> dict:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
        }

    def get_tokens_per_second(self, total_time_ms: float) -> Optional[float]:
        if total_time_ms <= 0:
            return None
        return self.output_tokens / (total_time_ms / 1000)
