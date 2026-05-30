from __future__ import annotations


class AgentError(Exception):
    """Base error for agent failures."""


class ContextOverflowError(AgentError):
    """Context window exceeded even after compaction."""


class ToolExecutionError(AgentError):
    """A tool failed during execution."""

    def __init__(self, tool_name: str, original_error: Exception) -> None:
        self.tool_name = tool_name
        self.original_error = original_error
        super().__init__(f"Tool '{tool_name}' failed: {original_error}")


class StreamError(AgentError):
    """Streaming failed, fallback attempted."""


class ApprovalDeniedError(AgentError):
    """User denied tool execution."""

    def __init__(self, tool_name: str) -> None:
        self.tool_name = tool_name
        super().__init__(f"Tool '{tool_name}' was denied by user")


def is_context_overflow_error(error_message: str) -> bool:
    """Check if an error message indicates context overflow."""
    msg_lower = error_message.lower()
    overflow_indicators = [
        "context length",
        "context window",
        "maximum context",
        "too many tokens",
        "input length",
        "reduce the length",
        "token limit",
    ]
    return any(indicator in msg_lower for indicator in overflow_indicators)


def format_user_facing_error(error_message: str, provider: str) -> str:
    """Format an error message for display to the user."""
    if is_context_overflow_error(error_message):
        return (
            f"The conversation exceeded {provider}'s context limit. "
            "I've cleared older messages and you can try again."
        )
    return f"{provider} error: {error_message}"
