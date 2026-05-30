from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional


@dataclass
class AgentConfig:
    """Configuration for the Agent."""

    model: str = "deepseek-chat"
    max_iterations: int = 10
    memory_enabled: bool = True
    signal: Optional[object] = None
    request_tool_approval: Optional[Callable[[str, dict], bool]] = None
    session_approved_tools: set[str] = field(default_factory=set)
    channel: Optional[str] = None
    group_context: Optional[str] = None
    message_queue: Optional[object] = None
