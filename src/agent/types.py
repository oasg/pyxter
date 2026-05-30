from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional

StreamMode = Literal["requesting", "responding", "thinking", "tool-input", "tool-use"]


@dataclass
class TokenUsage:
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0


@dataclass
class ToolCallRecord:
    tool: str = ""
    input: dict = field(default_factory=dict)
    result: Optional[str] = None
    error: Optional[str] = None
    thinking: Optional[str] = None


@dataclass
class StreamProgressEvent:
    type: Literal["stream_progress"] = "stream_progress"
    char_delta: int = 0
    mode: StreamMode = "responding"


@dataclass
class ThinkingEvent:
    type: Literal["thinking"] = "thinking"
    message: str = ""


@dataclass
class ToolStartEvent:
    type: Literal["tool_start"] = "tool_start"
    tool: str = ""
    tool_call_id: str = ""
    input: dict = field(default_factory=dict)


@dataclass
class ToolEndEvent:
    type: Literal["tool_end"] = "tool_end"
    tool: str = ""
    tool_call_id: str = ""
    result: str = ""


@dataclass
class ToolErrorEvent:
    type: Literal["tool_error"] = "tool_error"
    tool: str = ""
    tool_call_id: str = ""
    error: str = ""


@dataclass
class ToolDeniedEvent:
    type: Literal["tool_denied"] = "tool_denied"
    tool: str = ""
    tool_call_id: str = ""


@dataclass
class DoneEvent:
    type: Literal["done"] = "done"
    answer: str = ""
    tool_calls: list[ToolCallRecord] = field(default_factory=list)
    iterations: int = 0
    total_time: float = 0.0
    token_usage: Optional[TokenUsage] = None
    tokens_per_second: Optional[float] = None


@dataclass
class ContextClearedEvent:
    type: Literal["context_cleared"] = "context_cleared"
    cleared_count: int = 0
    kept_count: int = 0


@dataclass
class CompactionEvent:
    type: Literal["compaction"] = "compaction"
    phase: Literal["start", "end"] = "start"
    success: bool = True
    pre_compact_tokens: int = 0
    post_compact_tokens: int = 0
    compaction_model: Optional[str] = None


@dataclass
class MicrocompactEvent:
    type: Literal["microcompact"] = "microcompact"
    cleared: int = 0
    tokens_saved: int = 0


@dataclass
class MemoryFlushEvent:
    type: Literal["memory_flush"] = "memory_flush"
    phase: Literal["start", "end"] = "start"
    files_written: list[str] = field(default_factory=list)


@dataclass
class QueueDrainEvent:
    type: Literal["queue_drain"] = "queue_drain"
    message_count: int = 0
    merged_text: str = ""


AgentEvent = (
    StreamProgressEvent
    | ThinkingEvent
    | ToolStartEvent
    | ToolEndEvent
    | ToolErrorEvent
    | ToolDeniedEvent
    | DoneEvent
    | ContextClearedEvent
    | CompactionEvent
    | MicrocompactEvent
    | MemoryFlushEvent
    | QueueDrainEvent
)
