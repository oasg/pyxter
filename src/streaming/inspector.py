from __future__ import annotations

from langchain_core.messages import AIMessageChunk

from src.agent.types import StreamMode

MODE_PRIORITY: dict[StreamMode, int] = {
    "requesting": 0,
    "responding": 1,
    "thinking": 2,
    "tool-input": 3,
    "tool-use": 4,
}


def inspect_chunk_content(chunk: AIMessageChunk) -> tuple[int, StreamMode]:
    """Inspect a streaming chunk and return (char_delta, mode).

    Uses chunk.content_blocks when available (unified block representation),
    otherwise falls back to checking chunk.content directly.
    """
    try:
        blocks = chunk.content_blocks
    except Exception:
        blocks = None

    if blocks is not None:
        return _inspect_blocks(blocks)

    return _inspect_raw_content(chunk)


def _inspect_blocks(blocks: list[dict]) -> tuple[int, StreamMode]:
    char_delta = 0
    mode: StreamMode = "responding"

    for block in blocks:
        if not isinstance(block, dict):
            continue
        block_type = block.get("type", "")

        if block_type in ("text", "text_delta"):
            text = block.get("text", "")
            if isinstance(text, str):
                char_delta += len(text)
            if MODE_PRIORITY["responding"] > MODE_PRIORITY[mode]:
                mode = "responding"

        elif block_type in ("thinking", "thinking_delta", "redacted_thinking"):
            thinking_text = block.get("thinking", "")
            if isinstance(thinking_text, str):
                char_delta += len(thinking_text)
            if MODE_PRIORITY["thinking"] > MODE_PRIORITY[mode]:
                mode = "thinking"

        elif block_type in ("tool_use", "tool_call_chunk"):
            partial_json = block.get("args", "") or block.get("partial_json", "")
            if isinstance(partial_json, str):
                char_delta += len(partial_json)
            if MODE_PRIORITY["tool-input"] > MODE_PRIORITY[mode]:
                mode = "tool-input"

    return char_delta, mode


def _inspect_raw_content(chunk: AIMessageChunk) -> tuple[int, StreamMode]:
    """Fallback: inspect chunk.content directly."""
    content = chunk.content
    mode: StreamMode = "responding"

    if isinstance(content, str):
        return len(content), mode

    if not isinstance(content, list):
        return 0, mode

    char_delta = 0
    for part in content:
        if not isinstance(part, dict):
            continue
        part_type = part.get("type", "")
        if part_type == "text":
            text = part.get("text", "")
            if isinstance(text, str):
                char_delta += len(text)
        elif part_type in ("thinking", "redacted_thinking"):
            thinking_text = part.get("thinking", "")
            if isinstance(thinking_text, str):
                char_delta += len(thinking_text)
        elif part_type in ("tool_use", "input_json_delta"):
            partial_json = part.get("partial_json", "")
            if isinstance(partial_json, str):
                char_delta += len(partial_json)

    return char_delta, mode
