from __future__ import annotations

import json
from pathlib import Path
from typing import Optional


class ToolResultStorage:
    """Persists large tool results to disk to avoid consuming context window."""

    def __init__(
        self,
        base_dir: Optional[Path] = None,
        max_total_bytes: int = 50 * 1024 * 1024,  # 50 MB
    ) -> None:
        self._base_dir = base_dir or Path.home() / ".pyxter" / "tool_results"
        self._max_total_bytes = max_total_bytes
        self._base_dir.mkdir(parents=True, exist_ok=True)

    def exceeds_size_cap(self, content: str, threshold: int = 10_000) -> bool:
        """Check if content exceeds the size threshold for disk storage."""
        return len(content) > threshold

    def store(self, tool_name: str, tool_call_id: str, result: str) -> tuple[str, str]:
        """Store result to disk. Returns (preview_text, file_path)."""
        file_path = self._base_dir / f"{tool_call_id}.json"
        data = {
            "tool_name": tool_name,
            "tool_call_id": tool_call_id,
            "result": result,
        }
        file_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

        preview = result[:500]
        return preview, str(file_path)

    def build_persisted_content(self, file_path: str, preview: str, total_length: int) -> str:
        """Build a reference string for a persisted result."""
        return (
            f"[Tool result persisted to {file_path}]\n"
            f"Total length: {total_length} chars\n"
            f"Preview: {preview}..."
        )

    def retrieve(self, tool_call_id: str) -> Optional[str]:
        """Retrieve a stored result from disk."""
        file_path = self._base_dir / f"{tool_call_id}.json"
        if not file_path.exists():
            return None
        data = json.loads(file_path.read_text(encoding="utf-8"))
        return data.get("result")

    def delete(self, tool_call_id: str) -> None:
        """Delete a stored result."""
        file_path = self._base_dir / f"{tool_call_id}.json"
        if file_path.exists():
            file_path.unlink()

    def _enforce_budget(self) -> None:
        """Delete oldest results if total exceeds budget."""
        files = sorted(self._base_dir.glob("*.json"), key=lambda p: p.stat().st_mtime)
        total = sum(f.stat().st_size for f in files)
        while total > self._max_total_bytes and files:
            oldest = files.pop(0)
            total -= oldest.stat().st_size
            oldest.unlink()


def enforce_result_budget(tool_messages: list, max_chars_per_message: int = 50_000) -> list:
    """Truncate tool message content that exceeds the per-message budget."""
    from langchain_core.messages import ToolMessage

    result: list = []
    for tm in tool_messages:
        if not isinstance(tm, ToolMessage):
            result.append(tm)
            continue
        content = tm.content
        if isinstance(content, str) and len(content) > max_chars_per_message:
            truncated = content[:max_chars_per_message] + (
                f"\n\n[Truncated: {len(content) - max_chars_per_message} additional chars]"
            )
            result.append(tm.model_copy(update={"content": truncated}))
        else:
            result.append(tm)
    return result
