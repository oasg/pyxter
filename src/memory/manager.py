from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Optional

from langchain_core.messages import BaseMessage, messages_from_dict


class MemoryManager:
    """Persistent conversation memory across sessions.

    Stores conversation summaries as markdown files in ~/.pyxter/memory/.
    """

    def __init__(
        self,
        storage_path: Optional[Path] = None,
        max_entries: int = 50,
    ) -> None:
        self._path = storage_path or Path.home() / ".pyxter" / "memory"
        self._max_entries = max_entries
        self._path.mkdir(parents=True, exist_ok=True)

    async def save(
        self,
        session_id: str,
        summary: str,
        messages: list[BaseMessage],
    ) -> None:
        """Save conversation summary and messages to disk."""
        timestamp = datetime.now().isoformat()
        entry = {
            "session_id": session_id,
            "timestamp": timestamp,
            "summary": summary,
            "messages": self._serialize_messages(messages),
        }
        file_path = self._path / f"{session_id}.json"
        file_path.write_text(json.dumps(entry, ensure_ascii=False, indent=2), encoding="utf-8")
        self._enforce_max_entries()

    async def load(self, session_id: str) -> Optional[dict]:
        """Load a session's memory. Returns dict with summary and messages, or None."""
        file_path = self._path / f"{session_id}.json"
        if not file_path.exists():
            return None
        data = json.loads(file_path.read_text(encoding="utf-8"))
        data["messages"] = self._deserialize_messages(data.get("messages", []))
        return data

    async def list_files(self) -> list[str]:
        """List available session IDs."""
        return sorted(
            [p.stem for p in self._path.glob("*.json")],
            key=lambda sid: (self._path / f"{sid}.json").stat().st_mtime,
            reverse=True,
        )

    async def load_session_context(self) -> str:
        """Load the most recent session's summary as context text."""
        files = await self.list_files()
        if not files:
            return ""
        data = await self.load(files[0])
        if data is None:
            return ""
        return data.get("summary", "")

    async def delete(self, session_id: str) -> None:
        """Delete a session's memory."""
        file_path = self._path / f"{session_id}.json"
        if file_path.exists():
            file_path.unlink()

    def _serialize_messages(self, messages: list[BaseMessage]) -> list[dict]:
        """Convert LangChain messages to JSON-serializable dicts."""
        return [m.model_dump() for m in messages]

    def _deserialize_messages(self, data: list[dict]) -> list[BaseMessage]:
        """Convert JSON dicts back to LangChain messages."""
        if not data:
            return []
        return list(messages_from_dict(data))

    def _enforce_max_entries(self) -> None:
        """Delete oldest entries if count exceeds max."""
        files = sorted(self._path.glob("*.json"), key=lambda p: p.stat().st_mtime)
        while len(files) > self._max_entries:
            oldest = files.pop(0)
            oldest.unlink()
