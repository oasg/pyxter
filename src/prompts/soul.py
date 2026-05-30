from __future__ import annotations

from pathlib import Path
from typing import Optional

_SOUL_PATH = Path(__file__).parent / "soul.md"


async def load_soul_document() -> str:
    """Load the soul document that defines the agent's personality."""
    if _SOUL_PATH.exists():
        return _SOUL_PATH.read_text(encoding="utf-8")
    return ""


async def load_rules_document() -> str:
    """Load optional rules document."""
    rules_path = Path(__file__).parent / "rules.md"
    if rules_path.exists():
        return rules_path.read_text(encoding="utf-8")
    return ""
