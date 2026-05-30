from __future__ import annotations

from typing import Optional


def build_system_prompt(
    model: str,
    soul_content: str,
    channel: Optional[str] = None,
    group_context: Optional[str] = None,
    memory_files: Optional[list[str]] = None,
    memory_context: Optional[str] = None,
    rules_content: Optional[str] = None,
) -> str:
    """Build the system prompt from soul, memory, and rules components."""
    parts: list[str] = []

    # Core soul
    if soul_content.strip():
        parts.append(soul_content.strip())

    # Channel context
    if channel:
        parts.append(f"\nYou are responding in the channel: {channel}")

    # Group context
    if group_context:
        parts.append(f"\nGroup context:\n{group_context}")

    # Memory context
    if memory_files:
        parts.append(f"\nAvailable memory files: {', '.join(memory_files)}")

    if memory_context and memory_context.strip():
        parts.append(f"\nRelevant context from previous conversations:\n{memory_context.strip()}")

    # Rules
    if rules_content and rules_content.strip():
        parts.append(f"\nRules:\n{rules_content.strip()}")

    # Current date
    from datetime import datetime

    parts.append(f"\nCurrent date: {datetime.now().strftime('%Y-%m-%d')}")

    return "\n\n".join(parts)
