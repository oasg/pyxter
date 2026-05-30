from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Optional

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

from src.agent.types import AgentEvent, CompactionEvent, ContextClearedEvent, MemoryFlushEvent
from src.context.token_counter import TokenCounter
from src.llm import get_auto_compact_threshold
from src.memory.manager import MemoryManager
from src.messages.utils import estimate_tokens, strip_old_thinking, truncate_messages

MAX_CONSECUTIVE_COMPACTION_FAILURES = 3
MIN_TOOL_RESULTS_FOR_COMPACTION = 3
KEEP_TOOL_USES = 3


class RunContext:
    """Tracks state during a single agent run."""

    def __init__(self, query: str) -> None:
        import time

        self.query = query
        self.iteration = 0
        self.start_time = time.time()
        self.token_counter = TokenCounter()
        self.last_api_input_tokens = 0
        self.tool_results: list[dict] = []
        self.tool_call_records: list = []
        self.thinking_log: list[str] = []
        self.compaction_summary: Optional[str] = None

    def add_thinking(self, text: str) -> None:
        self.thinking_log.append(text)

    def add_tool_result(self, name: str, result: str, error: Optional[str] = None) -> None:
        self.tool_results.append({"name": name, "result": result, "error": error})

    def get_tool_results(self) -> list[dict]:
        return list(self.tool_results)

    def get_active_tool_result_count(self) -> int:
        return len([r for r in self.tool_results if r.get("error") is None])

    def format_tool_usage_for_prompt(self) -> str:
        total = len(self.tool_results)
        if total > 20:
            return (
                f"You have used {total} tool calls so far. "
                "Consider providing your final answer now if you have enough information."
            )
        return ""

    def set_compaction_summary(self, summary: str) -> None:
        self.compaction_summary = summary


class ContextManager:
    """Manages context window: compaction, microcompact, truncation."""

    def __init__(
        self,
        token_counter: TokenCounter,
        memory_manager: Optional[MemoryManager] = None,
        max_tokens: int = 128_000,
        compact_threshold: float = 0.7,
    ) -> None:
        self.token_counter = token_counter
        self.memory_manager = memory_manager
        self.max_tokens = max_tokens
        self.compact_threshold = compact_threshold
        self.compaction_failures = 0

    def microcompact(self, messages: list[BaseMessage]) -> dict:
        """Per-turn lightweight trimming: strip old thinking, truncate old rounds.

        Returns dict with keys: trigger (bool), messages (list), cleared (int),
        estimated_tokens_saved (int).
        """
        current_tokens = self._estimate_message_tokens(messages)
        threshold = int(self.max_tokens * self.compact_threshold)

        if current_tokens <= threshold:
            return {
                "trigger": False,
                "messages": messages,
                "cleared": 0,
                "estimated_tokens_saved": 0,
            }

        before_tokens = current_tokens
        messages = strip_old_thinking(messages, keep_last=2)
        messages, cleared = truncate_messages(messages, keep_rounds=KEEP_TOOL_USES * 2)
        after_tokens = self._estimate_message_tokens(messages)

        return {
            "trigger": True,
            "messages": messages,
            "cleared": cleared,
            "estimated_tokens_saved": before_tokens - after_tokens,
        }

    async def compact(
        self,
        messages: list[BaseMessage],
        model: BaseChatModel,
        query: str,
        system_prompt: str,
    ) -> dict:
        """Full compaction: summarize conversation using the LLM.

        Returns dict with: summary (str), usage (dict), success (bool).
        """
        try:
            summary = await self._summarize(messages, model, query, system_prompt)
            self.compaction_failures = 0
            return {"summary": summary, "usage": None, "success": True}
        except Exception:
            self.compaction_failures += 1
            return {"summary": "", "usage": None, "success": False}

    async def _summarize(
        self,
        messages: list[BaseMessage],
        model: BaseChatModel,
        query: str,
        system_prompt: str,
    ) -> str:
        """Ask the LLM to summarize the conversation context."""
        # Collect tool results for summarization
        tool_results: list[str] = []
        for msg in messages:
            if isinstance(msg, ToolMessage):
                content = msg.content
                if isinstance(content, str):
                    tool_results.append(f"[{msg.name}]: {content[:1000]}")
                else:
                    tool_results.append(f"[{msg.name}]: {str(content)[:1000]}")

        summary_prompt = (
            f"Original query: {query}\n\n"
            "Summarize the key findings from the tool results below. "
            "Be concise but retain all important facts, numbers, and conclusions. "
            "This summary will replace the full conversation history.\n\n"
            + "\n".join(tool_results)
        )

        summary_messages: list[BaseMessage] = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=summary_prompt),
        ]

        response = await model.ainvoke(summary_messages)
        content = response.content
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return "".join(
                p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text"
            )
        return str(content)

    def compact_messages(
        self, messages: list[BaseMessage], summary: str, query: str
    ) -> list[BaseMessage]:
        """Replace conversation with system message + compacted summary."""
        system_msg = messages[0] if messages and isinstance(messages[0], SystemMessage) else None
        result: list[BaseMessage] = []
        if system_msg:
            result.append(system_msg)
        result.append(HumanMessage(content=f"{query}\n\n[Previous context summary]:\n{summary}"))
        return result

    def truncate_to_fit(
        self,
        messages: list[BaseMessage],
        keep_rounds: int = KEEP_TOOL_USES,
    ) -> tuple[list[BaseMessage], int]:
        """Truncate oldest rounds until within token budget."""
        return truncate_messages(messages, keep_rounds)

    async def check_and_manage(
        self,
        ctx: RunContext,
        messages: list[BaseMessage],
        model: BaseChatModel,
        query: str,
        system_prompt: str,
        memory_flush_state: dict,
    ) -> AsyncIterator[AgentEvent]:
        """Check context threshold and manage: memory flush -> compaction -> truncation."""
        estimated_tokens = (
            ctx.last_api_input_tokens
            if ctx.last_api_input_tokens > 0
            else self._estimate_message_tokens(messages)
        )
        threshold = get_auto_compact_threshold()

        if estimated_tokens <= threshold:
            return

        # Step 1: Memory flush
        if self.memory_manager and not memory_flush_state.get("already_flushed"):
            yield MemoryFlushEvent(phase="start")
            try:
                tool_results = ctx.get_tool_results()
                summary = await self._summarize(messages, model, query, system_prompt)
                if summary:
                    await self.memory_manager.save(
                        session_id="latest",
                        summary=summary,
                        messages=messages,
                    )
                    memory_flush_state["already_flushed"] = True
                    yield MemoryFlushEvent(
                        phase="end",
                        files_written=["latest.json"],
                    )
                else:
                    yield MemoryFlushEvent(phase="end")
            except Exception:
                yield MemoryFlushEvent(phase="end")

        # Step 2: Compaction
        if (
            self.compaction_failures < MAX_CONSECUTIVE_COMPACTION_FAILURES
            and ctx.get_active_tool_result_count() >= MIN_TOOL_RESULTS_FOR_COMPACTION
        ):
            yield CompactionEvent(phase="start", pre_compact_tokens=estimated_tokens)

            result = await self.compact(messages, model, query, system_prompt)
            if result["success"] and result["summary"]:
                new_messages = self.compact_messages(messages, result["summary"], query)
                ctx.set_compaction_summary(result["summary"])
                memory_flush_state["already_flushed"] = False

                post_tokens = self._estimate_message_tokens(new_messages)
                yield CompactionEvent(
                    phase="end",
                    success=True,
                    pre_compact_tokens=estimated_tokens,
                    post_compact_tokens=post_tokens,
                )
                # Return the compacted messages via a side channel
                yield MemoryFlushEvent(
                    phase="end",
                    files_written=["__compacted__"],
                )
                return

            yield CompactionEvent(
                phase="end",
                success=False,
                pre_compact_tokens=estimated_tokens,
            )

        # Step 3: Fallback truncation
        new_messages, removed = self.truncate_to_fit(messages)
        if removed > 0:
            memory_flush_state["already_flushed"] = False
            yield ContextClearedEvent(cleared_count=removed, kept_count=KEEP_TOOL_USES)

    def _estimate_message_tokens(self, messages: list[BaseMessage]) -> int:
        """Estimate tokens for a list of messages."""
        total = 0
        for msg in messages:
            content = msg.content
            if isinstance(content, str):
                total += estimate_tokens(content)
            elif isinstance(content, list):
                for block in content:
                    if isinstance(block, dict):
                        total += estimate_tokens(block.get("text", "") or str(block))
                    else:
                        total += estimate_tokens(str(block))
            else:
                total += estimate_tokens(str(content))
            total += 4  # per-message overhead
        return max(1, total)
