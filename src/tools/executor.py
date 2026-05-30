from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Any, Callable, Optional

from langchain_core.messages import AIMessage
from langchain_core.tools import BaseTool

from src.agent.types import AgentEvent, ToolDeniedEvent, ToolEndEvent, ToolErrorEvent, ToolStartEvent
from src.tools.storage import ToolResultStorage


class AgentToolExecutor:
    """Executes tools with concurrent read-only and serial write dispatch."""

    def __init__(
        self,
        tools: list[BaseTool],
        storage: Optional[ToolResultStorage] = None,
        approval_callback: Optional[Callable[[str, dict[str, Any]], bool]] = None,
        session_approved: Optional[set[str]] = None,
        concurrency_limit: int = 5,
    ) -> None:
        self._tools: dict[str, BaseTool] = {t.name: t for t in tools}
        self._storage = storage or ToolResultStorage()
        self._approval_callback = approval_callback
        self._session_approved = session_approved or set()
        self._semaphore = asyncio.Semaphore(concurrency_limit)

    async def execute_all(
        self,
        ai_message: AIMessage,
    ) -> AsyncIterator[AgentEvent]:
        """Execute all tool calls from an AIMessage.

        Read-only tools run concurrently. Write tools run sequentially.
        Yields ToolStartEvent, ToolEndEvent, ToolErrorEvent, ToolDeniedEvent.
        """
        tool_calls = ai_message.tool_calls or []
        if not tool_calls:
            return

        # Split into read-only and write
        read_only_calls = []
        write_calls = []
        for tc in tool_calls:
            tool = self._tools.get(tc["name"])
            is_read_only = tool.metadata.get("read_only", False) if tool and tool.metadata else False
            if is_read_only:
                read_only_calls.append(tc)
            else:
                write_calls.append(tc)

        # Execute read-only tools concurrently
        if read_only_calls:
            # Yield start events
            for tc in read_only_calls:
                yield ToolStartEvent(
                    tool=tc["name"],
                    tool_call_id=tc.get("id", ""),
                    input=tc.get("args", {}),
                )
            tasks = [self._execute_single(tc) for tc in read_only_calls]
            results = await asyncio.gather(*tasks, return_exceptions=True)
            for tc, result in zip(read_only_calls, results):
                if isinstance(result, Exception):
                    yield ToolErrorEvent(
                        tool=tc["name"],
                        tool_call_id=tc.get("id", ""),
                        error=str(result),
                    )
                else:
                    yield result

        # Execute write tools sequentially
        for tc in write_calls:
            yield ToolStartEvent(
                tool=tc["name"],
                tool_call_id=tc.get("id", ""),
                input=tc.get("args", {}),
            )
            try:
                result = await self._execute_single(tc)
            except Exception as e:
                result = ToolErrorEvent(
                    tool=tc["name"],
                    tool_call_id=tc.get("id", ""),
                    error=str(e),
                )
            yield result

    async def _execute_single(self, tool_call: dict) -> AgentEvent:
        """Execute a single tool call with approval check and semaphore."""
        tool_name = tool_call["name"]
        tool_call_id = tool_call.get("id", "")
        tool_input = tool_call.get("args", {})

        tool = self._tools.get(tool_name)
        if tool is None:
            return ToolErrorEvent(
                tool=tool_name,
                tool_call_id=tool_call_id,
                error=f"Unknown tool: {tool_name}",
            )

        # Check approval
        if not await self._check_approval(tool_name, tool_input):
            return ToolDeniedEvent(tool=tool_name, tool_call_id=tool_call_id)

        async with self._semaphore:
            try:
                result = await tool.ainvoke(tool_input)
                result_str = str(result) if not isinstance(result, str) else result
                return ToolEndEvent(
                    tool=tool_name,
                    tool_call_id=tool_call_id,
                    result=result_str,
                )
            except Exception as e:
                return ToolErrorEvent(
                    tool=tool_name,
                    tool_call_id=tool_call_id,
                    error=str(e),
                )

    async def _check_approval(self, tool_name: str, tool_input: dict[str, Any]) -> bool:
        """Check if tool execution is approved."""
        if tool_name in self._session_approved:
            return True
        if self._approval_callback is not None:
            return self._approval_callback(tool_name, tool_input)
        return True

    def approve_session(self, tool_name: str) -> None:
        """Mark a tool as approved for the remainder of the session."""
        self._session_approved.add(tool_name)

    def reset_approvals(self) -> None:
        """Clear session-approved tools."""
        self._session_approved.clear()
