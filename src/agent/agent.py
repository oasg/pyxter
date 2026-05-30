from __future__ import annotations

import time
from collections.abc import AsyncIterator
from typing import Optional

from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import BaseTool

from src.agent.config import AgentConfig
from src.agent.errors import StreamError, format_user_facing_error, is_context_overflow_error
from src.agent.types import (
    AgentEvent,
    CompactionEvent,
    ContextClearedEvent,
    DoneEvent,
    MemoryFlushEvent,
    MicrocompactEvent,
    QueueDrainEvent,
    StreamProgressEvent,
    ThinkingEvent,
    TokenUsage,
    ToolCallRecord,
    ToolEndEvent,
    ToolErrorEvent,
    ToolStartEvent,
)
from src.context.manager import ContextManager, RunContext
from src.context.token_counter import TokenCounter
from src.llm import get_auto_compact_threshold, get_llm, get_provider_name
from src.memory.manager import MemoryManager
from src.messages.utils import (
    estimate_tokens,
    extract_text_content,
    has_tool_calls,
    strip_old_thinking,
    truncate_messages,
)
from src.prompts.soul import load_rules_document, load_soul_document
from src.prompts.system import build_system_prompt
from src.streaming.inspector import inspect_chunk_content
from src.tools.executor import AgentToolExecutor
from src.tools.storage import ToolResultStorage, enforce_result_budget

MAX_OVERFLOW_RETRIES = 2
OVERFLOW_KEEP_ROUNDS = 3
MAX_CONSECUTIVE_COMPACTION_FAILURES = 3
MIN_TOOL_RESULTS_FOR_COMPACTION = 3
KEEP_TOOL_USES = 3


class Agent:
    """Core agent that handles the agent loop with streaming, concurrent tools,
    and context management.

    Architecture:
    - Growing message array with full reasoning continuity
    - Concurrent execution for read-only tools
    - Streaming LLM responses with fallback to blocking
    - Per-turn microcompact + threshold-based full compaction
    """

    def __init__(
        self,
        config: AgentConfig,
        tools: list[BaseTool],
        system_prompt: str,
        tool_executor: AgentToolExecutor,
        context_manager: ContextManager,
        memory_manager: Optional[MemoryManager],
        message_queue: Optional[object] = None,
    ) -> None:
        self._model_name = config.model
        self._max_iterations = config.max_iterations
        self._tools = tools
        self._tool_map = {t.name: t for t in tools}
        self._tool_executor = tool_executor
        self._system_prompt = system_prompt
        self._signal = config.signal
        self._memory_enabled = config.memory_enabled
        self._message_queue = message_queue
        self._context_manager = context_manager
        self._memory_manager = memory_manager
        self._compaction_failures = 0

    @classmethod
    async def create(cls, config: Optional[AgentConfig] = None) -> Agent:
        """Factory method: build an Agent with all dependencies wired up."""
        if config is None:
            config = AgentConfig()

        model = config.model
        tools = _get_default_tools()
        storage = ToolResultStorage()

        tool_executor = AgentToolExecutor(
            tools=tools,
            storage=storage,
            approval_callback=config.request_tool_approval,
            session_approved=config.session_approved_tools,
        )

        token_counter = TokenCounter(model_name=model)
        memory_manager = MemoryManager() if config.memory_enabled else None

        context_manager = ContextManager(
            token_counter=token_counter,
            memory_manager=memory_manager,
        )

        soul_content = await load_soul_document()
        rules_content = await load_rules_document()

        memory_files: list[str] = []
        memory_context: Optional[str] = None
        if memory_manager:
            memory_files = await memory_manager.list_files()
            session_text = await memory_manager.load_session_context()
            if session_text.strip():
                memory_context = session_text

        system_prompt = build_system_prompt(
            model=model,
            soul_content=soul_content,
            channel=config.channel,
            group_context=config.group_context,
            memory_files=memory_files,
            memory_context=memory_context,
            rules_content=rules_content,
        )

        return cls(
            config=config,
            tools=tools,
            system_prompt=system_prompt,
            tool_executor=tool_executor,
            context_manager=context_manager,
            memory_manager=memory_manager,
            message_queue=config.message_queue,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def run(
        self,
        query: str,
        chat_history: Optional[list[BaseMessage]] = None,
    ) -> AsyncIterator[AgentEvent]:
        """Run the agent with streaming, concurrent tools, and context management."""
        start_time = time.time()

        if not self._tools:
            yield DoneEvent(
                answer="No tools available. Please check your API key configuration.",
                total_time=(time.time() - start_time) * 1000,
            )
            return

        ctx = RunContext(query)
        memory_flush_state: dict[str, bool] = {"already_flushed": False}

        # Build initial messages
        history = chat_history or []
        messages: list[BaseMessage] = [
            SystemMessage(content=self._system_prompt),
            *history,
            HumanMessage(content=query),
        ]

        overflow_retries = 0

        while ctx.iteration < self._max_iterations:
            ctx.iteration += 1

            # Microcompact: per-turn lightweight trimming before LLM call
            mc_result = self._context_manager.microcompact(messages)
            if mc_result["trigger"]:
                messages = mc_result["messages"]
                yield MicrocompactEvent(
                    cleared=mc_result["cleared"],
                    tokens_saved=mc_result["estimated_tokens_saved"],
                )

            # Strip old thinking from AIMessages
            messages = strip_old_thinking(messages, keep_last=2)

            # --- Call LLM (streaming with fallback to blocking) ---
            response: AIMessage
            usage: Optional[TokenUsage] = None
            stream_succeeded = False

            while True:
                try:
                    async for event in self._stream_llm(messages):
                        if isinstance(event, StreamProgressEvent):
                            yield event
                        elif isinstance(event, AIMessage):
                            response = event
                            stream_succeeded = True
                        elif isinstance(event, TokenUsage):
                            usage = event
                    if stream_succeeded:
                        overflow_retries = 0
                        break
                except Exception as e:
                    error_msg = str(e)
                    if is_context_overflow_error(error_msg) and overflow_retries < MAX_OVERFLOW_RETRIES:
                        overflow_retries += 1
                        messages, removed = truncate_messages(messages, OVERFLOW_KEEP_ROUNDS)
                        if removed > 0:
                            yield ContextClearedEvent(cleared_count=removed, kept_count=OVERFLOW_KEEP_ROUNDS)
                            continue
                    # Fallback to blocking
                    try:
                        response, usage = await self._call_llm_blocking(messages)
                        break
                    except Exception as e2:
                        total_time_ms = (time.time() - start_time) * 1000
                        provider = get_provider_name(self._model_name)
                        yield DoneEvent(
                            answer=f"Error: {format_user_facing_error(str(e2), provider)}",
                            tool_calls=ctx.tool_call_records,
                            iterations=ctx.iteration,
                            total_time=total_time_ms,
                        )
                        return

            if usage:
                ctx.last_api_input_tokens = usage.input_tokens

            response_text = extract_text_content(response)

            # Emit thinking if there are also tool calls
            if response_text.strip() and has_tool_calls(response):
                trimmed = response_text.strip()
                ctx.add_thinking(trimmed)
                yield ThinkingEvent(message=trimmed)

            # No tool calls = final answer
            if not has_tool_calls(response):
                total_time_ms = (time.time() - start_time) * 1000
                yield DoneEvent(
                    answer=response_text,
                    tool_calls=ctx.tool_call_records,
                    iterations=ctx.iteration,
                    total_time=total_time_ms,
                )
                return

            # Push AIMessage to conversation history
            messages.append(response)

            # Execute tools, collect ToolMessages
            tool_messages, denied = await self._execute_tools_and_collect(response, ctx)
            messages.extend(tool_messages)

            if denied:
                total_time_ms = (time.time() - start_time) * 1000
                yield DoneEvent(
                    answer="",
                    tool_calls=ctx.tool_call_records,
                    iterations=ctx.iteration,
                    total_time=total_time_ms,
                )
                return

            # Context threshold management (may mutate messages on compaction)
            compacted = False
            async for event in self._manage_context_threshold(
                ctx, messages, query, memory_flush_state
            ):
                if isinstance(event, MemoryFlushEvent) and "__compacted__" in event.files_written:
                    compacted = True
                    continue
                yield event

            if compacted:
                summary = ctx.compaction_summary or ""
                messages = self._context_manager.compact_messages(messages, summary, query)
                memory_flush_state["already_flushed"] = False

            # Inject tool usage warning if approaching limits
            tool_warning = ctx.format_tool_usage_for_prompt()
            if tool_warning:
                messages.append(HumanMessage(content=tool_warning))

            # Drain queued messages
            drain_result = self._drain_queue()
            if drain_result:
                messages.append(HumanMessage(content=drain_result["text"]))
                yield QueueDrainEvent(
                    message_count=drain_result["count"],
                    merged_text=drain_result["text"],
                )

        # Max iterations reached
        total_time_ms = (time.time() - start_time) * 1000
        yield DoneEvent(
            answer=(
                f"Reached maximum iterations ({self._max_iterations}). "
                "I was unable to complete the task in the allotted steps."
            ),
            tool_calls=ctx.tool_call_records,
            iterations=ctx.iteration,
            total_time=total_time_ms,
        )

    # ------------------------------------------------------------------
    # LLM calling
    # ------------------------------------------------------------------

    async def _stream_llm(
        self,
        messages: list[BaseMessage],
    ) -> AsyncIterator[AgentEvent]:
        """Stream the LLM response, yielding StreamProgressEvents followed by
        the final AIMessage and TokenUsage as events."""
        llm = get_llm(self._model_name, tools=self._tools)

        yield StreamProgressEvent(char_delta=0, mode="requesting")

        accumulated: Optional[AIMessageChunk] = None

        async for chunk in llm.astream(messages):
            if accumulated is None:
                accumulated = chunk
            else:
                accumulated = accumulated + chunk

            char_delta, mode = inspect_chunk_content(chunk)
            if char_delta > 0 or mode != "responding":
                yield StreamProgressEvent(char_delta=char_delta, mode=mode)

        if accumulated is None:
            raise StreamError("Stream produced no chunks")

        # Check for tool calls and emit tool-use mode
        if accumulated.tool_calls and len(accumulated.tool_calls) > 0:
            yield StreamProgressEvent(char_delta=0, mode="tool-use")

        response = AIMessage(
            content=accumulated.content,
            tool_calls=accumulated.tool_calls,
            invalid_tool_calls=accumulated.invalid_tool_calls,
            usage_metadata=accumulated.usage_metadata,
            response_metadata=accumulated.response_metadata,
        )

        if accumulated.usage_metadata:
            yield TokenUsage(
                input_tokens=accumulated.usage_metadata.get("input_tokens", 0),
                output_tokens=accumulated.usage_metadata.get("output_tokens", 0),
                total_tokens=accumulated.usage_metadata.get("total_tokens", 0),
            )

        yield response

    async def _call_llm_blocking(
        self,
        messages: list[BaseMessage],
    ) -> tuple[AIMessage, Optional[TokenUsage]]:
        """Blocking LLM call (fallback when streaming fails)."""
        llm = get_llm(self._model_name, tools=self._tools)
        response = await llm.ainvoke(messages)

        usage = None
        if hasattr(response, "usage_metadata") and response.usage_metadata:
            usage = TokenUsage(
                input_tokens=response.usage_metadata.get("input_tokens", 0),
                output_tokens=response.usage_metadata.get("output_tokens", 0),
                total_tokens=response.usage_metadata.get("total_tokens", 0),
            )

        return response, usage

    # ------------------------------------------------------------------
    # Tool execution
    # ------------------------------------------------------------------

    async def _execute_tools_and_collect(
        self,
        response: AIMessage,
        ctx: RunContext,
    ) -> tuple[list[ToolMessage], bool]:
        """Execute tools and collect ToolMessages in original tool_calls order."""
        tool_calls = response.tool_calls or []
        tool_message_map: dict[str, ToolMessage] = {}
        denied = False

        async for event in self._tool_executor.execute_all(response):
            if isinstance(event, ToolEndEvent) and event.tool_call_id:
                tool_message_map[event.tool_call_id] = ToolMessage(
                    content=event.result,
                    tool_call_id=event.tool_call_id,
                    name=event.tool,
                )
                ctx.add_tool_result(event.tool, event.result)
                ctx.tool_call_records.append(
                    ToolCallRecord(tool=event.tool, input={}, result=event.result)
                )
            elif isinstance(event, ToolErrorEvent) and event.tool_call_id:
                tool_message_map[event.tool_call_id] = ToolMessage(
                    content=f"Error: {event.error}",
                    tool_call_id=event.tool_call_id,
                    name=event.tool,
                )
                ctx.add_tool_result(event.tool, "", error=event.error)
                ctx.tool_call_records.append(
                    ToolCallRecord(tool=event.tool, input={}, error=event.error)
                )
            elif hasattr(event, "type") and event.type == "tool_denied" and hasattr(event, "tool_call_id"):
                tool_message_map[event.tool_call_id] = ToolMessage(
                    content="Tool execution denied by user.",
                    tool_call_id=event.tool_call_id,
                    name=event.tool,
                )
                denied = True

        # Produce ToolMessages in original tool_calls order
        tool_messages: list[ToolMessage] = []
        for tc in tool_calls:
            tc_id = tc.get("id", "")
            if tc_id in tool_message_map:
                tool_messages.append(tool_message_map[tc_id])
            else:
                tool_messages.append(
                    ToolMessage(
                        content="Skipped (already executed).",
                        tool_call_id=tc_id,
                        name=tc["name"],
                    )
                )

        # Cap large results and enforce budget
        storage = ToolResultStorage()
        processed: list[ToolMessage] = []
        for tm in tool_messages:
            content = tm.content if isinstance(tm.content, str) else str(tm.content)
            if storage.exceeds_size_cap(content):
                preview, file_path = storage.store(tm.name or "unknown", tm.tool_call_id, content)
                new_content = storage.build_persisted_content(file_path, preview, len(content))
                processed.append(tm.model_copy(update={"content": new_content}))
            else:
                processed.append(tm)

        processed = enforce_result_budget(processed)
        return processed, denied

    # ------------------------------------------------------------------
    # Context management
    # ------------------------------------------------------------------

    async def _manage_context_threshold(
        self,
        ctx: RunContext,
        messages: list[BaseMessage],
        query: str,
        memory_flush_state: dict[str, bool],
    ) -> AsyncIterator[AgentEvent]:
        """Check context and manage: memory flush -> compaction -> truncation."""
        estimated_tokens = (
            ctx.last_api_input_tokens
            if ctx.last_api_input_tokens > 0
            else estimate_tokens(
                "".join(
                    m.content if isinstance(m.content, str) else str(m.content)
                    for m in messages
                )
            )
        )
        threshold = get_auto_compact_threshold(self._model_name)

        if estimated_tokens <= threshold:
            return

        # Step 1: Memory flush
        if (
            self._memory_enabled
            and self._memory_manager
            and not memory_flush_state.get("already_flushed")
        ):
            yield MemoryFlushEvent(phase="start")
            try:
                llm = get_llm(self._model_name)
                compact_result = await self._context_manager.compact(
                    messages, llm, query, self._system_prompt
                )
                if compact_result["success"] and compact_result["summary"]:
                    await self._memory_manager.save(
                        session_id="latest",
                        summary=compact_result["summary"],
                        messages=messages,
                    )
                    memory_flush_state["already_flushed"] = True
                    yield MemoryFlushEvent(phase="end", files_written=["latest.json"])
                else:
                    yield MemoryFlushEvent(phase="end")
            except Exception:
                yield MemoryFlushEvent(phase="end")

        # Step 2: Compaction
        if (
            self._compaction_failures < MAX_CONSECUTIVE_COMPACTION_FAILURES
            and ctx.get_active_tool_result_count() >= MIN_TOOL_RESULTS_FOR_COMPACTION
        ):
            yield CompactionEvent(phase="start", pre_compact_tokens=estimated_tokens)

            try:
                llm = get_llm(self._model_name)
                result = await self._context_manager.compact(
                    messages, llm, query, self._system_prompt
                )

                if result["success"] and result["summary"]:
                    ctx.set_compaction_summary(result["summary"])
                    self._compaction_failures = 0
                    memory_flush_state["already_flushed"] = False

                    post_tokens = estimate_tokens(result["summary"])
                    yield CompactionEvent(
                        phase="end",
                        success=True,
                        pre_compact_tokens=estimated_tokens,
                        post_compact_tokens=post_tokens,
                        compaction_model=self._model_name,
                    )
                    yield MemoryFlushEvent(phase="end", files_written=["__compacted__"])
                    return

                yield CompactionEvent(
                    phase="end",
                    success=False,
                    pre_compact_tokens=estimated_tokens,
                )
            except Exception:
                self._compaction_failures += 1
                yield CompactionEvent(
                    phase="end",
                    success=False,
                    pre_compact_tokens=estimated_tokens,
                )

        # Step 3: Fallback truncation
        new_messages, removed = truncate_messages(messages, KEEP_TOOL_USES)
        if removed > 0:
            memory_flush_state["already_flushed"] = False
            yield ContextClearedEvent(cleared_count=removed, kept_count=KEEP_TOOL_USES)

    # ------------------------------------------------------------------
    # Message queue
    # ------------------------------------------------------------------

    def _drain_queue(self) -> Optional[dict]:
        """Drain queued messages into a merged text block."""
        if self._message_queue is None:
            return None
        if hasattr(self._message_queue, "is_empty") and self._message_queue.is_empty():
            return None
        if hasattr(self._message_queue, "dequeue_all"):
            msgs = self._message_queue.dequeue_all()
            if not msgs:
                return None
            texts = [m.text if hasattr(m, "text") else str(m) for m in msgs]
            return {"text": "\n\n".join(texts), "count": len(msgs)}
        return None


# ------------------------------------------------------------------
# Default tools (placeholder - extend as needed)
# ------------------------------------------------------------------

def _get_default_tools() -> list[BaseTool]:
    """Return the default tool set. Override with real tools as the project grows."""
    from langchain_core.tools import tool

    @tool
    async def get_current_time() -> str:
        """Get the current date and time."""
        from datetime import datetime
        return datetime.now().isoformat()

    return [get_current_time]
