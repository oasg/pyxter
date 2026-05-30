"""pyxter - AI Agent System."""

import asyncio
import sys

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from src.agent.agent import Agent
from src.agent.config import AgentConfig
from src.agent.types import DoneEvent, StreamProgressEvent, ThinkingEvent


async def run_query(
    agent: Agent,
    query: str,
    chat_history: list[BaseMessage],
) -> str:
    """Run one user query and return the final answer."""
    answer = ""

    print(f"Query: {query}\n")
    print("-" * 50)

    async for event in agent.run(query, chat_history=chat_history):
        if isinstance(event, StreamProgressEvent):
            if event.mode == "requesting":
                print("\n[thinking...]", end="", flush=True)
            elif event.mode == "responding" and event.char_delta > 0:
                print("." if event.char_delta < 5 else "", end="", flush=True)
            elif event.mode == "thinking":
                print(f"\n[reasoning: +{event.char_delta} chars]", end="", flush=True)
            elif event.mode == "tool-use":
                print("\n[using tools...]")
        elif isinstance(event, ThinkingEvent):
            print(f"\n[agent thinking]: {event.message[:200]}...")
        elif isinstance(event, DoneEvent):
            answer = event.answer
            print(f"\n\n{'-' * 50}")
            print(f"Answer: {event.answer}")
            print(f"Iterations: {event.iterations}, Time: {event.total_time:.0f}ms")
        elif hasattr(event, "type"):
            etype = event.type
            if etype == "tool_start":
                print(f"\n[Tool: {event.tool}]")
            elif etype == "tool_end":
                preview = event.result[:100] if hasattr(event, "result") else ""
                print(f"[Result: {preview}...]" if len(preview) == 100 else f"[Result: {preview}]")
            elif etype == "tool_error":
                print(f"\n[Error: {event.error}]")
            elif etype in ("context_cleared", "microcompact", "compaction", "memory_flush"):
                pass  # internal events, don't print by default

    print()
    return answer


async def main() -> None:
    """Run the agent in an interactive question-answer loop."""
    config = AgentConfig(model="deepseek-chat", max_iterations=10)
    agent = await Agent.create(config)
    chat_history: list[BaseMessage] = []

    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:])
        answer = await run_query(agent, query, chat_history)
        chat_history.extend([HumanMessage(content=query), AIMessage(content=answer)])

    print("Enter your question. Type 'exit', 'quit', or press Ctrl-D to stop.\n")
    while True:
        try:
            query = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not query:
            continue
        if query.lower() in {"exit", "quit"}:
            print("Bye!")
            break

        answer = await run_query(agent, query, chat_history)
        chat_history.extend([HumanMessage(content=query), AIMessage(content=answer)])


if __name__ == "__main__":
    asyncio.run(main())
