from __future__ import annotations

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage


def strip_old_thinking(messages: list[BaseMessage], keep_last: int = 2) -> list[BaseMessage]:
    """Strip text content from old AIMessages that have tool_calls, keeping recent N intact.

    LangChain messages are frozen, so we create new copies via model_copy.
    """
    ai_indices = [i for i, m in enumerate(messages) if isinstance(m, AIMessage)]
    if len(ai_indices) <= keep_last:
        return messages

    to_strip = set(ai_indices[:-keep_last])
    result: list[BaseMessage] = []
    for i, msg in enumerate(messages):
        if i in to_strip and isinstance(msg, AIMessage):
            tc = msg.tool_calls
            if tc and len(tc) > 0 and msg.content:
                result.append(msg.model_copy(update={"content": ""}))
                continue
        result.append(msg)
    return result


def truncate_messages(messages: list[BaseMessage], keep_rounds: int) -> tuple[list[BaseMessage], int]:
    """Remove oldest AI+Tool message rounds, keeping SystemMessage, history prefix,
    and the most recent N rounds. Returns (new_messages, removed_count).

    A "round" starts with an AIMessage and includes all following ToolMessages
    and HumanMessages until the next AIMessage.
    """
    # Find the first AIMessage index (marks start of conversation rounds)
    round_start = 0
    for i, m in enumerate(messages):
        if isinstance(m, AIMessage):
            round_start = i
            break
    if round_start == 0:
        return messages, 0

    # Identify rounds: each round starts with an AIMessage
    rounds: list[tuple[int, int]] = []
    i = round_start
    while i < len(messages):
        if isinstance(messages[i], AIMessage):
            start = i
            i += 1
            while i < len(messages) and (
                isinstance(messages[i], ToolMessage) or isinstance(messages[i], HumanMessage)
            ):
                i += 1
            rounds.append((start, i))
        else:
            i += 1

    rounds_to_remove = max(0, len(rounds) - keep_rounds)
    if rounds_to_remove == 0:
        return messages, 0

    remove_end = rounds[rounds_to_remove - 1][1]
    removed = remove_end - round_start
    return messages[:round_start] + messages[remove_end:], removed


def has_tool_calls(message: AIMessage) -> bool:
    """Check if an AIMessage contains tool calls."""
    return bool(message.tool_calls and len(message.tool_calls) > 0)


def extract_text_content(message: AIMessage) -> str:
    """Extract text content from an AIMessage."""
    content = message.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        text_parts = [p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text"]
        return "".join(text_parts)
    return str(content)


def estimate_tokens(text: str) -> int:
    """Quick token estimate: ~4 chars per token."""
    return max(1, len(text) // 4)
