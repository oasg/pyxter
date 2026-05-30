# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Development commands

- Install/sync dependencies: `uv sync`
- Run the interactive agent: `uv run python main.py`
- Run one prompt, then enter the interactive loop: `uv run python main.py "your prompt here"`
- Syntax/import smoke check: `uv run python -m compileall main.py src`
- Python version: 3.13, from `.python-version` and `pyproject.toml`.

There is currently no test runner, lint command, formatter, or test directory configured in `pyproject.toml`. If tests are added with pytest, the expected commands would be `uv run pytest` for the suite and `uv run pytest path/to/test_file.py::test_name` for a single test.

## Runtime configuration

- The LLM client is configured in `src/llm.py` as a LangChain `ChatOpenAI` client pointed at DeepSeek (`https://api.deepseek.com`).
- The default model is `deepseek-chat`; `deepseek-reasoner` also has a known context limit in the code.
- `DEEPSEEK_API_KEY` is read from the environment after `python-dotenv` loads `.env`.
- Persistent agent memory and large tool results are written outside the repo under `~/.pyxter/memory/` and `~/.pyxter/tool_results/`.

## High-level architecture

This is a small LangChain-based asynchronous agent runtime with a CLI entrypoint.

- `main.py` wires `AgentConfig(model="deepseek-chat", max_iterations=10)` into `Agent.create()`, prints streamed progress events, and maintains in-process chat history between user turns.
- `src/agent/agent.py` is the orchestration core. `Agent.create()` builds default tools, tool execution, token/context management, optional memory, and the system prompt. `Agent.run()` is an async event generator that loops through LLM calls, tool execution, context management, queued messages, and final `DoneEvent` output.
- Event types are dataclasses in `src/agent/types.py`. The CLI and any future integrations should consume these event classes rather than parsing strings.
- LLM setup is isolated in `src/llm.py`. Use `get_llm(model, tools=...)` to create the DeepSeek-backed chat model and bind tools.
- Tool execution lives in `src/tools/executor.py`. Tools marked with `metadata["read_only"]` run concurrently; other tools run sequentially. Approval callbacks and session-approved tool names are passed through `AgentConfig`.
- The only built-in default tool is currently `get_current_time()` inside `_get_default_tools()` in `src/agent/agent.py`. Add new default tools there or refactor that function if the tool set grows.
- Context-window handling is split between `src/agent/agent.py`, `src/context/manager.py`, `src/context/token_counter.py`, and `src/messages/utils.py`. The agent strips older thinking text, can microcompact before LLM calls, does full LLM summarization when token thresholds are crossed, and finally truncates older rounds if needed.
- `src/memory/manager.py` stores compacted session summaries as JSON. `Agent.create()` loads the most recent summary into the system prompt when memory is enabled.
- Prompt construction is in `src/prompts/system.py`; it combines the static soul document (`src/prompts/soul.md`), optional channel/group context, memory metadata/context, optional `rules.md`, and current date.
- Streaming inspection is in `src/streaming/inspector.py`; it classifies chunks as responding, thinking, tool input, or tool use for progress events.

## Notes for changes

- Keep imports absolute from `src` as the existing code does (for example, `from src.agent.agent import Agent`).
- The repository uses dataclasses for configuration/events and asynchronous APIs throughout the agent loop; preserve those patterns when extending the runtime.
- If adding provider support beyond DeepSeek, update `src/llm.py` and context-limit helpers together so compaction thresholds remain accurate.
