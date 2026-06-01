from __future__ import annotations

import asyncio
from datetime import datetime
import os
import re
from typing import Any

import akshare as ak
from langchain_core.tools import tool


@tool
async def get_current_time() -> str:
    """Get the current date and time."""
    return datetime.now().isoformat()


@tool
async def add_numbers(a: int, b: int) -> int:
    """Add two integers and return the result."""
    return a + b


_MARKET_ALIASES = {
    "a": "A股",
    "ashare": "A股",
    "cn": "A股",
    "sh": "A股",
    "sz": "A股",
    "bj": "A股",
    "hk": "港股",
    "hkg": "港股",
    "us": "美股",
    "usa": "美股",
    "nasdaq": "美股",
    "nyse": "美股",
}


def _normalize_ticker(ticker: str) -> tuple[str, str | None]:
    text = ticker.strip().upper()
    compact = re.sub(r"\s+", "", text)
    parts = [p for p in re.split(r"[:.。]", compact) if p]

    if len(parts) == 2:
        left, right = parts
        if left.lower() in _MARKET_ALIASES:
            return right, _MARKET_ALIASES[left.lower()]
        if right.lower() in _MARKET_ALIASES:
            return left, _MARKET_ALIASES[right.lower()]

    for prefix in ("SH", "SZ", "BJ", "HK", "US"):
        if compact.startswith(prefix) and len(compact) > len(prefix):
            market = _MARKET_ALIASES[prefix.lower()]
            return compact.removeprefix(prefix), market

    return compact, None


def _candidate_markets(symbol: str, market_hint: str | None) -> list[str]:
    if market_hint:
        return [market_hint]
    if symbol.isdigit() and len(symbol) == 6:
        return ["A股"]
    if symbol.isdigit() and len(symbol) == 5:
        return ["港股"]
    if re.fullmatch(r"[A-Z][A-Z0-9-]{0,9}", symbol):
        return ["美股"]
    return ["A股", "港股", "美股"]


def _is_probable_stock_code(ticker: str, symbol: str, market_hint: str | None) -> bool:
    compact = re.sub(r"\s+", "", ticker.strip())
    if not compact:
        return False
    if market_hint:
        return True
    if symbol.isdigit() and len(symbol) in (5, 6):
        return True
    return bool(re.fullmatch(r"[A-Z][A-Z0-9-]{0,9}", symbol))


def _is_probable_stock_name(ticker: str, symbol: str, market_hint: str | None) -> bool:
    compact = re.sub(r"\s+", "", ticker.strip())
    if not compact:
        return False
    if re.search(r"[一-鿿]", compact):
        return True
    if not _is_probable_stock_code(ticker, symbol, market_hint):
        return True
    if market_hint:
        return False

    # A title-cased English word like "Apple" is more likely a company name than
    # a US ticker, while all-uppercase/all-lowercase short inputs are common code forms.
    return bool(
        re.fullmatch(r"[A-Za-z]{2,10}", compact)
        and not compact.isupper()
        and not compact.islower()
    )


def _add_stock_code_candidate(
    candidates: list[tuple[str, str | None]],
    seen: set[tuple[str, str | None]],
    symbol: str,
    market_hint: str | None = None,
) -> None:
    normalized = symbol.strip().upper().replace("。", ".")
    if not normalized:
        return
    if normalized.endswith(".HK"):
        normalized = normalized.removesuffix(".HK")
        market_hint = market_hint or "港股"
    elif normalized.endswith(".US"):
        normalized = normalized.removesuffix(".US")
        market_hint = market_hint or "美股"
    normalized = normalized.replace(".", "-")

    key = (normalized, market_hint)
    if key not in seen:
        seen.add(key)
        candidates.append(key)


def _extract_stock_code_candidates(text: str) -> list[tuple[str, str | None]]:
    candidates: list[tuple[str, str | None]] = []
    seen: set[tuple[str, str | None]] = set()

    for match in re.finditer(r"(?i)\b(?:SH|SZ|BJ)[.:：\s-]*(\d{6})\b", text):
        _add_stock_code_candidate(candidates, seen, match.group(1), "A股")
    for match in re.finditer(r"(?i)\b(?:HK|HKG|HKEX)[.:：\s-]*(\d{1,5})\b", text):
        _add_stock_code_candidate(candidates, seen, match.group(1), "港股")
    for match in re.finditer(r"(?i)\b(\d{1,5})\.HK\b", text):
        _add_stock_code_candidate(candidates, seen, match.group(1), "港股")
    for match in re.finditer(r"(?i)\b(?:NASDAQ|NYSE|AMEX)[.:：\s-]+([A-Z][A-Z0-9.-]{0,9})\b", text):
        _add_stock_code_candidate(candidates, seen, match.group(1), "美股")

    labeled_code_pattern = re.compile(
        r"(?i)(?:股票代码|证券代码|代码|ticker|symbol|stock code)"
        r"[^A-Z0-9一-鿿]{0,12}"
        r"([A-Z]{1,5}|\d{5,6}|\d{1,5}\.HK)"
    )
    for match in labeled_code_pattern.finditer(text):
        symbol = match.group(1)
        _, market_hint = _normalize_ticker(symbol)
        _add_stock_code_candidate(candidates, seen, symbol, market_hint)

    return candidates


def _find_quote_row(quotes, symbol: str):
    symbol_upper = symbol.upper()
    symbol_no_zero = symbol_upper.lstrip("0") or symbol_upper
    for code_column in ("代码", "symbol", "代码代码"):
        if code_column not in quotes.columns:
            continue
        codes = quotes[code_column].astype(str).str.upper()
        matched = quotes[
            (codes == symbol_upper)
            | (codes.str.lstrip("0") == symbol_no_zero)
            | (codes.str.endswith(symbol_upper))
        ]
        if not matched.empty:
            return matched.iloc[0]

    for name_column in ("名称", "name", "股票简称", "中文名称", "英文名称"):
        if name_column not in quotes.columns:
            continue
        names = quotes[name_column].astype(str).str.upper()
        exact_matched = quotes[names == symbol_upper]
        if not exact_matched.empty:
            return exact_matched.iloc[0]
        contains_matched = quotes[names.str.contains(re.escape(symbol_upper), na=False)]
        if not contains_matched.empty:
            return contains_matched.iloc[0]
    return None


def _format_quote(market: str, row) -> str:
    name = row.get("名称") or row.get("name") or "未知"
    code = row.get("代码") or row.get("symbol") or "未知代码"
    price = row.get("最新价") or row.get("最新") or row.get("现价")
    change = row.get("涨跌幅") or row.get("涨幅")
    currency = {"A股": "CNY", "港股": "HKD", "美股": "USD"}[market]

    result = f"{market} {name}({code}) 当前价格：{price} {currency}"
    if change is not None:
        result += f"，涨跌幅：{change}%"
    return result


def _extract_tavily_results(response: dict[str, Any]) -> list[dict[str, Any]]:
    answer = response.get("answer")
    results = response.get("results", [])
    extracted = []

    if answer:
        extracted.append({"type": "answer", "content": answer})

    for result in results:
        item = {
            "title": result.get("title", ""),
            "url": result.get("url", ""),
            "content": result.get("content", ""),
        }
        score = result.get("score")
        if score is not None:
            item["score"] = score
        extracted.append(item)

    return extracted


@tool
async def search_stock_code_by_name(stock_name: str) -> str:
    """Search Tavily for stock ticker codes by company or stock name."""
    api_key = os.environ.get("TAVILY_API_KEY", "")
    if not api_key:
        return "未配置 TAVILY_API_KEY，无法使用 Tavily 搜索股票代码。"

    try:
        from tavily import TavilyClient
    except ImportError:
        return "未安装 tavily-python，无法使用 Tavily 搜索股票代码。"

    query = f"{stock_name} 股票代码 ticker symbol stock code"

    def _search() -> dict[str, Any]:
        client = TavilyClient(api_key=api_key)
        return client.search(
            query=query,
            topic="finance",
            search_depth="basic",
            max_results=5,
            include_answer=True,
        )

    try:
        response = await asyncio.to_thread(_search)
    except Exception as e:
        return f"Tavily 搜索失败：{e}"

    results = _extract_tavily_results(response)
    if not results:
        return f"未通过 Tavily 搜索到 {stock_name} 的股票代码。"

    lines = [f"Tavily 搜索查询：{query}", "可能相关的股票代码信息："]
    for index, result in enumerate(results, start=1):
        if result.get("type") == "answer":
            lines.append(f"{index}. {result['content']}")
            continue

        title = result.get("title") or "无标题"
        content = result.get("content") or "无摘要"
        url = result.get("url")
        score = result.get("score")
        line = f"{index}. {title}：{content}"
        if url:
            line += f"\n   来源：{url}"
        if score is not None:
            line += f"\n   相关度：{score}"
        lines.append(line)

    return "\n".join(lines)


@tool
async def get_stk_price(ticker: str) -> str:
    """Get the current stock price for an A-share, Hong Kong, or US ticker/name."""
    symbol, market_hint = _normalize_ticker(ticker)
    quote_loaders = {
        "A股": ak.stock_zh_a_spot_em,
        "港股": ak.stock_hk_spot_em,
        "美股": ak.stock_us_spot_em,
    }

    errors = []
    symbols_to_try = [(symbol, market_hint)]
    if _is_probable_stock_name(ticker, symbol, market_hint):
        search_result = await search_stock_code_by_name.ainvoke({"stock_name": ticker})
        code_candidates = _extract_stock_code_candidates(search_result)
        if not code_candidates:
            return f"输入 {ticker} 看起来是股票名称，但未能先搜索到对应股票代码。\n{search_result}"
        symbols_to_try = code_candidates

    for current_symbol, current_market_hint in symbols_to_try:
        for market in _candidate_markets(current_symbol, current_market_hint):
            try:
                quotes = quote_loaders[market]()
            except Exception as e:
                errors.append(f"{market}: {e}")
                continue

            row = _find_quote_row(quotes, current_symbol)
            if row is not None:
                return _format_quote(market, row)

    if errors:
        return f"未找到股票 {ticker} 的实时行情；部分市场获取失败：{'；'.join(errors)}"
    return f"未找到股票 {ticker} 的实时行情，请检查代码或名称是否正确"


def get_builtin_tools():
    """Return built-in tools available to the agent."""
    return [
        get_current_time,
        add_numbers,
        get_stk_price,
        search_stock_code_by_name,
    ]
