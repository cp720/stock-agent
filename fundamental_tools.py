"""
fundamental_tools.py
YFinance toolkit for the Fundamental Analyst that records, in code, whether real
fundamental data was actually retrieved for each ticker.

Why: the Fundamental Analyst's 1–10 score is one of the three LLM judgments that feed
the deterministic conviction score (up to 40 of 100 points). If Yahoo Finance is down,
or the model simply skips its tools, it can still return a confident score written from
memory — and nothing downstream could tell. This toolkit wraps agno's YFinanceTools so
every data call is classified as "real data" or "failed/empty" and logged per symbol.
pm_agent.decide_and_execute() then refuses to use a score that no successful fetch
backs up (see fundamental_data_status).

Only the valuation/financials sources count as evidence — a price, chart, or news call
says nothing about P/E, margins, or leverage.
"""

import functools
import json
import threading
import time

from agno.tools.yfinance import YFinanceTools

from logger import get_logger

logger = get_logger(__name__)

# A score is accepted only if one of these returned real data for the ticker within
# FUNDAMENTAL_DATA_MAX_AGE_S. They all read yfinance's .info, which carries the
# valuation ratios, margins, growth, and leverage the scoring rubric relies on.
EVIDENCE_METHODS = ("get_stock_fundamentals", "get_company_info", "get_key_financial_ratios")

# Also tracked (shown in the status for context) but never sufficient on their own.
SUPPORTING_METHODS = ("get_income_statements", "get_analyst_recommendations")

FUNDAMENTAL_DATA_MAX_AGE_S = 1800   # one analysis run; a stale fetch from hours ago doesn't count

# Fields that must be populated for a response to count as real data. Yahoo outages tend
# to return a skeleton (name/sector present, every number null) rather than an error, so
# "the call returned JSON" is not enough — at least _MIN_POPULATED of these must be set.
_REQUIRED_FIELDS = {
    "get_stock_fundamentals": ("market_cap", "pe_ratio", "pb_ratio", "eps", "beta"),
    "get_company_info": ("P/E Ratio", "EPS", "Gross Margins", "Revenue Growth",
                         "Free Cash flow", "EBITDA"),
    "get_key_financial_ratios": ("marketCap", "trailingPE", "forwardPE",
                                 "priceToSalesTrailing12Months", "grossMargins",
                                 "profitMargins", "revenueGrowth", "debtToEquity",
                                 "freeCashflow"),
}
_MIN_POPULATED = 2

_FETCHES: dict = {}       # SYMBOL -> {method: (monotonic timestamp, ok: bool)}
_LOCK = threading.Lock()  # agno may run member tool calls concurrently


def _norm(symbol: str) -> str:
    """Normalize a ticker across Alpaca ('BRK.B') and Yahoo ('BRK-B') spellings."""
    return (symbol or "").strip().upper().replace("-", ".")


def _populated(value) -> bool:
    return value not in (None, "", "N/A")


def has_real_data(method: str, result) -> bool:
    """True when a YFinanceTools result carries actual data rather than an error/skeleton."""
    if not isinstance(result, str):
        return False
    text = result.strip()
    if not text or text.startswith(("Error", "Could not fetch")):
        return False
    try:
        data = json.loads(text)
    except (ValueError, TypeError):
        return False   # every tracked method returns JSON on success
    if not data:
        return False   # '{}' / '[]' — e.g. an empty income statement during an outage

    required = _REQUIRED_FIELDS.get(method)
    if required:
        if not isinstance(data, dict):
            return False
        return sum(_populated(data.get(f)) for f in required) >= _MIN_POPULATED

    # Tabular results (income statements, analyst recommendations): need at least
    # one non-null cell somewhere.
    if isinstance(data, dict):
        return any(
            any(_populated(v) for v in row.values()) if isinstance(row, dict) else _populated(row)
            for row in data.values()
        )
    return True


def record_fetch(symbol: str, method: str, ok: bool) -> None:
    with _LOCK:
        _FETCHES.setdefault(_norm(symbol), {})[method] = (time.monotonic(), ok)
    if not ok:
        logger.warning("Fundamental data fetch returned no usable data: %s(%s)", method, symbol)


def fundamental_data_status(symbol: str, max_age_s: float = FUNDAMENTAL_DATA_MAX_AGE_S) -> dict:
    """Whether real fundamental data was retrieved for `symbol` recently.

    Returns {'ok': bool, 'succeeded': [...], 'failed': [...], 'note': str}. 'ok' is True
    only when at least one EVIDENCE_METHODS call returned real data within max_age_s.
    """
    now = time.monotonic()
    with _LOCK:
        calls = dict(_FETCHES.get(_norm(symbol), {}))
    fresh = {m: ok for m, (ts, ok) in calls.items() if now - ts <= max_age_s}
    succeeded = sorted(m for m, ok in fresh.items() if ok)
    failed = sorted(m for m, ok in fresh.items() if not ok)
    ok = any(m in EVIDENCE_METHODS for m in succeeded)

    if ok:
        note = f"fundamental data retrieved ({', '.join(succeeded)})"
    elif failed:
        note = f"every fundamental data call failed or came back empty ({', '.join(failed)})"
    elif succeeded:
        note = (f"only supporting data was retrieved ({', '.join(succeeded)}) — no "
                f"valuation/financials source succeeded")
    else:
        note = "the Fundamental Analyst made no fundamental data calls for this ticker"
    return {"ok": ok, "succeeded": succeeded, "failed": failed, "note": note}


def _tracked(name: str):
    """Wrap a YFinanceTools method so each call records whether it returned real data.

    functools.wraps keeps the original name, docstring and signature, so the tool
    schema the LLM sees is unchanged.
    """
    original = getattr(YFinanceTools, name)

    @functools.wraps(original)
    def method(self, symbol: str, *args, **kwargs):
        result = original(self, symbol, *args, **kwargs)
        record_fetch(symbol, name, has_real_data(name, result))
        return result

    return method


class TrackedYFinanceTools(YFinanceTools):
    """YFinanceTools with per-symbol data-retrieval tracking (see module docstring)."""

    get_stock_fundamentals = _tracked("get_stock_fundamentals")
    get_company_info = _tracked("get_company_info")
    get_key_financial_ratios = _tracked("get_key_financial_ratios")
    get_income_statements = _tracked("get_income_statements")
    get_analyst_recommendations = _tracked("get_analyst_recommendations")


def _reset_for_tests() -> None:
    with _LOCK:
        _FETCHES.clear()


__all__ = [
    "TrackedYFinanceTools", "fundamental_data_status", "has_real_data", "record_fetch",
    "EVIDENCE_METHODS", "FUNDAMENTAL_DATA_MAX_AGE_S",
]
