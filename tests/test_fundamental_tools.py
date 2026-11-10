"""
tests/test_fundamental_tools.py

Tests for fundamental_tools.py — classifying YFinanceTools results as real data or
not, and the per-ticker evidence record decide_and_execute relies on.
No network: the yfinance-backed YFinanceTools methods are patched.
"""
import json
from unittest.mock import patch

import pytest

import fundamental_tools as ft
from fundamental_tools import (
    TrackedYFinanceTools,
    fundamental_data_status,
    has_real_data,
    record_fetch,
)


@pytest.fixture(autouse=True)
def _clean_registry():
    ft._reset_for_tests()
    yield
    ft._reset_for_tests()


_GOOD_FUNDAMENTALS = json.dumps({
    "symbol": "KO", "company_name": "The Coca-Cola Company", "sector": "Consumer Defensive",
    "market_cap": 413111681024, "pe_ratio": 27.2, "pb_ratio": 11.1, "eps": 3.39, "beta": 0.27,
})

# What a Yahoo outage tends to look like: identity fields present, every number missing.
_SKELETON_FUNDAMENTALS = json.dumps({
    "symbol": "KO", "company_name": "", "sector": "", "market_cap": "N/A",
    "pe_ratio": "N/A", "pb_ratio": "N/A", "eps": "N/A", "beta": "N/A",
})


# ===========================================================================
# has_real_data
# ===========================================================================

class TestHasRealData:

    def test_populated_fundamentals(self):
        assert has_real_data("get_stock_fundamentals", _GOOD_FUNDAMENTALS)

    def test_skeleton_fundamentals_is_not_data(self):
        assert not has_real_data("get_stock_fundamentals", _SKELETON_FUNDAMENTALS)

    def test_one_populated_field_is_not_enough(self):
        one = json.dumps({"market_cap": 1e9, "pe_ratio": "N/A", "pb_ratio": None,
                          "eps": "N/A", "beta": "N/A"})
        assert not has_real_data("get_stock_fundamentals", one)

    @pytest.mark.parametrize("text", [
        "Error getting fundamentals for KO: *** YAHOO! FINANCE IS CURRENTLY DOWN! ***",
        "Could not fetch company info for KO",
        "",
        "{}",
        "not json at all",
    ])
    def test_errors_and_empties(self, text):
        assert not has_real_data("get_stock_fundamentals", text)

    def test_non_string_result(self):
        assert not has_real_data("get_stock_fundamentals", None)

    def test_company_info_with_null_numbers(self):
        """get_company_info formats some fields as strings like 'None USD' — only the
        required numeric fields decide."""
        info = json.dumps({"Name": "KO", "Current Stock Price": "None USD",
                           "P/E Ratio": None, "EPS": None, "Gross Margins": None,
                           "Revenue Growth": None, "Free Cash flow": None, "EBITDA": None})
        assert not has_real_data("get_company_info", info)

    def test_raw_info_ratios(self):
        ratios = json.dumps({"address1": "x", "trailingPE": 27.0, "grossMargins": 0.61})
        assert has_real_data("get_key_financial_ratios", ratios)

    def test_tabular_with_values(self):
        table = json.dumps({"Total Revenue": {"1767139200000": 4.7e10, "1735603200000": None}})
        assert has_real_data("get_income_statements", table)

    def test_tabular_all_null(self):
        table = json.dumps({"Total Revenue": {"1767139200000": None}})
        assert not has_real_data("get_income_statements", table)


# ===========================================================================
# fundamental_data_status
# ===========================================================================

class TestFundamentalDataStatus:

    def test_no_calls(self):
        status = fundamental_data_status("KO")
        assert status["ok"] is False
        assert "no fundamental data calls" in status["note"]

    def test_evidence_call_succeeded(self):
        record_fetch("KO", "get_stock_fundamentals", True)
        status = fundamental_data_status("KO")
        assert status["ok"] is True
        assert status["succeeded"] == ["get_stock_fundamentals"]

    def test_all_calls_failed(self):
        record_fetch("KO", "get_stock_fundamentals", False)
        record_fetch("KO", "get_company_info", False)
        status = fundamental_data_status("KO")
        assert status["ok"] is False
        assert status["failed"] == ["get_company_info", "get_stock_fundamentals"]
        assert "failed or came back empty" in status["note"]

    def test_supporting_data_alone_is_not_enough(self):
        record_fetch("KO", "get_income_statements", True)
        record_fetch("KO", "get_analyst_recommendations", True)
        status = fundamental_data_status("KO")
        assert status["ok"] is False
        assert "only supporting data" in status["note"]

    def test_one_success_among_failures_is_enough(self):
        record_fetch("KO", "get_company_info", False)
        record_fetch("KO", "get_key_financial_ratios", True)
        assert fundamental_data_status("KO")["ok"] is True

    def test_later_failure_replaces_earlier_success_for_same_method(self):
        record_fetch("KO", "get_stock_fundamentals", True)
        record_fetch("KO", "get_stock_fundamentals", False)
        assert fundamental_data_status("KO")["ok"] is False

    def test_stale_fetch_does_not_count(self):
        with patch("fundamental_tools.time.monotonic", return_value=1000.0):
            record_fetch("KO", "get_stock_fundamentals", True)
        with patch("fundamental_tools.time.monotonic",
                   return_value=1000.0 + ft.FUNDAMENTAL_DATA_MAX_AGE_S + 1):
            assert fundamental_data_status("KO")["ok"] is False

    def test_other_tickers_do_not_count(self):
        record_fetch("PEP", "get_stock_fundamentals", True)
        assert fundamental_data_status("KO")["ok"] is False

    @pytest.mark.parametrize("fetched,asked", [
        ("ko", "KO"), ("BRK-B", "BRK.B"), ("BRK.B", "brk-b"),
    ])
    def test_symbol_normalization(self, fetched, asked):
        record_fetch(fetched, "get_stock_fundamentals", True)
        assert fundamental_data_status(asked)["ok"] is True


# ===========================================================================
# TrackedYFinanceTools
# ===========================================================================

class TestTrackedToolkit:

    def test_successful_call_is_recorded_and_result_passed_through(self):
        tk = TrackedYFinanceTools()
        with patch("agno.tools.yfinance.YFinanceTools.get_stock_fundamentals",
                   return_value=_GOOD_FUNDAMENTALS):
            # Re-wrap so the patched original is the one being called.
            tk_method = ft._tracked("get_stock_fundamentals").__get__(tk)
            assert tk_method("KO") == _GOOD_FUNDAMENTALS
        assert fundamental_data_status("KO")["ok"] is True

    def test_failed_call_is_recorded(self):
        tk = TrackedYFinanceTools()
        with patch("agno.tools.yfinance.yf.Ticker", side_effect=RuntimeError("YAHOO DOWN")):
            out = tk.get_stock_fundamentals("KO")
        assert out.startswith("Error")
        status = fundamental_data_status("KO")
        assert status["ok"] is False
        assert status["failed"] == ["get_stock_fundamentals"]

    def test_tool_schema_is_unchanged_for_the_llm(self):
        tk = TrackedYFinanceTools()
        fn = tk.get_functions()["get_stock_fundamentals"]
        fn.process_entrypoint()
        assert fn.parameters["required"] == ["symbol"]
        assert fn.description.startswith("Use this function to get fundamental data")

    def test_agno_entrypoint_records(self):
        """The path the agent actually uses: agno's Function entrypoint, keyword args."""
        tk = TrackedYFinanceTools()
        fn = tk.get_functions()["get_company_info"]
        fn.process_entrypoint()
        with patch("agno.tools.yfinance.yf.Ticker", side_effect=RuntimeError("down")):
            fn.entrypoint(symbol="KO")
        assert fundamental_data_status("KO")["failed"] == ["get_company_info"]

    def test_untracked_methods_are_not_evidence(self):
        tk = TrackedYFinanceTools()
        with patch("agno.tools.yfinance.yf.Ticker") as ticker:
            ticker.return_value.info = {"regularMarketPrice": 96.0}
            tk.get_current_stock_price("KO")
        assert fundamental_data_status("KO")["succeeded"] == []
