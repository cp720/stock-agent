"""
tests/test_decide_and_execute.py

Tests for pm_agent.decide_and_execute — the deterministic decision path that
replaced the LLM-driven Phases 3–6 (conviction math, action, sizing, execution,
journaling).

The technical read, sizing, risk snapshot, and order submission are patched at
their seams; the journal writes go to the in-memory DB so the tests can assert
on what was actually recorded.
"""
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

import pm_agent
from pm_agent import decide_and_execute, _parse_execution_result
from trade_journal import TradeDecision, SignalSnapshot, OpenPosition
from tests.conftest import make_mock_account, make_mock_position


def _tech(**overrides):
    """A bullish technical read: 7/8 votes, High confidence, no reversal."""
    fields = dict(
        symbol="NVDA", price=100.0, bullish_votes=7, signal_confidence="High",
        overall_signal="Bullish", adx_value=31.4, rsi_value=58.0, rsi_signal="Neutral",
        momentum_pct=4.2, macd_crossover="Bullish", bb_squeeze=False,
        reversal_alert="None", reversal_factors="No converging reversal signals",
        rsi_divergence="None", macd_divergence="None", obv_divergence="None",
    )
    fields.update(overrides)
    return SimpleNamespace(**fields)


_CLEAN_RISK = {
    "positions": [], "sector_exposure": {}, "risk_metrics": {"drawdown_from_peak": 0.0},
    "risk_flags": ["NO RISK FLAGS: Portfolio within normal parameters"],
}

_EXECUTED_BUY = {
    "execution_status": "executed", "order_id": "ord-1", "status": "filled",
    "filled_qty": "40", "filled_price": "100.50", "execution_note": "BUY bracket submitted.",
}


_DATA_OK = {"ok": True, "succeeded": ["get_stock_fundamentals"], "failed": [],
            "note": "fundamental data retrieved (get_stock_fundamentals)"}
_DATA_FAILED = {"ok": False, "succeeded": [], "failed": ["get_stock_fundamentals"],
                "note": "every fundamental data call failed or came back empty "
                        "(get_stock_fundamentals)"}
_DATA_NONE = {"ok": False, "succeeded": [], "failed": [],
              "note": "the Fundamental Analyst made no fundamental data calls for this ticker"}


_NEWS_OK = {"ok": True, "articles": 6, "feed": "alpaca",
            "note": "6 article(s) retrieved from alpaca"}
_NEWS_NONE = {"ok": False, "articles": 0, "feed": None,
              "note": "no news source returned any article for this ticker"}


@pytest.fixture
def run(in_memory_db):
    """Call decide_and_execute with every external seam patched.

    Returns (result, mocks) where mocks exposes the size/execute patches.
    """
    def _run(
        tech=None, held=None, size=None, risk=None, execution=None,
        tech_missing=False, positions_error=None, fundamental_data=None,
        news_data=None, **kwargs,
    ):
        client = MagicMock()
        client.get_account.return_value = make_mock_account(equity=100_000.0, cash=50_000.0)
        if positions_error:
            client.get_all_positions.side_effect = positions_error
        else:
            client.get_all_positions.return_value = [
                make_mock_position(sym, market_value=qty * 100.0, qty=qty)
                for sym, qty in (held or {}).items()
            ]
        mocks = SimpleNamespace(
            size=MagicMock(return_value=size or {"shares": 40, "note": "sized.", "sector": "Technology"}),
            execute=MagicMock(return_value=execution or dict(_EXECUTED_BUY)),
        )
        args = dict(ticker="NVDA", fundamental_score=8, news_sentiment="Positive",
                    critical_risk=False)
        args.update(kwargs)
        with (
            patch.object(pm_agent, "alpaca_trading_client", client),
            patch.object(pm_agent, "JOURNAL_ENABLED", True),
            patch("pm_agent.initialize_db"),
            patch("pm_agent.latest_technicals",
                  return_value=None if tech_missing else (tech or _tech())),
            patch("pm_agent._size_buy", mocks.size),
            patch("pm_agent._risk_snapshot", return_value=risk or _CLEAN_RISK),
            patch("pm_agent._run_execute", mocks.execute),
            patch("pm_agent.fundamental_data_status",
                  return_value=fundamental_data or _DATA_OK),
            patch("pm_agent.news_data_status", return_value=news_data or _NEWS_OK),
        ):
            return decide_and_execute.entrypoint(**args), mocks
    return _run


# ===========================================================================
# BUY path
# ===========================================================================

class TestBuy:

    def test_high_conviction_buys_sized_quantity_and_journals(self, run):
        # 7/8 × 45 × 1.0 = 39.4 + 32 + 15 = 86.4
        result, mocks = run()
        assert result["action"] == "BUY"
        assert result["conviction"] == 86.4
        assert result["execution_status"] == "executed"
        mocks.size.assert_called_once_with("NVDA", 86.4, 100.0)
        mocks.execute.assert_called_once_with("NVDA", "BUY", 40)

        decision = TradeDecision.get()
        assert (decision.action, decision.quantity, decision.execution_status) == ("BUY", 40, "executed")
        assert decision.order_id == "ord-1"
        assert decision.filled_price == 100.50
        assert "Conviction 86.4/100" in decision.thesis

        lot = OpenPosition.get()
        assert (lot.ticker, lot.entry_qty, lot.entry_price) == ("NVDA", 40, 100.50)

        snap = SignalSnapshot.get()
        assert snap.conviction_score == 86.4
        assert snap.fundamental_score == 8
        assert snap.news_sentiment == "Positive"
        assert snap.technical_price == 100.0

    def test_journal_records_filled_quantity_when_execution_trims_it(self, run):
        """execute_trade's sector cap can fill fewer shares than were requested."""
        execution = dict(_EXECUTED_BUY, filled_qty="25")
        result, _ = run(execution=execution)
        assert result["quantity"] == 25
        assert TradeDecision.get().quantity == 25
        assert OpenPosition.get().entry_qty == 25

    def test_risk_flags_cut_the_size(self, run):
        risk = dict(_CLEAN_RISK, risk_flags=["LOW CASH: Only 10.0% cash remaining"])
        result, mocks = run(risk=risk)
        mocks.execute.assert_called_once_with("NVDA", "BUY", 20)
        assert "LOW CASH" in result["sizing_note"]
        assert result["risk_flags"] == ["LOW CASH: Only 10.0% cash remaining"]

    def test_zero_shares_becomes_hold_without_executing(self, run):
        result, mocks = run(size={"shares": 0, "note": "no room.", "sector": None})
        assert result["action"] == "HOLD"
        assert result["execution_status"] == "hold"
        mocks.execute.assert_not_called()
        assert TradeDecision.get().action == "HOLD"
        assert OpenPosition.select().count() == 0

    def test_held_position_below_add_threshold_holds(self, run):
        # 6/8 × 45 × 0.85 = 28.7 + 28 + 5 = 61.7 … use score 8 → 65.7 (≥62, <70)
        tech = _tech(bullish_votes=6, signal_confidence="Moderate")
        result, mocks = run(tech=tech, held={"NVDA": 50}, news_sentiment="Mixed")
        assert result["conviction"] == 65.7
        assert result["action"] == "HOLD"
        mocks.execute.assert_not_called()

    def test_skipped_order_is_journaled_without_a_position(self, run):
        execution = {"execution_status": "skipped",
                     "execution_note": "Market is currently closed. Order not submitted."}
        result, _ = run(execution=execution)
        assert result["action"] == "BUY"
        assert result["execution_status"] == "skipped"
        decision = TradeDecision.get()
        assert (decision.action, decision.execution_status) == ("BUY", "skipped")
        assert OpenPosition.select().count() == 0


# ===========================================================================
# SELL path
# ===========================================================================

class TestSell:

    _EXECUTED_SELL = {
        "execution_status": "executed", "order_id": "ord-2", "status": "filled",
        "filled_qty": "30", "filled_price": "90.00", "execution_note": "SELL submitted.",
    }

    def test_low_conviction_sells_half_of_a_held_position(self, run):
        # 1/8 × 45 × 0.6 = 3.4 + 8 − 15 → 0 (clamped)
        tech = _tech(bullish_votes=1, signal_confidence="Low", overall_signal="Bearish")
        result, mocks = run(
            tech=tech, held={"NVDA": 60}, fundamental_score=2, news_sentiment="Negative",
            execution=dict(self._EXECUTED_SELL),
        )
        assert result["action"] == "SELL"
        mocks.execute.assert_called_once_with("NVDA", "SELL", 30)
        mocks.size.assert_not_called()

    def test_low_conviction_not_held_is_hold(self, run):
        tech = _tech(bullish_votes=1, signal_confidence="Low")
        result, mocks = run(tech=tech, fundamental_score=2, news_sentiment="Negative")
        assert result["action"] == "HOLD"
        mocks.execute.assert_not_called()

    def test_critical_risk_sells_despite_a_high_score(self, run):
        result, mocks = run(
            held={"NVDA": 60}, critical_risk=True, critical_risk_detail="SEC investigation",
            execution=dict(self._EXECUTED_SELL),
        )
        assert result["action"] == "SELL"
        mocks.execute.assert_called_once_with("NVDA", "SELL", 30)
        assert TradeDecision.get().thesis.startswith("CRITICAL RISK: SEC investigation")
        assert SignalSnapshot.get().critical_risk is True

    def test_critical_risk_not_held_is_hold(self, run):
        result, mocks = run(critical_risk=True)
        assert result["action"] == "HOLD"
        mocks.execute.assert_not_called()


# ===========================================================================
# Degraded inputs — must never produce a score-driven trade
# ===========================================================================

class TestDegradedInputs:

    def test_missing_technicals_holds(self, run):
        result, mocks = run(tech_missing=True)
        assert result["action"] == "HOLD"
        assert result["conviction"] is None
        mocks.execute.assert_not_called()
        assert SignalSnapshot.get().conviction_score is None

    @pytest.mark.parametrize("missing", [None, 0])
    def test_missing_fundamental_score_holds(self, run, missing):
        """0 is the 'no score' sentinel the model passes; None is the code-side form."""
        result, mocks = run(fundamental_score=missing)
        assert result["action"] == "HOLD"
        assert result["conviction"] is None
        mocks.execute.assert_not_called()
        assert SignalSnapshot.get().fundamental_score is None

    def test_missing_technicals_still_sells_on_critical_risk(self, run):
        result, mocks = run(tech_missing=True, held={"NVDA": 10}, critical_risk=True,
                            execution=dict(TestSell._EXECUTED_SELL, filled_qty="5"))
        assert result["action"] == "SELL"
        mocks.execute.assert_called_once_with("NVDA", "SELL", 5)

    def test_positions_unavailable_holds_even_on_critical_risk(self, run):
        result, mocks = run(positions_error=RuntimeError("alpaca down"), critical_risk=True)
        assert result["action"] == "HOLD"
        assert result["held_before"] is None
        mocks.execute.assert_not_called()

    def test_malformed_technical_data_holds(self, run):
        result, mocks = run(tech=_tech(signal_confidence="???"))
        assert result["action"] == "HOLD"
        assert result["conviction"] is None
        mocks.execute.assert_not_called()

    @pytest.mark.parametrize("kwargs", [
        dict(news_sentiment="Bullish"),
        dict(fundamental_score=11),
        dict(fundamental_score=-1),
        dict(ticker="  "),
    ])
    def test_invalid_arguments_return_error_and_journal_nothing(self, run, kwargs):
        result, mocks = run(**kwargs)
        assert "error" in result
        mocks.execute.assert_not_called()
        assert TradeDecision.select().count() == 0

    def test_ticker_is_normalized(self, run):
        result, mocks = run(ticker=" nvda ")
        assert result["ticker"] == "NVDA"
        mocks.execute.assert_called_once_with("NVDA", "BUY", 40)


# ===========================================================================
# Fundamental evidence check — a score with no data behind it is discarded
# ===========================================================================

class TestFundamentalEvidence:

    @pytest.mark.parametrize("status", [_DATA_FAILED, _DATA_NONE])
    def test_unbacked_score_is_discarded_and_holds(self, run, status):
        """Score 8 + 7/8 High + Positive would be a BUY at 86.4 — without data, HOLD."""
        result, mocks = run(fundamental_data=status)
        assert result["action"] == "HOLD"
        assert result["conviction"] is None
        assert result["fundamental_score_used"] is None
        assert result["fundamental_data"] == status["note"]
        mocks.execute.assert_not_called()
        mocks.size.assert_not_called()

    def test_discard_is_journaled_with_the_reason(self, run):
        run(fundamental_data=_DATA_FAILED, fundamental_key_metric="P/E 27 vs sector 22")
        decision = TradeDecision.get()
        assert decision.action == "HOLD"
        assert "Fundamental score 8/10 DISCARDED" in decision.thesis
        assert "failed or came back empty" in decision.thesis
        snap = SignalSnapshot.get()
        assert snap.fundamental_score is None
        assert snap.fundamental_key_metric.startswith("DISCARDED score 8 (")
        assert snap.fundamental_key_metric.endswith(": P/E 27 vs sector 22")

    def test_backed_score_is_used(self, run):
        result, _ = run(fundamental_data=_DATA_OK)
        assert result["fundamental_score_used"] == 8
        assert result["conviction"] == 86.4
        assert "DISCARDED" not in TradeDecision.get().thesis

    def test_critical_risk_sell_still_runs_without_data(self, run):
        result, mocks = run(
            fundamental_data=_DATA_NONE, held={"NVDA": 60}, critical_risk=True,
            execution=dict(TestSell._EXECUTED_SELL),
        )
        assert result["action"] == "SELL"
        mocks.execute.assert_called_once_with("NVDA", "SELL", 30)

    def test_zero_sentinel_is_not_reported_as_discarded(self, run):
        """The analyst said N/A and the PM passed 0 — nothing to discard."""
        result, _ = run(fundamental_data=_DATA_FAILED, fundamental_score=0)
        assert result["action"] == "HOLD"
        thesis = TradeDecision.get().thesis
        assert "Fundamental score unavailable." in thesis
        assert "DISCARDED" not in thesis


# ===========================================================================
# News evidence check — sentiment with no retrieved news is scored as Neutral
# ===========================================================================

class TestNewsEvidence:

    def test_unbacked_positive_sentiment_is_neutralized(self, run):
        """6/8 × Moderate (28.7) + score 8 (32) = 60.7. Positive (+15) would make it a
        BUY at 75.7; with no news retrieved it scores Neutral and stays a HOLD."""
        tech = _tech(bullish_votes=6, signal_confidence="Moderate")
        result, mocks = run(tech=tech, news_data=_NEWS_NONE, news_summary="Great quarter.")
        assert result["conviction"] == 60.7
        assert result["action"] == "HOLD"
        assert result["news_sentiment_used"] == "Neutral"
        assert result["news_data"] == _NEWS_NONE["note"]
        mocks.execute.assert_not_called()

        assert "News sentiment Positive DISCARDED" in TradeDecision.get().thesis
        snap = SignalSnapshot.get()
        assert snap.news_sentiment == "Neutral"
        assert snap.news_summary.startswith("DISCARDED sentiment Positive (")
        assert snap.news_summary.endswith(": Great quarter.")

    def test_unbacked_negative_sentiment_cannot_trigger_a_sell(self, run):
        """3/8 × High (16.9) + score 6 (24) = 40.9 → HOLD. Negative (-15) would be 25.9,
        a SELL of the held position; neutralized, it stays a HOLD."""
        tech = _tech(bullish_votes=3, overall_signal="Neutral")
        result, mocks = run(tech=tech, held={"NVDA": 40}, fundamental_score=6,
                            news_sentiment="Negative", news_data=_NEWS_NONE)
        assert result["conviction"] == 40.9
        assert result["action"] == "HOLD"
        mocks.execute.assert_not_called()

    def test_backed_sentiment_is_used(self, run):
        tech = _tech(bullish_votes=6, signal_confidence="Moderate")
        result, _ = run(tech=tech, news_data=_NEWS_OK)
        assert result["conviction"] == 75.7
        assert result["action"] == "BUY"
        assert result["news_sentiment_used"] == "Positive"
        assert "DISCARDED" not in TradeDecision.get().thesis

    def test_neutral_sentiment_without_news_is_not_flagged(self, run):
        result, _ = run(news_sentiment="Neutral", news_data=_NEWS_NONE, news_summary="Quiet.")
        thesis = TradeDecision.get().thesis
        assert "DISCARDED" not in thesis
        assert "News Neutral — Quiet." in thesis
        assert SignalSnapshot.get().news_summary == "Quiet."

    def test_critical_risk_is_honoured_even_without_retrieved_news(self, run):
        result, mocks = run(
            news_data=_NEWS_NONE, held={"NVDA": 60}, critical_risk=True,
            news_sentiment="Negative", execution=dict(TestSell._EXECUTED_SELL),
        )
        assert result["action"] == "SELL"
        mocks.execute.assert_called_once_with("NVDA", "SELL", 30)


# ===========================================================================
# _parse_execution_result
# ===========================================================================

class TestParseExecutionResult:

    def test_executed_result(self):
        parsed = _parse_execution_result(
            "execution_status: executed | order_id: abc-123 | status: filled | "
            "filled_qty: 10 | filled_price: 101.25 | execution_note: BUY bracket for 10 "
            "shares of NVDA submitted — stop-loss $93.15 (-8.0%, fixed), take-profit $131.63."
        )
        assert parsed["execution_status"] == "executed"
        assert parsed["order_id"] == "abc-123"
        assert parsed["filled_qty"] == "10"
        assert parsed["filled_price"] == "101.25"
        assert parsed["execution_note"].startswith("BUY bracket for 10 shares")

    def test_skipped_result(self):
        parsed = _parse_execution_result(
            "execution_status: skipped | execution_note: Market is currently closed. Order not submitted."
        )
        assert parsed == {
            "execution_status": "skipped",
            "execution_note": "Market is currently closed. Order not submitted.",
        }

    def test_note_containing_the_delimiter_and_colons(self):
        parsed = _parse_execution_result(
            "execution_status: failed | execution_note: Alpaca API error — bad | worse (status: 403)"
        )
        assert parsed["execution_status"] == "failed"
        assert parsed["execution_note"] == "Alpaca API error — bad | worse (status: 403)"

    def test_unparseable_string_is_a_failure(self):
        parsed = _parse_execution_result("something unexpected")
        assert parsed["execution_status"] == "failed"
        assert parsed["execution_note"] == "something unexpected"
