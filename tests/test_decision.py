"""
tests/test_decision.py

Tests for decision.py — the deterministic conviction / action / sizing-cut math.
Pure functions: no mocks, no Alpaca, no DB.
"""
import pytest

from decision import (
    compute_conviction,
    decide_action,
    sell_quantity,
    risk_size_multiplier,
    normalize_sentiment,
    BUY_THRESHOLD,
    ADD_THRESHOLD,
    SELL_THRESHOLD,
)


# ===========================================================================
# compute_conviction
# ===========================================================================

class TestComputeConviction:

    def test_documented_example(self):
        """6/8 × Moderate + score 7 + Positive, no penalty.
        technical = 6/8 × 45 × 0.85 = 28.6875; fundamental = 28; news = +15 → 71.7."""
        c = compute_conviction(6, "Moderate", 7, "Positive")
        assert c.technical == 28.7
        assert c.fundamental == 28.0
        assert c.news == 15.0
        assert c.penalty == 0.0
        assert c.score == 71.7

    def test_maximum_is_100(self):
        assert compute_conviction(8, "High", 10, "Positive").score == 100.0

    def test_clamped_at_zero(self):
        c = compute_conviction(
            0, "Low", 1, "Negative",
            reversal_alert="Potential Bearish Reversal",
            rsi_divergence="Bearish Divergence",
            macd_divergence="Bearish Divergence",
            obv_divergence="Bearish",
        )
        assert c.score == 0.0

    @pytest.mark.parametrize("confidence,expected", [
        ("High", 45.0), ("Moderate", 38.2), ("Low", 27.0),
    ])
    def test_adx_confidence_scales_technical(self, confidence, expected):
        assert compute_conviction(8, confidence, 5, "Neutral").technical == expected

    @pytest.mark.parametrize("sentiment,adjustment", [
        ("Positive", 15.0), ("Mixed", 5.0), ("Neutral", 0.0), ("Negative", -15.0),
    ])
    def test_news_adjustment(self, sentiment, adjustment):
        assert compute_conviction(4, "High", 5, sentiment).news == adjustment

    def test_inputs_are_case_insensitive(self):
        a = compute_conviction(6, "moderate", 7, " positive ")
        b = compute_conviction(6, "Moderate", 7, "Positive")
        assert a.score == b.score
        assert a.news_sentiment == "Positive"
        assert a.signal_confidence == "Moderate"

    def test_bearish_reversal_penalty(self):
        base = compute_conviction(6, "High", 7, "Neutral")
        hit = compute_conviction(6, "High", 7, "Neutral",
                                 reversal_alert="Potential Bearish Reversal")
        assert hit.penalty == 12.0
        assert hit.score == pytest.approx(base.score - 12.0, abs=0.11)

    def test_penalties_stack(self):
        c = compute_conviction(
            6, "High", 7, "Neutral",
            reversal_alert="Potential Bearish Reversal",
            rsi_divergence="Bearish Divergence",
            macd_divergence="Bearish Divergence",
            obv_divergence="Bearish",
        )
        assert c.penalty == 22.0
        assert len(c.penalties) == 3

    def test_single_divergence_is_not_a_double(self):
        c = compute_conviction(6, "High", 7, "Neutral", rsi_divergence="Bearish Divergence")
        assert c.penalty == 0.0

    def test_bullish_reversal_adds_and_removes_nothing(self):
        base = compute_conviction(3, "High", 5, "Neutral")
        bull = compute_conviction(
            3, "High", 5, "Neutral",
            reversal_alert="Potential Bullish Reversal",
            rsi_divergence="Bullish Divergence",
            macd_divergence="Bullish Divergence",
            obv_divergence="Bullish",
        )
        assert bull.score == base.score

    @pytest.mark.parametrize("kwargs", [
        dict(bullish_votes=9, signal_confidence="High", fundamental_score=5, news_sentiment="Neutral"),
        dict(bullish_votes=-1, signal_confidence="High", fundamental_score=5, news_sentiment="Neutral"),
        dict(bullish_votes=4, signal_confidence="High", fundamental_score=0, news_sentiment="Neutral"),
        dict(bullish_votes=4, signal_confidence="High", fundamental_score=11, news_sentiment="Neutral"),
        dict(bullish_votes=4, signal_confidence="Strong", fundamental_score=5, news_sentiment="Neutral"),
        dict(bullish_votes=4, signal_confidence="High", fundamental_score=5, news_sentiment="Bullish"),
    ])
    def test_malformed_inputs_raise(self, kwargs):
        with pytest.raises(ValueError):
            compute_conviction(**kwargs)

    def test_formula_string_shows_every_component(self):
        text = compute_conviction(6, "Moderate", 7, "Positive").formula()
        assert "71.7/100" in text
        assert "6/8 × Moderate" in text
        assert "score 7" in text
        assert "+15" in text


def test_normalize_sentiment_rejects_unknown():
    assert normalize_sentiment("MIXED") == "Mixed"
    with pytest.raises(ValueError):
        normalize_sentiment("")


# ===========================================================================
# decide_action
# ===========================================================================

class TestDecideAction:

    def test_buy_at_threshold_when_not_held(self):
        assert decide_action(BUY_THRESHOLD, held=False, critical_risk=False)[0] == "BUY"

    def test_hold_just_below_buy_threshold(self):
        assert decide_action(BUY_THRESHOLD - 0.1, held=False, critical_risk=False)[0] == "HOLD"

    def test_held_position_needs_add_threshold(self):
        assert decide_action(ADD_THRESHOLD - 0.1, held=True, critical_risk=False)[0] == "HOLD"
        assert decide_action(ADD_THRESHOLD, held=True, critical_risk=False)[0] == "BUY"

    def test_sell_at_threshold_when_held(self):
        assert decide_action(SELL_THRESHOLD, held=True, critical_risk=False)[0] == "SELL"

    def test_no_short_selling(self):
        assert decide_action(5.0, held=False, critical_risk=False)[0] == "HOLD"

    def test_hold_just_above_sell_threshold(self):
        assert decide_action(SELL_THRESHOLD + 0.1, held=True, critical_risk=False)[0] == "HOLD"

    def test_critical_risk_overrides_a_high_score(self):
        assert decide_action(95.0, held=True, critical_risk=True)[0] == "SELL"
        assert decide_action(95.0, held=False, critical_risk=True)[0] == "HOLD"

    def test_unscored_conviction_is_hold(self):
        assert decide_action(None, held=True, critical_risk=False)[0] == "HOLD"
        assert decide_action(None, held=False, critical_risk=False)[0] == "HOLD"

    def test_unscored_conviction_still_honours_critical_risk(self):
        assert decide_action(None, held=True, critical_risk=True)[0] == "SELL"


# ===========================================================================
# sell_quantity
# ===========================================================================

@pytest.mark.parametrize("held,expected", [
    (100, 50), (5, 2), (2, 1), (1, 1), (0.5, 0), (0, 0),
])
def test_sell_quantity_is_half_with_one_share_minimum(held, expected):
    assert sell_quantity(held) == expected


# ===========================================================================
# risk_size_multiplier
# ===========================================================================

def _risk(positions=None, sectors=None, flags=None, drawdown=0.0):
    return {
        "positions": positions or [],
        "sector_exposure": sectors or {},
        "risk_flags": flags or [],
        "risk_metrics": {"drawdown_from_peak": drawdown},
    }


class TestRiskSizeMultiplier:

    def test_clean_portfolio_is_unchanged(self):
        assert risk_size_multiplier("NVDA", "Technology", _risk()) == (1.0, [])

    def test_high_concentration_in_this_ticker_halves(self):
        risk = _risk(positions=[{"ticker": "NVDA", "weight_pct": 12.0}])
        assert risk_size_multiplier("NVDA", "Technology", risk)[0] == 0.5

    def test_concentration_in_another_ticker_is_ignored(self):
        risk = _risk(positions=[{"ticker": "AAPL", "weight_pct": 14.0}])
        assert risk_size_multiplier("NVDA", "Technology", risk)[0] == 1.0

    def test_sector_concentration_halves(self):
        risk = _risk(sectors={"Technology": {"pct": 25.0}})
        assert risk_size_multiplier("NVDA", "Technology", risk)[0] == 0.5

    def test_other_sector_concentration_is_ignored(self):
        risk = _risk(sectors={"Energy": {"pct": 29.0}})
        assert risk_size_multiplier("NVDA", "Technology", risk)[0] == 1.0

    def test_unknown_sector_is_exempt(self):
        risk = _risk(sectors={"Technology": {"pct": 29.0}})
        assert risk_size_multiplier("NVDA", None, risk)[0] == 1.0

    def test_heavy_exposure_and_low_cash_count_once(self):
        risk = _risk(flags=["LOW CASH: Only 10.0% cash remaining",
                            "HEAVY EXPOSURE: 90.0% of equity is invested"])
        assert risk_size_multiplier("NVDA", "Technology", risk)[0] == 0.5

    def test_deep_drawdown_halves_but_shallow_does_not(self):
        assert risk_size_multiplier("NVDA", None, _risk(drawdown=-10.0))[0] == 0.5
        assert risk_size_multiplier("NVDA", None, _risk(drawdown=-9.9))[0] == 1.0

    def test_conditions_stack(self):
        risk = _risk(
            positions=[{"ticker": "NVDA", "weight_pct": 13.0}],
            sectors={"Technology": {"pct": 27.0}},
            flags=["LOW CASH: Only 10.0% cash remaining"],
            drawdown=-12.0,
        )
        multiplier, reasons = risk_size_multiplier("NVDA", "Technology", risk)
        assert multiplier == 0.0625
        assert len(reasons) == 4

    def test_unavailable_assessment_does_not_cut(self):
        risk = {"positions": [], "sector_exposure": {}, "risk_metrics": {},
                "risk_flags": ["RISK ASSESSMENT UNAVAILABLE: boom"]}
        assert risk_size_multiplier("NVDA", "Technology", risk) == (1.0, [])
