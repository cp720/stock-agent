"""
tests/test_backtest.py

Tests for backtest.py — the trade simulator's fill rules, the daily screen proxy,
trade de-duplication, the portfolio simulation's sizing/limits, and the walk-forward
selection. All synthetic data; no network.
"""
import numpy as np
import pandas as pd
import pytest

import backtest
from backtest import (
    ExitConfig,
    screen_day,
    simulate_portfolio,
    simulate_trade,
    take_trades,
    trade_stats,
    walk_forward,
    curve_stats,
    add_conviction,
)

NO_SLIP = 0.0
BRACKET = ExitConfig(atr_mult=2.5, take_profit_pct=0.30, trail=False)
TRAILING = ExitConfig(atr_mult=2.5, take_profit_pct=0.30, trail=True, arm_r=1.0)


def _bars(rows):
    """rows: [(open, high, low, close), ...] -> four lists."""
    o, h, l, c = zip(*rows)
    return list(o), list(h), list(l), list(c)


def _sim(rows, stop_pct=0.10, cfg=BRACKET, entry_idx=0, slippage_bps=NO_SLIP):
    o, h, l, c = _bars(rows)
    return simulate_trade(o, h, l, c, entry_idx, stop_pct, cfg, slippage_bps)


# ===========================================================================
# simulate_trade — fill rules
# ===========================================================================

class TestSimulateTrade:

    def test_stop_hit_intraday_fills_at_the_stop(self):
        out = _sim([(100, 101, 99, 100), (100, 100, 89, 92)])
        assert (out.reason, out.exit_price, out.exit_idx) == ("stop", 90.0, 1)
        assert out.r_multiple == pytest.approx(-1.0)

    def test_gap_through_the_stop_fills_at_the_open(self):
        """A gap down loses MORE than 1R — the stop does not protect against gaps."""
        out = _sim([(100, 101, 99, 100), (80, 82, 78, 81)])
        assert (out.reason, out.exit_price) == ("stop", 80.0)
        assert out.r_multiple == pytest.approx(-2.0)

    def test_stop_can_hit_on_the_entry_bar(self):
        out = _sim([(100, 100, 88, 95)])
        assert (out.reason, out.exit_price, out.hold_days) == ("stop", 90.0, 0)

    def test_target_hit_intraday_fills_at_the_target(self):
        out = _sim([(100, 105, 99, 104), (104, 131, 103, 128)])
        assert (out.reason, out.exit_price) == ("target", 130.0)
        assert out.r_multiple == pytest.approx(3.0)

    def test_gap_through_the_target_fills_at_the_open(self):
        out = _sim([(100, 105, 99, 104), (140, 142, 138, 141)])
        assert (out.reason, out.exit_price) == ("target", 140.0)

    def test_bar_touching_both_counts_as_the_stop(self):
        out = _sim([(100, 135, 85, 110)])
        assert out.reason == "stop"

    def test_no_take_profit_leg(self):
        cfg = ExitConfig(2.5, None, trail=False)
        out = _sim([(100, 150, 99, 149), (149, 200, 148, 199)], cfg=cfg)
        assert out.reason == "open"
        assert out.exit_price == 199

    def test_still_open_is_marked_at_the_last_close(self):
        out = _sim([(100, 104, 98, 103), (103, 106, 101, 105)])
        assert (out.reason, out.exit_price, out.exit_idx) == ("open", 105, 1)
        assert out.ret_pct == pytest.approx(0.05)

    def test_entry_past_the_end_returns_none(self):
        assert _sim([(100, 101, 99, 100)], entry_idx=1) is None

    def test_slippage_is_charged_on_both_sides(self):
        flat = [(100, 101, 99, 100), (100, 101, 99, 100)]
        out = _sim(flat, slippage_bps=10)
        assert out.ret_pct == pytest.approx(100 * 0.999 / (100 * 1.001) - 1)
        assert out.ret_pct < 0


class TestTrailingRatchet:

    def test_not_armed_below_one_r(self):
        """High of 109 is under +1R (110): the stop stays at 90."""
        out = _sim([(100, 109, 99, 108), (108, 108, 91, 92), (92, 92, 89, 90)], cfg=TRAILING)
        assert (out.reason, out.exit_price, out.exit_idx) == ("stop", 90.0, 2)

    def test_armed_at_one_r_moves_stop_to_breakeven(self):
        """High of 110.5 clears +1R (110): stop -> max(entry 100, 110.5 * 0.9) = 100."""
        out = _sim([(100, 110.5, 99, 109), (109, 109, 99, 100)], cfg=TRAILING)
        assert (out.reason, out.exit_price) == ("trail", 100.0)
        assert out.r_multiple == pytest.approx(0.0)

    def test_trail_follows_the_high_water_mark(self):
        """HWM 125 -> stop 112.5; a later lower high never pulls it back down."""
        out = _sim([(100, 125, 99, 124), (124, 124, 115, 116), (116, 118, 112, 113)],
                   cfg=TRAILING)
        assert (out.reason, out.exit_price, out.exit_idx) == ("trail", 112.5, 2)
        assert out.r_multiple == pytest.approx(1.25)

    def test_ratchet_takes_effect_the_next_bar_not_the_same_bar(self):
        """The bar that makes the new high also dips to 95 — below where the ratcheted
        stop (108) will sit — but the old stop (90) is still the one in force that day."""
        out = _sim([(100, 120, 95, 118), (118, 119, 107, 110)], cfg=TRAILING)
        assert out.exit_idx == 1
        assert out.exit_price == 108.0     # 120 * 0.9

    def test_trail_off_keeps_the_original_stop(self):
        out = _sim([(100, 125, 99, 124), (124, 124, 91, 92), (92, 92, 89, 90)], cfg=BRACKET)
        assert (out.reason, out.exit_price) == ("stop", 90.0)


# ===========================================================================
# trade_stats / curve_stats
# ===========================================================================

def test_trade_stats():
    s = trade_stats([2.0, -1.0, -1.0, 1.0])
    assert s["trades"] == 4
    assert s["win_rate"] == 0.5
    assert s["avg_r"] == pytest.approx(0.25)
    assert s["total_r"] == pytest.approx(1.0)
    assert s["avg_win_r"] == pytest.approx(1.5)
    assert s["avg_loss_r"] == pytest.approx(-1.0)
    assert s["profit_factor"] == pytest.approx(1.5)


def test_trade_stats_empty():
    assert trade_stats([])["trades"] == 0


def test_curve_stats():
    idx = pd.date_range("2025-01-01", periods=366, freq="D")
    equity = pd.Series(np.linspace(100.0, 120.0, 366), index=idx)
    equity.iloc[100] = 60.0     # one-day 50%+ dip
    s = curve_stats(equity)
    assert s["total_return"] == pytest.approx(0.20)
    assert s["cagr"] == pytest.approx(0.20, abs=0.002)
    assert s["max_drawdown"] < -0.40


# ===========================================================================
# screen_day — stage-1 proxy + live stage-2 filter
# ===========================================================================

class TestScreenDay:

    def _screen(self, table, cap=15):
        df = pd.DataFrame(table).T
        df.columns = ["volume", "ret1", "close", "rvol", "rs", "liquid"]
        df = df.astype(float)
        return screen_day(df["volume"], df["ret1"], df["close"], df["rvol"], df["rs"],
                          df["liquid"].astype(bool), min_price=5.0, min_rvol=1.5,
                          min_rs=0.0, cap=cap)

    def test_filters_and_ranks_by_rvol(self):
        picks = self._screen({
            "AAA": (9e6, 0.05, 50.0, 3.0, 0.10, True),
            "BBB": (8e6, 0.04, 40.0, 5.0, 0.02, True),
            "LOWRVOL": (7e6, 0.03, 30.0, 1.2, 0.05, True),
            "PENNY": (6e6, 0.20, 3.0, 9.0, 0.30, True),
            "LAGGARD": (5e6, -0.06, 20.0, 4.0, -0.08, True),
            "ILLIQUID": (4e6, 0.50, 25.0, 9.0, 0.40, False),
        })
        assert picks == [("BBB", 5.0), ("AAA", 3.0)]

    def test_relative_strength_filter_skipped_when_it_would_drop_everyone(self):
        picks = self._screen({
            "AAA": (9e6, 0.05, 50.0, 3.0, -0.10, True),
            "BBB": (8e6, 0.04, 40.0, 5.0, -0.02, True),
        })
        assert [p[0] for p in picks] == ["BBB", "AAA"]

    def test_missing_relative_strength_passes(self):
        picks = self._screen({
            "NEWIPO": (9e6, 0.05, 50.0, 3.0, np.nan, True),
            "LAGGARD": (8e6, 0.04, 40.0, 5.0, -0.02, True),
        })
        assert picks == [("NEWIPO", 3.0)]

    def test_cap_and_benchmark_excluded(self):
        table = {f"S{n:02d}": (1e6 + n, 0.01 * n, 50.0, 2.0 + n, 0.05, True) for n in range(20)}
        table["SPY"] = (9e9, 0.01, 500.0, 9.0, 0.0, True)
        picks = self._screen(table, cap=5)
        assert len(picks) == 5
        assert "SPY" not in [p[0] for p in picks]
        assert picks[0][0] == "S19"

    def test_nobody_liquid(self):
        assert self._screen({"AAA": (9e6, 0.05, 50.0, 3.0, 0.10, False)}) == []


# ===========================================================================
# add_conviction
# ===========================================================================

def test_add_conviction_uses_live_math_plus_assumed_points():
    signals = pd.DataFrame([
        dict(bullish_votes=8, signal_confidence="High", reversal_alert="None",
             rsi_divergence="None", macd_divergence="None", obv_divergence="None"),
        dict(bullish_votes=6, signal_confidence="Moderate",
             reversal_alert="Potential Bearish Reversal",
             rsi_divergence="None", macd_divergence="None", obv_divergence="Bearish"),
    ])
    out = add_conviction(signals, other_points=30.0)
    assert out["technical"].tolist() == [45.0, 28.7]
    assert out["penalty"].tolist() == [0.0, 16.0]
    assert out["conviction"].tolist() == pytest.approx([75.0, 42.7])


# ===========================================================================
# take_trades — one open trade per symbol
# ===========================================================================

def _outcomes(rows):
    cols = ["symbol", "entry_date", "exit_date", "conviction", "rank", "r"]
    df = pd.DataFrame(rows, columns=cols)
    df["entry_date"] = pd.to_datetime(df["entry_date"])
    df["exit_date"] = pd.to_datetime(df["exit_date"])
    return df


class TestTakeTrades:

    def test_skips_signals_while_the_symbol_is_still_held(self):
        trades = take_trades(_outcomes([
            ("AAA", "2025-01-02", "2025-01-10", 70, 0, 1.0),
            ("AAA", "2025-01-03", "2025-01-12", 70, 0, 2.0),   # overlaps -> skipped
            ("AAA", "2025-01-10", "2025-01-15", 70, 0, 3.0),   # exit day itself -> skipped
            ("AAA", "2025-01-13", "2025-01-20", 70, 0, 4.0),   # after exit -> taken
            ("BBB", "2025-01-03", "2025-01-06", 70, 1, 5.0),
        ]), threshold=62)
        assert sorted(trades["r"]) == [1.0, 4.0, 5.0]

    def test_threshold_is_inclusive(self):
        trades = take_trades(_outcomes([
            ("AAA", "2025-01-02", "2025-01-10", 62.0, 0, 1.0),
            ("BBB", "2025-01-02", "2025-01-10", 61.9, 1, 2.0),
        ]), threshold=62)
        assert trades["symbol"].tolist() == ["AAA"]

    def test_a_skipped_low_conviction_signal_does_not_block_a_later_one(self):
        trades = take_trades(_outcomes([
            ("AAA", "2025-01-02", "2025-03-01", 50, 0, 1.0),   # below threshold
            ("AAA", "2025-01-05", "2025-01-09", 80, 0, 2.0),
        ]), threshold=62)
        assert trades["r"].tolist() == [2.0]


# ===========================================================================
# simulate_portfolio — sizing and limits
# ===========================================================================

def _flat_bars(symbols, days, price=100.0):
    idx = pd.bdate_range("2025-01-01", periods=days)
    frame = pd.DataFrame({"open": price, "high": price, "low": price, "close": price,
                          "volume": 1e6}, index=idx)
    return {s: frame.copy() for s in list(symbols) + ["SPY"]}, idx


def _portfolio_rows(idx, specs):
    """specs: [(symbol, entry_day, exit_day, exit_price, conviction, stop_pct)]"""
    rows = []
    for rank, (sym, d0, d1, exit_price, conviction, stop_pct) in enumerate(specs):
        rows.append(dict(symbol=sym, entry_date=idx[d0], exit_date=idx[d1], entry_open=100.0,
                         exit_price=exit_price, conviction=conviction, stop_pct=stop_pct,
                         rank=rank, reason="target", r=0.0))
    return pd.DataFrame(rows)


class TestSimulatePortfolio:

    @pytest.fixture(autouse=True)
    def _no_slippage(self, monkeypatch):
        monkeypatch.setattr(backtest, "SLIPPAGE_BPS", 0.0)

    def test_risk_based_size_and_pnl(self):
        """Conviction 62 risks 0.5% of $100k = $500; a 10% stop on $100 is $10/share
        -> 50 shares. Selling at 130 makes 50 * 30 = $1,500."""
        bars, idx = _flat_bars(["AAA"], 10)
        result = simulate_portfolio(
            _portfolio_rows(idx, [("AAA", 1, 5, 130.0, 62.0, 0.10)]), 62, bars, 100_000)
        trade = result["trades"].iloc[0]
        assert trade["shares"] == 50
        assert trade["pnl"] == pytest.approx(1500.0)
        assert result["equity"]["equity"].iloc[-1] == pytest.approx(101_500.0)

    def test_position_cap_binds_for_a_tight_stop(self):
        """Conviction 100 risks 1.5% = $1,500; a 5% stop is $5/share -> 300 shares
        ($30k), capped at 15% of equity = 150 shares."""
        bars, idx = _flat_bars(["AAA"], 10)
        result = simulate_portfolio(
            _portfolio_rows(idx, [("AAA", 1, 5, 100.0, 100.0, 0.05)]), 62, bars, 100_000)
        assert result["trades"].iloc[0]["shares"] == 150

    def test_symbol_already_held_is_not_bought_again(self):
        bars, idx = _flat_bars(["AAA"], 12)
        result = simulate_portfolio(_portfolio_rows(idx, [
            ("AAA", 1, 8, 100.0, 70.0, 0.10),
            ("AAA", 3, 9, 100.0, 70.0, 0.10),
        ]), 62, bars, 100_000)
        assert len(result["trades"]) == 1

    def test_daily_trade_limit(self):
        symbols = [f"S{n:02d}" for n in range(14)]
        bars, idx = _flat_bars(symbols, 10)
        result = simulate_portfolio(_portfolio_rows(
            idx, [(s, 1, 5, 100.0, 62.0, 0.15) for s in symbols]), 62, bars, 100_000)
        assert len(result["trades"]) == 10

    def test_below_threshold_is_ignored(self):
        bars, idx = _flat_bars(["AAA"], 10)
        result = simulate_portfolio(
            _portfolio_rows(idx, [("AAA", 1, 5, 130.0, 61.0, 0.10)]), 62, bars, 100_000)
        assert len(result["trades"]) == 0

    def test_heavy_exposure_halves_new_positions(self):
        """Six 15% positions leave cash at 10% of equity (LOW CASH / HEAVY EXPOSURE).
        The next buy would be $500 risk / $15 per share = 33 shares; it gets 16."""
        symbols = [f"S{n}" for n in range(7)]
        bars, idx = _flat_bars(symbols, 12)
        specs = [(s, 1, 9, 100.0, 100.0, 0.05) for s in symbols[:6]]
        specs.append((symbols[6], 3, 9, 100.0, 62.0, 0.15))
        result = simulate_portfolio(_portfolio_rows(idx, specs), 62, bars, 100_000)
        shares = result["trades"].set_index("symbol")["shares"]
        assert (shares[symbols[:6]] == 150).all()
        assert shares["S6"] == 16

    def test_cash_only_no_margin(self):
        symbols = [f"S{n}" for n in range(9)]
        bars, idx = _flat_bars(symbols, 10)
        result = simulate_portfolio(_portfolio_rows(
            idx, [(s, 1, 6, 100.0, 100.0, 0.05) for s in symbols]), 62, bars, 100_000)
        assert (result["equity"]["exposure"] <= 1.0 + 1e-9).all()
        assert result["trades"]["shares"].sum() * 100.0 <= 100_000


# ===========================================================================
# walk_forward
# ===========================================================================

def _monthly_trades(spec):
    """spec: {month 'YYYY-MM': (n_trades, r_each)} -> trades entered mid-month, closed 3 days later."""
    rows = []
    for month, (n, r) in spec.items():
        start = pd.Timestamp(month + "-10")
        for k in range(n):
            rows.append({"entry_date": start, "exit_date": start + pd.Timedelta(days=3), "r": r})
    return pd.DataFrame(rows)


class TestWalkForward:

    MONTHS = [str(p) for p in pd.period_range("2025-01", "2025-06", freq="M")]

    def test_picks_the_best_trailing_set_and_scores_it_out_of_sample(self):
        good_early = _monthly_trades({m: (20, 1.0 if m < "2025-04" else -1.0) for m in self.MONTHS})
        steady = _monthly_trades({m: (20, 0.2) for m in self.MONTHS})
        wf = walk_forward({"early": good_early, "steady": steady}, baseline_key="steady",
                          train_months=3, min_train_trades=40)
        assert wf["month"].tolist() == ["2025-04", "2025-05", "2025-06"]
        # April: the trailing window (Jan-Mar) favours "early", which then loses.
        april = wf.iloc[0]
        assert april["chosen"] == "early"
        assert april["chosen_total_r"] == pytest.approx(-20.0)
        assert april["baseline_total_r"] == pytest.approx(4.0)
        # By June the window (Mar-May) has seen two losing months and switches.
        assert wf.iloc[2]["chosen"] == "steady"

    def test_trades_not_yet_closed_are_not_used_for_fitting(self):
        """A set whose winning trades are still open at the month start can't be picked."""
        open_winners = _monthly_trades({m: (30, 5.0) for m in self.MONTHS})
        open_winners["exit_date"] = pd.Timestamp("2026-01-01")
        steady = _monthly_trades({m: (20, 0.2) for m in self.MONTHS})
        wf = walk_forward({"open": open_winners, "steady": steady}, baseline_key="steady",
                          train_months=3, min_train_trades=40)
        assert set(wf["chosen"]) == {"steady"}

    def test_minimum_training_trades(self):
        thin = _monthly_trades({m: (2, 9.0) for m in self.MONTHS})
        steady = _monthly_trades({m: (20, 0.2) for m in self.MONTHS})
        wf = walk_forward({"thin": thin, "steady": steady}, baseline_key="steady",
                          train_months=3, min_train_trades=40)
        assert set(wf["chosen"]) == {"steady"}

    def test_not_enough_history(self):
        steady = _monthly_trades({"2025-01": (20, 0.2), "2025-02": (20, 0.2)})
        assert walk_forward({"steady": steady}, "steady", train_months=12).empty


# ===========================================================================
# build_signals — no look-ahead
# ===========================================================================

def _random_market(n_symbols=40, n_days=300, seed=7):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2024-01-01", periods=n_days)
    bars = {}
    for k in range(n_symbols + 1):
        sym = "SPY" if k == 0 else f"T{k:02d}"
        close = 50 * np.exp(np.cumsum(rng.normal(0.0005, 0.02 if k else 0.008, n_days)))
        open_ = close * (1 + rng.normal(0, 0.004, n_days))
        high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.008, n_days)))
        low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.008, n_days)))
        volume = rng.lognormal(13, 0.3, n_days) * np.where(rng.random(n_days) < 0.08, 4.0, 1.0)
        bars[sym] = pd.DataFrame({"open": open_, "high": high, "low": low, "close": close,
                                  "volume": volume}, index=idx)
    return bars


def test_build_signals_has_no_look_ahead(tmp_path, monkeypatch):
    """A day's signals must not change when later bars are removed from the data."""
    monkeypatch.setattr(backtest, "CACHE_DIR", tmp_path)
    full = _random_market()
    cut = 15
    truncated = {s: d.iloc[:-cut] for s, d in full.items()}

    sig_full = backtest.build_signals(full, years=0.25)
    sig_trunc = backtest.build_signals(truncated, years=0.25)
    assert len(sig_full) > 50, "the synthetic market should produce candidates"

    last_shared = truncated["SPY"].index[-2]       # last truncated day that has an entry bar
    first_shared = sig_full["date"].min()
    a = sig_full[sig_full["date"] <= last_shared]
    b = sig_trunc[sig_trunc["date"] >= first_shared]
    assert len(a) > 30
    pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True))


def test_build_signals_enters_on_the_next_bar(tmp_path, monkeypatch):
    monkeypatch.setattr(backtest, "CACHE_DIR", tmp_path)
    bars = _random_market()
    signals = backtest.build_signals(bars, years=0.25)
    for row in signals.head(40).itertuples(index=False):
        df = bars[row.symbol]
        assert df.index[row.entry_idx] == row.entry_date
        assert df.index[row.entry_idx - 1] == row.date
        assert row.entry_open == df["open"].iloc[row.entry_idx]
        assert row.close == round(df["close"].iloc[row.entry_idx - 1], 2)


# ===========================================================================
# Split-adjusted vs real prices
# ===========================================================================

def test_price_filter_uses_the_real_price_not_the_split_adjusted_one(tmp_path, monkeypatch):
    """A stock that later reverse-splits looks expensive in adjusted history. If it
    really traded under $5 the live screener would have dropped it, so must we."""
    monkeypatch.setattr(backtest, "CACHE_DIR", tmp_path)
    bars = _random_market()
    plain = backtest.build_signals(bars, years=0.25)
    victim = plain["symbol"].value_counts().index[0]

    for df in bars.values():
        df["raw_close"] = df["close"]
    bars[victim]["raw_close"] = bars[victim]["close"] / 100.0     # really a ~$0.50 stock
    fixed = backtest.build_signals(bars, years=0.25, refresh=True)

    assert victim in set(plain["symbol"])
    assert victim not in set(fixed["symbol"])
    assert (fixed["price_scale"] == 1.0).all()


def test_portfolio_counts_whole_shares_at_the_real_price(monkeypatch):
    """Adjusted price $100 but the stock really traded at $1 (price_scale 0.01):
    $500 risk / (10% of $1) = 5,000 real shares. P&L is unchanged by the scaling."""
    monkeypatch.setattr(backtest, "SLIPPAGE_BPS", 0.0)
    bars, idx = _flat_bars(["AAA"], 10)
    rows = _portfolio_rows(idx, [("AAA", 1, 5, 130.0, 62.0, 0.10)])
    rows["price_scale"] = 0.01
    result = simulate_portfolio(rows, 62, bars, 100_000)
    trade = result["trades"].iloc[0]
    assert trade["shares"] == 5000
    assert trade["pnl"] == pytest.approx(1500.0)


# ===========================================================================
# r_as_of — valuing trades as they stood at a past date
# ===========================================================================

class TestRAsOf:

    def _setup(self):
        idx = pd.bdate_range("2025-01-01", periods=30)
        closes = np.linspace(100.0, 158.0, 30)          # +2 per day
        bars = {"AAA": pd.DataFrame({"close": closes}, index=idx)}
        trades = pd.DataFrame([
            # closed well before the cutoff: keeps its final R
            dict(symbol="AAA", entry_idx=1, entry_open=100.0, stop_pct=0.10,
                 entry_date=idx[1], exit_date=idx[5], r=-1.0),
            # still open at the cutoff: final R (+5) must NOT be used
            dict(symbol="AAA", entry_idx=2, entry_open=100.0, stop_pct=0.10,
                 entry_date=idx[2], exit_date=idx[29], r=5.0),
        ])
        return bars, trades, idx

    def test_closed_trades_keep_their_result(self, monkeypatch):
        monkeypatch.setattr(backtest, "SLIPPAGE_BPS", 0.0)
        bars, trades, idx = self._setup()
        assert backtest.r_as_of(trades, idx[11], bars).iloc[0] == -1.0

    def test_open_trades_are_marked_to_the_last_close_before_the_cutoff(self, monkeypatch):
        monkeypatch.setattr(backtest, "SLIPPAGE_BPS", 0.0)
        bars, trades, idx = self._setup()
        # last close before idx[11] is idx[10] = 120 -> +20% on a 10% stop = +2R, not +5R
        assert backtest.r_as_of(trades, idx[11], bars).iloc[1] == pytest.approx(2.0)

    def test_trade_entered_after_the_cutoff_is_dropped(self, monkeypatch):
        monkeypatch.setattr(backtest, "SLIPPAGE_BPS", 0.0)
        bars, trades, idx = self._setup()
        assert len(backtest.r_as_of(trades, idx[2], bars)) == 1


# ===========================================================================
# Cache reuse
# ===========================================================================

class TestFindCachedBars:

    def _touch(self, tmp_path, name):
        (tmp_path / name).write_bytes(b"x")

    def _utc(self, text):
        from datetime import datetime, timezone
        return datetime.strptime(text, "%Y%m%d").replace(tzinfo=timezone.utc)

    def test_recent_cache_that_starts_early_enough_is_reused(self, tmp_path, monkeypatch):
        monkeypatch.setattr(backtest, "CACHE_DIR", tmp_path)
        self._touch(tmp_path, "bars_20221225_20261109.pkl")
        found = backtest.find_cached_bars(self._utc("20230101"), self._utc("20261114"))
        assert found is not None and found[0].name == "bars_20221225_20261109.pkl"
        assert found[1] == self._utc("20221225") and found[2] == self._utc("20261109")

    def test_stale_cache_is_not_reused(self, tmp_path, monkeypatch):
        monkeypatch.setattr(backtest, "CACHE_DIR", tmp_path)
        self._touch(tmp_path, "bars_20221225_20261109.pkl")
        assert backtest.find_cached_bars(self._utc("20230101"), self._utc("20261120")) is None

    def test_cache_that_starts_too_late_is_not_reused(self, tmp_path, monkeypatch):
        monkeypatch.setattr(backtest, "CACHE_DIR", tmp_path)
        self._touch(tmp_path, "bars_20240101_20261109.pkl")
        assert backtest.find_cached_bars(self._utc("20230101"), self._utc("20261110")) is None

    def test_newest_qualifying_cache_wins_and_other_files_are_ignored(self, tmp_path, monkeypatch):
        monkeypatch.setattr(backtest, "CACHE_DIR", tmp_path)
        for name in ("bars_20221225_20261105.pkl", "bars_20221225_20261109.pkl",
                     "raw_20221225_20261109.pkl", "bars_notadate.pkl"):
            self._touch(tmp_path, name)
        found = backtest.find_cached_bars(self._utc("20230101"), self._utc("20261110"))
        assert found[0].name == "bars_20221225_20261109.pkl"


# ===========================================================================
# Entry-rule study
# ===========================================================================

def _study_frame(rows):
    """rows: [(date, excess, flags dict)] -> a signals-like frame with the columns the
    entry rules read, defaulting to a plain, unextended candidate."""
    base = dict(src_volume=False, src_gainers=True, src_losers=False, day_ret=0.08, rvol=2.0,
                entry_gap=0.0, dist_sma20=0.10, ret20=0.2, rsi=60.0, close_loc=0.8,
                atr_pct=0.05, spy_vs_sma200=0.05, technical=30.0, penalty=0.0)
    out = []
    for date, excess, flags in rows:
        out.append({**base, **flags, "date": pd.Timestamp(date), "excess": excess})
    return pd.DataFrame(out)


class TestClusteredStats:

    def test_every_day_counts_once(self):
        df = pd.DataFrame({"date": pd.to_datetime(["2025-01-02"] * 3 + ["2025-01-03"]),
                           "excess": [0.30, 0.30, 0.30, -0.10]})
        assert backtest.clustered_mean(df) == pytest.approx(0.10)     # (0.30 + -0.10) / 2
        assert df["excess"].mean() == pytest.approx(0.20)             # the naive mean differs

    def test_empty_frame(self):
        empty = pd.DataFrame({"date": pd.to_datetime([]), "excess": []})
        assert np.isnan(backtest.clustered_mean(empty))
        assert np.isnan(backtest.clustered_t(empty))

    def test_t_statistic(self):
        days = pd.date_range("2025-01-01", periods=10)
        df = pd.DataFrame({"date": days, "excess": [0.01, 0.03] * 5})
        # mean 0.02, std 0.01054, n 10 -> t = 6.0
        assert backtest.clustered_t(df) == pytest.approx(6.0, abs=0.01)


def test_period_means_splits_by_signal_year():
    df = _study_frame([("2024-03-01", 0.02, {}), ("2024-03-04", 0.04, {}),
                       ("2025-06-02", -0.01, {})])
    m = backtest.period_means(df)
    assert m["n"] == 3
    assert m[2024] == pytest.approx(0.03) and m[2025] == pytest.approx(-0.01)
    assert np.isnan(m[2023]) and np.isnan(m[2026])


class TestEntryRules:

    def _mask(self, name, **flags):
        rule = dict(backtest.ENTRY_RULES)[name]
        return bool(rule(_study_frame([("2025-01-02", 0.0, flags)])).iloc[0])

    def test_gainers_only_is_excluded_but_gainers_that_are_also_active_are_not(self):
        name = "not on day-gainers list only"
        assert not self._mask(name)                                   # gainers only (default)
        assert self._mask(name, src_volume=True)                      # also most-active
        assert self._mask(name, src_gainers=False, src_losers=True)   # a loser

    def test_not_extended_needs_all_three_conditions(self):
        name = "not extended (live screener rule)"
        assert self._mask(name)
        assert not self._mask(name, day_ret=0.25)
        assert not self._mask(name, rvol=6.0)
        assert not self._mask(name, entry_gap=0.04)
        assert not self._mask(name, entry_gap=-0.04)          # gaps down count too

    def test_boundaries_are_inclusive(self):
        assert self._mask("signal-day move <= +20%", day_ret=0.20)
        assert self._mask("RVOL <= 5x", rvol=5.0)
        assert not self._mask("RSI <= 70", rsi=70.1)

    def test_spy_regime_rule(self):
        assert self._mask("SPY above its 200-day SMA", spy_vs_sma200=0.01)
        assert not self._mask("SPY above its 200-day SMA", spy_vs_sma200=-0.01)

    def test_contrarian_rule_uses_net_technical_score(self):
        assert self._mask("contrarian: technical score < 20", technical=25.0, penalty=8.0)
        assert not self._mask("contrarian: technical score < 20", technical=25.0, penalty=0.0)

    def test_missing_feature_never_passes(self):
        """A NaN feature must exclude the row, not crash the evaluation."""
        df = _study_frame([("2025-01-02", 0.01, {"atr_pct": np.nan}),
                           ("2025-01-03", 0.02, {})])
        rule = dict(backtest.ENTRY_RULES)["ATR <= 8% of price"]
        ev = backtest.evaluate_rules(df, rules=[("ATR <= 8%", rule)])
        assert ev.set_index("rule").loc["ATR <= 8%", "n"] == 1


class TestEvaluateRules:

    def _frame(self):
        rows = []
        for year in (2024, 2025, 2026):
            rows += [(f"{year}-03-0{d}", -0.04, {"day_ret": 0.40}) for d in (1, 4, 5)]   # extended: bad
            rows += [(f"{year}-03-1{d}", 0.01, {}) for d in (1, 4, 5)]                    # plain: fine
        return _study_frame(rows)

    def test_rule_that_removes_the_losers_beats_the_pool_every_year(self):
        rules = [("move <= 20%", lambda d: d["day_ret"] <= 0.20)]
        ev = backtest.evaluate_rules(self._frame(), rules=rules).set_index("rule")
        assert ev.loc["all candidates", "all"] == pytest.approx(-0.015)
        assert ev.loc["move <= 20%", "all"] == pytest.approx(0.01)
        assert ev.loc["move <= 20%", "share"] == pytest.approx(0.5)
        assert ev.loc["move <= 20%", "yrs_beat"] == 3
        assert ev.loc["move <= 20%", "yrs_pos"] == 3
        assert ev.loc["all candidates", "yrs_pos"] == 0

    def test_fit_and_holdout_split_at_fit_end(self):
        rules = [("everything", lambda d: d["day_ret"] > -1)]
        ev = backtest.evaluate_rules(self._frame(), rules=rules,
                                     fit_end=pd.Timestamp("2025-01-01")).set_index("rule")
        assert ev.loc["everything", "fit_n"] == 6          # 2024 only
        assert ev.loc["everything", "hold_n"] == 12        # 2025 + 2026

    def test_rule_that_keeps_nothing(self):
        rules = [("nothing", lambda d: d["day_ret"] > 99)]
        ev = backtest.evaluate_rules(self._frame(), rules=rules).set_index("rule")
        assert ev.loc["nothing", "n"] == 0
        assert np.isnan(ev.loc["nothing", "all"])
        assert ev.loc["nothing", "yrs_pos"] == 0


class TestBucketsAndSources:

    def test_bucket_table_orders_buckets_and_reports_years(self):
        rows = [(f"2025-02-{d:02d}", 0.001 * d, {"day_ret": 0.01 * d}) for d in range(1, 21)]
        table = backtest.bucket_table(_study_frame(rows), "day_ret", buckets=4)
        assert len(table) == 4
        assert table["n"].sum() == 20
        assert table["all"].is_monotonic_increasing
        assert table.loc[0, 2025] == pytest.approx(table.loc[0, "all"])

    def test_bucket_table_constant_feature_returns_empty(self):
        rows = [(f"2025-02-{d:02d}", 0.0, {}) for d in range(1, 6)]
        assert backtest.bucket_table(_study_frame(rows), "rvol").empty

    def test_source_label(self):
        from types import SimpleNamespace as NS
        assert backtest.source_label(NS(src_volume=True, src_gainers=True, src_losers=False)) == "active+gainers"
        assert backtest.source_label(NS(src_volume=False, src_gainers=True, src_losers=False)) == "gainers"
        assert backtest.source_label(NS(src_volume=False, src_gainers=False, src_losers=False)) == "none"

    def test_stage1_sources_are_tagged_separately_and_exclude_spy(self):
        syms = ["SPY"] + [f"S{n:02d}" for n in range(60)]
        volume = pd.Series([9e9] + [1e6 + n for n in range(60)], index=syms)
        ret1 = pd.Series([0.03] + [0.001 * n for n in range(60)], index=syms)
        liquid = pd.Series(True, index=syms)
        active, gainers, losers = backtest.stage1_sources(volume, ret1, liquid)
        assert "SPY" not in active | gainers | losers
        # SPY takes one of the 25 most-active slots and is then dropped as the benchmark.
        assert len(active) == backtest.STAGE1_TOP_VOLUME - 1 and "S59" in active
        assert len(gainers) == backtest.STAGE1_TOP_GAINERS and "S59" in gainers
        assert len(losers) == backtest.STAGE1_TOP_LOSERS and "S00" in losers
        assert backtest.stage1_sources(volume, ret1, liquid & False) == (set(), set(), set())


class TestExcessAndYearReturns:

    def _bars(self):
        idx = pd.bdate_range("2025-01-01", periods=20)
        stock = pd.DataFrame({"open": 100.0, "close": np.linspace(100, 119, 20)}, index=idx)
        spy = pd.DataFrame({"open": 400.0, "close": np.linspace(400, 438, 20)}, index=idx)
        return {"AAA": stock, "SPY": spy}

    def test_excess_is_stock_return_minus_spy_return_over_the_same_dates(self):
        bars = self._bars()
        # entry bar 2, horizon 10 -> exit on bar 11: stock 100 -> close[11]; spy open[2] -> close[11]
        value = backtest._excess_one(bars["SPY"], bars["AAA"], 2, 100.0, 10)
        stock_ret = bars["AAA"]["close"].iloc[11] / 100.0 - 1
        spy_ret = bars["SPY"]["close"].iloc[11] / bars["SPY"]["open"].iloc[2] - 1
        assert value == pytest.approx(stock_ret - spy_ret)

    def test_excess_is_nan_when_the_data_ends_first(self):
        bars = self._bars()
        assert np.isnan(backtest._excess_one(bars["SPY"], bars["AAA"], 15, 100.0, 10))

    def test_add_excess_adds_a_column_aligned_with_the_signals(self):
        bars = self._bars()
        signals = pd.DataFrame({"symbol": ["AAA", "AAA"], "entry_idx": [2, 15],
                                "entry_open": [100.0, 100.0]})
        out = backtest.add_excess(signals, bars)
        assert out["excess"].notna().tolist() == [True, False]
        assert "excess" not in signals.columns            # input is not mutated

    def test_year_returns(self):
        idx = pd.to_datetime(["2024-06-03", "2024-12-31", "2025-06-02", "2025-12-31"])
        equity = pd.Series([105.0, 110.0, 99.0, 121.0], index=idx)
        out = backtest.year_returns(equity, start_equity=100.0)
        assert out[2024] == pytest.approx(0.10)
        assert out[2025] == pytest.approx(0.10)           # 110 -> 121
