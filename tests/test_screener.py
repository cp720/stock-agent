"""
tests/test_screener.py

Tests for screener.py:
  - _filter_and_rank()  — price filter, RVOL filter, sort, cap at 15
  - _get_alpaca_candidates()  — error handling
  - _get_yfinance_candidates() — error handling
  - get_dynamic_watchlist()   — fallback to static WATCHLIST
"""
import pandas as pd
import numpy as np
import pytest
from datetime import datetime, timedelta
from unittest.mock import MagicMock, patch

from screener import (
    _expected_session_fraction,
    _filter_and_rank,
    _get_alpaca_candidates,
    _get_sector_industry,
    _get_yfinance_candidates,
    _sector_etf_strength,
    get_dynamic_watchlist,
    MAX_CANDIDATES,
    MIN_PRICE,
    MIN_RVOL,
    _ET,
    _MIN_SESSION_FRACTION,
)
from watchlist import WATCHLIST as STATIC_WATCHLIST


@pytest.fixture(autouse=True)
def _offline_sector_lookup():
    """The theme overlay must never hit yFinance during tests.

    Patches the module attribute, so overlay tests can inject sector data by
    re-patching screener._get_sector_industry inside the test. The cache tests
    are unaffected — they call the real function via the direct import above.
    """
    with patch("screener._get_sector_industry", return_value={}):
        yield


# ---------------------------------------------------------------------------
# Helper: build a MultiIndex (symbol, timestamp) DataFrame
# ---------------------------------------------------------------------------

def _make_bars_df(
    symbol: str,
    n_bars: int = 35,
    close_price: float = 50.0,
    avg_volume: float = 1_000_000.0,
    today_rvol: float = 2.0,
    close_start: float | None = None,
) -> pd.DataFrame:
    """Single-symbol bars DataFrame with controlled close/volume.

    `close_start` ramps closes linearly from close_start to close_price
    (rising or falling trend); None keeps them flat at close_price.
    """
    dates = pd.date_range("2025-01-01", periods=n_bars, freq="D")
    vols = np.full(n_bars, avg_volume)
    vols[-1] = avg_volume * today_rvol  # last bar is "today"
    if close_start is None:
        closes = np.full(n_bars, close_price)
    else:
        closes = np.linspace(close_start, close_price, n_bars)

    return pd.DataFrame(
        {
            "open": closes * 0.99,
            "high": closes * 1.01,
            "low": closes * 0.98,
            "close": closes,
            "volume": vols,
        },
        index=pd.MultiIndex.from_tuples(
            [(symbol, d) for d in dates], names=["symbol", "timestamp"]
        ),
    )


def _mock_bars_response(*symbol_dfs):
    """Wraps several per-symbol DataFrames into a mock bars response."""
    combined = pd.concat(symbol_dfs)
    mock_resp = MagicMock()
    mock_resp.df = combined
    mock_client = MagicMock()
    mock_client.get_stock_bars.return_value = mock_resp
    return mock_client


# ===========================================================================
# _filter_and_rank() tests
# ===========================================================================

class TestFilterAndRank:

    def test_empty_input_returns_empty_list(self):
        assert _filter_and_rank([]) == []

    def test_symbol_missing_from_bars_is_skipped(self):
        """Symbol requested but absent from Alpaca response → excluded."""
        df = _make_bars_df("AAPL", close_price=100.0, today_rvol=2.0)
        mock_client = _mock_bars_response(df)
        with patch("screener.StockHistoricalDataClient", return_value=mock_client):
            result = _filter_and_rank(["AAPL", "MISSING"])
        assert "MISSING" not in result

    def test_price_below_min_is_dropped(self):
        df = _make_bars_df("CHEAP", close_price=MIN_PRICE - 0.01, today_rvol=3.0)
        mock_client = _mock_bars_response(df)
        with patch("screener.StockHistoricalDataClient", return_value=mock_client):
            result = _filter_and_rank(["CHEAP"])
        assert result == []

    def test_price_at_min_passes(self):
        df = _make_bars_df("OK", close_price=MIN_PRICE, today_rvol=3.0)
        mock_client = _mock_bars_response(df)
        with patch("screener.StockHistoricalDataClient", return_value=mock_client):
            result = _filter_and_rank(["OK"])
        assert "OK" in result

    def test_rvol_below_threshold_is_dropped(self):
        """today_vol / avg_vol < MIN_RVOL → excluded."""
        df = _make_bars_df("LOW", close_price=50.0, avg_volume=1_000_000, today_rvol=MIN_RVOL - 0.1)
        mock_client = _mock_bars_response(df)
        with patch("screener.StockHistoricalDataClient", return_value=mock_client):
            result = _filter_and_rank(["LOW"])
        assert result == []

    def test_rvol_at_threshold_passes(self):
        df = _make_bars_df("PASS", close_price=50.0, avg_volume=1_000_000, today_rvol=MIN_RVOL)
        mock_client = _mock_bars_response(df)
        with patch("screener.StockHistoricalDataClient", return_value=mock_client):
            result = _filter_and_rank(["PASS"])
        assert "PASS" in result

    def test_zero_avg_volume_is_skipped_safely(self):
        """avg_vol = 0 → division guard → symbol excluded, no crash."""
        n = 35
        dates = pd.date_range("2025-01-01", periods=n, freq="D")
        vols = np.zeros(n)  # all zeros
        vols[-1] = 500_000   # today has volume, but avg of prior bars = 0
        closes = np.full(n, 50.0)
        df = pd.DataFrame(
            {"open": closes, "high": closes, "low": closes, "close": closes, "volume": vols},
            index=pd.MultiIndex.from_tuples(
                [("ZERO", d) for d in dates], names=["symbol", "timestamp"]
            ),
        )
        mock_client = _mock_bars_response(df)
        with patch("screener.StockHistoricalDataClient", return_value=mock_client):
            result = _filter_and_rank(["ZERO"])
        assert result == []

    def test_insufficient_bars_skipped(self):
        """Symbol with < 5 bars → excluded."""
        dates = pd.date_range("2025-01-01", periods=4, freq="D")
        df = pd.DataFrame(
            {"open": [50]*4, "high": [51]*4, "low": [49]*4, "close": [50]*4, "volume": [1e6]*4},
            index=pd.MultiIndex.from_tuples(
                [("FEW", d) for d in dates], names=["symbol", "timestamp"]
            ),
        )
        mock_client = _mock_bars_response(df)
        with patch("screener.StockHistoricalDataClient", return_value=mock_client):
            result = _filter_and_rank(["FEW"])
        assert result == []

    def test_results_sorted_by_rvol_descending(self):
        """Higher RVOL symbol should appear first."""
        df_high = _make_bars_df("HIGH", close_price=50.0, avg_volume=1_000_000, today_rvol=5.0)
        df_low  = _make_bars_df("LOW",  close_price=50.0, avg_volume=1_000_000, today_rvol=2.0)
        combined = pd.concat([df_high, df_low])
        mock_resp = MagicMock(); mock_resp.df = combined
        mock_client = MagicMock(); mock_client.get_stock_bars.return_value = mock_resp
        with patch("screener.StockHistoricalDataClient", return_value=mock_client):
            result = _filter_and_rank(["LOW", "HIGH"])  # intentionally reversed input
        assert result[0] == "HIGH"
        assert result[1] == "LOW"

    def test_results_capped_at_max_candidates(self):
        """More than MAX_CANDIDATES valid symbols → only MAX_CANDIDATES returned."""
        symbols = [f"SYM{i:02d}" for i in range(MAX_CANDIDATES + 5)]
        dfs = [_make_bars_df(s, close_price=50.0, today_rvol=2.0) for s in symbols]
        combined = pd.concat(dfs)
        mock_resp = MagicMock(); mock_resp.df = combined
        mock_client = MagicMock(); mock_client.get_stock_bars.return_value = mock_resp
        with patch("screener.StockHistoricalDataClient", return_value=mock_client):
            result = _filter_and_rank(symbols)
        assert len(result) <= MAX_CANDIDATES

    def test_alpaca_bar_fetch_failure_falls_back_to_raw_list(self):
        """If bar fetch raises, returns first MAX_CANDIDATES from the raw list."""
        mock_client = MagicMock()
        mock_client.get_stock_bars.side_effect = Exception("network error")
        symbols = ["A", "B", "C"]
        with patch("screener.StockHistoricalDataClient", return_value=mock_client):
            result = _filter_and_rank(symbols)
        assert set(result).issubset(set(symbols))


# ===========================================================================
# Intraday RVOL adjustment tests
# ===========================================================================

# The _make_bars_df helper generates bars ending 2025-02-04; use that as "today"
# for partial-bar scenarios.
_LAST_BAR_DAY = datetime(2025, 2, 4)


def _et_time(hour: int, minute: int) -> datetime:
    return _LAST_BAR_DAY.replace(hour=hour, minute=minute, tzinfo=_ET)


class TestExpectedSessionFraction:

    def test_before_open_returns_none(self):
        assert _expected_session_fraction(_et_time(9, 0)) is None

    def test_at_open_returns_none(self):
        assert _expected_session_fraction(_et_time(9, 30)) is None

    def test_after_close_returns_none(self):
        assert _expected_session_fraction(_et_time(16, 0)) is None
        assert _expected_session_fraction(_et_time(19, 45)) is None

    def test_just_after_open_is_floored(self):
        """First minutes would extrapolate wildly — floored to _MIN_SESSION_FRACTION."""
        frac = _expected_session_fraction(_et_time(9, 31))
        assert frac == _MIN_SESSION_FRACTION

    def test_10am_matches_profile_anchor(self):
        """30 minutes into the session → 0.19 anchor exactly."""
        assert _expected_session_fraction(_et_time(10, 0)) == pytest.approx(0.19)

    def test_fraction_increases_monotonically(self):
        times = [(10, 0), (11, 0), (12, 30), (14, 0), (15, 30), (15, 59)]
        fracs = [_expected_session_fraction(_et_time(h, m)) for h, m in times]
        assert all(a < b for a, b in zip(fracs, fracs[1:]))


class TestIntradayRvolAdjustment:

    def test_partial_bar_understated_rvol_is_rescued(self):
        """
        Mid-morning, today's cumulative volume is only 0.5x the daily average —
        the naive ratio (0.5) fails MIN_RVOL, but scaled by the 10:00 session
        fraction (0.19) the adjusted RVOL is ~2.6x → passes.
        """
        df = _make_bars_df("MORN", close_price=50.0, avg_volume=1_000_000, today_rvol=0.5)
        mock_client = _mock_bars_response(df)
        with patch("screener.StockHistoricalDataClient", return_value=mock_client):
            result = _filter_and_rank(["MORN"], now_et=_et_time(10, 0))
        assert "MORN" in result

    def test_prior_day_rvol_rescues_quiet_morning(self):
        """
        Today's partial volume is negligible, but YESTERDAY traded 3x its average —
        the prior-day RVOL keeps the ticker in the list.
        """
        n = 35
        dates = pd.date_range("2025-01-01", periods=n, freq="D")
        vols = np.full(n, 1_000_000.0)
        vols[-2] = 3_000_000.0   # yesterday: 3x average
        vols[-1] = 50_000.0      # today so far: negligible
        closes = np.full(n, 50.0)
        df = pd.DataFrame(
            {"open": closes, "high": closes, "low": closes, "close": closes, "volume": vols},
            index=pd.MultiIndex.from_tuples(
                [("YEST", d) for d in dates], names=["symbol", "timestamp"]
            ),
        )
        mock_client = _mock_bars_response(df)
        with patch("screener.StockHistoricalDataClient", return_value=mock_client):
            result = _filter_and_rank(["YEST"], now_et=_et_time(10, 0))
        assert "YEST" in result

    def test_outside_market_hours_uses_plain_ratio(self):
        """
        Same understated data evaluated pre-market → last bar treated as complete,
        plain ratio (0.5) fails MIN_RVOL as before.
        """
        df = _make_bars_df("PREM", close_price=50.0, avg_volume=1_000_000, today_rvol=0.5)
        mock_client = _mock_bars_response(df)
        with patch("screener.StockHistoricalDataClient", return_value=mock_client):
            result = _filter_and_rank(["PREM"], now_et=_et_time(8, 0))
        assert result == []

    def test_stale_last_bar_not_treated_as_partial(self):
        """
        Mid-session now_et but the last bar is from a PRIOR day (weekend/holiday) —
        the complete-bar path applies, no intraday scaling.
        """
        df = _make_bars_df("STALE", close_price=50.0, avg_volume=1_000_000, today_rvol=0.5)
        mock_client = _mock_bars_response(df)
        later = datetime(2025, 2, 6, 10, 0, tzinfo=_ET)  # two days after last bar
        with patch("screener.StockHistoricalDataClient", return_value=mock_client):
            result = _filter_and_rank(["STALE"], now_et=later)
        assert result == []


# ===========================================================================
# Relative-strength filter tests
# ===========================================================================

class TestRelativeStrengthFilter:
    """
    Names must beat SPY's trailing 20-bar return to survive. All symbols here
    pass price/RVOL so the RS filter is the only variable. SPY is fetched as a
    benchmark only — it is appended to the bar request, never to the output.
    """

    def test_laggard_dropped_when_spy_flat(self):
        """Stock down ~17% over the window vs flat SPY → dropped.

        An outperforming name is included so the list isn't emptied (an empty
        result would trigger the graceful-degrade skip instead).
        """
        lag = _make_bars_df("LAG", close_price=50.0, close_start=60.0, today_rvol=3.0)
        lead = _make_bars_df("LEAD", close_price=50.0, close_start=40.0, today_rvol=2.0)
        spy = _make_bars_df("SPY", close_price=500.0)
        mock_client = _mock_bars_response(lag, lead, spy)
        with patch("screener.StockHistoricalDataClient", return_value=mock_client):
            result = _filter_and_rank(["LAG", "LEAD"])
        assert result == ["LEAD"]

    def test_outperformer_kept_when_spy_flat(self):
        """Stock up ~25% over the window vs flat SPY → kept."""
        stock = _make_bars_df("LEAD", close_price=50.0, close_start=40.0, today_rvol=3.0)
        spy = _make_bars_df("SPY", close_price=500.0)
        mock_client = _mock_bars_response(stock, spy)
        with patch("screener.StockHistoricalDataClient", return_value=mock_client):
            result = _filter_and_rank(["LEAD"])
        assert result == ["LEAD"]

    def test_flat_stock_dropped_when_spy_rising(self):
        """Underperformance is relative: flat stock vs rising SPY → laggard.

        A second, outperforming name is present so the graceful-degrade path
        (which would rescue a would-be-empty list) does not kick in.
        """
        flat = _make_bars_df("FLAT", close_price=50.0, today_rvol=3.0)
        lead = _make_bars_df("LEAD", close_price=50.0, close_start=30.0, today_rvol=2.0)
        spy = _make_bars_df("SPY", close_price=500.0, close_start=400.0)
        mock_client = _mock_bars_response(flat, lead, spy)
        with patch("screener.StockHistoricalDataClient", return_value=mock_client):
            result = _filter_and_rank(["FLAT", "LEAD"])
        assert result == ["LEAD"]

    def test_spy_missing_skips_rs_filter(self):
        """No SPY bars in the response → RS filter skipped, laggard survives."""
        stock = _make_bars_df("LAG", close_price=50.0, close_start=60.0, today_rvol=3.0)
        mock_client = _mock_bars_response(stock)
        with patch("screener.StockHistoricalDataClient", return_value=mock_client):
            result = _filter_and_rank(["LAG"])
        assert result == ["LAG"]

    def test_rs_filter_never_empties_the_list(self):
        """
        Every RVOL survivor underperforms SPY → the filter is skipped for the
        run instead of returning [] (which would trigger the static-watchlist
        fallback upstream).
        """
        lag1 = _make_bars_df("LAG1", close_price=50.0, close_start=60.0, today_rvol=3.0)
        lag2 = _make_bars_df("LAG2", close_price=50.0, close_start=70.0, today_rvol=2.0)
        spy = _make_bars_df("SPY", close_price=500.0, close_start=400.0)
        mock_client = _mock_bars_response(lag1, lag2, spy)
        with patch("screener.StockHistoricalDataClient", return_value=mock_client):
            result = _filter_and_rank(["LAG1", "LAG2"])
        assert set(result) == {"LAG1", "LAG2"}

    def test_benchmark_appended_to_bar_request(self):
        """SPY is added to the batch bar fetch when not among the candidates."""
        stock = _make_bars_df("AAPL", close_price=50.0, today_rvol=3.0)
        spy = _make_bars_df("SPY", close_price=500.0)
        mock_client = _mock_bars_response(stock, spy)
        with patch("screener.StockHistoricalDataClient", return_value=mock_client):
            _filter_and_rank(["AAPL"])
        request = mock_client.get_stock_bars.call_args[0][0]
        assert "SPY" in request.symbol_or_symbols
        assert "AAPL" in request.symbol_or_symbols


# ===========================================================================
# Sector/theme overlay tests
# ===========================================================================

class TestSectorEtfStrength:

    def test_rising_etf_vs_flat_spy_is_positive(self):
        spy = _make_bars_df("SPY", close_price=500.0)
        xlk = _make_bars_df("XLK", close_price=250.0, close_start=200.0)
        combined = pd.concat([spy, xlk])
        spy_closes = combined.xs("SPY", level="symbol")["close"]
        strength = _sector_etf_strength(combined, spy_closes)
        assert strength["Technology"] > 0

    def test_missing_etf_sectors_omitted(self):
        spy = _make_bars_df("SPY", close_price=500.0)
        xlk = _make_bars_df("XLK", close_price=250.0)
        combined = pd.concat([spy, xlk])
        spy_closes = combined.xs("SPY", level="symbol")["close"]
        strength = _sector_etf_strength(combined, spy_closes)
        assert "Energy" not in strength

    def test_no_spy_returns_empty(self):
        xlk = _make_bars_df("XLK", close_price=250.0)
        assert _sector_etf_strength(xlk, None) == {}


class TestThemeOverlay:
    """
    Rank score = RVOL percentile (0–1) + boosts. With 8 survivors, adjacent
    percentiles differ by 1/7 ≈ 0.143, so a single 0.15 boost lifts a name
    exactly one spot — each test asserts a boosted name overtakes its
    immediate RVOL superior while the unboosted leader stays on top.
    """

    @staticmethod
    def _eight_names(**overrides):
        """Eight symbols S0 (highest RVOL 5.0) … S7 (lowest 1.8), flat closes."""
        rvols = [5.0, 4.5, 4.0, 3.5, 3.0, 2.5, 2.0, 1.8]
        return [
            _make_bars_df(f"S{i}", close_price=50.0, today_rvol=r, **overrides)
            for i, r in enumerate(rvols)
        ]

    def test_industry_cluster_boost_promotes_pair(self):
        """S6 and S7 share an industry → cluster boost; S6 overtakes S5."""
        dfs = self._eight_names()
        mock_client = _mock_bars_response(*dfs)
        sector_map = {f"S{i}": (None, None) for i in range(6)}
        sector_map["S6"] = (None, "Semiconductors")
        sector_map["S7"] = (None, "Semiconductors")
        with (
            patch("screener.StockHistoricalDataClient", return_value=mock_client),
            patch("screener._get_sector_industry", return_value=sector_map),
        ):
            result = _filter_and_rank([f"S{i}" for i in range(8)])
        assert result[0] == "S0"
        assert result.index("S6") < result.index("S5")

    def test_lone_industry_gets_no_cluster_boost(self):
        """A single name in an industry is not a theme — order stays pure RVOL."""
        dfs = self._eight_names()
        mock_client = _mock_bars_response(*dfs)
        sector_map = {f"S{i}": (None, None) for i in range(8)}
        sector_map["S6"] = (None, "Semiconductors")  # alone in its industry
        with (
            patch("screener.StockHistoricalDataClient", return_value=mock_client),
            patch("screener._get_sector_industry", return_value=sector_map),
        ):
            result = _filter_and_rank([f"S{i}" for i in range(8)])
        assert result == [f"S{i}" for i in range(8)]

    def test_leading_sector_boost_promotes_member(self):
        """S6's sector ETF (XLK) is beating flat SPY → S6 overtakes S5."""
        dfs = self._eight_names()
        spy = _make_bars_df("SPY", close_price=500.0)
        xlk = _make_bars_df("XLK", close_price=250.0, close_start=200.0)
        mock_client = _mock_bars_response(*dfs, spy, xlk)
        sector_map = {f"S{i}": (None, None) for i in range(8)}
        sector_map["S6"] = ("Technology", None)
        with (
            patch("screener.StockHistoricalDataClient", return_value=mock_client),
            patch("screener._get_sector_industry", return_value=sector_map),
        ):
            result = _filter_and_rank([f"S{i}" for i in range(8)])
        assert result[0] == "S0"
        assert result.index("S6") < result.index("S5")

    def test_lagging_sector_gets_no_boost(self):
        """S6's sector ETF is UNDERPERFORMING flat SPY → no boost, pure RVOL order."""
        dfs = self._eight_names()
        spy = _make_bars_df("SPY", close_price=500.0)
        xle = _make_bars_df("XLE", close_price=80.0, close_start=100.0)  # falling
        mock_client = _mock_bars_response(*dfs, spy, xle)
        sector_map = {f"S{i}": (None, None) for i in range(8)}
        sector_map["S6"] = ("Energy", None)
        with (
            patch("screener.StockHistoricalDataClient", return_value=mock_client),
            patch("screener._get_sector_industry", return_value=sector_map),
        ):
            result = _filter_and_rank([f"S{i}" for i in range(8)])
        assert result == [f"S{i}" for i in range(8)]

    def test_sector_lookup_failure_degrades_to_rvol_order(self):
        """_get_sector_industry raising must not break ranking."""
        dfs = self._eight_names()
        mock_client = _mock_bars_response(*dfs)
        with (
            patch("screener.StockHistoricalDataClient", return_value=mock_client),
            patch("screener._get_sector_industry", side_effect=Exception("yf down")),
        ):
            result = _filter_and_rank([f"S{i}" for i in range(8)])
        assert result == [f"S{i}" for i in range(8)]


class TestSectorIndustryCache:
    """These call the real _get_sector_industry via the direct import (the
    autouse fixture only patches the attribute on the screener module)."""

    def test_lookup_cached_to_disk(self, tmp_path):
        cache_file = tmp_path / "sector_cache.json"
        mock_ticker = MagicMock()
        mock_ticker.return_value.get_info.return_value = {
            "sector": "Technology", "industry": "Semiconductors",
        }
        with (
            patch("screener._SECTOR_CACHE_PATH", cache_file),
            patch("screener.yf.Ticker", mock_ticker),
        ):
            first = _get_sector_industry(["NVDA"])
            assert first == {"NVDA": ("Technology", "Semiconductors")}
            assert mock_ticker.call_count == 1

            second = _get_sector_industry(["NVDA"])
            assert second == first
            assert mock_ticker.call_count == 1  # served from disk, no new call

    def test_failed_lookup_not_cached(self, tmp_path):
        """A yFinance outage must not poison the cache with None entries."""
        cache_file = tmp_path / "sector_cache.json"
        mock_ticker = MagicMock(side_effect=Exception("yf down"))
        with (
            patch("screener._SECTOR_CACHE_PATH", cache_file),
            patch("screener.yf.Ticker", mock_ticker),
        ):
            result = _get_sector_industry(["FAIL"])
        assert result == {"FAIL": (None, None)}
        assert not cache_file.exists()


# ===========================================================================
# Source error-handling tests
# ===========================================================================

class TestAlpacaCandidates:

    def test_screener_client_exception_returns_empty_set(self):
        """If ScreenerClient raises, _get_alpaca_candidates returns empty set, no crash."""
        with patch("screener.ScreenerClient", side_effect=Exception("API down")):
            result = _get_alpaca_candidates()
        assert isinstance(result, set)
        assert len(result) == 0


class TestYfinanceCandidates:

    def test_yf_screen_exception_returns_empty_set(self):
        """If yf.screen() raises for all screens, returns empty set."""
        with patch("screener.yf.screen", side_effect=Exception("yf down")):
            result = _get_yfinance_candidates()
        assert isinstance(result, set)
        assert len(result) == 0

    def test_empty_quotes_returns_empty_set(self):
        """yf.screen returns a response with no 'quotes' key."""
        with patch("screener.yf.screen", return_value={}):
            result = _get_yfinance_candidates()
        assert isinstance(result, set)
        assert len(result) == 0


# ===========================================================================
# get_dynamic_watchlist() fallback behaviour
# ===========================================================================

class TestDynamicWatchlistFallback:

    def test_all_sources_fail_returns_static_watchlist(self):
        """Both Alpaca and yfinance fail → falls back to STATIC_WATCHLIST."""
        with (
            patch("screener.ScreenerClient", side_effect=Exception("down")),
            patch("screener.yf.screen", side_effect=Exception("down")),
        ):
            result = get_dynamic_watchlist()
        assert result == list(STATIC_WATCHLIST)

    def test_candidates_fail_filter_returns_static_watchlist(self):
        """
        Sources return tickers but all fail the price/RVOL filter
        (price too low) → falls back to STATIC_WATCHLIST.
        """
        cheap_df = _make_bars_df("DIRT", close_price=1.0, today_rvol=3.0)
        mock_resp = MagicMock(); mock_resp.df = cheap_df
        mock_client = MagicMock(); mock_client.get_stock_bars.return_value = mock_resp

        with (
            patch("screener.ScreenerClient", side_effect=Exception("down")),
            patch("screener.yf.screen", return_value={"quotes": [{"symbol": "DIRT"}]}),
            patch("screener.StockHistoricalDataClient", return_value=mock_client),
        ):
            result = get_dynamic_watchlist()
        assert result == list(STATIC_WATCHLIST)

    def test_valid_candidates_do_not_return_static_watchlist(self):
        """Sources return a valid ticker that passes filters → NOT the static watchlist."""
        good_df = _make_bars_df("GOOD", close_price=50.0, today_rvol=3.0)
        mock_resp = MagicMock(); mock_resp.df = good_df
        mock_client = MagicMock(); mock_client.get_stock_bars.return_value = mock_resp

        with (
            patch("screener.ScreenerClient", side_effect=Exception("down")),
            patch("screener.yf.screen", return_value={"quotes": [{"symbol": "GOOD"}]}),
            patch("screener.StockHistoricalDataClient", return_value=mock_client),
        ):
            result = get_dynamic_watchlist()
        assert "GOOD" in result
        assert result != list(STATIC_WATCHLIST)
