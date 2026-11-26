"""
tests/test_pm_tools.py

Tests for the pure-logic portions of pm_agent.py:
  - get_portfolio_risk_assessment() — risk flag threshold boundary tests
  - execute_trade()                 — safeguard short-circuit tests

All Alpaca API calls are mocked. JOURNAL_ENABLED is patched to False to
skip the drawdown DB query (tested separately in test_trade_journal.py).
"""
import pytest
from datetime import datetime
from unittest.mock import MagicMock, patch

import pm_agent
from pm_agent import (
    get_portfolio_risk_assessment,
    execute_trade,
    calculate_position_size,
    MAX_POSITION_PCT,
    MAX_DAILY_TRADES,
    MAX_SECTOR_PCT,
    SECTOR_WARN_PCT,
)
from tests.conftest import make_mock_account, make_mock_position


@pytest.fixture(autouse=True)
def _offline_sector_lookup():
    """Sector lookups must never hit yFinance during tests.

    Default: every ticker resolves to no sector (cap/flag not applicable).
    Sector-specific tests override by re-patching pm_agent._get_sector_industry.
    """
    with patch("pm_agent._get_sector_industry", return_value={}):
        yield


_BIOTECH = ("Healthcare", "Biotechnology")


# ---------------------------------------------------------------------------
# Helper: build risk assessment result with controlled inputs
# ---------------------------------------------------------------------------

def _risk_result(
    equity: float = 100_000.0,
    cash: float = 30_000.0,
    long_market_value: float = 70_000.0,
    last_equity: float = None,
    positions=None,
):
    """
    Call get_portfolio_risk_assessment() with a fully mocked Alpaca client.
    Returns the resulting dict.
    """
    if positions is None:
        positions = []

    account = make_mock_account(
        equity=equity,
        cash=cash,
        long_market_value=long_market_value,
        last_equity=last_equity if last_equity is not None else equity,
    )

    mock_client = MagicMock()
    mock_client.get_account.return_value = account
    mock_client.get_all_positions.return_value = positions

    with (
        patch.object(pm_agent, "alpaca_trading_client", mock_client),
        patch.object(pm_agent, "JOURNAL_ENABLED", False),
    ):
        return get_portfolio_risk_assessment.entrypoint()


def _flags(result: dict) -> list:
    return result["risk_flags"]


def _has_flag(result: dict, keyword: str) -> bool:
    return any(keyword in f for f in _flags(result))


# ===========================================================================
# Risk flag — HIGH CONCENTRATION (position ≥ 12% of equity)
# ===========================================================================

class TestHighConcentrationFlag:

    def test_exactly_12pct_triggers_flag(self):
        pos = make_mock_position("AAPL", market_value=12_000.0)  # 12% of 100k
        result = _risk_result(equity=100_000.0, positions=[pos])
        assert _has_flag(result, "HIGH CONCENTRATION")

    def test_below_12pct_no_flag(self):
        pos = make_mock_position("AAPL", market_value=11_900.0)  # 11.9%
        result = _risk_result(equity=100_000.0, positions=[pos])
        assert not _has_flag(result, "HIGH CONCENTRATION")

    def test_multiple_positions_only_heavy_one_flagged(self):
        pos_big   = make_mock_position("NVDA", market_value=15_000.0)  # 15%
        pos_small = make_mock_position("MSFT", market_value=5_000.0)   # 5%
        result = _risk_result(equity=100_000.0,
                              long_market_value=20_000.0,
                              positions=[pos_big, pos_small])
        flags = _flags(result)
        assert any("NVDA" in f and "HIGH CONCENTRATION" in f for f in flags)
        assert not any("MSFT" in f and "HIGH CONCENTRATION" in f for f in flags)


# ===========================================================================
# Risk flag — SECTOR CONCENTRATION (sector ≥ 25% of equity; hard cap 30%)
# ===========================================================================

class TestSectorConcentrationFlag:

    def test_sector_at_25pct_triggers_flag(self):
        pos_a = make_mock_position("CRSP", market_value=13_000.0)
        pos_b = make_mock_position("MRNA", market_value=12_000.0)  # Healthcare = 25%
        with patch("pm_agent._get_sector_industry",
                   return_value={"CRSP": _BIOTECH, "MRNA": _BIOTECH}):
            result = _risk_result(equity=100_000.0, positions=[pos_a, pos_b])
        assert _has_flag(result, "SECTOR CONCENTRATION")
        assert _has_flag(result, "Healthcare")
        assert result["risk_metrics"]["largest_sector_pct"] == 25.0

    def test_sector_below_25pct_no_flag(self):
        pos_a = make_mock_position("CRSP", market_value=13_000.0)
        pos_b = make_mock_position("MRNA", market_value=11_800.0)  # 24.8%
        with patch("pm_agent._get_sector_industry",
                   return_value={"CRSP": _BIOTECH, "MRNA": _BIOTECH}):
            result = _risk_result(equity=100_000.0, positions=[pos_a, pos_b])
        assert not _has_flag(result, "SECTOR CONCENTRATION")

    def test_same_total_split_across_sectors_no_flag(self):
        """25% total across two sectors → neither sector concentrated."""
        pos_a = make_mock_position("CRSP", market_value=13_000.0)
        pos_b = make_mock_position("XOM", market_value=12_000.0)
        with patch("pm_agent._get_sector_industry",
                   return_value={"CRSP": _BIOTECH, "XOM": ("Energy", "Oil & Gas")}):
            result = _risk_result(equity=100_000.0, positions=[pos_a, pos_b])
        assert not _has_flag(result, "SECTOR CONCENTRATION")

    def test_unknown_sector_never_flagged(self):
        """Unresolvable sectors (default fixture) are exempt — fail open."""
        pos = make_mock_position("MYSTERY", market_value=50_000.0)  # 50% of equity
        result = _risk_result(equity=100_000.0, positions=[pos])
        assert not _has_flag(result, "SECTOR CONCENTRATION")
        assert "Unknown" in result["sector_exposure"]
        assert result["risk_metrics"]["largest_sector_pct"] == 0.0

    def test_sector_exposure_section_in_result(self):
        pos = make_mock_position("CRSP", market_value=10_000.0)
        with patch("pm_agent._get_sector_industry", return_value={"CRSP": _BIOTECH}):
            result = _risk_result(equity=100_000.0, positions=[pos])
        assert result["sector_exposure"]["Healthcare"] == {
            "market_value": 10_000.0, "pct": 10.0,
        }


# ===========================================================================
# Risk flag — PORTFOLIO DRAWDOWN (drawdown ≤ -5% from peak equity)
# ===========================================================================

class TestPortfolioDrawdownFlag:
    """
    JOURNAL_ENABLED=False means drawdown_from_peak stays 0.0 throughout.
    To test the flag, we patch the drawdown value inline.
    """

    def test_drawdown_at_neg5_triggers_flag(self):
        """Patch drawdown_from_peak calculation to return exactly -5.0."""
        account = make_mock_account(equity=95_000.0, cash=30_000.0,
                                    long_market_value=65_000.0)
        mock_client = MagicMock()
        mock_client.get_account.return_value = account
        mock_client.get_all_positions.return_value = []

        peak_eq = MagicMock()
        peak_eq.equity = 100_000.0   # (95k - 100k)/100k * 100 = -5.0%

        with (
            patch.object(pm_agent, "alpaca_trading_client", mock_client),
            patch.object(pm_agent, "JOURNAL_ENABLED", True),
            patch("pm_agent.initialize_db"),
            patch("pm_agent.EquitySnapshot") as mock_snap,
        ):
            mock_snap.select.return_value.order_by.return_value.first.return_value = peak_eq
            result = get_portfolio_risk_assessment.entrypoint()

        assert _has_flag(result, "PORTFOLIO DRAWDOWN")

    def test_drawdown_at_neg4_9_no_flag(self):
        account = make_mock_account(equity=95_100.0, cash=30_000.0,
                                    long_market_value=65_100.0)
        mock_client = MagicMock()
        mock_client.get_account.return_value = account
        mock_client.get_all_positions.return_value = []

        peak_eq = MagicMock()
        peak_eq.equity = 100_000.0   # (95100 - 100000)/100000 * 100 = -4.9%

        with (
            patch.object(pm_agent, "alpaca_trading_client", mock_client),
            patch.object(pm_agent, "JOURNAL_ENABLED", True),
            patch("pm_agent.initialize_db"),
            patch("pm_agent.EquitySnapshot") as mock_snap,
        ):
            mock_snap.select.return_value.order_by.return_value.first.return_value = peak_eq
            result = get_portfolio_risk_assessment.entrypoint()

        assert not _has_flag(result, "PORTFOLIO DRAWDOWN")


# ===========================================================================
# Risk flag — LOW CASH (cash < 20% of equity, only when positions exist)
# ===========================================================================

class TestLowCashFlag:

    def test_cash_19_9_pct_with_positions_triggers_flag(self):
        pos = make_mock_position("X", market_value=10_000.0)
        result = _risk_result(equity=100_000.0, cash=19_900.0,
                              long_market_value=80_100.0, positions=[pos])
        assert _has_flag(result, "LOW CASH")

    def test_cash_20_pct_no_flag(self):
        pos = make_mock_position("X", market_value=10_000.0)
        result = _risk_result(equity=100_000.0, cash=20_000.0,
                              long_market_value=80_000.0, positions=[pos])
        assert not _has_flag(result, "LOW CASH")

    def test_low_cash_no_positions_no_flag(self):
        """LOW CASH flag only fires when positions exist (len(positions) > 0)."""
        result = _risk_result(equity=100_000.0, cash=5_000.0,
                              long_market_value=0.0, positions=[])
        assert not _has_flag(result, "LOW CASH")


# ===========================================================================
# Risk flag — HEAVY EXPOSURE (invested > 80% of equity)
# ===========================================================================

class TestHeavyExposureFlag:

    def test_invested_80_1_pct_triggers_flag(self):
        result = _risk_result(equity=100_000.0, cash=19_900.0,
                              long_market_value=80_100.0)
        assert _has_flag(result, "HEAVY EXPOSURE")

    def test_invested_exactly_80_pct_no_flag(self):
        result = _risk_result(equity=100_000.0, cash=20_000.0,
                              long_market_value=80_000.0)
        assert not _has_flag(result, "HEAVY EXPOSURE")


# ===========================================================================
# Risk flag — INTRADAY LOSS (intraday P&L loss > 1% of equity)
# ===========================================================================

class TestIntradayLossFlag:

    def test_intraday_loss_above_1pct_triggers_flag(self):
        # Loss of $1,001 on $100k equity = 1.001% → triggers flag
        pos = make_mock_position("A", market_value=50_000.0, unrealized_intraday_pl=-1_001.0)
        result = _risk_result(equity=100_000.0, positions=[pos])
        assert _has_flag(result, "INTRADAY LOSS")

    def test_intraday_loss_below_1pct_no_flag(self):
        pos = make_mock_position("A", market_value=50_000.0, unrealized_intraday_pl=-999.0)
        result = _risk_result(equity=100_000.0, positions=[pos])
        assert not _has_flag(result, "INTRADAY LOSS")

    def test_intraday_gain_no_flag(self):
        pos = make_mock_position("A", market_value=50_000.0, unrealized_intraday_pl=500.0)
        result = _risk_result(equity=100_000.0, positions=[pos])
        assert not _has_flag(result, "INTRADAY LOSS")


# ===========================================================================
# Risk flag — UNREALIZED LOSS (total unrealized P&L ≤ -5% of equity)
# ===========================================================================

class TestUnrealizedLossFlag:

    def test_unrealized_loss_at_neg5_1_pct_triggers_flag(self):
        pos = make_mock_position("B", market_value=50_000.0, unrealized_pl=-5_100.0)
        result = _risk_result(equity=100_000.0, positions=[pos])
        assert _has_flag(result, "UNREALIZED LOSS")

    def test_unrealized_loss_at_neg4_9_pct_no_flag(self):
        pos = make_mock_position("B", market_value=50_000.0, unrealized_pl=-4_900.0)
        result = _risk_result(equity=100_000.0, positions=[pos])
        assert not _has_flag(result, "UNREALIZED LOSS")


# ===========================================================================
# No flags scenario
# ===========================================================================

class TestNoRiskFlags:

    def test_healthy_portfolio_returns_no_risk_flags(self):
        pos = make_mock_position("AAPL", market_value=5_000.0)  # 5% — well within limits
        result = _risk_result(
            equity=100_000.0,
            cash=30_000.0,
            long_market_value=70_000.0,
            positions=[pos],
        )
        assert _has_flag(result, "NO RISK FLAGS")


# ===========================================================================
# execute_trade() safeguard tests
# ===========================================================================

class TestExecuteTradeSafeguards:

    def _mock_clock(self, is_open: bool):
        clock = MagicMock()
        clock.is_open = is_open
        return clock

    def _mock_orders(self, filled_count: int):
        """Return a list of mock orders that all have filled_at set."""
        return [MagicMock() for _ in range(filled_count)]

    def test_market_closed_skips_order(self):
        mock_client = MagicMock()
        mock_client.get_clock.return_value = self._mock_clock(is_open=False)

        with patch.object(pm_agent, "alpaca_trading_client", mock_client):
            result = execute_trade.entrypoint("AAPL", "BUY", 10)

        assert "skipped" in result
        assert "market" in result.lower() or "closed" in result.lower()
        mock_client.submit_order.assert_not_called()

    def test_daily_trade_limit_reached_skips_order(self):
        mock_client = MagicMock()
        mock_client.get_clock.return_value = self._mock_clock(is_open=True)
        mock_client.get_orders.return_value = self._mock_orders(MAX_DAILY_TRADES)

        with patch.object(pm_agent, "alpaca_trading_client", mock_client):
            result = execute_trade.entrypoint("AAPL", "BUY", 10)

        assert "skipped" in result
        assert "limit" in result.lower() or "daily" in result.lower()
        mock_client.submit_order.assert_not_called()

    def test_sell_without_position_skips_order(self):
        mock_client = MagicMock()
        mock_client.get_clock.return_value = self._mock_clock(is_open=True)
        # Fewer than MAX_DAILY_TRADES filled orders
        mock_client.get_orders.return_value = self._mock_orders(0)
        # No positions held
        mock_client.get_all_positions.return_value = []

        with patch.object(pm_agent, "alpaca_trading_client", mock_client):
            result = execute_trade.entrypoint("NVDA", "SELL", 5)

        assert "skipped" in result
        assert "not held" in result.lower() or "position" in result.lower()
        mock_client.submit_order.assert_not_called()

    def test_buy_at_max_allocation_skips_order(self):
        """BUY when existing position already ≥ MAX_POSITION_PCT of equity → skipped."""
        equity = 100_000.0
        max_val = equity * MAX_POSITION_PCT   # default 15 000.0

        mock_account = make_mock_account(equity=equity, cash=30_000.0)
        existing_pos = MagicMock()
        existing_pos.market_value = str(max_val)   # exactly at limit

        mock_client = MagicMock()
        mock_client.get_clock.return_value = self._mock_clock(is_open=True)
        mock_client.get_orders.return_value = self._mock_orders(0)
        mock_client.get_account.return_value = mock_account
        mock_client.get_open_position.return_value = existing_pos

        with patch.object(pm_agent, "alpaca_trading_client", mock_client):
            result = execute_trade.entrypoint("AAPL", "BUY", 50)

        assert "skipped" in result
        assert "max allocation" in result.lower() or "allocation" in result.lower()
        mock_client.submit_order.assert_not_called()

    def test_buy_within_add_cooldown_skips_order(self):
        """A filled BUY for the ticker earlier in the cooldown window → BUY skipped."""
        earlier_buy = MagicMock()
        earlier_buy.symbol = "AAPL"
        earlier_buy.filled_at = datetime.now()

        mock_client = MagicMock()
        mock_client.get_clock.return_value = self._mock_clock(is_open=True)
        # First get_orders call = daily-limit check (no fills today yet);
        # second = the cooldown lookup, which finds this morning's BUY.
        mock_client.get_orders.side_effect = [[], [earlier_buy]]

        with patch.object(pm_agent, "alpaca_trading_client", mock_client):
            result = execute_trade.entrypoint("AAPL", "BUY", 10)

        assert "skipped" in result
        assert "cooldown" in result.lower()
        mock_client.submit_order.assert_not_called()


# ===========================================================================
# Sector concentration cap — calculate_position_size (Cap 3)
# ===========================================================================

class TestSectorCapSizing:
    """
    Fixed test frame: equity $100k, buying power $200k, price $100, conviction 100
    (risk 1.5% = $1,500), ATR unavailable → 8% fallback stop → $8/share risk →
    187 shares by risk budget; 15% position cap → 150 shares. The sector cap only
    binds when it allows fewer than 150.
    """

    def _size(self, sector_map, held_positions, ticker="CRSP"):
        from alpaca.common.exceptions import APIError

        account = make_mock_account(equity=100_000.0, cash=100_000.0)
        account.buying_power = "200000"

        mock_client = MagicMock()
        mock_client.get_account.return_value = account
        mock_client.get_open_position.side_effect = APIError(
            '{"code": 40410000, "message": "position does not exist"}'
        )
        mock_client.get_all_positions.return_value = held_positions

        with (
            patch.object(pm_agent, "alpaca_trading_client", mock_client),
            patch("pm_agent._get_atr", return_value=None),
            patch("pm_agent._get_sector_industry", return_value=sector_map),
        ):
            return calculate_position_size.entrypoint(ticker, conviction=100.0, price=100.0)

    def test_sector_room_binds_the_size(self):
        """Healthcare already at $28k of the $30k cap → only $2k room → 20 shares."""
        held = [make_mock_position("MRNA", market_value=28_000.0)]
        result = self._size({"CRSP": _BIOTECH, "MRNA": _BIOTECH}, held)
        assert result["shares"] == 20
        assert result["capped_by"] == f"sector_cap_{MAX_SECTOR_PCT*100:.0f}pct"
        assert result["sector"] == "Healthcare"

    def test_sector_at_cap_gives_zero_shares(self):
        held = [make_mock_position("MRNA", market_value=30_000.0)]
        result = self._size({"CRSP": _BIOTECH, "MRNA": _BIOTECH}, held)
        assert result["shares"] == 0
        assert result["capped_by"] == f"sector_cap_{MAX_SECTOR_PCT*100:.0f}pct"

    def test_sector_with_room_does_not_bind(self):
        """$10k held in Healthcare → $20k room = 200 shares > the 150-share position cap."""
        held = [make_mock_position("MRNA", market_value=10_000.0)]
        result = self._size({"CRSP": _BIOTECH, "MRNA": _BIOTECH}, held)
        assert result["shares"] == 150
        assert result["capped_by"] == "max_position_15pct"

    def test_other_sectors_do_not_consume_room(self):
        """$28k held but in Energy — Healthcare room is the full $30k."""
        held = [make_mock_position("XOM", market_value=28_000.0)]
        result = self._size(
            {"CRSP": _BIOTECH, "XOM": ("Energy", "Oil & Gas")}, held
        )
        assert result["shares"] == 150
        assert result["capped_by"] == "max_position_15pct"

    def test_unknown_sector_cap_not_applied(self):
        """Sector unresolvable → fail open: sized by the other caps only."""
        held = [make_mock_position("MRNA", market_value=30_000.0)]
        result = self._size({}, held)  # ticker resolves to no sector
        assert result["shares"] == 150
        assert result["capped_by"] == "max_position_15pct"
        assert result["sector"] is None


# ===========================================================================
# Sector concentration cap — execute_trade backstop
# ===========================================================================

class TestExecuteTradeSectorCap:

    def _mock_client(self, held_positions, equity=100_000.0):
        from alpaca.common.exceptions import APIError

        account = make_mock_account(equity=equity, cash=50_000.0)
        mock_client = MagicMock()
        clock = MagicMock(); clock.is_open = True
        mock_client.get_clock.return_value = clock
        mock_client.get_orders.return_value = []       # daily limit + cooldown checks
        mock_client.get_account.return_value = account
        mock_client.get_open_position.side_effect = APIError(
            '{"code": 40410000, "message": "position does not exist"}'
        )
        mock_client.get_all_positions.return_value = held_positions
        return mock_client

    def test_buy_skipped_when_sector_full(self):
        held = [make_mock_position("MRNA", market_value=30_000.0)]  # at the 30% cap
        mock_client = self._mock_client(held)
        with (
            patch.object(pm_agent, "alpaca_trading_client", mock_client),
            patch("pm_agent._get_sector_industry",
                  return_value={"CRSP": _BIOTECH, "MRNA": _BIOTECH}),
            patch("pm_agent._latest_price", return_value=100.0),
        ):
            result = execute_trade.entrypoint("CRSP", "BUY", 50)
        assert "skipped" in result
        assert "sector cap" in result.lower()
        mock_client.submit_order.assert_not_called()

    def test_buy_quantity_reduced_to_sector_room(self):
        """$28k held in Healthcare → $2k room at $100 → BUY of 50 reduced to 20."""
        held = [make_mock_position("MRNA", market_value=28_000.0)]
        mock_client = self._mock_client(held)
        order = MagicMock()
        mock_client.submit_order.return_value = order
        with (
            patch.object(pm_agent, "alpaca_trading_client", mock_client),
            patch("pm_agent._get_sector_industry",
                  return_value={"CRSP": _BIOTECH, "MRNA": _BIOTECH}),
            patch("pm_agent._latest_price", return_value=100.0),
            patch("pm_agent._wait_for_fill", side_effect=lambda o: o),
        ):
            result = execute_trade.entrypoint("CRSP", "BUY", 50)
        assert "executed" in result
        submitted = mock_client.submit_order.call_args[0][0]
        assert int(submitted.qty) == 20

    def test_buy_within_room_not_reduced(self):
        held = [make_mock_position("MRNA", market_value=10_000.0)]  # $20k room
        mock_client = self._mock_client(held)
        order = MagicMock()
        mock_client.submit_order.return_value = order
        with (
            patch.object(pm_agent, "alpaca_trading_client", mock_client),
            patch("pm_agent._get_sector_industry",
                  return_value={"CRSP": _BIOTECH, "MRNA": _BIOTECH}),
            patch("pm_agent._latest_price", return_value=100.0),
            patch("pm_agent._wait_for_fill", side_effect=lambda o: o),
        ):
            result = execute_trade.entrypoint("CRSP", "BUY", 50)
        assert "executed" in result
        submitted = mock_client.submit_order.call_args[0][0]
        assert int(submitted.qty) == 50

    def test_unknown_sector_proceeds_unchanged(self):
        """Default fixture: no sector resolvable → guard is a no-op (fail open)."""
        held = [make_mock_position("MRNA", market_value=30_000.0)]
        mock_client = self._mock_client(held)
        order = MagicMock()
        mock_client.submit_order.return_value = order
        with (
            patch.object(pm_agent, "alpaca_trading_client", mock_client),
            patch("pm_agent._latest_price", return_value=100.0),
            patch("pm_agent._wait_for_fill", side_effect=lambda o: o),
        ):
            result = execute_trade.entrypoint("CRSP", "BUY", 50)
        assert "executed" in result
        submitted = mock_client.submit_order.call_args[0][0]
        assert int(submitted.qty) == 50


# ===========================================================================
# Add-cooldown helper tests
# ===========================================================================

class TestAddCooldownHelpers:

    def _order(self, symbol: str, filled: bool):
        o = MagicMock()
        o.symbol = symbol
        o.filled_at = datetime.now() if filled else None
        return o

    def test_unfilled_buys_do_not_count(self):
        """Canceled/expired BUY orders (filled_at=None) never trigger the cooldown."""
        mock_client = MagicMock()
        mock_client.get_orders.return_value = [
            self._order("NVDA", filled=False),
            self._order("AMD", filled=True),
        ]
        with patch.object(pm_agent, "alpaca_trading_client", mock_client):
            bought = pm_agent._tickers_bought_since(datetime.now())
        assert bought == {"AMD"}

    def test_filter_recent_buys_drops_bought_tickers(self):
        mock_client = MagicMock()
        mock_client.get_orders.return_value = [self._order("NVDA", filled=True)]
        with patch.object(pm_agent, "alpaca_trading_client", mock_client):
            result = pm_agent._filter_recent_buys(["NVDA", "AAPL", "TSLA"])
        assert result == ["AAPL", "TSLA"]

    def test_filter_passes_watchlist_through_when_no_recent_buys(self):
        mock_client = MagicMock()
        mock_client.get_orders.return_value = []
        with patch.object(pm_agent, "alpaca_trading_client", mock_client):
            result = pm_agent._filter_recent_buys(["NVDA", "AAPL"])
        assert result == ["NVDA", "AAPL"]

    def test_cooldown_lookup_fails_open_on_api_error(self):
        """An Alpaca API failure must not veto trading — returns empty set."""
        from alpaca.common.exceptions import APIError

        mock_client = MagicMock()
        mock_client.get_orders.side_effect = APIError('{"code": 42, "message": "boom"}')
        with patch.object(pm_agent, "alpaca_trading_client", mock_client):
            bought = pm_agent._tickers_bought_since(datetime.now())
        assert bought == set()


# ===========================================================================
# run_watchlist — an empty screener result means "sit out", not "analyze nothing"
# ===========================================================================

class TestRunWatchlistEmpty:

    def test_empty_watchlist_still_syncs_exits_but_runs_no_analysis(self):
        with (
            patch("screener.get_dynamic_watchlist", return_value=[]),
            patch.object(pm_agent, "reconcile_broker_exits") as reconcile,
            patch.object(pm_agent, "manage_trailing_stops") as trail,
            patch.object(pm_agent, "_filter_recent_buys") as cooldown,
            patch.object(pm_agent.trading_team, "print_response") as analyze,
        ):
            pm_agent.run_watchlist()
        reconcile.assert_called_once()
        trail.assert_called_once()
        cooldown.assert_not_called()
        analyze.assert_not_called()
