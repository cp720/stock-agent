import time
import pandas_ta as ta
from config import (
    ALPACA_TRADING_KEY, ALPACA_TRADING_SECRET,
    ALPACA_API_KEY, ALPACA_SECRET_KEY, OPENAI_API_KEY,
)
from agno.agent import Agent
from agno.team import Team
from agno.models.openai import OpenAIChat
from agno.tools import tool
from alpaca.trading.client import TradingClient
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest, StockLatestTradeRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.data.enums import DataFeed
from datetime import datetime, timezone, timedelta
from typing import Optional
from zoneinfo import ZoneInfo
from alpaca.trading.requests import (
    MarketOrderRequest, LimitOrderRequest, GetOrdersRequest,
    TakeProfitRequest, StopLossRequest, ReplaceOrderRequest,
)
from alpaca.trading.enums import OrderSide, TimeInForce, QueryOrderStatus, OrderClass
from alpaca.common.exceptions import APIError
from fundamental_analyst import fundamental_analyst_agent
from technical_analyst import technical_analyst_agent, latest_technicals
from fundamental_tools import fundamental_data_status
from news_tools import news_data_status
from market_news_analyst import market_news_analyst_agent
from instructions.pm_instructions import PM_INSTRUCTIONS
from watchlist import WATCHLIST
from screener import _get_sector_industry
from decision import (
    compute_conviction, decide_action, sell_quantity, risk_size_multiplier,
    normalize_sentiment, BUY_THRESHOLD, SELL_FRACTION,
)
from logger import get_logger

logger = get_logger(__name__)

# --- Trade Journal (graceful degradation) ---
try:
    from trade_journal import (
        initialize_db, TradeDecision, SignalSnapshot,
        OpenPosition, EquitySnapshot, close_oldest_position
    )
    JOURNAL_ENABLED = True
except ImportError:
    JOURNAL_ENABLED = False
    logger.warning("Trade journal not available — trade logging disabled.")

# initialize Alpaca trading client
alpaca_trading_client = TradingClient(ALPACA_TRADING_KEY, ALPACA_TRADING_SECRET, paper=True)

# market-data client (used by exit management to compute ATR for volatility-adaptive stops)
alpaca_data_client = StockHistoricalDataClient(ALPACA_API_KEY, ALPACA_SECRET_KEY)

# --- Trade Execution Safeguards ---
MAX_POSITION_PCT = 0.15       # No single position > 15% of total equity
MAX_DAILY_TRADES = 10         # Max 10 executed trades per calendar day

# --- Sector Concentration ---
# The screener's theme overlay deliberately concentrates the candidate list in hot
# sectors, and each BUY is sized independently — six biotech names at 7% each would
# be 42% of equity in one correlated trade with no single flag firing. These bound
# that: the WARN threshold raises an advisory SECTOR CONCENTRATION risk flag in
# Phase 2; the hard cap shrinks (or blocks) BUYs in calculate_position_size and
# execute_trade so no sector's positions can exceed it. Sector membership comes from
# the screener's cached yFinance lookup; unknown sectors are exempt (fail open).
MAX_SECTOR_PCT = 0.30         # Hard cap: BUYs may not push one sector past 30% of equity
SECTOR_WARN_PCT = 0.25        # Advisory SECTOR CONCENTRATION flag threshold

# --- Same-ticker Add Cooldown ---
# Signals come from DAILY bars, so a ticker that scores BUY at 10:00 will score BUY
# again at 14:30 on the same information — without a cooldown, every intraday re-run
# pyramids further into the same name (and can re-buy a position that just stopped
# out). No second BUY of a ticker is allowed within this many ET trading days,
# counted from ET midnight (day-granular, so yesterday's 10:00 buy never blocks
# this morning's entry). Enforced twice: run_watchlist() drops these tickers before
# any analyst LLM call (cost), and execute_trade() blocks the order (backstop —
# also covers run_single(), which skips the watchlist filter).
ADD_COOLDOWN_DAYS = 1          # 1 = no second BUY of the same ticker per ET day
_ET_TZ = ZoneInfo("America/New_York")

# --- Broker-exit Reconciliation ---
# Broker-side bracket legs (stop-loss/take-profit) fill without this program running,
# so the journal isn't notified. reconcile_broker_exits() scans this many days of filled
# SELL orders and writes any not-yet-journaled exits back into the trade journal.
RECONCILE_LOOKBACK_DAYS = 7

# --- Broker-side Exit Bracket (attached to every BUY) ---
# Each BUY is submitted as an Alpaca bracket order: a market entry plus two OCO
# (one-cancels-other) exit legs that live at the broker. They protect the position
# 24/7 — even when this program is not running — and the first leg to fill cancels
# the other. The STOP-LOSS leg is placed at the same bounded ATR distance the position
# was SIZED for (see _entry_stop_pct), so the risk we size for and the stop we actually
# place agree, and the stop adapts to each name's volatility (5–15% of price) instead of
# a flat 5% that shakes high-momentum movers out on ordinary noise. The TAKE-PROFIT leg
# is a fixed percentage above the entry reference.
TAKE_PROFIT_BRACKET_PCT = 0.30  # Take-profit (limit) leg 30% above entry

# --- Trailing-stop Ratchet (manage_trailing_stops) ---
# The entry bracket's stop never moves on its own, so a position that runs up and
# reverses round-trips back to a full loss. Each scan (and `python pm_agent.py trail`)
# ratchets stops UP on winners: once the high-water mark is TRAIL_ARM_R stop-distances
# above entry, the stop moves to max(breakeven, HWM − stop-distance). Stops never move
# down, and this pass never force-sells — if price already fell back through the
# would-be trail level, the existing stop stays in force.
TRAIL_ARM_R = 1.0                   # Arm the ratchet once the position has been up ≥ 1R
TRAIL_MIN_IMPROVEMENT_PCT = 0.0025  # Skip cancel/replace churn for moves < 0.25% of price

# Stop distances for ENTRY-SIDE risk sizing AND the broker-side stop-loss leg adapt to each
# stock's volatility via ATR (Average True Range). stop distance = ATR_STOP_MULT × ATR,
# expressed as a % of price, bounded by the floor/ceiling below. STOP_LOSS_PCT is the
# fallback used when ATR cannot be computed (e.g. data error, insufficient history).
# Both calculate_position_size and execute_trade's bracket go through _entry_stop_pct.
ATR_PERIOD = 14                # ATR lookback (trading days)
ATR_STOP_MULT = 2.5            # Risk-sizing stop reference: entry − 2.5 × ATR
ATR_STOP_MIN_PCT = 0.05        # Stop never tighter than 5% of price
ATR_STOP_MAX_PCT = 0.15        # Stop never wider than 15% of price
STOP_LOSS_PCT = 0.08           # Fallback hard stop when ATR is unavailable

# --- Risk-based Position Sizing (entry side) ---
# Size each BUY so that hitting its ATR stop costs a conviction-scaled fraction of
# equity. This ties entry size to the same volatility measure as the exit stop:
# volatile names (wide stop) get fewer shares, quiet names (tight stop) get more,
# for the same dollar risk per trade.
RISK_PER_TRADE_MIN = 0.005     # Risk 0.5% of equity at the BUY threshold (conviction 62)
RISK_PER_TRADE_MAX = 0.015     # Risk 1.5% of equity at max conviction (100)
BUY_CONVICTION_FLOOR = BUY_THRESHOLD  # Conviction at which BUY sizing begins (decision.py)

# --- Save Recommendation Tool ---
@tool(show_result=True)
def save_recommendation(
    ticker: str,
    action: str,
    quantity: int,
    thesis: str,
    in_portfolio: bool,
    execution_status: str = "hold",
    order_id: str = "",
    filled_price: str = "",
    execution_note: str = ""
):
    """
    REQUIRED FINAL STEP: Save the trade recommendation and execution result to the journal.
    You MUST call this for every recommendation, including HOLD.

    Args:
        ticker (str): The stock symbol (e.g., 'AAPL').
        action (str): The recommended action ('BUY', 'SELL', or 'HOLD').
        quantity (int): The number of shares to trade (0 for HOLD).
        thesis (str): A 5-6 sentence explanation covering technical reasoning, fundamental score,
                      news context, position status, and execution result.
        in_portfolio (bool): Whether the stock is currently held in the portfolio.
        execution_status (str): One of 'executed', 'skipped', 'failed', or 'hold'. Default 'hold'.
        order_id (str): The Alpaca order ID if the trade was executed. Empty string otherwise.
        filled_price (str): The actual fill price if the trade was executed. Empty string otherwise.
        execution_note (str): Reason for skip or failure, or confirmation of execution.
    Returns:
        str: A confirmation message indicating the recommendation was saved.
    """
    result_message = f"Recommendation saved: {action} {ticker} (status: {execution_status})."

    # --- Auto-log trade decision to journal ---
    if JOURNAL_ENABLED:
        try:
            initialize_db()

            # Parse filled_price to float
            fp = None
            if filled_price and filled_price not in ("", "pending"):
                try:
                    fp = float(filled_price)
                except (ValueError, TypeError):
                    fp = None

            # Account snapshot
            acct_equity = acct_buying_power = acct_cash = None
            try:
                account = alpaca_trading_client.get_account()
                acct_equity = float(account.equity)
                acct_buying_power = float(account.buying_power)
                acct_cash = float(account.cash)
            except Exception:
                pass

            decision = TradeDecision.create(
                ticker=ticker,
                action=action.upper(),
                quantity=quantity,
                execution_status=execution_status,
                order_id=order_id or "",
                filled_price=fp,
                filled_qty=quantity if execution_status == "executed" else None,
                execution_note=execution_note or "",
                equity=acct_equity,
                buying_power=acct_buying_power,
                cash=acct_cash,
                thesis=thesis,
            )

            # Position lifecycle
            if execution_status == "executed" and fp is not None:
                if action.upper() == "BUY":
                    OpenPosition.create(
                        ticker=ticker,
                        status='open',
                        entry_date=datetime.utcnow(),
                        entry_price=fp,
                        entry_qty=quantity,
                        entry_decision=decision,
                    )
                elif action.upper() == "SELL":
                    close_oldest_position(ticker, fp, quantity, decision)

            # Equity snapshot
            if acct_equity is not None:
                EquitySnapshot.create(
                    equity=acct_equity,
                    cash=acct_cash,
                    buying_power=acct_buying_power,
                )

            logger.info("Trade decision logged: %s %s %s (status: %s, id: %d)",
                        action, quantity, ticker, execution_status, decision.id)
        except Exception as e:
            logger.error("Failed to log trade decision: %s", e)

    return result_message


# --- Alpaca account tools ---

@tool(show_result=True)
def get_account_balance() -> dict:
    """
    Retrieves the current Alpaca account balance, equity, and buying power. 
    Use this tool to determine how much capital is available for a trade.

    Returns:
    dict: A dictionary containing 'equity', 'buying_power', and 'cash'.
    """
    account = alpaca_trading_client.get_account()
    return {
        "equity": float(account.equity),
        "buying_power": float(account.buying_power),
        "cash": float(account.cash)
    }

@tool(show_result=True)
def get_portfolio_positions() -> dict:
    """
    Retrieves all current stock positions in the Alpaca account.
    Use this to check if a stock is already owned and how many shares are held.
    
    Returns:
        dict: A mapping of ticker symbols to their current quantities (e.g., {'AAPL': 10}).
    """
    positions = alpaca_trading_client.get_all_positions()

    return {p.symbol: float(p.qty) for p in positions}


# --- Portfolio Risk Assessment Tool ---

@tool(show_result=True)
def get_portfolio_risk_assessment() -> dict:
    """
    Returns a comprehensive portfolio risk snapshot including exposure summary,
    per-position risk detail, portfolio-level risk metrics, and advisory risk flags.
    Use this tool in Phase 2 to understand portfolio risk before making trade decisions.
    This is advisory only — no actions are blocked.

    Returns:
        dict: A dictionary with keys 'exposure_summary', 'positions', 'sector_exposure',
              'risk_metrics', and 'risk_flags'.
    """
    try:
        # --- Account data ---
        account = alpaca_trading_client.get_account()
        equity = float(account.equity)
        cash = float(account.cash)
        last_equity = float(account.last_equity) if account.last_equity else None
        long_market_value = float(account.long_market_value) if account.long_market_value else 0.0

        # --- Positions data ---
        positions = alpaca_trading_client.get_all_positions()

        position_details = []
        total_unrealized_pnl = 0.0
        total_intraday_pnl = 0.0

        for p in positions:
            mv = float(p.market_value) if p.market_value else 0.0
            cost = float(p.cost_basis) if p.cost_basis else 0.0
            upl = float(p.unrealized_pl) if p.unrealized_pl else 0.0
            uplpc = float(p.unrealized_plpc) if p.unrealized_plpc else 0.0
            intra_pl = float(p.unrealized_intraday_pl) if p.unrealized_intraday_pl else 0.0
            cur_price = float(p.current_price) if p.current_price else 0.0
            avg_entry = float(p.avg_entry_price) if p.avg_entry_price else 0.0
            weight = (abs(mv) / equity * 100) if equity > 0 else 0.0

            total_unrealized_pnl += upl
            total_intraday_pnl += intra_pl

            position_details.append({
                "ticker": p.symbol,
                "qty": float(p.qty),
                "market_value": round(mv, 2),
                "cost_basis": round(cost, 2),
                "avg_entry_price": round(avg_entry, 2),
                "current_price": round(cur_price, 2),
                "unrealized_pnl": round(upl, 2),
                "unrealized_pnl_pct": round(uplpc * 100, 2),
                "weight_pct": round(weight, 2),
                "intraday_pnl": round(intra_pl, 2),
            })

        # --- Exposure summary ---
        invested_pct = (long_market_value / equity * 100) if equity > 0 else 0.0
        cash_pct = (cash / equity * 100) if equity > 0 else 0.0

        exposure_summary = {
            "total_equity": round(equity, 2),
            "cash": round(cash, 2),
            "total_invested": round(long_market_value, 2),
            "cash_pct": round(cash_pct, 1),
            "invested_pct": round(invested_pct, 1),
            "num_positions": len(positions),
        }

        # --- Sector exposure ---
        sector_exposure = {}
        try:
            for sector, mv in _sector_exposures(positions).items():
                pct = (mv / equity * 100) if equity > 0 else 0.0
                sector_exposure[sector] = {
                    "market_value": round(mv, 2),
                    "pct": round(pct, 1),
                }
        except Exception as exc:
            logger.warning("Sector exposure computation failed: %s", exc)

        # --- Drawdown from peak (trade journal) ---
        drawdown_from_peak = 0.0
        if JOURNAL_ENABLED:
            try:
                initialize_db()
                peak_row = (EquitySnapshot
                            .select(EquitySnapshot.equity)
                            .order_by(EquitySnapshot.equity.desc())
                            .first())
                if peak_row and peak_row.equity > 0:
                    drawdown_from_peak = ((equity - peak_row.equity) / peak_row.equity) * 100
            except Exception:
                pass

        # --- Risk metrics ---
        largest_position_pct = max((pos["weight_pct"] for pos in position_details), default=0.0)
        total_unrealized_pnl_pct = (total_unrealized_pnl / equity * 100) if equity > 0 else 0.0
        day_change_pct = (
            ((equity - last_equity) / last_equity * 100)
            if last_equity and last_equity > 0 else 0.0
        )

        largest_sector_pct = max(
            (v["pct"] for s, v in sector_exposure.items() if s != "Unknown"),
            default=0.0,
        )

        risk_metrics = {
            "largest_position_pct": round(largest_position_pct, 2),
            "largest_sector_pct": round(largest_sector_pct, 2),
            "total_unrealized_pnl": round(total_unrealized_pnl, 2),
            "total_unrealized_pnl_pct": round(total_unrealized_pnl_pct, 2),
            "intraday_pnl": round(total_intraday_pnl, 2),
            "drawdown_from_peak": round(drawdown_from_peak, 2),
            "day_change_pct": round(day_change_pct, 2),
        }

        # --- Advisory risk flags ---
        risk_flags = []

        for pos in position_details:
            if pos["weight_pct"] >= 12.0:
                risk_flags.append(
                    f"HIGH CONCENTRATION: {pos['ticker']} is {pos['weight_pct']:.1f}% "
                    f"of equity (near 15% limit)"
                )

        for sector, exp in sector_exposure.items():
            if sector != "Unknown" and exp["pct"] >= SECTOR_WARN_PCT * 100:
                risk_flags.append(
                    f"SECTOR CONCENTRATION: {sector} is {exp['pct']:.1f}% of equity "
                    f"(hard cap {MAX_SECTOR_PCT*100:.0f}%)"
                )

        if drawdown_from_peak <= -5.0:
            risk_flags.append(
                f"PORTFOLIO DRAWDOWN: {drawdown_from_peak:.1f}% from peak equity"
            )

        if cash_pct < 20.0 and len(positions) > 0:
            risk_flags.append(f"LOW CASH: Only {cash_pct:.1f}% cash remaining")

        if invested_pct > 80.0:
            risk_flags.append(f"HEAVY EXPOSURE: {invested_pct:.1f}% of equity is invested")

        if total_intraday_pnl < 0 and equity > 0 and abs(total_intraday_pnl) > equity * 0.01:
            intraday_pct = (total_intraday_pnl / equity * 100)
            risk_flags.append(
                f"INTRADAY LOSS: Portfolio down ${total_intraday_pnl:,.2f} "
                f"({intraday_pct:.1f}%) today"
            )

        if total_unrealized_pnl_pct <= -5.0:
            risk_flags.append(
                f"UNREALIZED LOSS: Total unrealized P&L is "
                f"${total_unrealized_pnl:,.2f} ({total_unrealized_pnl_pct:.1f}%)"
            )

        if not risk_flags:
            risk_flags.append("NO RISK FLAGS: Portfolio within normal parameters")

        return {
            "exposure_summary": exposure_summary,
            "positions": position_details,
            "sector_exposure": sector_exposure,
            "risk_metrics": risk_metrics,
            "risk_flags": risk_flags,
        }

    except Exception as e:
        logger.error("Failed to get portfolio risk assessment: %s", e)
        return {
            "exposure_summary": {},
            "positions": [],
            "sector_exposure": {},
            "risk_metrics": {},
            "risk_flags": [f"RISK ASSESSMENT UNAVAILABLE: {str(e)}"],
        }


# --- Sector Concentration helpers ---

def _sector_of(ticker: str) -> Optional[str]:
    """The ticker's sector via the screener's disk-cached yFinance lookup.

    Returns None when the sector can't be resolved (ETF, lookup failure) — callers
    treat that as "cap/flag not applicable" rather than blocking the trade.
    """
    try:
        return _get_sector_industry([ticker]).get(ticker, (None, None))[0]
    except Exception as exc:
        logger.warning("Sector lookup failed for %s: %s", ticker, exc)
        return None


def _sector_exposures(positions) -> dict[str, float]:
    """Total |market value| held per sector for the given Alpaca positions.

    Positions whose sector can't be resolved are grouped under 'Unknown' — shown
    for visibility but exempt from the concentration flag and hard cap.
    """
    symbols = [p.symbol for p in positions]
    if not symbols:
        return {}
    try:
        info = _get_sector_industry(symbols)
    except Exception as exc:
        logger.warning("Sector exposure lookup failed: %s — sectors unknown.", exc)
        info = {}
    exposures: dict[str, float] = {}
    for p in positions:
        sector = (info.get(p.symbol) or (None, None))[0] or "Unknown"
        mv = abs(float(p.market_value)) if p.market_value else 0.0
        exposures[sector] = exposures.get(sector, 0.0) + mv
    return exposures


# --- Same-ticker Add Cooldown helpers ---

def _add_cooldown_cutoff() -> datetime:
    """Start of the add-cooldown window: ET midnight, ADD_COOLDOWN_DAYS-1 days back.

    Day-granular by design — a rolling 24h window would block a 9:45 entry because
    of yesterday's 10:00 buy, which is not the churn this guard exists to stop.
    """
    midnight_et = datetime.now(_ET_TZ).replace(hour=0, minute=0, second=0, microsecond=0)
    return midnight_et - timedelta(days=ADD_COOLDOWN_DAYS - 1)


def _tickers_bought_since(cutoff: datetime, symbols: Optional[list] = None) -> set:
    """Symbols with a FILLED BUY order at Alpaca since `cutoff`.

    Reads broker order history rather than the trade journal — Alpaca is the source
    of truth and catches buys the journal missed. Fails open (empty set, logged):
    consistent with the daily-trade-limit guard, an API hiccup should not silently
    veto trading.
    """
    try:
        orders = alpaca_trading_client.get_orders(filter=GetOrdersRequest(
            status=QueryOrderStatus.CLOSED,
            side=OrderSide.BUY,
            after=cutoff,
            symbols=symbols,
            limit=500,
        ))
        return {o.symbol for o in orders if o.filled_at is not None}
    except APIError as e:
        logger.warning("Add-cooldown check failed: %s — proceeding without it.", e.message)
        return set()


def _filter_recent_buys(watchlist: list) -> list:
    """Drop tickers already bought within the add cooldown BEFORE any analysis.

    Saves the full analyst-team LLM cost for names the execute_trade cooldown guard
    would reject anyway. Trade-off (accepted): a position bought this morning gets no
    afternoon SELL/CRITICAL_RISK re-evaluation — its broker-side bracket still
    protects it.
    """
    bought = _tickers_bought_since(_add_cooldown_cutoff())
    if not bought:
        return watchlist
    skipped = [t for t in watchlist if t in bought]
    if skipped:
        logger.info(
            "Add cooldown (%d day(s)): skipping %s — already bought this window.",
            ADD_COOLDOWN_DAYS, ", ".join(skipped),
        )
    return [t for t in watchlist if t not in bought]


# --- Trade Execution Tool ---

@tool(show_result=True)
def execute_trade(ticker: str, action: str, quantity: int) -> str:
    """
    Execute a paper trade via Alpaca. Enforces safeguards before submitting:
      - Market must be open
      - SELL orders require an existing position (no short selling)
      - No second BUY of the same ticker within the add cooldown (1 ET trading day)
      - No single position may exceed 15% of total equity
      - No sector may exceed 30% of total equity (BUY quantity is reduced to fit
        the remaining sector room, or skipped when there is none)
      - Maximum 10 trades per day

    Call this tool ONLY for BUY or SELL actions. Do NOT call for HOLD.

    Args:
        ticker (str): The stock symbol (e.g., 'AAPL').
        action (str): 'BUY' or 'SELL'.
        quantity (int): The number of shares to trade.
    Returns:
        str: A pipe-delimited result string containing execution_status, order_id,
             filled_qty, filled_price, and execution_note.
    """
    action = action.upper().strip()

    # --- Guard: only BUY or SELL ---
    if action not in ("BUY", "SELL"):
        return "execution_status: skipped | execution_note: HOLD actions do not require execution."

    # --- Guard: market must be open ---
    clock = alpaca_trading_client.get_clock()
    if not clock.is_open:
        return "execution_status: skipped | execution_note: Market is currently closed. Order not submitted."

    # --- Guard: daily trade count ---
    today_start = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    try:
        orders_request = GetOrdersRequest(
            status=QueryOrderStatus.CLOSED,
            after=today_start,
            limit=MAX_DAILY_TRADES + 1
        )
        today_orders = alpaca_trading_client.get_orders(filter=orders_request)
        filled_today = [o for o in today_orders if o.filled_at is not None]
        if len(filled_today) >= MAX_DAILY_TRADES:
            return (
                f"execution_status: skipped | "
                f"execution_note: Daily trade limit reached ({MAX_DAILY_TRADES} trades today). Order not submitted."
            )
    except APIError as e:
        logger.warning("Failed to check daily trade count: %s — proceeding with order.", e.message)

    # --- SELL guards ---
    if action == "SELL":
        positions = alpaca_trading_client.get_all_positions()
        held = {p.symbol: float(p.qty) for p in positions}
        if ticker not in held:
            return (
                f"execution_status: skipped | "
                f"execution_note: SELL signal for {ticker} but position not held. Informational only — no short selling."
            )
        # Cap quantity to actual held shares
        held_qty = int(held[ticker])
        if quantity > held_qty:
            logger.info("Requested SELL qty %d exceeds held %d for %s — capping.", quantity, held_qty, ticker)
            quantity = held_qty

    # --- BUY guard: same-ticker add cooldown ---
    if action == "BUY":
        cutoff = _add_cooldown_cutoff()
        if ticker in _tickers_bought_since(cutoff, symbols=[ticker]):
            return (
                f"execution_status: skipped | "
                f"execution_note: BUY for {ticker} skipped — already bought within the add "
                f"cooldown ({ADD_COOLDOWN_DAYS} trading day(s) between adds). Prevents "
                f"intraday pyramiding and stop-out re-entry churn."
            )

    # --- BUY guard: max position size ---
    if action == "BUY":
        try:
            account = alpaca_trading_client.get_account()
            equity = float(account.equity)
            max_position_value = equity * MAX_POSITION_PCT

            existing_value = 0.0
            try:
                pos = alpaca_trading_client.get_open_position(ticker)
                existing_value = abs(float(pos.market_value))
            except APIError:
                pass  # No existing position — that's fine

            if existing_value >= max_position_value:
                return (
                    f"execution_status: skipped | "
                    f"execution_note: Position in {ticker} already at max allocation "
                    f"({MAX_POSITION_PCT*100:.0f}% of equity = ${max_position_value:,.0f}). "
                    f"No additional shares purchased."
                )
        except APIError as e:
            logger.warning("Failed to check position size for %s: %s — proceeding.", ticker, e.message)

    # --- BUY guard: sector concentration cap (backstop — sizing already caps) ---
    # calculate_position_size applies the same cap, but this also covers run_single()
    # and any path where the agent picks a quantity itself. Mirrors the SELL-qty
    # behavior: reduce to what fits rather than rejecting outright.
    if action == "BUY":
        try:
            sector = _sector_of(ticker)
            if sector:
                account = alpaca_trading_client.get_account()
                equity = float(account.equity)
                sector_value = _sector_exposures(
                    alpaca_trading_client.get_all_positions()
                ).get(sector, 0.0)
                sector_room = equity * MAX_SECTOR_PCT - sector_value
                ref_price = _latest_price(ticker)
                if ref_price and ref_price > 0:
                    max_shares = int(sector_room / ref_price) if sector_room > 0 else 0
                    if max_shares <= 0:
                        return (
                            f"execution_status: skipped | "
                            f"execution_note: BUY for {ticker} skipped — {sector} positions "
                            f"already total ${sector_value:,.0f}, at/above the "
                            f"{MAX_SECTOR_PCT*100:.0f}% sector cap "
                            f"(${equity * MAX_SECTOR_PCT:,.0f} of ${equity:,.0f} equity). "
                            f"Correlated names in one sector stop out together."
                        )
                    if quantity > max_shares:
                        logger.info(
                            "Sector cap: reducing %s BUY from %d to %d shares — %s at "
                            "$%.0f of the %.0f%% cap.",
                            ticker, quantity, max_shares, sector, sector_value,
                            MAX_SECTOR_PCT * 100,
                        )
                        quantity = max_shares
        except APIError as e:
            logger.warning("Sector cap check failed for %s: %s — proceeding.", ticker, e.message)
        except Exception as e:
            logger.warning("Sector cap check failed for %s: %s — proceeding.", ticker, e)

    # --- Submit order ---
    try:
        if action == "BUY":
            # Attach a broker-side OCO exit bracket: a volatility-adjusted stop-loss (the
            # same bounded ATR distance the position was sized for, 5–15% of price) and a
            # take-profit 30% above the entry. Since this is a market entry, the leg prices
            # are derived from the latest trade price (a few cents of slippage vs. the actual
            # fill is expected). GTC so the legs persist across sessions and protect 24/7.
            ref_price = _latest_price(ticker)
            if ref_price is None or ref_price <= 0:
                return (
                    f"execution_status: skipped | "
                    f"execution_note: Could not fetch a reference price for {ticker} to set "
                    f"the stop-loss/take-profit bracket. Order not submitted."
                )
            stop_pct, stop_basis, _ = _entry_stop_pct(ticker, ref_price)
            stop_price = round(ref_price * (1 - stop_pct), 2)
            limit_price = round(ref_price * (1 + TAKE_PROFIT_BRACKET_PCT), 2)

            order_request = MarketOrderRequest(
                symbol=ticker,
                qty=quantity,
                side=OrderSide.BUY,
                time_in_force=TimeInForce.GTC,
                order_class=OrderClass.BRACKET,
                take_profit=TakeProfitRequest(limit_price=limit_price),
                stop_loss=StopLossRequest(stop_price=stop_price),
            )
            order = alpaca_trading_client.submit_order(order_request)
            # Poll for the actual fill — the submit response reports PENDING_NEW, and
            # the journal needs a real fill price to open the position record.
            order = _wait_for_fill(order)

            logger.info(
                "Bracket BUY submitted: %d shares of %s — entry ref $%.2f, stop $%.2f (-%.1f%%, %s), "
                "take-profit $%.2f (+%.0f%%), order_id: %s, status: %s, filled: %s @ %s",
                quantity, ticker, ref_price, stop_price, stop_pct * 100, stop_basis,
                limit_price, TAKE_PROFIT_BRACKET_PCT * 100, order.id, order.status,
                order.filled_qty or 0, order.filled_avg_price or "pending"
            )

            return (
                f"execution_status: executed | "
                f"order_id: {order.id} | "
                f"status: {order.status} | "
                f"filled_qty: {order.filled_qty or 'pending'} | "
                f"filled_price: {order.filled_avg_price or 'pending'} | "
                f"execution_note: BUY bracket for {quantity} shares of {ticker} submitted — "
                f"stop-loss ${stop_price:.2f} (-{stop_pct*100:.1f}%, {stop_basis}), "
                f"take-profit ${limit_price:.2f} (+{TAKE_PROFIT_BRACKET_PCT*100:.0f}%) "
                f"off ${ref_price:.2f} reference."
            )

        # SELL — the position's shares are reserved by the bracket's open exit legs
        # (qty_available), so a SELL submitted while they're open is rejected. Cancel
        # them first (either OCO leg cancels its sibling), then sell at market.
        if not _cancel_open_orders(ticker):
            return (
                f"execution_status: failed | "
                f"execution_note: Could not cancel open exit orders for {ticker} — "
                f"shares still reserved at the broker. SELL not submitted; the "
                f"existing bracket stop-loss/take-profit remain in force."
            )

        order_request = MarketOrderRequest(
            symbol=ticker,
            qty=quantity,
            side=OrderSide.SELL,
            time_in_force=TimeInForce.DAY
        )
        order = alpaca_trading_client.submit_order(order_request)
        order = _wait_for_fill(order)

        logger.info(
            "Order submitted: %s %d shares of %s — order_id: %s, status: %s, filled: %s @ %s",
            action, quantity, ticker, order.id, order.status,
            order.filled_qty or 0, order.filled_avg_price or "pending"
        )

        # Partial SELLs leave shares behind with no exits (the bracket was canceled
        # above) — re-attach an OCO stop-loss/take-profit to whatever remains.
        rearm_note = _rearm_exit_bracket(ticker)

        return (
            f"execution_status: executed | "
            f"order_id: {order.id} | "
            f"status: {order.status} | "
            f"filled_qty: {order.filled_qty or 'pending'} | "
            f"filled_price: {order.filled_avg_price or 'pending'} | "
            f"execution_note: {action} order for {quantity} shares of {ticker} submitted; {rearm_note}."
        )
    except APIError as e:
        logger.error("Order execution failed for %s %d %s: %s", action, quantity, ticker, e.message)
        return (
            f"execution_status: failed | "
            f"execution_note: Alpaca API error — {e.message} (status: {e.status_code})"
        )
    except Exception as e:
        logger.error("Unexpected error executing order for %s: %s", ticker, e)
        return f"execution_status: failed | execution_note: Unexpected error — {str(e)}"


# --- Trade Journal Signal Attribution Tool ---

@tool(show_result=True)
def log_trade_signals(
    ticker: str,
    # Decision synthesis
    conviction_score: Optional[float] = None,
    # Technical — core signals
    overall_signal: Optional[str] = None,
    signal_confidence: Optional[str] = None,
    rsi_value: Optional[float] = None,
    rsi_signal: Optional[str] = None,
    momentum_pct: Optional[float] = None,
    macd_crossover: Optional[str] = None,
    adx_value: Optional[float] = None,
    bb_squeeze: Optional[bool] = None,
    reversal_alert: Optional[str] = None,
    technical_price: Optional[float] = None,
    # Fundamental
    fundamental_score: Optional[int] = None,
    fundamental_key_metric: Optional[str] = None,
    # News
    news_sentiment: Optional[str] = None,
    critical_risk: Optional[bool] = None,
    news_summary: Optional[str] = None,
) -> str:
    """
    Log signal attribution data for the most recent trade decision on this ticker.
    Call this AFTER save_recommendation to attach signal data for performance analysis.
    All fields except ticker are optional — pass None for any value not available.

    Args:
        ticker: The stock ticker this signal data belongs to (required).
        conviction_score: The 0–100 conviction score computed in Phase 3 that drove the action.
        overall_signal: Technical overall signal (Bullish/Bearish/Neutral).
        signal_confidence: Signal confidence derived from ADX (High/Moderate/Low).
        rsi_value: RSI-14 numeric value.
        rsi_signal: RSI interpretation (Oversold/Overbought/Neutral).
        momentum_pct: 10-day ROC percentage.
        macd_crossover: MACD crossover status (Bullish/Bearish/None).
        adx_value: ADX numeric value.
        bb_squeeze: True if a Bollinger Band squeeze is active.
        reversal_alert: Reversal alert (Potential Bearish Reversal/Potential Bullish Reversal/None).
        technical_price: Price from the Technical Analyst report.
        fundamental_score: Fundamental score integer (1-10).
        fundamental_key_metric: Key metric driving the fundamental score.
        news_sentiment: News sentiment (Positive/Negative/Neutral/Mixed).
        critical_risk: True if CRITICAL_RISK: YES was flagged by the news analyst.
        news_summary: Brief news summary from the Market News Analyst.
    Returns:
        str: Confirmation that signals were logged.
    """
    if not JOURNAL_ENABLED:
        return "Trade journal not available — signals not logged."

    try:
        initialize_db()

        decision = (TradeDecision
                    .select()
                    .where(TradeDecision.ticker == ticker)
                    .order_by(TradeDecision.timestamp.desc())
                    .first())

        if not decision:
            return f"No trade decision found for {ticker} — signals not logged."

        SignalSnapshot.create(
            decision=decision,
            conviction_score=conviction_score,
            overall_signal=overall_signal,
            signal_confidence=signal_confidence,
            rsi_value=rsi_value,
            rsi_signal=rsi_signal,
            momentum_pct=momentum_pct,
            macd_crossover=macd_crossover,
            adx_value=adx_value,
            bb_squeeze=bb_squeeze,
            reversal_alert=reversal_alert,
            technical_price=technical_price,
            fundamental_score=fundamental_score,
            fundamental_key_metric=fundamental_key_metric,
            news_sentiment=news_sentiment,
            critical_risk=critical_risk,
            news_summary=news_summary,
        )

        return f"Signal attribution logged for {ticker} (decision #{decision.id})."

    except Exception as e:
        logger.error("Failed to log signals for %s: %s", ticker, e)
        return f"Failed to log signals: {str(e)}"


# --- Exit Management (mechanical, runs outside the agent flow) ---

def _latest_price(ticker: str) -> Optional[float]:
    """Return the latest trade price for a ticker, or None if unavailable.

    Used to set bracket leg prices for a market BUY (the actual fill is unknown at
    submission time). Uses the IEX feed for free-tier compatibility.
    """
    try:
        req = StockLatestTradeRequest(symbol_or_symbols=ticker, feed=DataFeed.IEX)
        trade = alpaca_data_client.get_stock_latest_trade(req)
        price = float(trade[ticker].price)
        return price if price > 0 else None
    except Exception as e:
        logger.warning("Latest-price fetch failed for %s: %s", ticker, e)
        return None


def _wait_for_fill(order, timeout_s: float = 12.0, poll_s: float = 1.5):
    """Poll an order until it reports a fill price, a terminal state, or timeout.

    A market order's submit response almost never contains the fill (status
    PENDING_NEW). The journal only creates/closes positions when a real fill price
    is saved, so returning 'pending' silently breaks P&L tracking and exit
    reconciliation downstream. Returns the freshest order object either way.
    """
    deadline = time.monotonic() + timeout_s
    while not order.filled_avg_price and time.monotonic() < deadline:
        status = str(order.status).lower()
        if any(s in status for s in ("canceled", "rejected", "expired")):
            break
        time.sleep(poll_s)
        try:
            order = alpaca_trading_client.get_order_by_id(order.id)
        except APIError as e:
            logger.warning("Fill poll failed for order %s: %s", order.id, e.message)
            break
    return order


def _cancel_open_orders(ticker: str, timeout_s: float = 10.0, poll_s: float = 1.0) -> bool:
    """Cancel all open orders for a ticker and wait until none remain.

    Bracket exit legs hold the position's shares at Alpaca (qty_available), so a
    SELL submitted while they are open is rejected for insufficient quantity.
    Canceling either OCO leg cancels its sibling. Returns True once the ticker
    has no open orders.
    """
    try:
        open_orders = alpaca_trading_client.get_orders(filter=GetOrdersRequest(
            status=QueryOrderStatus.OPEN, symbols=[ticker]))
    except APIError as e:
        logger.error("Failed to list open orders for %s: %s", ticker, e.message)
        return False
    if not open_orders:
        return True

    for oo in open_orders:
        try:
            alpaca_trading_client.cancel_order_by_id(oo.id)
        except APIError as e:
            # The OCO sibling may already be gone after the first cancellation.
            logger.info("Cancel request for %s order %s: %s", ticker, oo.id, e.message)

    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            remaining = alpaca_trading_client.get_orders(filter=GetOrdersRequest(
                status=QueryOrderStatus.OPEN, symbols=[ticker]))
        except APIError as e:
            logger.error("Failed to re-check open orders for %s: %s", ticker, e.message)
            return False
        if not remaining:
            logger.info("All open orders for %s canceled — shares released.", ticker)
            return True
        time.sleep(poll_s)

    logger.error("Open orders for %s still pending cancellation after %.0fs.", ticker, timeout_s)
    return False


def _submit_oco_exit(ticker: str, qty: int, stop_price: float, limit_price: float):
    """Submit an OCO stop-loss/take-profit pair on held shares.

    Returns the order, or None on rejection (caller decides how to restore protection).
    """
    try:
        oco = alpaca_trading_client.submit_order(LimitOrderRequest(
            symbol=ticker,
            qty=qty,
            side=OrderSide.SELL,
            time_in_force=TimeInForce.GTC,
            order_class=OrderClass.OCO,
            take_profit=TakeProfitRequest(limit_price=limit_price),
            stop_loss=StopLossRequest(stop_price=stop_price),
        ))
        return oco
    except APIError as e:
        logger.error("OCO submit failed for %d %s (stop $%.2f / take-profit $%.2f): %s",
                     qty, ticker, stop_price, limit_price, e.message)
        return None


def _rearm_exit_bracket(ticker: str) -> str:
    """Re-attach an OCO stop-loss/take-profit to shares remaining after a partial SELL.

    Selling requires canceling the original bracket legs, which strips protection from
    ALL shares — not just the ones sold. This re-arms the remainder. Leg prices are
    derived from the latest trade price (not the original entry): after a losing trim
    the entry-based stop can sit above the market, which Alpaca rejects, so 'protect
    from here' is the shape that is always valid. Returns a note for the execution report.
    """
    try:
        pos = alpaca_trading_client.get_open_position(ticker)
        remaining = int(float(pos.qty_available if pos.qty_available is not None else pos.qty))
    except APIError:
        return "position fully closed — no exit bracket needed"
    if remaining <= 0:
        return "position fully closed — no exit bracket needed"

    ref_price = _latest_price(ticker)
    if ref_price is None or ref_price <= 0:
        logger.error("Cannot re-arm exits for %s: no reference price.", ticker)
        return (f"WARNING: {remaining} remaining share(s) have NO exit orders — "
                f"could not fetch a reference price to re-arm the bracket")

    stop_pct, _, _ = _entry_stop_pct(ticker, ref_price)
    stop_price = round(ref_price * (1 - stop_pct), 2)
    limit_price = round(ref_price * (1 + TAKE_PROFIT_BRACKET_PCT), 2)
    oco = _submit_oco_exit(ticker, remaining, stop_price, limit_price)
    if oco is None:
        return (f"WARNING: {remaining} remaining share(s) have NO exit orders — "
                f"re-arm failed")
    logger.info(
        "Re-armed OCO exits on %d remaining %s: stop $%.2f / take-profit $%.2f (order %s).",
        remaining, ticker, stop_price, limit_price, oco.id)
    return (f"re-armed stop ${stop_price:.2f} / take-profit ${limit_price:.2f} "
            f"on {remaining} remaining share(s)")


def _get_atr(ticker: str, period: int = ATR_PERIOD) -> Optional[float]:
    """Return the latest ATR (Average True Range) for a ticker, or None if unavailable.

    ATR measures recent price volatility in dollar terms. It is used to scale stop
    distances to each stock's character rather than applying a flat percentage to all.
    """
    try:
        end = datetime.now(timezone.utc)
        # ~4× the period in calendar days gives enough trading bars for the EMA warm-up.
        start = end - timedelta(days=period * 4 + 15)
        bars = alpaca_data_client.get_stock_bars(StockBarsRequest(
            symbol_or_symbols=[ticker], timeframe=TimeFrame.Day,
            start=start, end=end, adjustment='split', feed=DataFeed.IEX))
        df = bars.df
        if df is None or df.empty:
            return None
        df = df.loc[ticker]
        atr_series = ta.atr(df['high'], df['low'], df['close'], length=period)
        if atr_series is None:
            return None
        atr_series = atr_series.dropna()
        if atr_series.empty:
            return None
        atr = float(atr_series.iloc[-1])
        return atr if atr > 0 else None
    except Exception as e:
        logger.warning("ATR computation failed for %s: %s — falling back to fixed-%% stops.", ticker, e)
        return None


def _bounded_stop_pct(atr: float, price: float, multiplier: float) -> float:
    """Stop distance as a fraction of price: multiplier × ATR/price, clamped to bounds.

    Shared by the exit manager (to place stops) and position sizing (to size off the
    same stop), so the two never disagree about how far away the stop sits.
    """
    raw = multiplier * (atr / price)
    return min(max(raw, ATR_STOP_MIN_PCT), ATR_STOP_MAX_PCT)


def _entry_stop_pct(ticker: str, price: float):
    """Bounded ATR-based stop distance (as a fraction of price) for a fresh entry.

    Single source of truth for the entry stop: `calculate_position_size` sizes the
    position off this distance and `execute_trade` places the broker-side stop-loss leg
    at the same distance, so the risk the position is SIZED for and the stop actually
    PLACED can never disagree. Adapts to each name's volatility — a high-momentum mover
    whose daily range exceeds 5% gets a wider stop (up to 15%) rather than being shaken
    out by ordinary noise; quiet names get a tighter one (floor 5%). Falls back to the
    fixed STOP_LOSS_PCT when ATR is unavailable.

    Returns (stop_pct, basis_text, atr) — atr is None when it could not be computed.
    """
    atr = _get_atr(ticker)
    if atr is not None:
        return _bounded_stop_pct(atr, price, ATR_STOP_MULT), f"ATR ${atr:.2f} x {ATR_STOP_MULT}", atr
    return STOP_LOSS_PCT, "fixed % (ATR unavailable)", None


def _update_high_water_mark(ticker: str, entry_price: float, current_price: float) -> float:
    """Return the position's high-water mark and persist it to the open journal lots.

    The HWM is the highest daily high since the oldest open lot's entry date (plus the
    entry and current prices as floors). Persisting it on open_positions.high_water_mark
    makes the trail survive restarts and price spikes between runs. When the journal has
    no lot for the ticker (journaling gap), the HWM degrades to the highest directly
    observed price — trailing still works, just without inter-run memory.

    Note: the entry-day bar's high can pre-date the actual fill (a morning spike before a
    2pm entry), which can only make the trail slightly tighter — never looser.
    """
    hwm = max(entry_price, current_price)
    lots = []
    entry_date = None
    if JOURNAL_ENABLED:
        try:
            initialize_db()
            lots = list(OpenPosition.select().where(
                (OpenPosition.ticker == ticker) & (OpenPosition.status == 'open')))
            for lot in lots:
                if lot.high_water_mark:
                    hwm = max(hwm, float(lot.high_water_mark))
                ed = lot.entry_date
                if isinstance(ed, str):
                    try:
                        ed = datetime.fromisoformat(ed)
                    except ValueError:
                        ed = None
                if ed is not None and (entry_date is None or ed < entry_date):
                    entry_date = ed
        except Exception as e:
            logger.warning("HWM journal lookup failed for %s: %s — using observed prices.", ticker, e)

    if entry_date is not None:
        try:
            start = entry_date if entry_date.tzinfo else entry_date.replace(tzinfo=timezone.utc)
            bars = alpaca_data_client.get_stock_bars(StockBarsRequest(
                symbol_or_symbols=[ticker], timeframe=TimeFrame.Day,
                start=start, end=datetime.now(timezone.utc),
                adjustment='split', feed=DataFeed.IEX))
            df = bars.df
            if df is not None and not df.empty:
                hwm = max(hwm, float(df.loc[ticker]['high'].max()))
        except Exception as e:
            logger.warning("HWM bars fetch failed for %s: %s — using observed prices.", ticker, e)

    if lots:
        try:
            OpenPosition.update(high_water_mark=hwm).where(
                (OpenPosition.ticker == ticker) & (OpenPosition.status == 'open')).execute()
        except Exception as e:
            logger.warning("HWM persist failed for %s: %s", ticker, e)
    return hwm


def manage_trailing_stops() -> int:
    """Ratchet broker-side stop-loss legs UP on winning positions (never down).

    The entry bracket's stop is set once at the bounded ATR distance below entry and
    never moves, so a position that runs +20% and reverses round-trips back to a full
    -1R loss. This pass converts those round-trips into breakeven-or-better exits:

      1. Track each position's high-water mark (highest daily high since entry,
         persisted in open_positions.high_water_mark between runs).
      2. Once the HWM is >= TRAIL_ARM_R stop-distances above entry (the position has
         been up >= 1R), ratchet the stop to max(entry, HWM - stop-distance) —
         breakeven first, then a bounded-ATR-width trail below the high.
      3. Stops only ever move up; the existing take-profit leg price is preserved.
      4. A position found with NO open exit orders gets its protection restored
         (at least a bounded-ATR stop below the current price).

    Deliberately conservative: this pass never initiates a market SELL. If price has
    already fallen back through the would-be trail level between runs, the existing
    stop stays in force rather than being jammed up against the market. Positions are
    only ratcheted when this runs (scan start / `python pm_agent.py trail`); between
    runs the last-set broker-side stop still protects 24/7.

    Returns the number of positions whose protection was moved or restored.
    """
    try:
        positions = alpaca_trading_client.get_all_positions()
    except APIError as e:
        logger.error("Trailing pass: could not list positions: %s", e.message)
        return 0
    if not positions:
        logger.info("Trailing pass: no open positions.")
        return 0

    moved = 0
    for pos in positions:
        ticker = pos.symbol
        try:
            qty = int(float(pos.qty))
        except (TypeError, ValueError):
            continue
        if qty <= 0:
            continue  # long-only system

        entry = float(pos.avg_entry_price)
        current = _latest_price(ticker) or float(pos.current_price or 0)
        if current <= 0:
            logger.warning("Trailing pass: no price for %s — skipping.", ticker)
            continue

        hwm = _update_high_water_mark(ticker, entry, current)
        stop_pct, stop_basis, _ = _entry_stop_pct(ticker, current)

        # Existing exit legs. A bracket/OCO stop sibling sits in HELD status and does
        # NOT appear in a QueryOrderStatus.OPEN listing (only the take-profit limit
        # does), so fetch ALL recent orders and keep the live ones client-side.
        try:
            all_orders = alpaca_trading_client.get_orders(filter=GetOrdersRequest(
                status=QueryOrderStatus.ALL, symbols=[ticker], limit=100))
        except APIError as e:
            logger.error("Trailing pass: could not list orders for %s: %s — skipping.",
                         ticker, e.message)
            continue
        LIVE = {"new", "accepted", "held", "partially_filled", "pending_new"}
        LIMBO = {"pending_cancel", "pending_replace"}
        live_sells, in_limbo = [], False
        for oo in all_orders:
            if not str(oo.side).lower().endswith("sell"):
                continue
            status = str(oo.status).lower().rsplit(".", 1)[-1]
            if status in LIMBO:
                in_limbo = True
            elif status in LIVE:
                live_sells.append(oo)
        if in_limbo:
            # A cancel/replace from a previous run hasn't settled (common after hours).
            # The OCO's fate is unknowable right now — touch nothing; the next pass
            # sees the settled state and restores protection if the legs died.
            logger.warning("Trailing pass: %s has orders in pending_cancel/replace — "
                           "skipping until they settle.", ticker)
            continue

        stop_leg = cur_limit = None
        for oo in live_sells:
            if oo.stop_price is not None:
                if stop_leg is None or float(oo.stop_price) > float(stop_leg.stop_price):
                    stop_leg = oo
            elif oo.limit_price is not None:
                cur_limit = float(oo.limit_price)
        cur_stop = float(stop_leg.stop_price) if stop_leg is not None else None

        desired = None
        reason = ""
        if hwm >= entry * (1 + TRAIL_ARM_R * stop_pct):
            trail = max(entry, hwm * (1 - stop_pct))
            if trail < current:
                desired = trail
                reason = ("breakeven" if trail == entry
                          else f"{stop_pct * 100:.1f}% below HWM ${hwm:.2f} ({stop_basis})")
            else:
                logger.info(
                    "Trailing pass: %s already fell through the would-be trail "
                    "($%.2f >= price $%.2f) — existing stop %s stays in force.",
                    ticker, trail, current,
                    f"${cur_stop:.2f}" if cur_stop else "None")
        if cur_stop is None:
            # No stop at the broker (legs canceled/expired?) — restore protection at
            # minimum 'a bounded-ATR stop below here', or the trail level if higher.
            desired = max(desired or 0.0, current * (1 - stop_pct))
            reason = reason or f"restored missing protection ({stop_basis})"

        if desired is None:
            continue
        desired = round(desired, 2)
        if cur_stop is not None and desired <= cur_stop + current * TRAIL_MIN_IMPROVEMENT_PCT:
            continue  # not a meaningful move up — skip the replace churn

        if stop_leg is not None:
            # Ratchet in place: replace the stop leg's price. The OCO linkage and the
            # take-profit leg are untouched, so there is no unprotected window — the
            # replace either succeeds or leaves the original stop in force.
            try:
                upd = alpaca_trading_client.replace_order_by_id(
                    stop_leg.id, ReplaceOrderRequest(stop_price=desired))
                moved += 1
                logger.info(
                    "Trailing pass: %s stop $%.2f -> $%.2f (%s; entry $%.2f, HWM $%.2f, "
                    "price $%.2f, order %s).",
                    ticker, cur_stop, desired, reason, entry, hwm, current, upd.id)
            except APIError as e:
                logger.error(
                    "Trailing pass: replace failed for %s stop leg ($%.2f -> $%.2f): %s "
                    "— original stop still in force.", ticker, cur_stop, desired, e.message)
            continue

        # No live stop protects the position. Stray sell orders (e.g. a lone take-profit)
        # reserve the shares and must be canceled before an OCO can be armed — a brief
        # unprotected window if this run dies in between; the next pass heals it.
        if live_sells and not _cancel_open_orders(ticker):
            logger.error("Trailing pass: could not release stray sell orders for %s — skipping.",
                         ticker)
            continue
        try:
            p2 = alpaca_trading_client.get_open_position(ticker)
            sellable = int(float(p2.qty_available if p2.qty_available is not None else p2.qty))
        except APIError:
            sellable = qty
        if sellable <= 0:
            logger.warning("Trailing pass: no sellable shares for %s — skipping.", ticker)
            continue

        limit_price = cur_limit or round(max(entry, current) * (1 + TAKE_PROFIT_BRACKET_PCT), 2)
        order = _submit_oco_exit(ticker, sellable, desired, limit_price)
        if order is None:
            logger.critical("Trailing pass: %s has NO exit orders — manual attention needed.",
                            ticker)
            continue

        moved += 1
        logger.info(
            "Trailing pass: %s stop None -> $%.2f (%s; entry $%.2f, HWM $%.2f, price $%.2f, "
            "take-profit $%.2f, order %s).",
            ticker, desired, reason, entry, hwm, current, limit_price, order.id)

    logger.info("Trailing pass complete: %d position(s) moved/restored.", moved)
    return moved


# --- Risk-based Position Sizing Tool (entry side) ---

@tool(show_result=True)
def calculate_position_size(ticker: str, conviction: float, price: float) -> dict:
    """
    Compute a risk-based BUY size (number of shares) using ATR volatility.

    The position is sized so that if an ATR-based stop-loss were hit, the loss equals a
    conviction-scaled fraction of equity (0.5% at conviction 62 -> 1.5% at conviction 100).
    Volatile names (wide ATR stop) get fewer shares, quiet names (tight stop) get more,
    for the same dollar risk per trade. The broker-side stop-loss leg attached at execution
    is placed at this same bounded ATR distance (both go through _entry_stop_pct), so the
    realized dollar risk matches the budget rather than being capped tighter by a flat stop.

    The result is capped at MAX_POSITION_PCT (15%) of equity — accounting for any existing
    position in the ticker — at available buying power, and at the MAX_SECTOR_PCT (30%)
    sector-concentration cap (the BUY may not push the combined value of all positions in
    the ticker's sector past 30% of equity; correlated names in one hot theme stop out
    together, so their risk adds up). Call this in Phase 3 for BUY actions only, after
    computing the conviction score. If 'shares' is 0, treat as HOLD.

    Args:
        ticker (str): Stock symbol.
        conviction (float): The 0-100 conviction score from Phase 3 (BUY value, >= 62).
        price (float): Current price — use the Technical Analyst's reported price.
    Returns:
        dict: 'shares' plus a full breakdown (atr, stop_pct, risk_pct, risk_budget,
              risk_per_share, capped_by, note) for inclusion in the thesis.
    """
    try:
        account = alpaca_trading_client.get_account()
        equity = float(account.equity)
        buying_power = float(account.buying_power)
    except Exception as e:
        return {"shares": 0, "note": f"Could not fetch account data: {e}"}

    if price <= 0 or equity <= 0:
        return {"shares": 0, "note": "Invalid price or equity — cannot size position."}

    # Conviction-scaled risk budget (clamp conviction to the 62-100 BUY band).
    c = max(BUY_CONVICTION_FLOOR, min(conviction, 100.0))
    risk_pct = (RISK_PER_TRADE_MIN
                + ((c - BUY_CONVICTION_FLOOR) / (100.0 - BUY_CONVICTION_FLOOR))
                * (RISK_PER_TRADE_MAX - RISK_PER_TRADE_MIN))
    risk_budget = equity * risk_pct

    # Stop distance for risk sizing — the SAME bounded ATR distance the broker-side
    # stop-loss leg will be placed at (see _entry_stop_pct / execute_trade), so sized
    # risk and placed stop agree.
    stop_pct, stop_basis, atr = _entry_stop_pct(ticker, price)
    risk_per_share = stop_pct * price

    shares_by_risk = risk_budget / risk_per_share if risk_per_share > 0 else 0.0

    # Cap 1: max 15% of equity, accounting for any existing position in this ticker.
    existing_value = 0.0
    try:
        pos = alpaca_trading_client.get_open_position(ticker)
        existing_value = abs(float(pos.market_value))
    except APIError:
        pass  # no existing position
    except Exception:
        pass
    remaining_position_room = max(0.0, equity * MAX_POSITION_PCT - existing_value)
    shares_by_position = remaining_position_room / price

    # Cap 2: available buying power.
    shares_by_bp = buying_power / price

    # Cap 3: sector concentration — this BUY may not push the combined value of the
    # ticker's sector past MAX_SECTOR_PCT of equity. Unknown sector or a failed
    # positions fetch → cap not applied (fail open, consistent with other guards).
    sector = _sector_of(ticker)
    sector_value = 0.0
    shares_by_sector = None
    if sector:
        try:
            positions = alpaca_trading_client.get_all_positions()
            sector_value = _sector_exposures(positions).get(sector, 0.0)
            sector_room = max(0.0, equity * MAX_SECTOR_PCT - sector_value)
            shares_by_sector = sector_room / price
        except Exception as e:
            logger.warning("Sector cap check failed for %s: %s — cap not applied.", ticker, e)
            shares_by_sector = None

    candidates = [
        (shares_by_risk, "risk_budget"),
        (shares_by_position, "max_position_15pct"),
        (shares_by_bp, "buying_power"),
    ]
    if shares_by_sector is not None:
        candidates.append((shares_by_sector, f"sector_cap_{MAX_SECTOR_PCT*100:.0f}pct"))
    raw_shares, capped_by = min(candidates, key=lambda x: x[0])
    shares = int(raw_shares)  # floor to whole shares

    sector_note = ""
    if sector:
        sector_note = (
            f" Sector {sector}: ${sector_value:,.0f} held "
            f"({sector_value / equity * 100:.1f}% of equity, cap {MAX_SECTOR_PCT*100:.0f}%)."
        )

    return {
        "ticker": ticker,
        "shares": shares,
        "price": round(price, 2),
        "conviction": round(conviction, 1),
        "atr": round(atr, 2) if atr is not None else None,
        "stop_pct": round(stop_pct * 100, 1),
        "risk_pct": round(risk_pct * 100, 2),
        "risk_budget": round(risk_budget, 2),
        "risk_per_share": round(risk_per_share, 2),
        "capped_by": capped_by,
        "sector": sector,
        "note": (
            f"Risk {risk_pct * 100:.2f}% of ${equity:,.0f} equity = ${risk_budget:,.0f} budget; "
            f"stop {stop_pct * 100:.1f}% ({stop_basis}) = ${risk_per_share:.2f}/share risk; "
            f"-> {shares} shares (bound by {capped_by})." + sector_note
        ),
    }


# --- Broker-exit Reconciliation ---

def reconcile_broker_exits(lookback_days: int = RECONCILE_LOOKBACK_DAYS) -> int:
    """Sync broker-side bracket exit fills into the trade journal.

    Every BUY ships with an OCO stop-loss/take-profit bracket that lives at Alpaca. When
    one of those legs fills, this program usually isn't running, so the journal's FIFO
    position stays open and realized P&L never lands in the reports. This scans recent
    filled SELL orders and, for any not already journaled, records a SELL TradeDecision
    and closes the matching open position(s) via close_oldest_position().

    Idempotent: journaled exits are keyed by Alpaca order_id, so re-running is a no-op for
    already-synced fills. Only exits that match an open journal position are reconciled —
    entries are still journaled by the normal agent flow (save_recommendation), not here.

    Returns the number of exits reconciled.
    """
    if not JOURNAL_ENABLED:
        logger.info("Reconcile: trade journal disabled — nothing to do.")
        return 0

    try:
        initialize_db()
    except Exception as e:
        logger.error("Reconcile: DB init failed: %s — aborting.", e)
        return 0

    since = datetime.now(timezone.utc) - timedelta(days=lookback_days)
    try:
        orders = alpaca_trading_client.get_orders(filter=GetOrdersRequest(
            status=QueryOrderStatus.CLOSED,
            side=OrderSide.SELL,
            after=since,
            limit=500,
        ))
    except APIError as e:
        logger.error("Reconcile: failed to fetch orders: %s", e.message)
        return 0

    filled_sells = [
        o for o in orders
        if o.filled_at is not None and o.filled_qty and int(float(o.filled_qty)) > 0
    ]
    if not filled_sells:
        logger.info("Reconcile: no filled SELL orders in the last %d days.", lookback_days)
        return 0

    known_ids = {
        d.order_id for d in
        TradeDecision.select(TradeDecision.order_id).where(TradeDecision.order_id != "")
    }

    reconciled = 0
    for o in filled_sells:
        oid = str(o.id)
        if oid in known_ids:
            continue  # already journaled — agent SELL or a prior reconcile pass

        ticker = o.symbol
        qty = int(float(o.filled_qty))
        price = float(o.filled_avg_price) if o.filled_avg_price else None
        if price is None or qty <= 0:
            continue

        # Only reconcile exits that match an open journal position — otherwise there is
        # nothing to close (e.g. a SELL for a position the journal never tracked).
        open_lots = list(OpenPosition.select().where(
            (OpenPosition.ticker == ticker) & (OpenPosition.status == 'open')))
        open_qty = sum(lot.entry_qty for lot in open_lots)
        if open_qty <= 0:
            logger.info(
                "Reconcile: filled SELL %d %s @ $%.2f (order %s) has no open journal "
                "position — skipping.", qty, ticker, price, oid[:8])
            continue

        # Classify the exit from the order type for a readable journal note.
        otype = str(getattr(o, 'type', '') or '').lower()
        if 'stop' in otype:
            reason = "broker stop-loss"
        elif 'limit' in otype:
            reason = "broker take-profit"
        else:
            reason = "broker exit"

        close_qty = min(qty, int(open_qty))  # never close more than the journal holds

        acct_equity = acct_bp = acct_cash = None
        try:
            a = alpaca_trading_client.get_account()
            acct_equity, acct_bp, acct_cash = float(a.equity), float(a.buying_power), float(a.cash)
        except Exception:
            pass

        try:
            decision = TradeDecision.create(
                ticker=ticker,
                action="SELL",
                quantity=close_qty,
                execution_status="executed",
                order_id=oid,
                filled_price=price,
                filled_qty=close_qty,
                execution_note=(
                    f"Auto-reconciled {reason} — leg filled "
                    f"{o.filled_at:%Y-%m-%d %H:%M} UTC (not journaled live)."
                ),
                equity=acct_equity,
                buying_power=acct_bp,
                cash=acct_cash,
                thesis=(
                    f"Reconciled broker-side exit ({reason}). Sold {close_qty} share(s) "
                    f"of {ticker} @ ${price:.2f} from an OCO bracket leg."
                ),
            )
            close_oldest_position(ticker, price, close_qty, decision)
            if acct_equity is not None:
                EquitySnapshot.create(equity=acct_equity, cash=acct_cash, buying_power=acct_bp)
            reconciled += 1
            logger.info(
                "Reconciled exit: SELL %d %s @ $%.2f (%s, order %s).",
                close_qty, ticker, price, reason, oid[:8])
        except Exception as e:
            logger.error("Reconcile: failed to journal exit for %s (order %s): %s", ticker, oid[:8], e)

    logger.info("Reconcile complete: %d broker exit(s) synced to the journal.", reconciled)
    return reconciled


# --- Deterministic Decision Path ---
# The analysts' LLMs supply three judgments (fundamental score, news sentiment,
# critical risk). Everything after that — conviction math, the BUY/SELL/HOLD mapping,
# sizing, the order itself, and journaling — runs here in plain Python, in one call,
# so an LLM can no longer mis-add a score, invent a quantity, or execute a trade and
# then fail to journal it. The math lives in decision.py (pure, backtestable); this
# section wires it to live account data.

def _size_buy(ticker: str, conviction: float, price: float) -> dict:
    """ATR risk-based BUY size (thin seam over the sizing tool, patched in tests)."""
    return calculate_position_size.entrypoint(ticker, conviction=conviction, price=price)


def _risk_snapshot() -> dict:
    """Portfolio risk snapshot (thin seam over the risk tool, patched in tests)."""
    return get_portfolio_risk_assessment.entrypoint()


_EXECUTION_KEYS = ("execution_status", "order_id", "status", "filled_qty",
                   "filled_price", "execution_note")


def _parse_execution_result(result: str) -> dict:
    """Parse execute_trade's 'key: value | key: value' string into a dict.

    A segment that doesn't start with a known key (e.g. a broker error message that
    itself contains ' | ') is treated as a continuation of the previous value.
    """
    parsed: dict = {}
    last_key = None
    for part in result.split(" | "):
        key, sep, value = part.partition(": ")
        if sep and key.strip() in _EXECUTION_KEYS:
            last_key = key.strip()
            parsed[last_key] = value.strip()
        elif last_key:
            parsed[last_key] += " | " + part
    parsed.setdefault("execution_status", "failed")
    parsed.setdefault("execution_note", result)
    return parsed


def _run_execute(ticker: str, action: str, quantity: int) -> dict:
    """Submit the order through execute_trade (all safeguards) → parsed result dict."""
    return _parse_execution_result(execute_trade.entrypoint(ticker, action, quantity))


def _to_float(value) -> Optional[float]:
    """float(value), or None for '', 'pending', None, and anything non-numeric."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


@tool(show_result=True)
def decide_and_execute(
    ticker: str,
    fundamental_score: Optional[int],
    news_sentiment: str,
    critical_risk: bool,
    fundamental_key_metric: Optional[str] = None,
    news_summary: Optional[str] = None,
    critical_risk_detail: Optional[str] = None,
) -> dict:
    """
    REQUIRED FINAL STEP for every trade-analysis request. Call this exactly ONCE after
    all three analyst reports are in. Pass the analysts' findings; this tool then
    computes the conviction score, chooses BUY / SELL / HOLD, sizes the position,
    executes the trade (with every safeguard), and writes the trade journal.

    Do NOT compute a conviction score, pick an action, or choose a quantity yourself —
    report what this tool returns.

    Args:
        ticker (str): The stock symbol (e.g., 'AAPL').
        fundamental_score (int): The Fundamental Analyst's score, an integer 1–10.
            Pass 0 ONLY if the analyst could not produce a score. A score is used
            only if the Fundamental Analyst actually retrieved data this run; the
            result's 'fundamental_data' field says whether it did.
        news_sentiment (str): The Market News Analyst's SENTIMENT — exactly one of
            'Positive', 'Mixed', 'Neutral', 'Negative'.
        critical_risk (bool): True if the Market News Analyst reported CRITICAL_RISK: YES.
        fundamental_key_metric (str): The key metric driving the fundamental score.
        news_summary (str): The Market News Analyst's NEWS_SUMMARY.
        critical_risk_detail (str): The CRITICAL_RISK_DETAIL text when critical_risk is True.
    Returns:
        dict: The decision and its outcome — action, quantity, conviction and its
              breakdown, execution_status, order_id, filled_qty, filled_price,
              execution_note, risk_flags, and the journaled thesis. If 'error' is
              present, nothing was traded or journaled: fix the argument and call again.
    """
    ticker = (ticker or "").upper().strip()
    if not ticker:
        return {"error": "ticker is required."}
    try:
        sentiment = normalize_sentiment(news_sentiment)
    except ValueError as e:
        return {"error": str(e)}
    if fundamental_score is not None:
        try:
            fundamental_score = int(fundamental_score)
        except (TypeError, ValueError):
            return {"error": f"fundamental_score must be an integer 1-10 — got {fundamental_score!r}"}
        if fundamental_score == 0:
            # 0 is the "analyst produced no score" sentinel (the tool schema types this
            # argument as a required number, so the model can't reliably send null).
            fundamental_score = None
        elif not 1 <= fundamental_score <= 10:
            return {"error": f"fundamental_score must be an integer 1-10 — got {fundamental_score}"}
    critical_risk = bool(critical_risk)

    # --- Fundamental evidence check ---
    # The score is an LLM judgment worth up to 40 conviction points. Accept it only if
    # code saw the Fundamental Analyst actually retrieve valuation/financials data for
    # this ticker this run — otherwise it may have been written from memory (Yahoo
    # outage, or the tools were never called). A discarded score is treated exactly like
    # a missing one: conviction can't be scored, so the action falls to HOLD (a
    # critical-risk SELL of a held position still goes through; it needs no score).
    reported_fundamental_score = fundamental_score
    fundamental_data = fundamental_data_status(ticker)
    fundamental_discarded = fundamental_score is not None and not fundamental_data["ok"]
    if fundamental_discarded:
        logger.warning(
            "Discarding fundamental score %d for %s — %s.",
            fundamental_score, ticker, fundamental_data["note"],
        )
        fundamental_score = None

    # --- News evidence check ---
    # Sentiment moves conviction by up to 15 points either way. If no news source
    # returned a single article for this ticker this run, a non-Neutral sentiment has
    # nothing behind it, so it is neutralized (0 points) rather than trusted.
    # critical_risk is deliberately NOT gated: it can only trim a held position, and
    # wrongly ignoring a real fraud/bankruptcy flag costs more than a wrong trim.
    reported_sentiment = sentiment
    news_data = news_data_status(ticker)
    news_discarded = sentiment != "Neutral" and not news_data["ok"]
    if news_discarded:
        logger.warning(
            "Neutralizing %s news sentiment for %s — %s.",
            sentiment, ticker, news_data["note"],
        )
        sentiment = "Neutral"

    # --- Inputs gathered by code, not the LLM ---
    try:
        tech = latest_technicals(ticker)
    except Exception as e:
        logger.error("Technical indicators unavailable for %s: %s", ticker, e)
        tech = None

    held_qty = None
    try:
        held_qty = {
            p.symbol: float(p.qty) for p in alpaca_trading_client.get_all_positions()
        }.get(ticker, 0.0)
    except Exception as e:
        logger.error("Could not fetch positions for %s decision: %s", ticker, e)
    held = bool(held_qty and held_qty > 0)

    risk = _risk_snapshot()
    risk_flags = [f for f in risk.get("risk_flags", []) if not f.startswith("NO RISK FLAGS")]

    # --- Conviction + action ---
    conviction = None
    if tech is not None and fundamental_score is not None:
        try:
            conviction = compute_conviction(
                bullish_votes=tech.bullish_votes,
                signal_confidence=tech.signal_confidence,
                fundamental_score=fundamental_score,
                news_sentiment=sentiment,
                reversal_alert=tech.reversal_alert,
                rsi_divergence=tech.rsi_divergence,
                macd_divergence=tech.macd_divergence,
                obv_divergence=tech.obv_divergence,
            )
        except ValueError as e:
            # Malformed technical data must not become a trade — falls through to HOLD.
            logger.error("Conviction could not be scored for %s: %s", ticker, e)
    score = conviction.score if conviction else None

    if held_qty is None:
        # Without knowing what we hold, neither the add-hysteresis nor a SELL is safe.
        action, reason = "HOLD", "account positions unavailable — no action taken"
    else:
        action, reason = decide_action(score, held, critical_risk)

    # --- Size ---
    quantity = 0
    sizing_note = ""
    if action == "BUY":
        sizing = _size_buy(ticker, score, tech.price)
        quantity = int(sizing.get("shares") or 0)
        sizing_note = sizing.get("note", "")
        multiplier, cuts = risk_size_multiplier(ticker, sizing.get("sector"), risk)
        if cuts and quantity > 0:
            reduced = int(quantity * multiplier)
            sizing_note += (
                f" Risk-flag cut ×{multiplier:g} ({'; '.join(cuts)}): "
                f"{quantity} -> {reduced} shares."
            )
            quantity = reduced
        if quantity <= 0:
            action, reason = "HOLD", f"{reason}, but sizing returned 0 shares"
    elif action == "SELL":
        quantity = sell_quantity(held_qty)
        sizing_note = (
            f"Selling {quantity} of {held_qty:g} held shares "
            f"({SELL_FRACTION * 100:.0f}% trim)."
        )
        if quantity <= 0:
            action, reason = "HOLD", f"{reason}, but less than one whole share is held"

    # --- Execute ---
    if action in ("BUY", "SELL"):
        execution = _run_execute(ticker, action, quantity)
    else:
        execution = {"execution_status": "hold", "execution_note": ""}
    status = execution.get("execution_status", "failed")
    order_id = execution.get("order_id", "")
    filled_price = _to_float(execution.get("filled_price"))
    filled_qty = _to_float(execution.get("filled_qty"))
    # execute_trade may trim the quantity (sector cap, held-share cap), so journal
    # what actually filled when the broker has told us.
    journal_qty = int(filled_qty) if status == "executed" and filled_qty else quantity

    # --- Thesis (assembled from the computed values) ---
    parts = []
    if critical_risk:
        parts.append(f"CRITICAL RISK: {critical_risk_detail or 'flagged by the Market News Analyst'}.")
    if conviction:
        parts.append(f"{conviction.formula()} -> {action} ({reason}).")
    else:
        parts.append(f"Conviction not scored -> {action} ({reason}).")
    if tech is not None:
        parts.append(
            f"Technical: {tech.overall_signal}, {tech.bullish_votes} of 8 bullish, "
            f"confidence {tech.signal_confidence} (ADX {tech.adx_value:.1f}), "
            f"price ${tech.price:.2f}"
            + ("; BB squeeze — breakout alert." if tech.bb_squeeze else ".")
        )
        if tech.reversal_alert == "None":
            parts.append("No reversal signals — trend intact.")
        else:
            parts.append(f"{tech.reversal_alert}: {tech.reversal_factors}.")
    else:
        parts.append("Technical indicators unavailable.")
    if fundamental_score is not None:
        parts.append(
            f"Fundamental score {fundamental_score}/10"
            + (f" — {fundamental_key_metric.rstrip('. ')}." if fundamental_key_metric else ".")
        )
    elif fundamental_discarded:
        parts.append(
            f"Fundamental score {reported_fundamental_score}/10 DISCARDED — "
            f"{fundamental_data['note']}, so the score is not backed by data."
        )
    else:
        parts.append("Fundamental score unavailable.")
    if news_discarded:
        parts.append(
            f"News sentiment {reported_sentiment} DISCARDED — {news_data['note']}; "
            f"scored as Neutral."
        )
    else:
        parts.append(f"News {sentiment}" + (f" — {news_summary}" if news_summary else "."))
    if held_qty is None:
        parts.append("Position: unknown (positions unavailable).")
    elif held:
        parts.append(f"Position: holding {held_qty:g} shares.")
    else:
        parts.append("Position: not held.")
    if sizing_note:
        parts.append(f"Sizing: {sizing_note}")
    if status == "hold":
        parts.append("Execution: none (HOLD).")
    else:
        parts.append(
            f"Execution: {status}"
            + (f" — order {order_id}" if order_id else "")
            + (f", filled {journal_qty} @ ${filled_price:.2f}" if filled_price else "")
            + f". {execution.get('execution_note', '')}"
        )
    if risk_flags:
        parts.append("Portfolio risk flags: " + "; ".join(risk_flags) + ".")
    else:
        parts.append("No portfolio risk flags.")
    thesis = " ".join(p.strip() for p in parts if p)

    # --- Journal (same call as the decision, so an executed trade is always recorded) ---
    save_recommendation.entrypoint(
        ticker=ticker,
        action=action,
        quantity=journal_qty,
        thesis=thesis,
        in_portfolio=held,
        execution_status=status,
        order_id=order_id,
        filled_price="" if filled_price is None else str(filled_price),
        execution_note=execution.get("execution_note", ""),
    )
    log_trade_signals.entrypoint(
        ticker=ticker,
        conviction_score=score,
        overall_signal=tech.overall_signal if tech else None,
        signal_confidence=tech.signal_confidence if tech else None,
        rsi_value=tech.rsi_value if tech else None,
        rsi_signal=tech.rsi_signal if tech else None,
        momentum_pct=tech.momentum_pct if tech else None,
        macd_crossover=tech.macd_crossover if tech else None,
        adx_value=tech.adx_value if tech else None,
        bb_squeeze=tech.bb_squeeze if tech else None,
        reversal_alert=tech.reversal_alert if tech else None,
        technical_price=tech.price if tech else None,
        fundamental_score=fundamental_score,
        fundamental_key_metric=(
            f"DISCARDED score {reported_fundamental_score} ({fundamental_data['note']})"
            + (f": {fundamental_key_metric}" if fundamental_key_metric else "")
            if fundamental_discarded else (fundamental_key_metric or None)
        ),
        news_sentiment=sentiment,
        critical_risk=critical_risk,
        news_summary=(
            f"DISCARDED sentiment {reported_sentiment} ({news_data['note']})"
            + (f": {news_summary}" if news_summary else "")
            if news_discarded else (news_summary or None)
        ),
    )

    logger.info(
        "Decision for %s: %s %d (conviction %s, status %s) — %s",
        ticker, action, journal_qty, score if score is not None else "n/a", status, reason,
    )

    return {
        "ticker": ticker,
        "action": action,
        "quantity": journal_qty,
        "reason": reason,
        "conviction": score,
        "conviction_breakdown": conviction.formula() if conviction else None,
        "fundamental_score_used": fundamental_score,
        "fundamental_data": fundamental_data["note"],
        "news_sentiment_used": sentiment,
        "news_data": news_data["note"],
        "held_before": held_qty,
        "execution_status": status,
        "order_id": order_id,
        "filled_qty": filled_qty,
        "filled_price": filled_price,
        "execution_note": execution.get("execution_note", ""),
        "sizing_note": sizing_note,
        "risk_flags": risk_flags,
        "thesis": thesis,
    }


# --- The Team ---
trading_team = Team(
    name="Portfolio Management Team",
    role="Chief Investment Team responsible for making informed trading decisions based on the combined insights of technical and fundamental analysis.",
    members=[fundamental_analyst_agent, technical_analyst_agent, market_news_analyst_agent],
    # The team gets read-only account tools plus the single decision entry point.
    # execute_trade / calculate_position_size / save_recommendation / log_trade_signals
    # are deliberately NOT exposed: decide_and_execute calls them in code.
    tools=[get_account_balance, get_portfolio_positions, get_portfolio_risk_assessment, decide_and_execute],
    model=OpenAIChat(id="gpt-4.1", temperature=0.3, api_key=OPENAI_API_KEY),
    add_member_tools_to_context=True,
    add_datetime_to_context=True,
    markdown=True,
    instructions=PM_INSTRUCTIONS,
)

def run_single(ticker: str):
    """Analyze a single ticker and generate a trade recommendation."""
    trading_team.print_response(
        f"Analyze {ticker}. Should I buy, sell, or hold?",
        stream=True
    )


def ask(question: str):
    """
    Ask the team an informational question without triggering a trade recommendation.
    Use this for market overviews, sector news, or any non-ticker-specific queries.

    Examples:
        ask("What were the biggest market events this week?")
        ask("How did the latest FOMC decision affect tech stocks?")
        ask("What is happening in the AI infrastructure sector?")
    """
    trading_team.print_response(question, stream=True)


_INTER_TICKER_DELAY = 20   # seconds between tickers — prevents TPM buildup
_MAX_RETRIES = 3           # retry attempts on rate limit before skipping
_RETRY_BASE_DELAY = 60     # seconds; multiplied by attempt number (60s, 120s, 180s)


def _is_rate_limit_error(exc: Exception) -> bool:
    s = str(exc).lower()
    return "429" in s or "rate_limit" in s or "rate limit" in s


def run_watchlist():
    """Analyze each screener-selected ticker sequentially with rate-limit safeguards.

    The watchlist comes from the dynamic screener (market-driven, capped at 15 by RVOL).
    get_dynamic_watchlist() already falls back to the static WATCHLIST when its sources
    fail or nothing passes the price/RVOL filters; the except here only guards against
    the screener module itself blowing up. It returns an EMPTY list when names are
    moving but every one is extended — then this scan sits out (after still syncing
    exits and ratcheting stops).
    """
    try:
        from screener import get_dynamic_watchlist
        watchlist = get_dynamic_watchlist()
    except Exception as e:
        logger.error("Dynamic screener failed: %s — falling back to static WATCHLIST.", e)
        watchlist = list(WATCHLIST)

    # Exits are handled broker-side: every BUY ships with an OCO stop-loss/take-profit
    # bracket, so held positions are protected 24/7 between runs. First sync any bracket
    # legs that filled while we were offline into the journal, then ratchet stops up on
    # winners (reconcile first, so already-exited positions aren't trailed).
    logger.info("Reconciling broker-side exit fills into the journal ...")
    reconcile_broker_exits()
    logger.info("Ratcheting trailing stops on open positions ...")
    manage_trailing_stops()

    if not watchlist:
        logger.info(
            "=== Watchlist Scan: every screener candidate was extended — nothing to analyze. ===")
        return

    # Drop tickers already bought within the add cooldown BEFORE any analyst LLM
    # runs — execute_trade would reject the BUY anyway, so analyzing them is pure cost.
    watchlist = _filter_recent_buys(watchlist)
    if not watchlist:
        logger.info("=== Watchlist Scan: all candidates in add cooldown — nothing to analyze. ===")
        return

    logger.info("=== Watchlist Scan Started — Tickers: %s ===", ", ".join(watchlist))

    for i, ticker in enumerate(watchlist):
        if i > 0:
            logger.info("Pausing %ds before next ticker to stay within TPM limits ...", _INTER_TICKER_DELAY)
            time.sleep(_INTER_TICKER_DELAY)

        logger.info("Analyzing %s ...", ticker)

        for attempt in range(1, _MAX_RETRIES + 1):
            try:
                trading_team.print_response(
                    f"Analyze {ticker}. Should I buy, sell, or hold?",
                    stream=True
                )
                logger.info("Completed analysis for %s.", ticker)
                break
            except Exception as e:
                if _is_rate_limit_error(e):
                    if attempt < _MAX_RETRIES:
                        wait = _RETRY_BASE_DELAY * attempt
                        logger.warning(
                            "Rate limit hit for %s (attempt %d/%d) — retrying in %ds.",
                            ticker, attempt, _MAX_RETRIES, wait
                        )
                        time.sleep(wait)
                    else:
                        logger.error(
                            "Rate limit persisted after %d attempts for %s — skipping.",
                            _MAX_RETRIES, ticker
                        )
                else:
                    logger.error("Failed to analyze %s: %s", ticker, e)
                    break

    logger.info("=== Watchlist Scan Complete ===")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "reconcile":
        # Sync broker-side bracket exit fills into the journal — no new-entry analysis.
        n = reconcile_broker_exits()
        print(f"Reconciled {n} broker exit(s) into the trade journal.")
    elif len(sys.argv) > 1 and sys.argv[1] == "trail":
        # Ratchet broker-side stops up on winning positions — no new-entry analysis.
        n = manage_trailing_stops()
        print(f"Trailing pass complete — {n} position(s) had protection moved or restored.")
    else:
        run_watchlist()