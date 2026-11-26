"""
screener.py
Dynamic watchlist generator — replaces static watchlist.py with market-driven candidates.

Two-stage pipeline
------------------
Stage 1 — Generate (~40-70 raw symbols):
    Alpaca ScreenerClient  → most actives (top 25 by volume)
                           → top movers: gainers (15) + losers (15)
    yfinance screeners     → "day_gainers" (top 25)
                           → "most_actives" (top 25)

Stage 2 — Filter & rank:
    Fetch 70 days of daily OHLCV from Alpaca for candidates + SPY + the 11 SPDR
    sector ETFs (one batch request)
    Compute: price (last bar close), avg_vol (30-day mean), RVOL = today / avg,
             rel_strength = trailing 20-bar return minus SPY's over the same window
    Keep:    price >= $5, RVOL >= 1.5x, rel_strength >= 0 (outperforming SPY)
    Rank:    RVOL percentile + sector/theme boosts (see below)
    Cap:     MAX_CANDIDATES (15)

    Relative strength: momentum is cross-sectional — a high-RVOL name that is
    UNDERPERFORMING the market is usually an event (sell-off, earnings miss), not a
    theme. Requiring the trailing ~1-month return to beat SPY's keeps only names the
    market is rewarding. The filter degrades gracefully: if SPY bars are unavailable,
    or it would drop every RVOL survivor, it is skipped for that run (logged) — it
    never empties the list on its own.

Sector/theme overlay (ranking only — never drops anyone):
    Each survivor's rank score is its RVOL percentile (0–1) plus:
      +SECTOR_LEADER_BOOST  if its sector's SPDR ETF is beating SPY over the RS
                            window (strong stock in a strong group)
      +THEME_CLUSTER_BOOST  if >= THEME_CLUSTER_MIN survivors share its industry
                            (several names from one industry spiking together IS
                            the theme — a per-ticker screen can't see it)
    Sector/industry membership comes from yFinance and is cached permanently in
    data/sector_cache.json (one lookup per ticker, ever). If sector data or SPY
    bars are unavailable the overlay degrades to pure RVOL-descending order.

    RVOL intraday handling: during regular hours "today's" daily bar is partial, so a
    naive today/avg ratio understates RVOL (~25% of a day's volume by 10:30 would look
    like RVOL 0.25). While the session is open, RVOL is computed as
        max(today_cumulative / (avg_vol × expected_session_fraction),  prior-day RVOL)
    where expected_session_fraction comes from a U-shaped intraday volume curve. This
    captures "unusually active right now" AND "was unusually active yesterday" without
    penalizing morning runs. Outside market hours the last bar is complete and the
    plain ratio is used unchanged.

Fallback: returns WATCHLIST from watchlist.py if all sources fail or filter yields 0.
"""

from __future__ import annotations

import json
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import yfinance as yf
from alpaca.data.enums import DataFeed, MarketType, MostActivesBy
from alpaca.data.historical import ScreenerClient, StockHistoricalDataClient
from alpaca.data.requests import (
    MarketMoversRequest,
    MostActivesRequest,
    StockBarsRequest,
)
from alpaca.data.timeframe import TimeFrame

from config import ALPACA_API_KEY, ALPACA_SECRET_KEY
from logger import get_logger
from watchlist import WATCHLIST as STATIC_WATCHLIST

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
MIN_PRICE = 5.0          # Minimum last-bar close price ($)
MIN_RVOL = 1.5           # Today's volume must be >= 1.5x 30-day average
RS_LOOKBACK_BARS = 20    # Trading bars (~1 month) for the relative-strength window
MIN_RELATIVE_STRENGTH = 0.0  # 20-bar return minus SPY's must be >= this (outperformers only)
MAX_CANDIDATES = 15      # Maximum tickers returned to the PM agent
_BENCHMARK = "SPY"       # Relative-strength benchmark
_AVG_VOL_BARS = 30       # Prior bars averaged for RVOL (fixed — independent of fetch window)
_BAR_LOOKBACK_DAYS = 70  # Calendar days fetched — covers RS lookback + 30 avg-vol bars

# --- "Not extended" filter ---------------------------------------------------
# A 3-year backtest (python backtest.py entries) found the screener's losses sit in
# its most extended candidates: names up > ~20% on the day, trading > ~5x normal
# volume, or that have already moved several percent since the day that flagged them
# lost 6-10% vs SPY over the next 10 days, every year, while the rest were flat.
# Dropping them kept ~half the candidates and beat the unfiltered pool in every year,
# half-year and threshold combination tested. It removes harm; it does not add edge.
# backtest.py imports these so the live rule and the replay cannot drift apart.
MAX_RVOL = 5.0           # Drop candidates trading above 5x their average volume
MAX_DAY_MOVE = 0.20      # Drop candidates up more than 20% on the day that flagged them
MAX_ENTRY_GAP = 0.03     # Drop carry-over candidates now > 3% away from that day's close

# --- Sector/theme overlay ---------------------------------------------------
# Boosts are added to a candidate's RVOL percentile (0–1 scale); 0.15 moves a
# name up ~2 spots in a full 15-name list. Both can stack (max +0.30).
SECTOR_LEADER_BOOST = 0.15   # Candidate's sector ETF is beating SPY over the RS window
THEME_CLUSTER_BOOST = 0.15   # Candidate shares an industry with >= THEME_CLUSTER_MIN survivors
THEME_CLUSTER_MIN = 2        # Survivors in the same industry that constitute a "theme"

# yFinance sector name → SPDR sector ETF (fetched in the same batch bar request).
_SECTOR_TO_ETF = {
    "Technology": "XLK",
    "Financial Services": "XLF",
    "Energy": "XLE",
    "Healthcare": "XLV",
    "Industrials": "XLI",
    "Consumer Cyclical": "XLY",
    "Consumer Defensive": "XLP",
    "Utilities": "XLU",
    "Basic Materials": "XLB",
    "Real Estate": "XLRE",
    "Communication Services": "XLC",
}

# Sector/industry membership is static — cache lookups so each ticker costs one
# yFinance call ever, not one per run.
_SECTOR_CACHE_PATH = Path(__file__).resolve().parent / "data" / "sector_cache.json"

# Cumulative fraction of a typical US-equity session's volume traded by N minutes
# after the 9:30 ET open. U-shaped: heavy open, quiet midday, heavy close.
# Piecewise-linear interpolation between anchors; session is 390 minutes.
_INTRADAY_CUM_VOL_PROFILE = [
    (0, 0.00), (15, 0.12), (30, 0.19), (60, 0.28), (120, 0.42),
    (180, 0.52), (240, 0.61), (300, 0.71), (360, 0.85), (390, 1.00),
]
_MIN_SESSION_FRACTION = 0.05  # floor — avoids wild extrapolation in the first minutes
_ET = ZoneInfo("America/New_York")


def _expected_session_fraction(now_et: datetime) -> float | None:
    """Expected cumulative fraction of the day's volume traded by `now_et`.

    Returns None outside regular hours (before 9:30 or after 16:00 ET) — the last
    daily bar is then complete and RVOL needs no intraday adjustment. Weekends and
    holidays are handled upstream: the last bar's date won't match today, so the
    partial-bar path is never taken.
    """
    minutes = (now_et.hour - 9) * 60 + (now_et.minute - 30)
    if minutes <= 0 or minutes >= 390:
        return None
    for (m0, f0), (m1, f1) in zip(_INTRADAY_CUM_VOL_PROFILE, _INTRADAY_CUM_VOL_PROFILE[1:]):
        if minutes <= m1:
            frac = f0 + (f1 - f0) * (minutes - m0) / (m1 - m0)
            return max(frac, _MIN_SESSION_FRACTION)
    return None


# ---------------------------------------------------------------------------
# Stage 1 helpers — candidate generation
# ---------------------------------------------------------------------------

def _get_alpaca_candidates(top: int = 25) -> set[str]:
    """
    Pull most-actives + top gainers + top losers from Alpaca ScreenerClient.
    Uses the market-data API keys (same pair as StockHistoricalDataClient).
    """
    tickers: set[str] = set()
    try:
        client = ScreenerClient(api_key=ALPACA_API_KEY, secret_key=ALPACA_SECRET_KEY)

        # Most active by volume
        actives = client.get_most_actives(
            MostActivesRequest(top=top, by=MostActivesBy.VOLUME)
        )
        for s in actives.most_actives:
            tickers.add(s.symbol)

        # Top movers — gainers and losers
        movers = client.get_market_movers(
            MarketMoversRequest(top=top // 2, market_type=MarketType.STOCKS)
        )
        for m in movers.gainers:
            tickers.add(m.symbol)
        for m in movers.losers:
            tickers.add(m.symbol)

        logger.info("Alpaca screener: %d raw candidates", len(tickers))
    except Exception as exc:
        logger.warning("Alpaca ScreenerClient failed: %s", exc)

    return tickers


def _get_yfinance_candidates() -> set[str]:
    """
    Pull day_gainers and most_actives from yfinance predefined screeners.
    No API key required.
    """
    tickers: set[str] = set()
    for screen_name in ("day_gainers", "most_actives"):
        try:
            result = yf.screen(screen_name, count=25)
            for q in result.get("quotes", []):
                sym = q.get("symbol")
                if sym:
                    tickers.add(sym)
            logger.info("yfinance '%s': %d tickers", screen_name, len(result.get("quotes", [])))
        except Exception as exc:
            logger.warning("yfinance screen '%s' failed: %s", screen_name, exc)

    return tickers


# ---------------------------------------------------------------------------
# Stage 2 — filter and rank by RVOL + relative strength using Alpaca bar data
# ---------------------------------------------------------------------------

def _trailing_return(closes, lookback: int) -> float | None:
    """Simple return over the last `lookback` bars; None if history is too short."""
    if lookback < 1 or len(closes) <= lookback:
        return None
    base = float(closes.iloc[-1 - lookback])
    if base <= 0:
        return None
    return float(closes.iloc[-1]) / base - 1.0


def _get_sector_industry(symbols: list[str]) -> dict[str, tuple[str | None, str | None]]:
    """Map each symbol to its (sector, industry) via yFinance, with a disk cache.

    Successful lookups are cached to _SECTOR_CACHE_PATH permanently (sector
    membership doesn't change). Failed lookups and sector-less instruments
    (ETFs) are NOT cached, so a transient yFinance outage can't poison the
    cache — they just resolve to (None, None) for this run.
    """
    cache: dict = {}
    try:
        if _SECTOR_CACHE_PATH.exists():
            cache = json.loads(_SECTOR_CACHE_PATH.read_text())
    except Exception as exc:
        logger.warning("Sector cache unreadable (%s) — starting fresh.", exc)
        cache = {}

    out: dict[str, tuple[str | None, str | None]] = {}
    added = False
    for sym in symbols:
        entry = cache.get(sym)
        if entry is None:
            sector = industry = None
            try:
                info = yf.Ticker(sym).get_info()
                sector = info.get("sector")
                industry = info.get("industry")
            except Exception as exc:
                logger.warning("Sector lookup failed for %s: %s", sym, exc)
            if sector or industry:
                cache[sym] = {"sector": sector, "industry": industry}
                added = True
            out[sym] = (sector, industry)
        else:
            out[sym] = (entry.get("sector"), entry.get("industry"))

    if added:
        try:
            _SECTOR_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
            _SECTOR_CACHE_PATH.write_text(json.dumps(cache, indent=2, sort_keys=True))
        except Exception as exc:
            logger.warning("Could not write sector cache: %s", exc)

    return out


def _sector_etf_strength(bars_df, spy_closes) -> dict[str, float]:
    """Relative strength of each sector ETF vs SPY over RS_LOOKBACK_BARS.

    Returns {yfinance sector name: etf_return − spy_return}. Sectors whose ETF
    bars are missing are omitted; empty dict if SPY is unavailable.
    """
    if spy_closes is None:
        return {}
    spy_ret = _trailing_return(spy_closes, RS_LOOKBACK_BARS)
    if spy_ret is None:
        return {}

    strength: dict[str, float] = {}
    for sector, etf in _SECTOR_TO_ETF.items():
        try:
            etf_closes = bars_df.xs(etf, level="symbol")["close"]
        except KeyError:
            continue
        etf_ret = _trailing_return(etf_closes, RS_LOOKBACK_BARS)
        if etf_ret is not None:
            strength[sector] = etf_ret - spy_ret
    return strength


def _apply_theme_overlay(
    scored: list[tuple[str, float, float | None]], bars_df, spy_closes
) -> list[str]:
    """Order survivors by RVOL percentile plus sector/theme boosts.

    Two additive boosts on top of each name's RVOL percentile (0–1):
      - SECTOR_LEADER_BOOST if the name's sector ETF is beating SPY over the
        RS window (strong stock in a strong group)
      - THEME_CLUSTER_BOOST if >= THEME_CLUSTER_MIN survivors share the name's
        industry — several names from one industry spiking together is the
        theme signal a single-ticker screen can't see

    Degrades to pure RVOL-descending order when sector data is unavailable.
    """
    if len(scored) <= 1:
        return [sym for sym, _, _ in scored]

    try:
        info = _get_sector_industry([sym for sym, _, _ in scored])
    except Exception as exc:
        logger.warning("Sector lookup failed (%s) — theme overlay skipped.", exc)
        info = {}
    sector_rs = _sector_etf_strength(bars_df, spy_closes)

    industry_counts = Counter(ind for _, ind in info.values() if ind)
    clustered = {ind for ind, n in industry_counts.items() if n >= THEME_CLUSTER_MIN}

    # RVOL percentile: 0 for the lowest survivor, 1 for the highest
    by_rvol = sorted(scored, key=lambda x: x[1])
    pct = {sym: i / (len(by_rvol) - 1) for i, (sym, _, _) in enumerate(by_rvol)}

    ranked: list[tuple[str, float]] = []
    for sym, rvol, _ in scored:
        sector, industry = info.get(sym, (None, None))
        score = pct[sym]
        notes = []
        if sector and sector_rs.get(sector, 0.0) > 0.0:
            score += SECTOR_LEADER_BOOST
            notes.append(f"{sector} leading SPY {sector_rs[sector]:+.1%}")
        if industry and industry in clustered:
            score += THEME_CLUSTER_BOOST
            notes.append(f"{industry} cluster ×{industry_counts[industry]}")
        if notes:
            logger.info("Theme boost: %s — %s", sym, "; ".join(notes))
        ranked.append((sym, score))

    ranked.sort(key=lambda x: x[1], reverse=True)
    return [sym for sym, _ in ranked]


def _bar_move(closes, i: int) -> float | None:
    """Close-to-close return of bar `i` (negative index from the end); None if unknown."""
    if len(closes) < abs(i) + 1:
        return None
    base = float(closes.iloc[i - 1])
    if base <= 0:
        return None
    return float(closes.iloc[i]) / base - 1.0


def _extension_reason(rvol: float, signal_move: float | None,
                      entry_gap: float | None) -> str | None:
    """Why a candidate counts as extended, or None if it is fine to analyze.

    rvol         relative volume that qualified the name
    signal_move  close-to-close return of the day that flagged it (the "signal day")
    entry_gap    move since the signal day's close, for a name flagged by YESTERDAY's
                 activity and bought today; 0 / None when today is the signal day
    Limits are inclusive (a name exactly at a limit passes). Only upside day moves
    count: a name that fell hard is handled by the relative-strength filter.
    """
    if rvol > MAX_RVOL:
        return f"RVOL {rvol:.1f}x > {MAX_RVOL:g}x"
    if signal_move is not None and signal_move > MAX_DAY_MOVE:
        return f"up {signal_move * 100:.0f}% on the signal day (limit {MAX_DAY_MOVE * 100:.0f}%)"
    if entry_gap is not None and abs(entry_gap) > MAX_ENTRY_GAP:
        return (f"moved {entry_gap * 100:+.1f}% since the signal-day close "
                f"(limit {MAX_ENTRY_GAP * 100:.0f}%)")
    return None


def _filter_and_rank(symbols: list[str], now_et: datetime | None = None) -> list[str]:
    """Stage 2 as a plain list of tickers — see _filter_and_rank_detail."""
    return _filter_and_rank_detail(symbols, now_et)[0]


def _filter_and_rank_detail(
    symbols: list[str], now_et: datetime | None = None
) -> tuple[list[str], int]:
    """
    Batch-fetch daily bars for candidates + SPY + sector ETFs (one Alpaca API
    call), then:
      - Compute price (last bar close) and RVOL (today vs 30-day avg volume)
      - During regular hours, today's bar is partial: RVOL is the max of the
        intraday-adjusted ratio (today ÷ expected session fraction) and the prior
        complete day's RVOL — see module docstring
      - Drop: price < MIN_PRICE or RVOL < MIN_RVOL
      - Drop EXTENDED names (_extension_reason): RVOL > MAX_RVOL, up more than
        MAX_DAY_MOVE on the day that flagged them, or — for a name flagged by
        yesterday's activity — now more than MAX_ENTRY_GAP from yesterday's close.
        Unlike the relative-strength filter this one is strict: it may leave nothing.
      - Drop names underperforming SPY over the trailing RS_LOOKBACK_BARS bars
        (skipped entirely if SPY data is missing or it would drop every survivor)
      - Rank by RVOL percentile + sector/theme boosts (_apply_theme_overlay),
        cap at MAX_CANDIDATES

    `now_et` is injectable for tests; defaults to the current Eastern time.
    Returns (tickers, extended_dropped) — the second value is how many otherwise
    qualifying names the extension filter removed, so the caller can tell "nothing
    is moving" from "everything moving is extended".
    """
    if not symbols:
        return [], 0

    if now_et is None:
        now_et = datetime.now(_ET)
    session_frac = _expected_session_fraction(now_et)

    end = datetime.now(timezone.utc)
    start = end - timedelta(days=_BAR_LOOKBACK_DAYS)

    fetch_symbols = list(symbols)
    for extra in (_BENCHMARK, *_SECTOR_TO_ETF.values()):
        if extra not in fetch_symbols:
            fetch_symbols.append(extra)

    try:
        data_client = StockHistoricalDataClient(
            api_key=ALPACA_API_KEY,
            secret_key=ALPACA_SECRET_KEY,
        )
        bars_df = data_client.get_stock_bars(
            StockBarsRequest(
                symbol_or_symbols=fetch_symbols,
                timeframe=TimeFrame.Day,
                start=start,
                end=end,
                feed=DataFeed.IEX,  # free-tier safe; default SIP rejects the most-recent window
            )
        ).df  # MultiIndex DataFrame: (symbol, timestamp)
    except Exception as exc:
        logger.error("Alpaca bar fetch failed in screener filter: %s — passing through raw list.", exc)
        return symbols[:MAX_CANDIDATES], 0

    spy_closes = None
    try:
        spy_bars = bars_df.xs(_BENCHMARK, level="symbol")
        if len(spy_bars) >= 2:
            spy_closes = spy_bars["close"]
    except KeyError:
        pass
    if spy_closes is None:
        logger.warning(
            "%s bars unavailable — relative-strength filter skipped this run.", _BENCHMARK
        )

    # (symbol, rvol, rel_strength) — rel_strength is None when not computable
    scored: list[tuple[str, float, float | None]] = []
    extended: list[tuple[str, str]] = []   # (symbol, reason) dropped by the extension filter

    for sym in symbols:
        try:
            sym_bars = bars_df.xs(sym, level="symbol")

            if len(sym_bars) < 5:
                continue  # Not enough history to compute a reliable avg

            price = float(sym_bars["close"].iloc[-1])
            if price < MIN_PRICE:
                continue

            # RVOL: today (last bar) vs mean of the prior _AVG_VOL_BARS bars
            avg_vol = float(sym_bars["volume"].iloc[:-1].tail(_AVG_VOL_BARS).mean())
            today_vol = float(sym_bars["volume"].iloc[-1])

            if avg_vol <= 0:
                continue

            rvol = today_vol / avg_vol

            # For the extension filter: the "signal day" is the day whose activity
            # qualifies the name. By default that is the last bar, and there is no
            # gap between the signal and the entry.
            closes = sym_bars["close"]
            signal_move = _bar_move(closes, -1)
            entry_gap = None

            # Mid-session, the last bar is today's PARTIAL bar — the plain ratio
            # understates activity. Use the better of (a) today's volume scaled up
            # by the expected session fraction and (b) the prior complete day's
            # RVOL, so a morning run sees both live spikes and yesterday's heat.
            last_bar_date = sym_bars.index[-1].date()
            if session_frac is not None and last_bar_date == now_et.date():
                adjusted_today = (today_vol / session_frac) / avg_vol
                prev_rvol = 0.0
                prev_avg = (
                    float(sym_bars["volume"].iloc[:-2].tail(_AVG_VOL_BARS).mean())
                    if len(sym_bars) >= 7
                    else 0.0
                )
                if prev_avg > 0:
                    prev_rvol = float(sym_bars["volume"].iloc[-2]) / prev_avg
                rvol = max(adjusted_today, prev_rvol)
                if prev_rvol > adjusted_today:
                    # Carry-over: YESTERDAY's activity is what qualifies this name, so
                    # yesterday is the signal day and today's price is the entry.
                    signal_move = _bar_move(closes, -2)
                    entry_gap = _bar_move(closes, -1)

            if rvol < MIN_RVOL:
                continue

            reason = _extension_reason(rvol, signal_move, entry_gap)
            if reason:
                extended.append((sym, reason))
                continue

            # Relative strength: trailing return vs SPY over the same span.
            # Recent listings with < RS_LOOKBACK_BARS history are compared over
            # the bars they have, so fresh IPOs aren't dropped for being new.
            rel_strength = None
            if spy_closes is not None:
                lookback = min(RS_LOOKBACK_BARS, len(sym_bars) - 1)
                stock_ret = _trailing_return(sym_bars["close"], lookback)
                spy_ret = _trailing_return(spy_closes, lookback)
                if stock_ret is not None and spy_ret is not None:
                    rel_strength = stock_ret - spy_ret

            scored.append((sym, rvol, rel_strength))

        except (KeyError, IndexError):
            continue  # Symbol sparse or missing from Alpaca response

    if extended:
        logger.info(
            "Extension filter: dropped %d extended name(s) — %s",
            len(extended), "; ".join(f"{s} ({why})" for s, why in extended),
        )

    # Relative-strength filter — keep only names beating SPY. A None rel_strength
    # (not computable) passes through rather than being penalized. If the filter
    # would drop every RVOL survivor, skip it: an empty result here would trigger
    # the static-watchlist fallback upstream, which is worse than ranking by RVOL.
    if spy_closes is not None and scored:
        strong = [
            row for row in scored
            if row[2] is None or row[2] >= MIN_RELATIVE_STRENGTH
        ]
        if strong:
            if len(strong) < len(scored):
                logger.info(
                    "Relative-strength filter (%d-bar return vs %s): dropped %d laggard(s)",
                    RS_LOOKBACK_BARS, _BENCHMARK, len(scored) - len(strong),
                )
            scored = strong
        else:
            logger.warning(
                "Relative-strength filter would drop all %d candidates — skipped this run.",
                len(scored),
            )

    ordered = _apply_theme_overlay(scored, bars_df, spy_closes)
    final = ordered[:MAX_CANDIDATES]

    logger.info(
        "Screener filter (price>=%.0f, RVOL %.1f-%.0fx, not extended, RS>=%s vs %s, "
        "theme overlay): %d/%d passed → %s",
        MIN_PRICE, MIN_RVOL, MAX_RVOL, MIN_RELATIVE_STRENGTH, _BENCHMARK,
        len(final), len(symbols), final,
    )
    return final, len(extended)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def get_dynamic_watchlist() -> list[str]:
    """
    Build and return a dynamic list of up to MAX_CANDIDATES tickers for the PM agent.

    Pipeline:
      1. Alpaca ScreenerClient  — most-actives + top movers
      2. yfinance               — day_gainers + most_actives
      3. Union and deduplicate
      4. Filter by price >= $5 and RVOL >= 1.5x using Alpaca daily bars
      5. Filter to names outperforming SPY over the trailing 20 bars
         (skipped if SPY data is missing or it would drop everything)
      6. Rank by RVOL percentile + sector-leadership and industry-cluster
         boosts, cap at MAX_CANDIDATES
      7. Fall back to STATIC_WATCHLIST if result is empty

    Returns:
        list[str]: Ticker symbols ready for analysis.
    """
    logger.info("=== Dynamic Screener: generating watchlist ===")

    # Stage 1 — gather raw candidates from all sources
    raw: set[str] = _get_alpaca_candidates(top=25) | _get_yfinance_candidates()
    logger.info("Combined raw candidates: %d unique symbols", len(raw))

    if not raw:
        logger.warning("All screener sources returned 0 candidates — using static WATCHLIST.")
        return list(STATIC_WATCHLIST)

    # Stage 2 — filter and rank
    filtered, extended_dropped = _filter_and_rank_detail(list(raw))

    if not filtered and extended_dropped:
        # Names ARE moving, but every one of them is extended. Sitting out is the
        # tested behaviour (the backtest simply made no trade on such days); falling
        # back to the ~50-name static list would spend a full analysis run instead.
        logger.warning(
            "All %d qualifying candidate(s) were extended — no watchlist this scan.",
            extended_dropped,
        )
        return []

    if not filtered:
        logger.warning(
            "All %d candidates failed price/RVOL filters — using static WATCHLIST.", len(raw)
        )
        return list(STATIC_WATCHLIST)

    logger.info("=== Dynamic Screener complete: %d tickers ===", len(filtered))
    return filtered


# ---------------------------------------------------------------------------
# CLI — run screener standalone for testing
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import logging as _logging

    _logging.basicConfig(
        level=_logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    )
    candidates = get_dynamic_watchlist()
    print(f"\n{'='*50}")
    print(f"  Dynamic Watchlist ({len(candidates)} tickers)")
    print(f"{'='*50}")
    for t in candidates:
        print(f"  {t}")
    print(f"{'='*50}\n")
