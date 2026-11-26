"""
backtest.py
Historical replay of the agent's deterministic pipeline: screener filter ->
technical vote tally -> conviction -> ATR-sized entry -> bracket + trailing-stop exits.

Purpose: check whether the fixed parameters (62 BUY threshold, 2.5x ATR stop, +30%
take-profit, +1R trailing ratchet) hold up on history, and re-check them on a sliding
monthly window as market behaviour drifts.

    python backtest.py                # baseline report with the live parameters
    python backtest.py sweep          # parameter grid, first 2/3 vs last 1/3 of history
    python backtest.py walkforward    # sliding monthly re-fit vs the fixed live parameters
    python backtest.py entries        # which candidates are worth buying? entry-rule study
    python backtest.py all
    options: --years N (default 3)  --refresh (re-download bars)  --other-points X
             --no-entry-filter (replay without the screener's extension filter)

WHAT IS AND IS NOT REPLAYED
  Replayed exactly (same code as live):
    - Technical indicators and the 8-vote tally  (technical_analyst.analyze_bars)
    - Conviction math and BUY threshold           (decision.py)
    - ATR stop distance and risk-based sizing     (pm_agent constants / _bounded_stop_pct)
  Approximated:
    - The screener's extension filter is applied in the backtest's timing: signal at
      the close, entry at the next open, so the "entry gap" is the overnight gap. Live,
      a name flagged by today's activity is bought the same day; that same-day entry is
      not what was tested. The filter is applied after the 15-name cap here (the cached
      candidates are the unfiltered top 15), whereas live filters first, then caps.
    - Screener stage 1. Alpaca/Yahoo "most active" and "top mover" lists are not
      available historically, so each day's candidates are rebuilt from a liquid
      universe: top 25 by volume + top 25 gainers + top 15 losers. Stage 2 (price,
      RVOL, relative strength vs SPY, cap 15) is the live rule. The sector/theme
      ranking boosts are omitted (no historical sector membership).
    - Entries fill at the next day's open; stops/targets are checked on daily bars.
      A bar that touches both the stop and the target is counted as a stop.
    - The trailing ratchet moves once per day (live: only when the program runs).
  NOT replayed:
    - Fundamental score and news sentiment are LLM judgments with no history. Every
      signal is given the journal's average contribution (ASSUMED_FUND_NEWS_POINTS),
      so results measure the screener + technical + exit rules, not the analysts.
    - Agent SELL signals, the sector cap, and adds to held positions.
  Known biases: the universe is today's listed symbols (survivorship bias: delisted
  names are missing, which flatters results), and it uses consolidated (SIP) volume
  while the live screener sees IEX-only volume.
  Prices are split-adjusted for returns and indicators, but the $5 price filter and
  whole-share sizing use the price the stock really traded at (see _attach_raw_close).
"""

import argparse
import hashlib
import pickle
import re
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import pandas_ta as ta

from decision import BUY_THRESHOLD, compute_conviction
from logger import get_logger

logger = get_logger(__name__)

# --- Universe / screener proxy ---
MIN_AVG_DOLLAR_VOLUME = 10_000_000   # trailing 20-day average $ volume to be a candidate
UNIVERSE_EXCHANGES = ("NYSE", "NASDAQ", "AMEX")
STAGE1_TOP_VOLUME = 25               # mirrors Alpaca/Yahoo "most actives"
STAGE1_TOP_GAINERS = 25              # mirrors Yahoo day_gainers + Alpaca gainers
STAGE1_TOP_LOSERS = 15               # mirrors Alpaca losers
BENCHMARK = "SPY"
WARMUP_DAYS = 320                    # calendar days of history fetched before the first test day
TECH_LOOKBACK_DAYS = 200             # same window the live Technical Analyst fetches
ATR_LOOKBACK_DAYS = 71               # same window pm_agent._get_atr fetches (14 * 4 + 15)

# Fundamental + news cannot be replayed. This is their average combined contribution in
# the trade journal (75 signal snapshots as of 2026-11-10: mean fundamental score 6.43
# -> 25.7 points, mean news adjustment +6.7).
ASSUMED_FUND_NEWS_POINTS = 32.4

SLIPPAGE_BPS = 5.0                   # per side, applied to entry and exit fills
START_EQUITY = 100_000.0

CACHE_DIR = Path(__file__).resolve().parent / "data" / "backtest_cache"
CACHE_MAX_AGE_DAYS = 7               # reuse downloaded history for up to a week (a 3-year
                                     # download takes ~15 minutes; one more week of bars
                                     # changes nothing material)


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ExitConfig:
    """Exit rules for one simulated trade. Defaults are filled from the live constants."""
    atr_mult: float
    take_profit_pct: Optional[float]     # None = no take-profit leg
    trail: bool
    arm_r: float = 1.0                   # ratchet arms once price has been up this many R

    def label(self) -> str:
        tp = f"{self.take_profit_pct * 100:.0f}%" if self.take_profit_pct else "none"
        return f"ATRx{self.atr_mult:g} TP {tp} trail {'on' if self.trail else 'off'}"


@dataclass(frozen=True)
class Outcome:
    """Result of one simulated trade."""
    exit_idx: int
    exit_price: float
    reason: str          # stop | trail | target | open (still open at the end of data)
    r_multiple: float    # P&L in units of initial risk, after slippage
    ret_pct: float       # P&L as a fraction of the entry fill, after slippage
    hold_days: int


def live_exit_config() -> ExitConfig:
    from pm_agent import ATR_STOP_MULT, TAKE_PROFIT_BRACKET_PCT, TRAIL_ARM_R
    return ExitConfig(ATR_STOP_MULT, TAKE_PROFIT_BRACKET_PCT, True, TRAIL_ARM_R)


def bounded_stop_pct(atr: Optional[float], price: float, atr_mult: float) -> float:
    """Stop distance as a fraction of price — the live rule, including the 8% fallback."""
    from pm_agent import STOP_LOSS_PCT, _bounded_stop_pct
    if atr is None or not np.isfinite(atr) or atr <= 0 or price <= 0:
        return STOP_LOSS_PCT
    return _bounded_stop_pct(atr, price, atr_mult)


def risk_pct_for(conviction: float) -> float:
    """Fraction of equity risked per trade — the live conviction-scaled rule."""
    from pm_agent import BUY_CONVICTION_FLOOR, RISK_PER_TRADE_MAX, RISK_PER_TRADE_MIN
    c = max(BUY_CONVICTION_FLOOR, min(conviction, 100.0))
    return (RISK_PER_TRADE_MIN
            + (c - BUY_CONVICTION_FLOOR) / (100.0 - BUY_CONVICTION_FLOOR)
            * (RISK_PER_TRADE_MAX - RISK_PER_TRADE_MIN))


# ---------------------------------------------------------------------------
# Trade simulation (pure — unit tested)
# ---------------------------------------------------------------------------

def simulate_trade(opens, highs, lows, closes, entry_idx: int, stop_pct: float,
                   cfg: ExitConfig, slippage_bps: float = SLIPPAGE_BPS) -> Optional[Outcome]:
    """Walk one long trade forward on daily bars from its entry at `opens[entry_idx]`.

    Mirrors the broker-side bracket: a stop `stop_pct` below entry and an optional
    take-profit above it, plus the trailing ratchet (once the high-water mark is
    `arm_r` stop-distances above entry the stop moves to max(entry, HWM - stop
    distance); up only; updated after each close so it takes effect the next bar).

    Fill rules: a gap through the stop fills at the open (worse than the stop); a gap
    through the target fills at the open (better than the target); a bar that touches
    both stop and target is counted as the stop. Returns None if entry_idx is past the
    end of the data.
    """
    n = len(opens)
    if entry_idx >= n:
        return None
    entry = float(opens[entry_idx])
    if not np.isfinite(entry) or entry <= 0:
        return None

    stop = entry * (1 - stop_pct)
    initial_stop = stop
    target = entry * (1 + cfg.take_profit_pct) if cfg.take_profit_pct else None
    hwm = entry
    slip = slippage_bps / 10_000.0
    entry_fill = entry * (1 + slip)

    exit_price = None
    reason = "open"
    i = entry_idx
    for i in range(entry_idx, n):
        o, h, l = float(opens[i]), float(highs[i]), float(lows[i])
        stop_reason = "trail" if stop > initial_stop else "stop"
        if i > entry_idx and o <= stop:
            exit_price, reason = o, stop_reason          # gapped down through the stop
            break
        if l <= stop:
            exit_price, reason = stop, stop_reason
            break
        if target is not None:
            if i > entry_idx and o >= target:
                exit_price, reason = o, "target"         # gapped up through the target
                break
            if h >= target:
                exit_price, reason = target, "target"
                break
        # End of day: ratchet the stop for the following bars.
        hwm = max(hwm, h)
        if cfg.trail and hwm >= entry * (1 + cfg.arm_r * stop_pct):
            stop = max(stop, max(entry, hwm * (1 - stop_pct)))

    if exit_price is None:
        exit_price = float(closes[n - 1])
        i = n - 1

    exit_fill = exit_price * (1 - slip)
    ret = exit_fill / entry_fill - 1
    return Outcome(
        exit_idx=i, exit_price=exit_price, reason=reason,
        r_multiple=ret / stop_pct, ret_pct=ret, hold_days=i - entry_idx,
    )


def trade_stats(r_multiples) -> dict:
    """Summary statistics for a list of trade results in R (initial-risk) units."""
    r = np.asarray(list(r_multiples), dtype=float)
    if r.size == 0:
        return {"trades": 0, "win_rate": 0.0, "avg_r": 0.0, "total_r": 0.0,
                "avg_win_r": 0.0, "avg_loss_r": 0.0, "profit_factor": 0.0}
    wins, losses = r[r > 0], r[r <= 0]
    gross_loss = -losses.sum()
    return {
        "trades": int(r.size),
        "win_rate": float(wins.size / r.size),
        "avg_r": float(r.mean()),
        "total_r": float(r.sum()),
        "avg_win_r": float(wins.mean()) if wins.size else 0.0,
        "avg_loss_r": float(losses.mean()) if losses.size else 0.0,
        "profit_factor": float(wins.sum() / gross_loss) if gross_loss > 0 else float("inf"),
    }


# ---------------------------------------------------------------------------
# Historical data
# ---------------------------------------------------------------------------

def _data_client():
    from alpaca.data.historical import StockHistoricalDataClient
    from config import ALPACA_API_KEY, ALPACA_SECRET_KEY
    return StockHistoricalDataClient(ALPACA_API_KEY, ALPACA_SECRET_KEY)


def _fetch_bars(symbols: list, start: datetime, end: datetime, timeframe, label: str) -> pd.DataFrame:
    """Split-adjusted consolidated (SIP) bars for many symbols, fetched in chunks."""
    from alpaca.data.enums import DataFeed
    from alpaca.data.requests import StockBarsRequest

    client = _data_client()
    frames = []
    chunk = 200
    for i in range(0, len(symbols), chunk):
        batch = symbols[i:i + chunk]
        for attempt in range(3):
            try:
                df = client.get_stock_bars(StockBarsRequest(
                    symbol_or_symbols=batch, timeframe=timeframe, start=start, end=end,
                    adjustment="split", feed=DataFeed.SIP)).df
                if df is not None and not df.empty:
                    frames.append(df)
                break
            except Exception as exc:
                if attempt == 2:
                    logger.warning("Bar fetch failed for %d symbols (%s): %s", len(batch), label, exc)
        print(f"  {label}: {min(i + chunk, len(symbols))}/{len(symbols)} symbols", end="\r", flush=True)
    print()
    return pd.concat(frames) if frames else pd.DataFrame()


def _listed_symbols() -> list:
    """Active, tradable common-exchange symbols (raw API: the SDK's exchange enum is stale)."""
    from alpaca.trading.client import TradingClient
    from alpaca.trading.enums import AssetClass, AssetStatus
    from alpaca.trading.requests import GetAssetsRequest
    from config import ALPACA_TRADING_KEY, ALPACA_TRADING_SECRET

    client = TradingClient(ALPACA_TRADING_KEY, ALPACA_TRADING_SECRET, paper=True, raw_data=True)
    assets = client.get_all_assets(GetAssetsRequest(
        asset_class=AssetClass.US_EQUITY, status=AssetStatus.ACTIVE))
    return sorted(a["symbol"] for a in assets
                  if a.get("tradable") and a.get("exchange") in UNIVERSE_EXCHANGES)


def find_cached_bars(start: datetime, end: datetime):
    """The newest bars cache that covers the requested span, or None.

    A cache qualifies when it begins on/before `start` and ends no more than
    CACHE_MAX_AGE_DAYS before `end`. Returns (path, cache_start, cache_end).
    """
    best = None
    for path in CACHE_DIR.glob("bars_*_*.pkl"):
        m = re.fullmatch(r"bars_(\d{8})_(\d{8})\.pkl", path.name)
        if not m:
            continue
        c_start = datetime.strptime(m.group(1), "%Y%m%d").replace(tzinfo=timezone.utc)
        c_end = datetime.strptime(m.group(2), "%Y%m%d").replace(tzinfo=timezone.utc)
        if c_start <= start and (end - c_end).days <= CACHE_MAX_AGE_DAYS:
            if best is None or c_end > best[2]:
                best = (path, c_start, c_end)
    return best


def load_bars(years: float, refresh: bool = False) -> dict:
    """Daily bars for the liquid universe -> {symbol: DataFrame indexed by date}.

    Two passes: monthly bars for every listed symbol pick out names that were ever
    liquid enough (>= MIN_AVG_DOLLAR_VOLUME in some month), then daily bars are
    fetched for just those. The per-day liquidity gate in build_signals() is
    point-in-time; this pass only avoids downloading thousands of illiquid symbols.
    Cached under data/backtest_cache/ (gitignored); a cache that ends within
    CACHE_MAX_AGE_DAYS of today and starts early enough is reused (find_cached_bars).
    """
    from alpaca.data.timeframe import TimeFrame

    end = (datetime.now(timezone.utc) - timedelta(days=1)).replace(
        hour=0, minute=0, second=0, microsecond=0)
    start = end - timedelta(days=int(365.25 * years) + WARMUP_DAYS)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cached = None if refresh else find_cached_bars(start, end)
    if cached is not None:
        cache, c_start, c_end = cached
        print(f"Using cached bars: {cache.name}")
        bars = pickle.loads(cache.read_bytes())
        return _attach_raw_close(bars, c_start, c_end, refresh)
    cache = CACHE_DIR / f"bars_{start:%Y%m%d}_{end:%Y%m%d}.pkl"

    print("Selecting the liquid universe (monthly bars) ...")
    listed = _listed_symbols()
    monthly = _fetch_bars(listed, start, end, TimeFrame.Month, "monthly")
    dollar = (monthly["volume"] * monthly["vwap"]) / 21.0        # ~average daily $ volume
    best = dollar.groupby(level="symbol").max()
    universe = sorted(set(best[best >= MIN_AVG_DOLLAR_VOLUME].index) | {BENCHMARK})
    print(f"  {len(universe)} of {len(listed)} listed symbols were ever liquid enough")

    print("Downloading daily bars ...")
    daily = _fetch_bars(universe, start, end, TimeFrame.Day, "daily")
    bars = {}
    for sym, df in daily.groupby(level="symbol"):
        df = df.droplevel("symbol")[["open", "high", "low", "close", "volume"]]
        df.index = pd.DatetimeIndex(df.index).tz_convert("America/New_York").normalize().tz_localize(None)
        bars[sym] = df[~df.index.duplicated()].sort_index()
    cache.write_bytes(pickle.dumps(bars))
    print(f"  cached {sum(len(d) for d in bars.values()):,} bars for {len(bars)} symbols")
    return _attach_raw_close(bars, start, end, refresh)


def _to_dates(index) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(index).tz_convert("America/New_York").normalize().tz_localize(None)


def _attach_raw_close(bars: dict, start: datetime, end: datetime, refresh: bool) -> dict:
    """Add a `raw_close` column: the price the stock ACTUALLY traded at on each day.

    Split-adjusted history rewrites the past: a penny stock that later does a 1-for-1500
    reverse split shows up as a four-figure stock in adjusted data, sails through the
    $5 price filter, and then collapses — trades the live screener would never have
    seen. Returns and indicators are right on adjusted prices; the price filter and
    whole-share sizing must use the real price.

    Only symbols that split inside the window need raw data. They are found cheaply by
    comparing monthly adjusted vs raw closes, then raw daily bars are fetched for just
    those. Everything else gets raw_close = close.
    """
    from alpaca.data.enums import DataFeed
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame

    cache = CACHE_DIR / f"raw_{start:%Y%m%d}_{end:%Y%m%d}.pkl"
    if cache.exists() and not refresh:
        raw = pickle.loads(cache.read_bytes())
    else:
        print("Finding symbols with splits (monthly adjusted vs raw) ...")
        client = _data_client()
        symbols = sorted(bars)

        def fetch(batch_symbols, timeframe, adjustment, label):
            frames = []
            for i in range(0, len(batch_symbols), 200):
                try:
                    df = client.get_stock_bars(StockBarsRequest(
                        symbol_or_symbols=batch_symbols[i:i + 200], timeframe=timeframe,
                        start=start, end=end, adjustment=adjustment, feed=DataFeed.SIP)).df
                    if df is not None and not df.empty:
                        frames.append(df["close"])
                except Exception as exc:
                    logger.warning("Raw-price fetch failed (%s): %s", label, exc)
                print(f"  {label}: {min(i + 200, len(batch_symbols))}/{len(batch_symbols)} symbols",
                      end="\r", flush=True)
            print()
            return pd.concat(frames) if frames else pd.Series(dtype=float)

        adjusted = fetch(symbols, TimeFrame.Month, "split", "monthly adjusted")
        unadjusted = fetch(symbols, TimeFrame.Month, "raw", "monthly raw")
        ratio = (adjusted / unadjusted).dropna()
        changed = (ratio - 1).abs() > 1e-6
        split_symbols = sorted(changed[changed].index.get_level_values("symbol").unique())
        print(f"  {len(split_symbols)} symbols split inside the window")

        raw = {}
        if split_symbols:
            daily = fetch(split_symbols, TimeFrame.Day, "raw", "daily raw")
            for sym, series in daily.groupby(level="symbol"):
                series = series.droplevel("symbol")
                series.index = _to_dates(series.index)
                raw[sym] = series[~series.index.duplicated()].sort_index()
        cache.write_bytes(pickle.dumps(raw))

    for sym, df in bars.items():
        series = raw.get(sym)
        df["raw_close"] = df["close"] if series is None else series.reindex(df.index).fillna(df["close"])
    return bars


# ---------------------------------------------------------------------------
# Signal generation: screener proxy -> live technical analysis
# ---------------------------------------------------------------------------

def stage1_sources(volume: pd.Series, ret1: pd.Series, liquid: pd.Series) -> tuple:
    """Stage-1 proxy: (most active, top gainers, top losers) among liquid names.

    Mirrors the live screener sources (Alpaca/Yahoo most-actives, day gainers, Alpaca
    losers). The benchmark is excluded. Returned separately so each candidate can be
    tagged with which list(s) it came from.
    """
    pool = liquid[liquid].index
    if len(pool) == 0:
        return set(), set(), set()
    by_volume = set(volume[pool].nlargest(STAGE1_TOP_VOLUME).index)
    day_ret = ret1[pool].dropna()
    gainers = set(day_ret.nlargest(STAGE1_TOP_GAINERS).index)
    losers = set(day_ret.nsmallest(STAGE1_TOP_LOSERS).index)
    for group in (by_volume, gainers, losers):
        group.discard(BENCHMARK)
    return by_volume, gainers, losers


def screen_day(volume: pd.Series, ret1: pd.Series, close: pd.Series, rvol: pd.Series,
               rel_strength: pd.Series, liquid: pd.Series,
               min_price: float, min_rvol: float, min_rs: float, cap: int) -> list:
    """One day's candidate list: stage-1 proxy, then the live stage-2 filter.

    All inputs are per-symbol Series for a single day. `close` must be the price the
    stock really traded at (not split-adjusted), since it drives the price filter.
    Returns [(symbol, rvol), ...] ranked by RVOL, at most `cap` long.
    """
    by_volume, gainers, losers = stage1_sources(volume, ret1, liquid)
    stage1 = by_volume | gainers | losers

    survivors = [s for s in stage1
                 if close[s] >= min_price and np.isfinite(rvol[s]) and rvol[s] >= min_rvol]
    # Relative-strength filter: keep names beating SPY. A missing value passes, and the
    # filter is skipped if it would drop everyone — both as in the live screener.
    strong = [s for s in survivors
              if not np.isfinite(rel_strength[s]) or rel_strength[s] >= min_rs]
    if strong:
        survivors = strong
    survivors.sort(key=lambda s: (-rvol[s], s))
    return [(s, float(rvol[s])) for s in survivors[:cap]]


def build_signals(bars: dict, years: float, refresh: bool = False) -> pd.DataFrame:
    """Every screener candidate on every test day, scored by the live technical code.

    One row per (day, symbol): the technical read as of that day's close, the ATR, and
    where the entry bar (next day's open) sits in the symbol's own history. No
    look-ahead: each row uses only bars up to and including its own date.
    """
    from screener import (MAX_CANDIDATES, MIN_PRICE, MIN_RELATIVE_STRENGTH, MIN_RVOL,
                          RS_LOOKBACK_BARS, _AVG_VOL_BARS)
    from technical_analyst import analyze_bars

    calendar = bars[BENCHMARK].index
    first_test_day = calendar[-1] - pd.Timedelta(days=int(365.25 * years))
    key = hashlib.md5(repr((
        str(calendar[0].date()), str(calendar[-1].date()), len(bars), years,
        MIN_AVG_DOLLAR_VOLUME, STAGE1_TOP_VOLUME, STAGE1_TOP_GAINERS, STAGE1_TOP_LOSERS,
        MAX_CANDIDATES, MIN_PRICE, MIN_RVOL, MIN_RELATIVE_STRENGTH, "features-v3",
    )).encode()).hexdigest()[:10]
    cache = CACHE_DIR / f"signals_{key}.pkl"
    if cache.exists() and not refresh:
        print(f"Using cached signals: {cache.name}")
        return pickle.loads(cache.read_bytes())

    print("Building daily screens ...")
    close_w = pd.DataFrame({s: d["close"] for s, d in bars.items()}).reindex(calendar)
    vol_w = pd.DataFrame({s: d["volume"] for s, d in bars.items()}).reindex(calendar)
    # Real traded price, for the price filter (see _attach_raw_close).
    raw_w = pd.DataFrame({s: d["raw_close"] if "raw_close" in d else d["close"]
                          for s, d in bars.items()}).reindex(calendar)
    ret1_w = close_w.pct_change(fill_method=None)
    rvol_w = vol_w / vol_w.shift(1).rolling(_AVG_VOL_BARS, min_periods=5).mean()
    ret_n = close_w / close_w.shift(RS_LOOKBACK_BARS) - 1
    rs_w = ret_n.sub(ret_n[BENCHMARK], axis=0)
    liquid_w = (close_w * vol_w).rolling(20, min_periods=20).mean() >= MIN_AVG_DOLLAR_VOLUME
    spy_close = close_w[BENCHMARK]
    spy_vs_sma200 = spy_close / spy_close.rolling(200, min_periods=200).mean() - 1
    spy_ret20 = spy_close / spy_close.shift(20) - 1

    test_days = [d for d in calendar if d >= first_test_day][:-1]   # last day has no entry bar
    rows = []
    for n, day in enumerate(test_days):
        liquid_today = liquid_w.loc[day].fillna(False)
        picks = screen_day(vol_w.loc[day], ret1_w.loc[day], raw_w.loc[day], rvol_w.loc[day],
                           rs_w.loc[day], liquid_today,
                           MIN_PRICE, MIN_RVOL, MIN_RELATIVE_STRENGTH, MAX_CANDIDATES)
        by_volume, gainers, losers = stage1_sources(vol_w.loc[day], ret1_w.loc[day], liquid_today)
        for rank, (sym, rvol) in enumerate(picks):
            df = bars[sym]
            pos = df.index.searchsorted(day)          # this day's row in the symbol's history
            if pos + 1 >= len(df) or df.index[pos] != day:
                continue                              # no next bar to enter on
            hist = df.iloc[: pos + 1]
            try:
                tech = analyze_bars(
                    sym, hist[hist.index > day - pd.Timedelta(days=TECH_LOOKBACK_DAYS)])
            except Exception:
                tech = None   # too little history for an indicator (recent listing) —
                              # the live tool logs and skips these the same way
            if tech is None:
                continue
            atr_hist = hist[hist.index > day - pd.Timedelta(days=ATR_LOOKBACK_DAYS)]
            atr_series = ta.atr(atr_hist["high"], atr_hist["low"], atr_hist["close"], length=14)
            atr = None
            if atr_series is not None and not atr_series.dropna().empty:
                atr = float(atr_series.dropna().iloc[-1])
            close = float(hist["close"].iloc[-1])
            prev = hist["close"].iloc[-2] if len(hist) >= 2 else np.nan
            hi, lo = float(hist["high"].iloc[-1]), float(hist["low"].iloc[-1])
            closes = hist["close"]
            rows.append({
                "date": day, "symbol": sym, "rank": rank, "rvol": rvol,
                "rel_strength": float(rs_w.at[day, sym]),
                "close": tech.price, "atr": atr, "entry_idx": pos + 1,
                # Where the name came from (a candidate can be on several lists).
                "src_volume": sym in by_volume, "src_gainers": sym in gainers,
                "src_losers": sym in losers,
                # Everything below is known at the signal day close (no look-ahead).
                "day_ret": close / prev - 1,
                "range_pct": (hi - lo) / close,
                "close_loc": (close - lo) / (hi - lo) if hi > lo else 0.5,
                "ret5": close / closes.iloc[-6] - 1 if len(closes) >= 6 else np.nan,
                "ret20": close / closes.iloc[-21] - 1 if len(closes) >= 21 else np.nan,
                "dist_sma20": close / tech.sma_20 - 1, "dist_sma50": close / tech.sma_50 - 1,
                "atr_pct": atr / close if atr else np.nan,
                "adv20": float((hist["close"] * hist["volume"]).tail(20).mean()),
                "raw_price": float(raw_w.at[day, sym]),
                "rsi": tech.rsi_value, "adx": tech.adx_value, "bb_pctb": tech.bb_percent_b,
                "stoch_k": tech.stoch_k, "momentum_pct": tech.momentum_pct,
                "entry_gap": float(df["open"].iloc[pos + 1]) / close - 1,
                "spy_vs_sma200": float(spy_vs_sma200.at[day]),
                "spy_ret20": float(spy_ret20.at[day]),
                # real price / adjusted price on the signal day (1.0 unless it later split)
                "price_scale": float(raw_w.at[day, sym] / close_w.at[day, sym]),
                "entry_date": df.index[pos + 1], "entry_open": float(df["open"].iloc[pos + 1]),
                "bullish_votes": tech.bullish_votes, "signal_confidence": tech.signal_confidence,
                "reversal_alert": tech.reversal_alert, "rsi_divergence": tech.rsi_divergence,
                "macd_divergence": tech.macd_divergence, "obv_divergence": tech.obv_divergence,
            })
        if n % 20 == 0:
            print(f"  {day.date()}  {n + 1}/{len(test_days)} days, {len(rows)} candidates",
                  end="\r", flush=True)
    print()
    signals = pd.DataFrame(rows)
    cache.write_bytes(pickle.dumps(signals))
    return signals


def add_conviction(signals: pd.DataFrame, other_points: float) -> pd.DataFrame:
    """Attach the technical component and the assumed-total conviction to each signal.

    The technical component and penalties come from decision.compute_conviction (called
    with a neutral fundamental/news so only those two parts are read). `other_points`
    stands in for the fundamental + news contribution, which cannot be replayed.
    """
    tech, penalty = [], []
    for row in signals.itertuples(index=False):
        c = compute_conviction(
            bullish_votes=row.bullish_votes, signal_confidence=row.signal_confidence,
            fundamental_score=5, news_sentiment="Neutral",
            reversal_alert=row.reversal_alert, rsi_divergence=row.rsi_divergence,
            macd_divergence=row.macd_divergence, obv_divergence=row.obv_divergence,
        )
        tech.append(c.technical)
        penalty.append(c.penalty)
    out = signals.copy()
    out["technical"] = tech
    out["penalty"] = penalty
    out["conviction"] = (out["technical"] + other_points - out["penalty"]).clip(0, 100)
    return out


# ---------------------------------------------------------------------------
# Trades and portfolio
# ---------------------------------------------------------------------------

class Arrays:
    """Per-symbol price arrays as plain lists (fast scalar access in the trade loop)."""

    def __init__(self, bars: dict):
        self._bars = bars
        self._cache = {}

    def get(self, symbol: str):
        if symbol not in self._cache:
            df = self._bars[symbol]
            self._cache[symbol] = (df["open"].tolist(), df["high"].tolist(),
                                   df["low"].tolist(), df["close"].tolist(), df.index)
        return self._cache[symbol]


def outcomes_for(signals: pd.DataFrame, arrays: Arrays, cfg: ExitConfig) -> pd.DataFrame:
    """Simulate every signal as a trade under one exit configuration."""
    records = []
    for row in signals.itertuples(index=False):
        opens, highs, lows, closes, index = arrays.get(row.symbol)
        stop_pct = bounded_stop_pct(row.atr, row.close, cfg.atr_mult)
        out = simulate_trade(opens, highs, lows, closes, row.entry_idx, stop_pct, cfg)
        if out is None:
            records.append((np.nan, pd.NaT, np.nan, "", np.nan, np.nan, 0))
        else:
            records.append((stop_pct, index[out.exit_idx], out.exit_price, out.reason,
                            out.r_multiple, out.ret_pct, out.hold_days))
    cols = ["stop_pct", "exit_date", "exit_price", "reason", "r", "ret", "hold_days"]
    out_df = pd.concat([signals.reset_index(drop=True),
                        pd.DataFrame(records, columns=cols)], axis=1)
    return out_df.dropna(subset=["r"])


def take_trades(outcomes: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Signals at or above the conviction threshold, one open trade per symbol at a time.

    A hot stock stays on the screener for days; like the live agent (which holds below
    the add threshold), a new signal for a symbol is skipped while its previous trade
    is still open.
    """
    eligible = outcomes[outcomes["conviction"] >= threshold].sort_values(["entry_date", "rank"])
    open_until = {}
    keep = []
    for idx, row in zip(eligible.index, eligible.itertuples(index=False)):
        last_exit = open_until.get(row.symbol)
        if last_exit is not None and row.entry_date <= last_exit:
            continue
        open_until[row.symbol] = row.exit_date
        keep.append(idx)
    return eligible.loc[keep]


def simulate_portfolio(outcomes: pd.DataFrame, threshold: float, bars: dict,
                       start_equity: float = START_EQUITY) -> dict:
    """Run the trades through one cash account with the live sizing and limits.

    Applies conviction-scaled ATR risk sizing, the 15% position cap, the daily trade
    limit, cash-only buying (no margin), and the advisory size cuts for heavy
    exposure / low cash and a 10% drawdown. Returns the equity curve and the trades
    actually taken (with share counts and dollar P&L).
    """
    from decision import DEEP_DRAWDOWN_PCT
    from pm_agent import MAX_DAILY_TRADES, MAX_POSITION_PCT

    calendar = bars[BENCHMARK].index
    eligible = outcomes[outcomes["conviction"] >= threshold].sort_values(["entry_date", "rank"])
    by_entry = {d: g for d, g in eligible.groupby("entry_date")}
    days = calendar[calendar >= eligible["entry_date"].min()] if len(eligible) else calendar[:0]
    closes = {}

    def close_on(sym, day):
        series = closes.get(sym)
        if series is None:
            series = closes[sym] = bars[sym]["close"]
        pos = series.index.searchsorted(day, side="right") - 1
        return float(series.iloc[pos]) if pos >= 0 else np.nan

    cash, peak = start_equity, start_equity
    held = {}            # symbol -> dict(shares, units, exit_fill, entry_fill, row)
    taken, curve = [], []
    slip = SLIPPAGE_BPS / 10_000.0
    invested = 0.0       # market value of holdings at the PREVIOUS close (no peeking)

    for day in days:
        equity_open = cash + invested

        # Entries at the open, sized on equity before today's exits are known.
        buys = 0
        for row in (by_entry[day].itertuples(index=False) if day in by_entry else ()):
            if buys >= MAX_DAILY_TRADES or row.symbol in held:
                continue
            entry_fill = row.entry_open * (1 + slip)
            # Whole shares are counted at the real traded price; `units` converts that
            # to split-adjusted shares so P&L can use the adjusted price series.
            scale = getattr(row, "price_scale", 1.0)
            real_price = entry_fill * scale
            risk_budget = equity_open * risk_pct_for(row.conviction)
            shares = risk_budget / (row.stop_pct * real_price)
            if cash < 0.20 * equity_open or invested > 0.80 * equity_open:
                shares *= 0.5                                     # HEAVY EXPOSURE / LOW CASH
            if (equity_open / peak - 1) * 100 <= DEEP_DRAWDOWN_PCT:
                shares *= 0.5                                     # PORTFOLIO DRAWDOWN
            shares = min(shares, equity_open * MAX_POSITION_PCT / real_price, cash / real_price)
            shares = int(shares)
            if shares <= 0:
                continue
            units = shares * scale
            cash -= units * entry_fill
            invested += units * entry_fill
            held[row.symbol] = {"shares": shares, "units": units, "entry_fill": entry_fill,
                                "row": row, "exit_fill": row.exit_price * (1 - slip)}
            buys += 1

        # Exits that fall on this day.
        for sym in [s for s, p in held.items() if p["row"].exit_date <= day]:
            p = held.pop(sym)
            cash += p["units"] * p["exit_fill"]
            record = p["row"]._asdict()
            record.update(shares=p["shares"],
                          pnl=p["units"] * (p["exit_fill"] - p["entry_fill"]))
            taken.append(record)

        invested = sum(p["units"] * close_on(s, day) for s, p in held.items())
        equity = cash + invested
        peak = max(peak, equity)
        curve.append((day, equity, 1 - cash / equity if equity > 0 else 0.0))

    equity_curve = pd.DataFrame(curve, columns=["date", "equity", "exposure"]).set_index("date")
    return {"equity": equity_curve, "trades": pd.DataFrame(taken), "open_positions": len(held)}


def curve_stats(equity: pd.Series) -> dict:
    """Total return, CAGR, max drawdown and Sharpe for a daily equity series."""
    if len(equity) < 2:
        return {"total_return": 0.0, "cagr": 0.0, "max_drawdown": 0.0, "sharpe": 0.0}
    years = (equity.index[-1] - equity.index[0]).days / 365.25
    total = equity.iloc[-1] / equity.iloc[0] - 1
    daily = equity.pct_change().dropna()
    drawdown = (equity / equity.cummax() - 1).min()
    sharpe = daily.mean() / daily.std() * np.sqrt(252) if daily.std() > 0 else 0.0
    return {
        "total_return": float(total),
        "cagr": float((1 + total) ** (1 / years) - 1) if years > 0 and total > -1 else 0.0,
        "max_drawdown": float(drawdown),
        "sharpe": float(sharpe),
    }


# ---------------------------------------------------------------------------
# Walk-forward (sliding monthly window)
# ---------------------------------------------------------------------------

def r_as_of(trades: pd.DataFrame, cutoff, bars: dict) -> pd.Series:
    """Each trade's result as it stood just before `cutoff` — nothing later is used.

    A trade that had closed keeps its final R. A trade still open is marked to the last
    close before the cutoff. Without this, judging settings on a past window is unfair
    in both directions: counting final results lets long-running winners borrow gains
    from the future, while counting only closed trades leaves out every winner that is
    still running (stop-outs close fast, winners don't).
    """
    slip = SLIPPAGE_BPS / 10_000.0
    values = trades["r"].to_numpy(dtype=float).copy()
    still_open = (trades["exit_date"] >= cutoff).to_numpy()
    for i in np.flatnonzero(still_open):
        row = trades.iloc[i]
        closes = bars[row["symbol"]]["close"]
        pos = closes.index.searchsorted(cutoff) - 1
        if pos < row["entry_idx"]:
            values[i] = np.nan                       # entered on/after the cutoff
            continue
        ret = closes.iloc[pos] * (1 - slip) / (row["entry_open"] * (1 + slip)) - 1
        values[i] = ret / row["stop_pct"]
    return pd.Series(values, index=trades.index).dropna()


def walk_forward(trade_sets: dict, baseline_key, train_months: int = 12,
                 min_train_trades: int = 40, bars: Optional[dict] = None) -> pd.DataFrame:
    """Re-pick the best parameter set each month from the trailing window.

    `trade_sets` maps a parameter key -> DataFrame of trades (entry_date, exit_date, r).
    For each month M: every parameter set is scored on trades ENTERED in the
    `train_months` before M, valued as they stood when M began (r_as_of — open trades
    marked to market, so nothing unknown at the time is used). Without `bars`, only
    trades already closed by then are counted. The set with the highest average R
    (needing at least `min_train_trades`) is then applied to month M. Returns one row
    per month with the chosen key and the out-of-sample results (final trade outcomes)
    for the chosen and baseline sets.
    """
    all_entries = pd.concat([t["entry_date"] for t in trade_sets.values() if len(t)])
    if all_entries.empty:
        return pd.DataFrame()
    months = pd.period_range(all_entries.min().to_period("M"), all_entries.max().to_period("M"), freq="M")
    rows = []
    for month in months[train_months:]:
        month_start = month.to_timestamp()
        train_start = (month - train_months).to_timestamp()
        best_key, best_avg = None, -np.inf
        for key, trades in trade_sets.items():
            window = trades[(trades["entry_date"] >= train_start)
                            & (trades["entry_date"] < month_start)]
            if bars is not None:
                train_r = r_as_of(window, month_start, bars)
            else:
                train_r = window[window["exit_date"] < month_start]["r"]
            if len(train_r) >= min_train_trades and train_r.mean() > best_avg:
                best_key, best_avg = key, float(train_r.mean())
        if best_key is None:
            continue

        def month_r(key):
            t = trade_sets[key]
            return t[t["entry_date"].dt.to_period("M") == month]["r"]

        chosen, base = month_r(best_key), month_r(baseline_key)
        rows.append({
            "month": str(month), "chosen": best_key, "train_avg_r": best_avg,
            "chosen_trades": len(chosen), "chosen_total_r": float(chosen.sum()),
            "baseline_trades": len(base), "baseline_total_r": float(base.sum()),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------

def _pct(x: float) -> str:
    return f"{x * 100:+.1f}%"


def _stats_line(label: str, s: dict) -> str:
    pf = "inf" if s["profit_factor"] == float("inf") else f"{s['profit_factor']:.2f}"
    return (f"{label:<34}{s['trades']:>6}  {s['win_rate'] * 100:>5.1f}%  {s['avg_r']:>+6.2f}R  "
            f"{s['total_r']:>+8.1f}R  {s['avg_win_r']:>+5.2f}R  {s['avg_loss_r']:>+5.2f}R  {pf:>5}")


_STATS_HEADER = (f"{'':<34}{'trades':>6}  {'win':>6}  {'avg':>7}  {'total':>9}  "
                 f"{'avgW':>6}  {'avgL':>6}  {'PF':>5}")


def forward_return_table(signals: pd.DataFrame, bars: dict, horizon: int = 10) -> pd.DataFrame:
    """Does the technical score predict anything? Average forward return vs SPY by score.

    For every screener candidate (no threshold, no exits): return from the entry open
    to the close `horizon` bars later, minus SPY's return over the same dates.
    """
    table = add_excess(signals, bars, horizon).dropna(subset=["excess"])
    table["band"] = pd.cut(table["technical"] - table["penalty"],
                           bins=[-100, 10, 20, 30, 38, 100],
                           labels=["< 10", "10-20", "20-30", "30-38", ">= 38"])
    grouped = table.groupby("band", observed=True)["excess"]
    return pd.DataFrame({"signals": grouped.size(), "avg_excess": grouped.mean(),
                         "median_excess": grouped.median(),
                         "beat_spy": grouped.apply(lambda x: (x > 0).mean())})


def report_baseline(signals: pd.DataFrame, bars: dict, arrays: Arrays, other_points: float):
    cfg = live_exit_config()
    outcomes = outcomes_for(signals, arrays, cfg)
    trades = take_trades(outcomes, BUY_THRESHOLD)
    first, last = signals["date"].min().date(), signals["date"].max().date()

    print(f"\n=== BASELINE: live parameters, {first} to {last} ===")
    print(f"Screener candidates: {len(signals):,} over {signals['date'].nunique()} days "
          f"({len(signals) / signals['date'].nunique():.1f}/day)")
    print(f"Assumed fundamental + news contribution: {other_points:g} points  "
          f"->  BUY when technical - penalties >= {BUY_THRESHOLD - other_points:.1f}")
    print(f"Exits: {cfg.label()}\n")

    print("-- Does the technical score predict returns? (every candidate, 10-day return minus SPY)")
    print(f"{'technical - penalties':<24}{'signals':>8}{'avg':>9}{'median':>9}{'beat SPY':>10}")
    for band, r in forward_return_table(signals, bars).iterrows():
        print(f"{band:<24}{int(r['signals']):>8}{_pct(r['avg_excess']):>9}"
              f"{_pct(r['median_excess']):>9}{r['beat_spy'] * 100:>9.1f}%")

    print("\n-- Trades (one per symbol at a time, every qualifying signal, equal risk)")
    print(_STATS_HEADER)
    print(_stats_line("All trades", trade_stats(trades["r"])))
    for reason, grp in trades.groupby("reason"):
        print(_stats_line(f"  exit: {reason}", trade_stats(grp["r"])))
    for year, grp in trades.groupby(trades["entry_date"].dt.year):
        print(_stats_line(f"  entered {year}", trade_stats(grp["r"])))
    print(f"Average hold: {trades['hold_days'].mean():.1f} trading days")

    result = simulate_portfolio(outcomes, BUY_THRESHOLD, bars)
    equity = result["equity"]["equity"]
    if len(equity) > 1:
        spy = bars[BENCHMARK]["close"].reindex(equity.index).ffill()
        ps, ss = curve_stats(equity), curve_stats(spy)
        print(f"\n-- Portfolio (${START_EQUITY:,.0f} start, live sizing and limits, cash only)")
        print(f"{'':<12}{'return':>10}{'CAGR':>9}{'max DD':>9}{'Sharpe':>8}")
        print(f"{'Strategy':<12}{_pct(ps['total_return']):>10}{_pct(ps['cagr']):>9}"
              f"{_pct(ps['max_drawdown']):>9}{ps['sharpe']:>8.2f}")
        print(f"{'SPY hold':<12}{_pct(ss['total_return']):>10}{_pct(ss['cagr']):>9}"
              f"{_pct(ss['max_drawdown']):>9}{ss['sharpe']:>8.2f}")
        taken = result["trades"]
        still_open = int((taken["reason"] == "open").sum()) if len(taken) else 0
        print(f"Trades taken: {len(taken)}  |  average exposure: "
              f"{result['equity']['exposure'].mean() * 100:.0f}% of equity  |  "
              f"still open at the end (valued at the last close): {still_open}")


SWEEP_THRESHOLDS = (58.0, 62.0, 66.0, 70.0)
SWEEP_ATR_MULTS = (1.5, 2.0, 2.5, 3.0)
SWEEP_TAKE_PROFITS = (0.15, 0.30, 0.50, None)
SWEEP_TRAIL = (True, False)


def build_trade_sets(signals: pd.DataFrame, arrays: Arrays) -> dict:
    """Trades for every parameter combination -> {(threshold, ExitConfig): DataFrame}."""
    arm_r = live_exit_config().arm_r
    candidates = signals[signals["conviction"] >= min(SWEEP_THRESHOLDS)]
    sets = {}
    configs = [ExitConfig(m, tp, tr, arm_r) for m in SWEEP_ATR_MULTS
               for tp in SWEEP_TAKE_PROFITS for tr in SWEEP_TRAIL]
    for n, cfg in enumerate(configs):
        outcomes = outcomes_for(candidates, arrays, cfg)
        for threshold in SWEEP_THRESHOLDS:
            sets[(threshold, cfg)] = take_trades(outcomes, threshold)
        print(f"  simulated {n + 1}/{len(configs)} exit configurations", end="\r", flush=True)
    print()
    return sets


def _key_label(key) -> str:
    threshold, cfg = key
    return f"BUY>={threshold:g} {cfg.label()}"


def report_sweep(trade_sets: dict, baseline_key, bars: dict):
    entries = pd.concat([t["entry_date"] for t in trade_sets.values() if len(t)])
    split = (entries.min() + (entries.max() - entries.min()) * (2 / 3)).normalize()
    print(f"\n=== PARAMETER SWEEP: fit on entries before {split.date()}, check on entries after ===")
    print("(fit-period trades are valued as they stood on the split date)")
    rows = []
    for key, trades in trade_sets.items():
        fit = trade_stats(r_as_of(trades[trades["entry_date"] < split], split, bars))
        check = trade_stats(trades[trades["entry_date"] >= split]["r"])
        rows.append((key, fit, check))
    rows.sort(key=lambda r: -r[1]["avg_r"])

    def line(key, fit, check):
        mark = "  <- live" if key == baseline_key else ""
        return (f"{_key_label(key):<44}{fit['trades']:>6}{fit['avg_r']:>+9.2f}R"
                f"{check['trades']:>9}{check['avg_r']:>+10.2f}R{mark}")

    print(f"{'':<44}{'fit n':>6}{'fit avg':>10}{'check n':>9}{'check avg':>11}")
    print("Top 10 by fit-period average R:")
    for key, fit, check in rows[:10]:
        print(line(key, fit, check))
    print("Live parameters:")
    for key, fit, check in rows:
        if key == baseline_key:
            print(line(key, fit, check))
    fit_avgs = np.array([r[1]["avg_r"] for r in rows])
    check_avgs = np.array([r[2]["avg_r"] for r in rows])
    corr = np.corrcoef(fit_avgs, check_avgs)[0, 1] if len(rows) > 2 else float("nan")
    print(f"Across all {len(rows)} combinations: fit-vs-check correlation {corr:+.2f} "
          f"(near 0 = picking the best fit-period settings does not carry forward); "
          f"{(check_avgs > 0).mean() * 100:.0f}% were positive in the check period.")


def report_walk_forward(trade_sets: dict, baseline_key, bars: dict):
    wf = walk_forward(trade_sets, baseline_key, bars=bars)
    print("\n=== WALK-FORWARD: re-pick parameters monthly from the trailing 12 months ===")
    if wf.empty:
        print("Not enough history for a 12-month training window.")
        return
    switches = int((wf["chosen"] != wf["chosen"].shift()).sum() - 1)
    print(f"{'month':<9}{'re-fit choice':<44}{'n':>4}{'R':>8}   {'live n':>6}{'live R':>8}")
    for row in wf.itertuples(index=False):
        print(f"{row.month:<9}{_key_label(row.chosen):<44}{row.chosen_trades:>4}"
              f"{row.chosen_total_r:>+8.1f}   {row.baseline_trades:>6}{row.baseline_total_r:>+8.1f}")
    print(f"\nOut-of-sample totals over {len(wf)} months:")
    print(f"  Re-fit monthly : {wf['chosen_trades'].sum():>5} trades, {wf['chosen_total_r'].sum():>+8.1f}R, "
          f"{(wf['chosen_total_r'] > 0).mean() * 100:.0f}% of months positive")
    print(f"  Live parameters: {wf['baseline_trades'].sum():>5} trades, {wf['baseline_total_r'].sum():>+8.1f}R, "
          f"{(wf['baseline_total_r'] > 0).mean() * 100:.0f}% of months positive")
    print(f"  The re-fit changed its choice {switches} time(s) in {len(wf)} months.")


# ---------------------------------------------------------------------------
# Entry-rule study: which candidates are worth buying?
# ---------------------------------------------------------------------------
#
# The baseline report showed that, among screener candidates, a higher technical score
# predicted WORSE returns, and that the candidate pool is dominated by the day's top
# gainers (extended, news-driven names that tend to give the move back). This section
# tests entry filters on top of the live screener + conviction threshold.
#
# Method, and its limits:
#   - Outcome: 10-day return from the entry open minus SPY, averaged per DAY and then
#     across days (candidates on the same day are correlated, so signal-level averages
#     overstate precision).
#   - A rule only counts as promising if it beats the unfiltered pool in EVERY full
#     year, not just on average; and each rule is also checked on a hold-out period
#     (entries from FIT_END on) after being ranked on the fit period.
#   - The rules were suggested by whole-sample tables, so the hold-out is not fully
#     clean. ~15 rules x 3 years also means a few will look consistent by luck (a
#     random rule beats the pool in all three years about 1 time in 8).

STUDY_YEARS = (2023, 2024, 2025, 2026)     # 2023 holds only the last two months
FULL_YEARS = (2024, 2025, 2026)            # years with a full set of signals
FIT_END = pd.Timestamp("2025-01-01")       # entries before: fit; on/after: hold-out


def _excess_one(spy: pd.DataFrame, df: pd.DataFrame, entry_idx: int, entry_open: float,
                horizon: int) -> float:
    """Return from `entry_open` to the close `horizon` bars later, minus SPY's over the
    same dates (SPY from the entry day's open to the same exit close). NaN if the data
    ends first."""
    end = entry_idx + horizon - 1
    if end >= len(df):
        return np.nan
    s0 = spy.index.searchsorted(df.index[entry_idx])
    s1 = spy.index.searchsorted(df.index[end])
    if s0 >= len(spy) or s1 >= len(spy):
        return np.nan
    stock = df["close"].iloc[end] / entry_open - 1
    return float(stock - (spy["close"].iloc[s1] / spy["open"].iloc[s0] - 1))


def add_excess(signals: pd.DataFrame, bars: dict, horizon: int = 10) -> pd.DataFrame:
    """Add an `excess` column: each candidate's `horizon`-day return minus SPY's."""
    spy = bars[BENCHMARK]
    values = [_excess_one(spy, bars[row.symbol], row.entry_idx, row.entry_open, horizon)
              for row in signals.itertuples(index=False)]
    return signals.assign(excess=values)


def control_excess(bars: dict, signals: pd.DataFrame, horizon: int = 10, n: int = 12000,
                   seed: int = 3) -> pd.DataFrame:
    """Random liquid stock-days over the same dates: what picking at random earns.

    Same universe rules as the screener's gates (>= $10M average dollar volume, real
    price >= $5, history to warm up), same entry convention (the sampled day's
    open) and the same excess-return measure. Returns a frame with `date` and `excess`.
    """
    from screener import MIN_PRICE

    rng = np.random.default_rng(seed)
    spy = bars[BENCHMARK]
    symbols = [s for s in bars if s != BENCHMARK and len(bars[s]) > 300]
    first, last = signals["date"].min(), signals["date"].max()
    rows, attempts = [], 0
    while len(rows) < n and attempts < n * 60:
        attempts += 1
        sym = symbols[int(rng.integers(len(symbols)))]
        df = bars[sym]
        i = int(rng.integers(60, len(df) - horizon - 1))
        day = df.index[i]
        if day < first or day > last:
            continue
        prior = df.iloc[i - 20:i]
        raw = prior["raw_close"] if "raw_close" in prior else prior["close"]
        if (prior["close"] * prior["volume"]).mean() < MIN_AVG_DOLLAR_VOLUME \
                or raw.iloc[-1] < MIN_PRICE:
            continue
        value = _excess_one(spy, df, i, float(df["open"].iloc[i]), horizon)
        if not np.isnan(value):
            rows.append((day, value))
    return pd.DataFrame(rows, columns=["date", "excess"])


def clustered_mean(df: pd.DataFrame, col: str = "excess") -> float:
    """Average of per-day averages (every day counts once), NaN for an empty frame."""
    if df.empty:
        return np.nan
    return float(df.groupby("date")[col].mean().mean())


def clustered_t(df: pd.DataFrame, col: str = "excess") -> float:
    """t-statistic of the per-day averages against zero (NaN if too few days)."""
    daily = df.groupby("date")[col].mean()
    if len(daily) < 3 or daily.std() == 0:
        return np.nan
    return float(daily.mean() / (daily.std() / np.sqrt(len(daily))))


def period_means(df: pd.DataFrame, col: str = "excess") -> dict:
    """{'n', 'all', 2023, 2024, ...}: day-clustered mean overall and per signal year."""
    out = {"n": len(df), "all": clustered_mean(df, col)}
    years = df["date"].dt.year
    for year in STUDY_YEARS:
        out[year] = clustered_mean(df[years == year], col)
    return out


def _all_rows(d: pd.DataFrame) -> pd.Series:
    return pd.Series(True, index=d.index)


def _gainers_only(d: pd.DataFrame) -> pd.Series:
    return d["src_gainers"] & ~d["src_volume"] & ~d["src_losers"]


def _not_extended(d: pd.DataFrame) -> pd.Series:
    """The live screener's extension filter, in the backtest's timing.

    Uses the screener's own limits (MAX_DAY_MOVE, MAX_RVOL, MAX_ENTRY_GAP). Here the
    signal day is always the bar that flagged the name and the entry is the next open,
    so `entry_gap` is the overnight gap. Live, a name flagged by today's activity is
    bought the same day (no gap to test); only carry-over names from yesterday have one.
    """
    from screener import MAX_DAY_MOVE, MAX_ENTRY_GAP, MAX_RVOL
    return ((d["day_ret"] <= MAX_DAY_MOVE) & (d["rvol"] <= MAX_RVOL)
            & (d["entry_gap"].abs() <= MAX_ENTRY_GAP))


# (name, function(df) -> boolean mask).  Chosen in advance from the first-pass tables.
ENTRY_RULES = [
    ("not on day-gainers list only", lambda d: ~_gainers_only(d)),
    ("on most-active list", lambda d: d["src_volume"]),
    ("signal-day move <= +20%", lambda d: d["day_ret"] <= 0.20),
    ("signal-day move <= +10%", lambda d: d["day_ret"] <= 0.10),
    ("RVOL <= 5x", lambda d: d["rvol"] <= 5.0),
    ("entry within 3% of prior close", lambda d: d["entry_gap"].abs() <= 0.03),
    ("<= 15% above 20-day SMA", lambda d: d["dist_sma20"] <= 0.15),
    ("20-day gain <= 50%", lambda d: d["ret20"] <= 0.50),
    ("RSI <= 70", lambda d: d["rsi"] <= 70),
    ("closed in top half of day range", lambda d: d["close_loc"] >= 0.5),
    ("ATR <= 8% of price", lambda d: d["atr_pct"] <= 0.08),
    ("SPY above its 200-day SMA", lambda d: d["spy_vs_sma200"] > 0),
    ("not extended (live screener rule)", _not_extended),
    ("not extended + SPY uptrend", lambda d: _not_extended(d) & (d["spy_vs_sma200"] > 0)),
    ("contrarian: technical score < 20", lambda d: (d["technical"] - d["penalty"]) < 20),
]


def evaluate_rules(sig: pd.DataFrame, rules=ENTRY_RULES, fit_end=FIT_END) -> pd.DataFrame:
    """Score each entry rule against the unfiltered pool.

    `sig` needs an `excess` column (NaN rows are dropped). One row per rule, with the
    day-clustered mean excess overall, per signal year, and on the fit / hold-out
    split, plus how many full years the rule beat the unfiltered pool (`yrs_beat`)
    and was positive (`yrs_pos`).
    """
    sig = sig.dropna(subset=["excess"])
    base = period_means(sig)
    rows = []
    for name, fn in [("all candidates", _all_rows)] + list(rules):
        sub = sig[fn(sig).fillna(False)]
        m = period_means(sub)
        fit, hold = sub[sub["date"] < fit_end], sub[sub["date"] >= fit_end]
        beat = sum(1 for y in FULL_YEARS
                   if not np.isnan(m[y]) and not np.isnan(base[y]) and m[y] > base[y])
        pos = sum(1 for y in FULL_YEARS if not np.isnan(m[y]) and m[y] > 0)
        rows.append({
            "rule": name, "n": m["n"], "share": m["n"] / len(sig) if len(sig) else 0.0,
            "all": m["all"], **{y: m[y] for y in STUDY_YEARS},
            "yrs_beat": beat if name != "all candidates" else np.nan,
            "yrs_pos": pos, "fit": clustered_mean(fit), "fit_n": len(fit),
            "hold": clustered_mean(hold), "hold_n": len(hold),
            "t": clustered_t(sub),
        })
    return pd.DataFrame(rows)


def source_label(row) -> str:
    """Which stage-1 list(s) a candidate came from, e.g. 'gainers' or 'active+gainers'."""
    parts = [name for flag, name in ((row.src_volume, "active"), (row.src_gainers, "gainers"),
                                     (row.src_losers, "losers")) if flag]
    return "+".join(parts) or "none"


def bucket_table(sig: pd.DataFrame, feature: str, buckets: int = 5) -> pd.DataFrame:
    """Day-clustered mean excess by quantile bucket of one feature, overall and per year."""
    data = sig.dropna(subset=["excess", feature])
    if data.empty or data[feature].nunique() < 2:
        return pd.DataFrame()
    cut = pd.qcut(data[feature], q=buckets, duplicates="drop")
    rows = []
    for interval, grp in data.groupby(cut, observed=True):
        m = period_means(grp)
        rows.append({"bucket": f"{interval.left:.3g} to {interval.right:.3g}",
                     "n": m["n"], "all": m["all"], **{y: m[y] for y in STUDY_YEARS}})
    return pd.DataFrame(rows)


def year_returns(equity: pd.Series, start_equity: float = START_EQUITY) -> dict:
    """Calendar-year returns of a daily equity series (first year runs from the start)."""
    out, prev = {}, start_equity
    for year, grp in equity.groupby(equity.index.year):
        last = float(grp.iloc[-1])
        out[int(year)] = last / prev - 1
        prev = last
    return out


def pipeline_for_rules(outcomes: pd.DataFrame, bars: dict, rules=ENTRY_RULES,
                       threshold: float = BUY_THRESHOLD) -> pd.DataFrame:
    """The full live pipeline with each entry rule applied first.

    For each rule: keep only the signals it allows, then run the usual conviction
    threshold, ATR sizing, exits and portfolio limits. One row per rule.
    """
    rows = []
    for name, fn in [("all candidates (live)", _all_rows)] + list(rules):
        sub = outcomes[fn(outcomes).fillna(False)]
        result = simulate_portfolio(sub, threshold, bars)
        trades, equity = result["trades"], result["equity"]["equity"]
        stats = curve_stats(equity)
        rows.append({
            "rule": name, "trades": len(trades),
            "avg_r": float(trades["r"].mean()) if len(trades) else np.nan,
            "total": stats["total_return"], "max_dd": stats["max_drawdown"],
            "sharpe": stats["sharpe"], "years": year_returns(equity) if len(equity) else {},
        })
    return pd.DataFrame(rows)


def _pc(x) -> str:
    """Percentage cell, e.g. ' +1.2%'; 'n/a' for missing values."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "    n/a"
    return f"{x * 100:+6.1f}%"


def _year_cells(row: dict) -> str:
    return "".join(f"{_pc(row.get(y)):>9}" for y in STUDY_YEARS)


def report_entries(signals: pd.DataFrame, bars: dict, arrays: Arrays):
    sig = add_excess(signals, bars)
    scored = sig.dropna(subset=["excess"])
    first, last = signals["date"].min().date(), signals["date"].max().date()
    base = period_means(scored)
    control_df = control_excess(bars, signals)
    control = period_means(control_df)
    year_head = "".join(f"{y:>9}" for y in STUDY_YEARS)

    print(f"\n=== ENTRY-RULE STUDY: {len(sig):,} candidates, {first} to {last} ===")
    print("Outcome: 10-day return from the entry open minus SPY, averaged per day, then across days.")
    print(f"2023 holds only two months of signals. FIT = entries before {FIT_END.date()}, "
          f"HOLD = on/after.")
    print(f"\n{'':<46}{'n':>7}{'all':>9}{year_head}")
    print(f"{'Random liquid stock-days (control)':<46}{control['n']:>7}{_pc(control['all']):>9}"
          f"{_year_cells(control)}")
    print(f"{'All screener candidates':<46}{base['n']:>7}{_pc(base['all']):>9}{_year_cells(base)}")

    print("\n-- Where candidates come from (a name can be on several stage-1 lists)")
    labelled = scored.assign(source=[source_label(r) for r in scored.itertuples()])
    for source, grp in sorted(labelled.groupby("source"), key=lambda kv: -len(kv[1])):
        m = period_means(grp)
        print(f"{source:<46}{m['n']:>7}{_pc(m['all']):>9}{_year_cells(m)}")

    print("\n-- Each feature in quintiles (cut points over the whole sample)")
    for feature in ("day_ret", "rvol", "entry_gap", "dist_sma20", "ret20", "atr_pct",
                    "rsi", "close_loc", "spy_vs_sma200"):
        table = bucket_table(sig, feature)
        if table.empty:
            continue
        print(feature)
        for r in table.to_dict("records"):
            print(f"  {r['bucket']:<44}{r['n']:>7}{_pc(r['all']):>9}{_year_cells(r)}")

    ev = evaluate_rules(sig).to_dict("records")
    print("\n-- Entry rules on the unfiltered pool. beat = full years (2024-26) better than "
          "the pool; pos = full years above zero")
    print(f"{'rule':<46}{'kept':>5}{'all':>9}{year_head}   beat  pos")
    for r in ev:
        beat = "   -" if np.isnan(r["yrs_beat"]) else f"{int(r['yrs_beat']):>3}/3"
        print(f"{r['rule']:<46}{r['share'] * 100:>4.0f}%{_pc(r['all']):>9}{_year_cells(r)}"
              f"  {beat} {int(r['yrs_pos']):>2}/3")

    print(f"\n-- Fit -> hold-out (ranked on entries before {FIT_END.date()}, best fit first)")
    print(f"{'rule':<46}{'fit n':>6}{'fit':>9}{'hold n':>8}{'hold':>9}{'t (all)':>9}")
    for r in sorted(ev, key=lambda r: -(r["fit"] if not np.isnan(r["fit"]) else -9)):
        print(f"{r['rule']:<46}{r['fit_n']:>6}{_pc(r['fit']):>9}{r['hold_n']:>8}{_pc(r['hold']):>9}"
              f"{r['t']:>9.1f}")
    ctrl_fit = clustered_mean(control_df[control_df["date"] < FIT_END])
    ctrl_hold = clustered_mean(control_df[control_df["date"] >= FIT_END])
    print(f"{'Random liquid stock-days (control)':<46}{'':>6}{_pc(ctrl_fit):>9}{'':>8}"
          f"{_pc(ctrl_hold):>9}")

    print(f"\n-- Through the live pipeline: rule first, then conviction >= {BUY_THRESHOLD:g}, "
          f"ATR sizing, exits, portfolio limits")
    outcomes = outcomes_for(signals, arrays, live_exit_config())
    spy_close = bars[BENCHMARK]["close"]
    spy_span = spy_close[spy_close.index >= signals["date"].min()]
    spy_years = year_returns(spy_span, start_equity=float(spy_span.iloc[0]))
    print(f"{'':<46}{'trades':>7}{'avg R':>8}{'return':>9}{'max DD':>8}{'Sharpe':>7}{year_head}")
    print(f"{'SPY buy-and-hold':<46}{'':>7}{'':>8}"
          f"{_pc(float(spy_span.iloc[-1] / spy_span.iloc[0] - 1)):>9}{'':>8}{'':>7}"
          f"{_year_cells(spy_years)}")
    for r in pipeline_for_rules(outcomes, bars).to_dict("records"):
        if r["trades"] == 0:
            # e.g. "technical score < 20" can never reach the conviction threshold
            print(f"{r['rule']:<46}{0:>7}   no trade reaches conviction {BUY_THRESHOLD:g} under this rule")
            continue
        print(f"{r['rule']:<46}{r['trades']:>7}{r['avg_r']:>+8.2f}{_pc(r['total']):>9}"
              f"{_pc(r['max_dd']):>8}{r['sharpe']:>7.2f}{_year_cells(r['years'])}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Backtest the agent's deterministic pipeline.")
    parser.add_argument("command", nargs="?", default="report",
                        choices=("report", "sweep", "walkforward", "entries", "all"))
    parser.add_argument("--years", type=float, default=3.0, help="years of history to test")
    parser.add_argument("--refresh", action="store_true", help="re-download bars and rebuild signals")
    parser.add_argument("--other-points", type=float, default=ASSUMED_FUND_NEWS_POINTS,
                        help="assumed fundamental + news conviction points per signal")
    parser.add_argument("--no-entry-filter", action="store_true",
                        help="replay WITHOUT the screener's extension filter (pre-2026-11 behaviour)")
    args = parser.parse_args(argv)

    bars = load_bars(args.years, refresh=args.refresh)
    signals = add_conviction(build_signals(bars, args.years, refresh=args.refresh),
                             args.other_points)
    arrays = Arrays(bars)

    if args.command == "entries":
        report_entries(signals, bars, arrays)      # always studies the unfiltered pool
        return

    # report / sweep / walkforward replay the LIVE pipeline, which drops extended names.
    live = signals if args.no_entry_filter else signals[_not_extended(signals).fillna(False)]
    print(f"\nExtension filter {'OFF' if args.no_entry_filter else 'ON (live screener rule)'}: "
          f"{len(live):,} of {len(signals):,} candidates replayed")
    signals = live

    if args.command in ("report", "all"):
        report_baseline(signals, bars, arrays, args.other_points)
    if args.command in ("sweep", "walkforward", "all"):
        print("\nSimulating the parameter grid ...")
        trade_sets = build_trade_sets(signals, arrays)
        baseline_key = (BUY_THRESHOLD, live_exit_config())
        if args.command in ("sweep", "all"):
            report_sweep(trade_sets, baseline_key, bars)
        if args.command in ("walkforward", "all"):
            report_walk_forward(trade_sets, baseline_key, bars)


if __name__ == "__main__":
    # The Windows console defaults to cp1252; reports are plain ASCII but symbols and
    # log lines may not be.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    main()
