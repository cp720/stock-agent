# Agent Project — CLAUDE.md

## Project Overview

An AI-powered multi-agent stock trading system that analyzes equities using technical and fundamental analysis, then executes trades directly via Alpaca. All trading is **paper trading only** (Alpaca paper mode).

## Architecture

```
pm_agent.py          ← Entry point; orchestrates the Team + executes trades
├── fundamental_analyst.py   ← Fundamental Analyst Agent (yFinance via fundamental_tools.TrackedYFinanceTools)
├── technical_analyst.py     ← Technical Analyst Agent (Alpaca + pandas-ta)
└── market_news_analyst.py   ← Market News Analyst Agent (news_tools: Alpaca News API → Yahoo fallback, Google News RSS for macro)
news_tools.py        ← News toolkit + per-ticker record of whether any news was actually retrieved
fundamental_tools.py ← YFinanceTools wrapper that records whether real fundamental data was fetched per ticker
decision.py          ← Deterministic decision math: conviction score, BUY/SELL/HOLD mapping, risk-flag size cuts (pure — no LLM, no broker calls)
backtest.py          ← Historical replay of screener → technical → conviction → exits; parameter sweep and monthly walk-forward
screener.py          ← Dynamic watchlist generator (Alpaca ScreenerClient + yFinance)
trade_journal.py     ← Trade journal: Peewee models, P&L reporting, CLI
config.py            ← Loads all API keys from .env
watchlist.py         ← Static fallback watchlist (used if screener returns 0 results)
```

### Agent Team (Agno framework)
- **Portfolio Management Team** (`pm_agent.py`) — `agno.team.Team`, model: `gpt-4.1`
  - Coordinates the sub-agents and hands their judgments to the `decide_and_execute` tool. The LLM does **not** score, size, or execute — that is all Python (see [LLM vs. Code Boundary](#llm-vs-code-boundary))
- **Fundamental Analyst** (`fundamental_analyst.py`) — `agno.agent.Agent`, model: `gpt-4.1`
  - Uses `YFinanceTools` for valuation ratios, earnings, news, analyst consensus; outputs score 1–10
- **Technical Analyst** (`technical_analyst.py`) — `agno.agent.Agent`, model: `gpt-4.1`
  - Fetches 60-day OHLCV from Alpaca, calculates RSI-14 and ROC-10 via `pandas-ta`

## Key Dependencies

| Package | Purpose |
|---|---|
| `agno` | Agent/Team framework |
| `openai` | LLM backend (GPT-4.1) |
| `alpaca-py` | Historical data, company news (`NewsClient`), paper trading |
| `yfinance` | Fundamental data |
| `pandas-ta-openbb` | Technical indicators (RSI, ROC) |
| `peewee` | ORM for trade journal (SQLite) |
| `python-dotenv` | Secrets management |

## Environment Variables (`.env`)

```
ALPACA_API_KEY=          # Market data
ALPACA_API_SECRET=       # Market data
ALPACA_TRADING_API_KEY=  # Paper trading
ALPACA_TRADING_SECRET=   # Paper trading
ALPACA_BASE_URL=         # Alpaca base URL
OPENAI_API_KEY=          # OpenAI API
```

## Running the Project

```bash
# Activate virtual environment
source venv_agent/bin/activate   # or venv_agent

# Run full team analysis (screener runs automatically)
python pm_agent.py

# Sync broker-side exit fills into the journal / ratchet trailing stops (no analysis)
python pm_agent.py reconcile
python pm_agent.py trail

# Test the dynamic screener standalone
python screener.py

# Run individual agents standalone
python fundamental_analyst.py
python technical_analyst.py
```

## Dynamic Screener

Each run, `screener.py` replaces the static watchlist with a market-driven candidate list. The static `watchlist.py` is kept only as a fallback (used when the screener returns 0 results).

**Two-stage pipeline:**

| Stage | Source | What it pulls |
|---|---|---|
| Stage 1 | Alpaca `ScreenerClient` | Most actives (top 25 by volume) + top movers: gainers (15) + losers (15) |
| Stage 1 | yFinance `yf.screen()` | `"day_gainers"` (top 25) + `"most_actives"` (top 25) |
| Stage 2 | Alpaca daily bars | Filter by price ≥ $5, RVOL 1.5–5×, **not extended**, and 20-day relative strength ≥ SPY — rank by RVOL percentile + sector/theme boosts, cap at 15 |

**RVOL (Relative Volume)** = today's bar volume ÷ 30-day average volume. High RVOL signals unusual activity (earnings, news, institutional flow) — the key signal to prioritize for deeper analysis.

**Intraday RVOL adjustment:** during regular hours, "today's" daily bar is partial, so the naive ratio understates activity (a 10:30 run sees only ~25% of a normal day's volume). While the session is open, RVOL = `max(today ÷ (avg × expected_session_fraction), prior-day RVOL)`, where the expected fraction comes from a U-shaped intraday volume curve (`_INTRADAY_CUM_VOL_PROFILE`). This catches both "unusually active right now" and "was unusually active yesterday." Outside market hours the plain complete-bar ratio applies.

**"Not extended" filter (`_extension_reason`):** the 3-year entry study (see [Backtest / Revalidation](#backtest--revalidation)) found the screener's losses sit in its most extended candidates, so stage 2 drops a name when any of these holds:
- RVOL > `MAX_RVOL` (5×) — the highest-RVOL names were the *worst*, not the best;
- it is up more than `MAX_DAY_MOVE` (20%) on its **signal day** (the day whose activity qualified it);
- it is a **carry-over** name (qualified by *yesterday's* RVOL, quiet today) and today's price is more than `MAX_ENTRY_GAP` (3%) away from yesterday's close, in either direction.

The signal day is today's bar when today's (session-adjusted) RVOL is the larger one, otherwise yesterday's. Big *down* days are not extensions (the RS filter handles laggards). The filter runs before the 15-name cap, so extended names can't crowd ordinary ones out, and each drop is logged with its reason. Unlike the RS filter it is **strict**: if names are moving but every one is extended, `get_dynamic_watchlist()` returns an empty list and `run_watchlist()` sits the scan out (after still reconciling exits and ratcheting stops) rather than spending a full analysis run on the ~50-name static list. The static fallback still applies when sources fail or nothing passes price/RVOL. `backtest.py` imports the three limits, so the live rule and the replay share one definition.

Caveats: the rule was tested with the backtest's timing (signal at the close, entry at the next open). Live, a name flagged by *today's* activity is bought the same day — that same-day entry is not what was tested. Live RVOL is also IEX-only and, early in the session, a noisy scaled-up estimate, so the 5× cap will drop more names in the first half hour.

**SPY relative-strength filter:** momentum is cross-sectional — a high-RVOL name that is *underperforming* the market is usually an event (sell-off, earnings miss), not a theme. Stage 2 fetches SPY in the same batch bar request and requires each candidate's trailing 20-bar (~1 month) return to be ≥ SPY's (`RS_LOOKBACK_BARS`, `MIN_RELATIVE_STRENGTH`). Recent listings with fewer bars are compared over the history they have. The filter degrades gracefully: if SPY bars are unavailable, or applying it would drop every RVOL survivor, it is skipped for that run (logged) — it never empties the list on its own, so it can't trigger the static-watchlist fallback.

**Sector/theme overlay (ranking only — never drops a name):** each survivor's rank score is its RVOL percentile (0–1) plus two stackable boosts:
- `SECTOR_LEADER_BOOST` (+0.15) — the name's sector SPDR ETF is beating SPY over the 20-bar RS window ("strong stock in a strong group"). The 11 sector ETFs ride along in the same batch bar request.
- `THEME_CLUSTER_BOOST` (+0.15) — ≥ `THEME_CLUSTER_MIN` (2) survivors share the name's industry. Several names from one industry spiking together *is* the theme signal a per-ticker screen can't see.

Sector/industry membership comes from yFinance `.get_info()` and is cached permanently in `data/sector_cache.json` (one lookup per ticker, ever; failed lookups are not cached so an outage can't poison the cache). If sector data or SPY bars are unavailable, ranking degrades to pure RVOL-descending order.

**Scalability path (future):**
- News heat layer — article count from Alpaca's News API (`news_tools._fetch_alpaca_news`) in the last 24h as a tiebreaker
- Earnings calendar filter — avoid or target earnings via yfinance `.calendar`
- Sector concentration cap — limit to N tickers per sector
- FMP fundamental pre-filter — eliminate junk before running full analysis

## Trade Decision Logic

1. **Fundamental Score > 7** AND **Technical = Bullish (RSI not overbought, Momentum positive)** → BUY
2. **Fundamental Score < 4** AND **Technical = Bearish** → SELL (if held)
3. Otherwise → HOLD

**Position sizing:** ATR risk-based (see [Position Sizing](#position-sizing-atr-risk-based) below) — each BUY is sized so that hitting its ATR stop costs a conviction-scaled fraction of equity, capped at 15% of equity and available buying power.

## Trade Execution

Once `decide_and_execute()` has chosen BUY/SELL/HOLD in code, it submits the order through `execute_trade()` in `pm_agent.py` using Alpaca's paper trading API. `execute_trade` is no longer exposed to the LLM as a tool. Built-in safeguards:

- **Market hours check** — orders only submitted when market is open
- **No short selling** — SELL orders skipped if position not held
- **Sector concentration cap** — no sector's combined positions may exceed 30% of equity (`MAX_SECTOR_PCT`). The screener's theme overlay deliberately concentrates candidates in hot sectors and each BUY is sized independently, so without this cap six biotech names at 7% each (42% of equity in one correlated trade) would raise no flag. Enforced twice: `calculate_position_size` adds sector room as a sizing cap (Cap 3), and `execute_trade` reduces the BUY quantity to fit the remaining room (or skips when there is none) as a backstop. Sector membership comes from the screener's cached yFinance lookup (`data/sector_cache.json`); unknown sectors are exempt (fail open). Existing over-cap positions are never force-sold — the cap only stops new accumulation.
- **Same-ticker add cooldown** — no second BUY of a ticker within `ADD_COOLDOWN_DAYS` (1 ET trading day, counted from ET midnight). Signals come from daily bars, so intraday re-runs would otherwise re-buy the same names on the same information (including re-entering a position that just stopped out). Enforced twice: `run_watchlist()` drops these tickers via `_filter_recent_buys()` **before any analyst LLM runs** (saves the full analysis cost), and `execute_trade()` blocks the order as a backstop (also covers `run_single()`). Checked against Alpaca's filled BUY orders, not the journal. Accepted trade-off: a position bought this morning gets no afternoon SELL/CRITICAL_RISK re-evaluation — its broker-side bracket still protects it.
- **Max position size** — no single position > 15% of total equity (`MAX_POSITION_PCT`)
- **Daily trade limit** — max 10 trades per day (`MAX_DAILY_TRADES`)
- **Protective bracket on every BUY** — each BUY is submitted as an Alpaca **bracket order**: a market entry plus two OCO exit legs that live broker-side; the stop is then ratcheted up on winners by the trailing pass (see [Exit Management](#exit-management))
- **Fill polling** — after submitting, `execute_trade` polls the order (~12s) for the actual fill price instead of returning `pending`, so the journal records real entry/exit prices (required for `open_positions` lifecycle and exit reconciliation)
- **SELLs cancel bracket legs first** — a position's shares are reserved by its open bracket exit legs, so `execute_trade` cancels the ticker's open orders (OCO: canceling one leg cancels its sibling) before submitting a SELL. After a **partial** SELL, it re-arms an OCO stop-loss/take-profit on the remaining shares, priced off the latest trade (`_rearm_exit_bracket`)

The PM agent flow: Phase 0 (classify) → Phase 1 (investigate — three analyst reports) → **Phase 2 (one `decide_and_execute` call)** → Phase 3 (report the tool's result).

### LLM vs. Code Boundary

LLMs are kept off the decision and execution path. The models supply only three judgments; everything downstream is deterministic Python, so the same inputs always produce the same trade:

| Supplied by the LLM (arguments to `decide_and_execute`) | Computed in code |
|---|---|
| `fundamental_score` (1–10; `0` = analyst produced no score) | Technical indicators + the 8-vote tally (`technical_analyst.latest_technicals`) |
| `news_sentiment` (Positive / Mixed / Neutral / Negative) | Conviction score and BUY/SELL/HOLD mapping (`decision.py`) |
| `critical_risk` (bool) + free-text key metric / news summary | Held-position lookup, ATR sizing, risk-flag size cuts |
| | Order submission (`execute_trade`), thesis text, journal + signal snapshot |

`decide_and_execute()` in `pm_agent.py` does all of this in **one call**, so a trade can't be executed and then left un-journaled, and the model can't mis-add a score or invent a quantity. The team's tool list is the three read-only account tools plus `decide_and_execute`; `execute_trade`, `calculate_position_size`, `save_recommendation` and `log_trade_signals` are called by code only.

- **Same numbers the analyst saw** — `get_technical_indicators` caches its latest result per symbol (15 min); `latest_technicals()` reuses it so the conviction score is computed from the exact read the Technical Analyst reported, not a second fetch of a moving intraday bar.
- **Fundamental score must be backed by data** — the Fundamental Analyst uses `TrackedYFinanceTools` (`fundamental_tools.py`), which records per ticker whether each Yahoo call returned real data. Errors, empty results, and outage "skeleton" responses (identity fields present, every number null) count as failures. `decide_and_execute` accepts the score only if `get_stock_fundamentals`, `get_company_info`, or `get_key_financial_ratios` returned real data for that ticker in the last 30 minutes. Otherwise the score is **discarded**, which is treated like a missing score (HOLD), and the thesis plus `signal_snapshots.fundamental_key_metric` record `DISCARDED score N (reason)`. This catches both a Yahoo outage and a model that never called its tools. Income statements and analyst recommendations are tracked but don't count as evidence by themselves.
- **News sentiment must be backed by retrieved news** — `get_ticker_news` (`news_tools.py`) pulls the last 10 days of symbol-tagged articles from Alpaca's News API (same market-data keys), falling back to Yahoo Finance when Alpaca fails, has nothing, or can't take the symbol (indexes like `^GSPC`). Results are de-duplicated by headline and ranked company-focused first: articles tagged with ≤ `FOCUSED_MAX_SYMBOLS` (3) symbols come before broad multi-ticker market pieces, newest first within each group; each item carries `tickers_tagged`. Every call records how many articles came back for that ticker. If none did in the last 30 minutes, `decide_and_execute` scores a non-Neutral sentiment as **Neutral** (0 points) and records `DISCARDED sentiment X (reason)` in the thesis and `signal_snapshots.news_summary`. `critical_risk` is deliberately **not** gated by this check — it can only trim a held position, and ignoring a real fraud/bankruptcy flag costs more than a wrong trim.
- **Fails closed** — invalid arguments return an `error` (nothing traded or journaled). Missing technicals, a missing fundamental score, or unavailable positions can only produce HOLD; the one exception is a `CRITICAL_RISK` SELL of a known held position, which needs no score.
- **To change scoring weights or thresholds, edit `decision.py`** — not the prompt. `instructions/pm_instructions.py` no longer contains any math.
- `decision.py` has no Alpaca/Agno imports, so a backtest can call `compute_conviction` / `decide_action` directly.

### Conviction Score

There are no rigid pass/fail gates. `decision.compute_conviction()` blends every signal into a single **conviction score (0–100)**, and `decision.decide_action()` maps it to an action:

```
conviction = technical (0–45, votes/8 × 45 × ADX-confidence multiplier)
           + fundamental (0–40, score/10 × 40)
           + news (−15 to +15)
           − reversal/divergence penalties
```

- **≥ 62 → BUY** (size via ATR risk-based sizing — see below)
- **≤ 28 → SELL** (held positions only — no shorting)
- **29–61 → HOLD**
- Hysteresis: adding to a held position requires conviction ≥ 70. `CRITICAL_RISK: YES` still hard-overrides to SELL.
- Penalties stack independently: bearish reversal alert −12, double (RSI + MACD) bearish divergence −6, OBV bearish divergence −4.
- Agent SELLs trim 50% of the position (minimum one share); the bracket keeps protecting the rest.

The score is persisted to `signal_snapshots.conviction_score`. Use `python trade_journal.py signals` to see win rate by conviction band and recalibrate the 62/28 thresholds from realized P&L.

### Position Sizing (ATR risk-based)

For BUY actions, `decide_and_execute` calls `calculate_position_size` rather than using a fixed equity percentage. It sizes the position so that if the position's **ATR stop is hit, the loss equals a conviction-scaled fraction of equity**:

```
risk_pct       = 0.5% at conviction 62 → 1.5% at conviction 100   (RISK_PER_TRADE_MIN/MAX)
risk_budget    = equity × risk_pct
risk_per_share = bounded_ATR_stop_pct × price        (entry-side ATR stop reference)
shares         = risk_budget / risk_per_share
```

The share count is then capped at `MAX_POSITION_PCT` (15% of equity, accounting for any existing position), available buying power, and the 30% sector-concentration cap (`MAX_SECTOR_PCT` — remaining room in the ticker's sector); the tool reports which bound was binding. Because sizing uses a **bounded ATR distance**, volatile names get smaller positions and quiet names larger ones for identical dollar risk. Example at ~$80k equity: KO (low vol) ~116 shares at conviction 65; TSLA (high vol) ~18 shares at conviction 80 — same ~$500–800 risked. Falls back to the fixed 8% stop distance when ATR is unavailable.

> **Note:** the broker-side stop-loss leg attached at execution is placed at the **same bounded ATR distance** (5–15%) the position was sized for — both go through `_entry_stop_pct`. So the risk sized for and the stop actually placed agree, and realized dollar risk matches the budget rather than being capped tighter by a flat stop. (The take-profit leg remains a fixed +30%.)

## Exit Management

Exits are handled **broker-side**. Every BUY is submitted as an Alpaca **bracket order** (`OrderClass.BRACKET`) in `execute_trade()` — a market entry plus two OCO (one-cancels-other) exit legs that live at Alpaca:

- **Stop-loss leg** — a **volatility-adjusted** distance below the entry reference price: the same bounded ATR stop the position was sized for (`_entry_stop_pct` → `2.5 × ATR`, clamped to 5–15% of price; falls back to `STOP_LOSS_PCT` 8% when ATR is unavailable). High-momentum movers whose normal daily range exceeds 5% get a wider stop instead of being shaken out on ordinary noise; quiet names get a tighter one.
- **Take-profit leg** — `TAKE_PROFIT_BRACKET_PCT` (30%) above the entry reference price

Whichever leg fills first cancels the other. Because the legs are submitted with `TimeInForce.GTC` and live at the broker, **positions are protected 24/7 even when this program is not running**. Since a market entry's fill price is unknown at submission, the leg prices are derived from the latest IEX trade price (`_latest_price()`), so expect a few cents of slippage versus the exact ATR-stop / +30% targets.

**Consequences of the broker-side model:**

- There is no `manage_exits()` and no `python pm_agent.py exits` command anymore.
- When a bracket leg fills at Alpaca, this program isn't notified live, so the exit is journaled **after the fact** by reconciliation (see below), not at fill time.

### Trailing Stop Ratchet

The entry bracket's stop never moves on its own, so a position that runs up and reverses would round-trip back to a full -1R loss (5 of the first 6 closed trades died at the entry stop; the 1 winner ran to the +30% take-profit). `manage_trailing_stops()` in `pm_agent.py` converts those round-trips into breakeven-or-better exits. It runs automatically at the start of every `run_watchlist()` scan (after reconciliation), and standalone via:

```bash
python pm_agent.py trail
```

Per open position:

1. **High-water mark** — the highest daily high since the oldest open lot's entry date, persisted in `open_positions.high_water_mark` so the trail survives between runs. Without a journal lot (journaling gap) it degrades to the highest directly observed price.
2. **Arm at +1R** — once the HWM is ≥ `TRAIL_ARM_R` (1.0) stop-distances above entry, the stop ratchets to `max(entry, HWM − stop-distance)` — breakeven first, then a bounded-ATR-width trail below the high (same `_entry_stop_pct` distance used at entry).
3. **Up only, replaced in place** — stops never move down; moves smaller than `TRAIL_MIN_IMPROVEMENT_PCT` (0.25% of price) are skipped to avoid churn. The move uses Alpaca's **replace-order** endpoint on the stop leg itself, so the OCO linkage and take-profit leg are untouched and there is **no unprotected window** — the replace either succeeds or leaves the original stop in force.
4. **Never force-sells** — if price already fell back through the would-be trail level between runs, the existing stop stays in force rather than being jammed against the market. Mechanical code here never initiates a market SELL.
5. **Restores missing protection** — a position found with no live stop gets an OCO bracket armed at a bounded-ATR stop below the current price (any stray sell order reserving the shares, e.g. a lone take-profit, is canceled first — the one path with a brief unprotected window, healed by the next pass).

Two Alpaca API gotchas baked into the implementation: a bracket/OCO **stop sibling sits in `HELD` status** and does not appear in a `QueryOrderStatus.OPEN` listing (only the take-profit limit does), so leg detection fetches `ALL` orders and filters live statuses client-side; and **after-hours cancels can hang in `pending_cancel`**, so tickers with unsettled cancels/replaces are skipped until they settle rather than acted on blind. Known trade-off: ratcheting only happens when the program runs — a spike-and-reverse between scans exits at the last-set stop.

### Exit Reconciliation

Because bracket legs fill broker-side while this program is offline, `reconcile_broker_exits()` in `pm_agent.py` syncs those fills into the journal. It scans the last `RECONCILE_LOOKBACK_DAYS` (7) of **filled SELL orders**, and for any whose Alpaca `order_id` isn't already in `trade_decisions`, it writes a SELL `TradeDecision` and closes the matching open position(s) via the FIFO `close_oldest_position` path (computing realized P&L). It runs automatically at the start of every `run_watchlist()` scan, and standalone via:

```bash
python pm_agent.py reconcile
```

- **Idempotent** — exits are keyed by `order_id`, so re-running only picks up new fills.
- **Exits only** — entries are still journaled by the normal agent flow (`save_recommendation`). A reconciled exit is skipped if the journal has no matching open position for that ticker.

## Portfolio Risk Assessment

`decide_and_execute` calls `get_portfolio_risk_assessment()` for a comprehensive portfolio snapshot on every decision (the tool is also available to the team for portfolio questions). Returns five sections:

- **Exposure Summary** — total equity, cash, invested amount, cash/invested percentages, number of positions
- **Per-Position Detail** — for each holding: market value, cost basis, unrealized P&L ($ and %), portfolio weight %, intraday P&L
- **Sector Exposure** — market value and % of equity per sector (unresolvable sectors grouped under `Unknown`)
- **Risk Metrics** — largest position concentration, largest sector concentration, total unrealized P&L, intraday P&L, drawdown from peak equity, day-over-day change
- **Advisory Risk Flags** — human-readable warnings when thresholds are breached:
  - `HIGH CONCENTRATION` — single position ≥ 12% of equity
  - `SECTOR CONCENTRATION` — single sector ≥ 25% of equity (`SECTOR_WARN_PCT`; the 30% hard cap is enforced at sizing/execution)
  - `PORTFOLIO DRAWDOWN` — equity ≥ 5% below peak
  - `LOW CASH` — cash < 20% of equity
  - `HEAVY EXPOSURE` — invested > 80% of equity
  - `INTRADAY LOSS` — portfolio down > 1% today
  - `UNREALIZED LOSS` — total unrealized P&L ≤ -5%

Risk flags are **advisory only** — they never hard-block an action, but four of them shrink BUY sizes deterministically (`decision.risk_size_multiplier`). Each condition that fires halves the share count, and they stack:

- `HIGH CONCENTRATION` in the ticker being bought
- `SECTOR CONCENTRATION` in that ticker's sector
- `HEAVY EXPOSURE` or `LOW CASH` (counted once together)
- `PORTFOLIO DRAWDOWN` of 10% or worse from peak

A BUY whose size is cut to zero shares becomes a HOLD. `INTRADAY LOSS` and `UNREALIZED LOSS` are reported in the thesis but do not change size.

## Trade Journal / P&L Tracker

Every decision (BUY, SELL, HOLD, skipped, failed) is automatically logged to a SQLite database at `data/trade_journal.db` using Peewee ORM. Signal attribution data (all technical indicators, fundamental score, news sentiment) is written by `decide_and_execute` in the same call as the decision (via `save_recommendation` + `log_trade_signals`, which are plain code paths now, not LLM tools). The journaled thesis is assembled in code from the computed values.

**CLI reporting:**
```bash
python trade_journal.py report      # P&L summary + per-ticker breakdown
python trade_journal.py decisions   # Last 20 trade decisions
python trade_journal.py signals     # Per-signal attribution analysis
python trade_journal.py positions   # Open positions in journal
python trade_journal.py all         # All reports
```

**Schema:** 4 tables — `trade_decisions`, `signal_snapshots`, `open_positions`, `equity_snapshots`. Position lifecycle uses FIFO matching (oldest BUY closed first on SELL).

## Backtest / Revalidation

`backtest.py` replays the deterministic part of the pipeline on history, to check the fixed parameters and re-check them as markets drift (a sliding monthly window).

```bash
python backtest.py                # baseline report with the live parameters (3 years)
python backtest.py sweep          # 128-combination grid: first 2/3 of history vs last 1/3
python backtest.py walkforward    # re-pick parameters monthly from the trailing 12 months
python backtest.py entries        # which candidates are worth buying? entry-rule study
python backtest.py all
# options: --years N   --refresh (re-download)   --other-points X
#          --no-entry-filter (replay without the screener's extension filter)
```

`report`, `sweep` and `walkforward` replay the **live** pipeline, so they apply the screener's "not extended" filter (in the backtest's timing: signal at the close, entry at the next open, overnight gap as the entry gap; applied after the 15-name cap because the cached candidates are the unfiltered top 15). `entries` always studies the unfiltered pool.

**Replayed with the live code:** technical indicators and the 8-vote tally (`technical_analyst.analyze_bars`, the same function the live tool calls, fed history truncated at each past date), conviction math (`decision.py`), the bounded ATR stop and conviction-scaled risk sizing (`pm_agent` constants), the 15% position cap, daily trade limit, and the heavy-exposure / drawdown size cuts.

**Approximated:**
- *Screener stage 1* — historical "most active / top mover" lists don't exist, so each day's candidates are rebuilt from a liquid universe (listed NYSE/NASDAQ/AMEX symbols with ≥ $10M trailing 20-day average dollar volume): top 25 by volume + top 25 gainers + top 15 losers. Stage 2 (price ≥ $5, RVOL ≥ 1.5×, RS ≥ SPY, cap 15) is the live rule; the sector/theme boosts are omitted.
- *Fills* — entry at the next day's open; stops/targets checked on daily bars. A gap through the stop fills at the open (worse than −1R); a bar touching both stop and target counts as the stop. The trailing ratchet moves once per day. 5 bps slippage per side.

**Not replayed — read results with this in mind:**
- **Fundamental score and news sentiment** are LLM judgments with no history. Every signal gets the journal's average combined contribution (`ASSUMED_FUND_NEWS_POINTS`, 32.4), so the backtest measures the *screener + technical + exit rules*, not the analysts. The "does the technical score predict returns" table needs no assumption at all.
- Agent SELL signals, the sector cap, and adds to held positions.
- **Survivorship bias:** the universe is today's listed symbols, so delisted names are missing (flatters results). Volume is consolidated SIP, while the live screener sees IEX-only volume.

- **Split-adjusted vs real prices:** returns and indicators use split-adjusted bars, but the $5 price filter and whole-share sizing use `raw_close`, the price the stock actually traded at (`_attach_raw_close`). Without this, penny stocks that later reverse-split appear as expensive stocks in adjusted history, pass the price filter, and collapse — 8.7% of candidates in the first 3-year run were such names, averaging −24% vs SPY over 10 days.

**Reading the reports:** results are in **R** (multiples of the initial risk; a stop-out is −1R). The sweep's fit-vs-check correlation says whether the best-fitting parameters carry forward — zero or negative means tuning to history is curve-fitting. The walk-forward compares re-fitting monthly against simply keeping the live parameters. Whenever settings are judged on a past window, trades are valued as they stood at the window's end (`r_as_of`: closed trades keep their result, open ones are marked to market), so no later information leaks in.

**Use it to monitor, not to auto-tune.** In the 3-year runs (to 2026-11) no threshold/exit setting carried forward: the fit-vs-check correlation was −0.91 without the extension filter and −0.67 with it. Monthly re-fitting lost 505R vs −73R for the fixed parameters without the filter; with the filter it totalled +292R vs +57R, but +202R of that came from a single month (2024-11) of never-sell settings, and both were positive in only 44% of months. Re-run the reports periodically to see whether the signal still works rather than to pick new numbers.

**Results with the filter on (3 years to 2026-11-05):** 1,104 trades averaging +0.12R (2024 +0.09R, 2025 +0.15R, 2026 −0.05R); portfolio +39.2%, max drawdown −17.2%, Sharpe 0.70, vs SPY +68.2% / −19.0% / 1.21. Without the filter (`--no-entry-filter`): 2,723 trades at 0.00R, portfolio −13.7%, max drawdown −38%. Among unextended names the technical score is no longer clearly inverse — roughly flat across bands.

### Entry-rule study (`python backtest.py entries`)

Tests filters on top of the live screener + conviction threshold. Outcome = 10-day return from the entry open minus SPY, averaged **per day** then across days (same-day candidates are correlated). Every candidate is tagged with its stage-1 source (active / gainers / losers) and ~20 features known at the signal-day close (day move, RVOL, gap, distance from SMAs, ATR %, RSI, close location, SPY trend…). A rule only counts as promising if it beats the unfiltered pool in **every** full year, and rules are also ranked on a fit period and checked on a hold-out (`FIT_END` 2025-01-01). Caveats: the rules were suggested by whole-sample tables (the hold-out is not fully clean), and with ~15 rules a few look consistent by luck (a random rule beats the pool in 3 of 3 years about 1 time in 8).

First run (3 years to 2026-11, 9,118 candidates):
- **The candidate pool is two-thirds day-gainers** (66% came only from the gainers list; 77% were on it at all). Candidates averaged −1.7% vs SPY over 10 days; random liquid stock-days averaged 0.0%.
- **The damage is concentrated in extended names, consistently every year.** Top quintile by signal-day move (> +24%): −7.6%; RVOL > 5.8×: −6.6%; > 44% above the 20-day SMA: −9.1%; ATR > 9.5% of price: −9.8%; entry gap beyond ±2%: −5% to −6%. The other ~80% of candidates are roughly flat vs SPY. Note the screener's design treats high RVOL as the key signal; the data says the highest-RVOL names are the worst.
- **"Not extended" (signal-day move ≤ 20% and RVOL ≤ 5× and entry within 3% of the prior close)** keeps 49% of candidates, averages +0.2% (control: 0.0%), and beat the unfiltered pool in 3/3 years, in 7/7 half-years, and in all 100 threshold combinations tried (move 10–50%, RVOL 3–∞, gap 2–∞%). It removes harm; it does not add edge — kept names are at the random-pick level. The monthly "best fit" rules did not carry to the hold-out (the best fit rule, "on most-active list", went +2.0% → −2.7%).
- **Through the live pipeline** (rule first, then conviction ≥ 62, ATR sizing, exits): live rules −13.7% / max DD −38% vs "not extended" +39.2% / max DD −17% (Sharpe 0.70), but SPY buy-and-hold made +68.3% and beat it in every full year (2024: +11% vs +23%; 2025: +10% vs +16%; 2026: −4% vs +8%). A technical-score-below-20 rule (contrarian) cannot reach the buy threshold, so it cannot be tested through the live pipeline.

Bars and signals are cached in `data/backtest_cache/` (gitignored). History is reused for up to `CACHE_MAX_AGE_DAYS` (7); the signals cache is keyed by date range and feature version. A 3-year download is ~4M daily bars for ~4,400 symbols (~15 min); building signals from cached bars takes ~7 min; `entries` takes ~4 min.

## Two Virtual Environments

- `venv/` — base environment
- `venv_agent/` — alternate environment (also has `playhouse`/peewee, `soupsieve`)

Use whichever is active; both should have the required packages.

## Important Notes

- **Paper trading only** — `TradingClient(..., paper=True)` is hardcoded
- API keys must never be committed; they live in `.env` (gitignored)
