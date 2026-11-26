# AI Multi-Agent Stock Trading System

An AI-powered, multi-agent stock trading system that screens the market for unusually active stocks, analyzes them with a team of specialized LLM agents (technical, fundamental, and news), and executes risk-sized paper trades directly through [Alpaca](https://alpaca.markets/).

> ⚠️ **Paper trading only.** All orders go to Alpaca's paper trading environment (`paper=True` is hardcoded). This project is for education and experimentation — it is **not** financial advice, and nothing here should be used with real money without serious additional work.

## How It Works

Each run follows a single pipeline: screen the market → analyze candidates with an agent team → score conviction → size the position by risk → execute with broker-side protective exits → journal everything.

```
screener.py  ──►  pm_agent.py (Portfolio Management Team)  ──►  Alpaca (paper)
                    ├── technical_analyst.py    (Alpaca bars + pandas-ta)
                    ├── fundamental_analyst.py  (yFinance)
                    └── market_news_analyst.py  (yFinance news + Google News RSS)
                                │
                                ▼
                    trade_journal.py (SQLite via Peewee)
```

### 1. Dynamic Screener (`screener.py`)

Instead of a fixed watchlist, each run builds a market-driven candidate list in two stages:

- **Stage 1 — Candidate gathering:** Alpaca's `ScreenerClient` (top 25 most active by volume, top 15 gainers, top 15 losers) plus yFinance screens (`day_gainers`, `most_actives`, 25 each).
- **Stage 2 — Filtering:** candidates must trade at **≥ $5** with **RVOL between 1.5× and 5×** (today's volume ÷ 30-day average) and must not be **extended** — up more than 20% on the day that flagged them, or (for a name flagged by yesterday's activity) already more than 3% away from yesterday's close. Sorted by RVOL descending, capped at 15 tickers.

RVOL is intraday-aware: during market hours the partial daily bar is normalized against a U-shaped intraday volume curve so a 10:30 AM run isn't fooled by a half-finished session. The static list in `watchlist.py` is only a fallback if the screener's sources fail or nothing passes price/RVOL; if every active name is extended, the scan sits out instead.

The "not extended" rule comes from a 3-year backtest (`python backtest.py entries`): the screener's most extended candidates lost 6–10% against SPY over the following 10 days in every year tested, while the rest were roughly flat.

### 2. Agent Team (Agno framework)

The **Portfolio Management Team** (`pm_agent.py`) is an [Agno](https://github.com/agno-agi/agno) `Team` (GPT-4.1) that coordinates three sub-agents per ticker:

| Agent | Data source | Output |
|---|---|---|
| **Technical Analyst** | 60-day OHLCV from Alpaca, indicators via `pandas-ta` (RSI-14, ROC-10, ADX, ATR, and more) | Bullish/bearish vote tally |
| **Fundamental Analyst** | yFinance (valuation ratios, earnings, analyst consensus) | Fundamental score 1–10 |
| **Market News Analyst** | Custom toolkit (`news_tools.py`): Alpaca News API for company news (Yahoo Finance fallback) + Google News RSS for macro — no extra API key | News sentiment |

The PM agent then hands the analysts' three judgments (fundamental score, news sentiment, critical-risk flag) to a single `decide_and_execute` call. From there everything is deterministic Python — conviction scoring (`decision.py`), sizing, execution, and journaling — so LLMs stay off the decision and execution path.

### 3. Conviction Score

Rather than rigid pass/fail gates, signals blend into a single **0–100 conviction score**:

```
conviction = technical (0–45)  +  fundamental (0–40)  +  news (−15 to +15)
             − reversal/divergence penalties
```

- **≥ 62 → BUY** &nbsp;·&nbsp; **≤ 28 → SELL** (held positions only — no shorting) &nbsp;·&nbsp; **29–61 → HOLD**
- Adding to an existing position requires conviction **≥ 70** (hysteresis).
- A `CRITICAL_RISK: YES` flag hard-overrides to SELL.

Scores are persisted so thresholds can be recalibrated later from realized P&L (`python trade_journal.py signals`).

### 4. ATR Risk-Based Position Sizing

Each BUY is sized so that hitting its ATR-based stop loses a **conviction-scaled fraction of equity** (0.5% at conviction 62 up to 1.5% at conviction 100):

```
shares = (equity × risk_pct) / (bounded_ATR_stop_% × price)
```

Volatile names get fewer shares, quiet names more — the same dollars are at risk either way. The result is capped at 15% of equity per position and available buying power.

### 5. Broker-Side Exits (Bracket Orders)

Every BUY is submitted as an Alpaca **bracket order**: a market entry plus two GTC OCO exit legs that live at the broker —

- **Stop-loss** 5% below entry
- **Take-profit** 30% above entry

Because the legs live at Alpaca, **positions stay protected 24/7 even when this program isn't running**. Fills that happen while offline are synced back into the journal by an idempotent reconciliation pass (`python pm_agent.py reconcile`, also run automatically at the start of every scan).

### 6. Trade Safeguards

- Market-hours check before submitting orders
- No short selling — SELLs skipped when the position isn't held
- Same-ticker BUY cooldown (1 ET trading day) to stop intraday re-buys/pyramiding — enforced pre-analysis (saves LLM cost) and again at execution
- Max 15% of equity per position, max 10 trades per day
- SELLs cancel a position's open bracket legs first; partial SELLs re-arm a fresh OCO bracket on the remaining shares
- Advisory portfolio risk flags (concentration, drawdown, low cash, heavy exposure, intraday/unrealized loss) inform sizing decisions

### 7. Trade Journal (`trade_journal.py`)

Every decision — BUY, SELL, HOLD, skipped, failed — is logged to SQLite (`data/trade_journal.db`) via Peewee, along with a full signal snapshot (all indicators, fundamental score, news sentiment) for attribution analysis. Position lifecycle uses FIFO matching.

## Getting Started

### Prerequisites

- Python 3.11+
- An [Alpaca](https://alpaca.markets/) account (free) — market data keys + paper trading keys
- An [OpenAI](https://platform.openai.com/) API key (agents run on GPT-4.1)

### Installation

```bash
git clone <this-repo>
cd "Agent Project"

python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

pip install -r requirements.txt
```

### Configuration

Create a `.env` file in the project root (never commit it — it's gitignored):

```
ALPACA_API_KEY=          # Market data
ALPACA_API_SECRET=       # Market data
ALPACA_TRADING_API_KEY=  # Paper trading
ALPACA_TRADING_SECRET=   # Paper trading
OPENAI_API_KEY=          # OpenAI API
```

`config.py` validates these at startup and fails fast with a clear message if any are missing.

## Usage

```bash
# Full pipeline: screen the market, analyze each candidate, execute paper trades
python pm_agent.py

# Sync broker-side bracket exit fills into the journal (no new analysis)
python pm_agent.py reconcile

# Test the dynamic screener standalone
python screener.py

# Run individual analysts standalone
python technical_analyst.py
python fundamental_analyst.py

# Automated runs: scan at 10:00 AM and 2:00 PM ET on market days
# (requires: pip install schedule pandas-market-calendars)
python scheduler.py
```

### Reports

```bash
python trade_journal.py report      # P&L summary + per-ticker breakdown
python trade_journal.py decisions   # Last 20 trade decisions
python trade_journal.py signals     # Win rate by signal / conviction band
python trade_journal.py positions   # Open positions in the journal
python trade_journal.py all         # Everything
```

## Project Structure

```
pm_agent.py             Entry point — orchestrates the team, sizes and executes trades
screener.py             Dynamic watchlist generator (Alpaca ScreenerClient + yFinance)
technical_analyst.py    Technical Analyst agent (Alpaca bars + pandas-ta)
fundamental_analyst.py  Fundamental Analyst agent (yFinance)
market_news_analyst.py  Market News Analyst agent
news_tools.py           Custom Agno toolkit: yFinance news + Google News RSS
trade_journal.py        Peewee models, P&L reporting, CLI
scheduler.py            Twice-daily scheduled runs on NYSE market days
watchlist.py            Static fallback watchlist (used only if the screener returns 0)
config.py               Loads and validates API keys from .env
logger.py               Shared logging setup
instructions/           Agent prompt/instruction modules
tests/                  Pytest suite (screener, journal, news tools, PM tools, technicals)
data/                   SQLite trade journal (created at runtime)
```

## Tests

```bash
pytest
```

Covers the screener, trade journal, news tools, PM agent tools, and technical analyst.

## Roadmap Ideas

- News heat layer — 24h headline count as a screener tiebreaker
- Earnings calendar filter (avoid or deliberately target earnings)
- Sector concentration cap
- Fundamental pre-filter to cut junk candidates before full analysis
- Recalibrate conviction thresholds (62/28) from realized P&L

## Disclaimer

This software is provided for educational purposes only. It executes trades exclusively against a paper (simulated) brokerage account. Past performance of any strategy, simulated or otherwise, does not guarantee future results. Do not use this code with a live brokerage account.
