"""
decision.py
Deterministic trade-decision math — no LLM, no broker calls, no I/O.

The analyst LLMs supply three judgments (fundamental score, news sentiment,
critical-risk flag). Everything downstream of those — the conviction score, the
BUY/SELL/HOLD mapping, the SELL quantity, and the advisory risk-flag size cuts —
is computed here so the same inputs always produce the same decision.

Kept free of Alpaca/Agno imports on purpose: pm_agent.decide_and_execute() wires
these functions to live data, and a backtest can call them directly.
"""

from dataclasses import dataclass, field
from typing import Optional

# --- Conviction score weights (0–100 total) ---
TECHNICAL_MAX = 45.0           # bullish_votes / 8 × 45 × ADX-confidence multiplier
FUNDAMENTAL_MAX = 40.0         # fundamental_score / 10 × 40
TOTAL_VOTES = 8

# ADX-derived signal_confidence scales the technical component: votes cast in a
# ranging market (ADX < 20) are less reliable than the same votes in a strong trend.
CONFIDENCE_MULTIPLIER = {"high": 1.00, "moderate": 0.85, "low": 0.60}

NEWS_ADJUSTMENT = {"positive": 15.0, "mixed": 5.0, "neutral": 0.0, "negative": -15.0}

# Reversal / divergence penalties. Each applies independently and they stack.
PENALTY_BEARISH_REVERSAL = 12.0    # reversal_alert == 'Potential Bearish Reversal'
PENALTY_DOUBLE_DIVERGENCE = 6.0    # RSI AND MACD both show bearish divergence
PENALTY_OBV_DIVERGENCE = 4.0       # obv_divergence == 'Bearish'

# --- Conviction → action thresholds ---
BUY_THRESHOLD = 62.0     # initiate a new position
ADD_THRESHOLD = 70.0     # hysteresis: adding to a held position needs a higher bar
SELL_THRESHOLD = 28.0    # sell/trim a held position

SELL_FRACTION = 0.50     # agent SELLs trim half the position; the bracket guards the rest

# --- Advisory risk-flag thresholds for BUY size cuts ---
HIGH_CONCENTRATION_PCT = 12.0      # this ticker's weight (matches the advisory flag)
SECTOR_CONCENTRATION_PCT = 25.0    # this ticker's sector weight (matches SECTOR_WARN_PCT)
DEEP_DRAWDOWN_PCT = -10.0          # portfolio drawdown from peak


@dataclass
class Conviction:
    """A conviction score with the components that produced it."""
    score: float
    technical: float
    fundamental: float
    news: float
    penalty: float
    bullish_votes: int
    signal_confidence: str
    fundamental_score: int
    news_sentiment: str
    penalties: list = field(default_factory=list)   # human-readable reasons

    # NOTE: strings built in this module end up in the journal, the log, and the
    # Windows console (cp1252), so they stick to characters cp1252 can encode —
    # '-', '>=', '<=' rather than the typographic minus / comparison signs.

    def formula(self) -> str:
        """One-line breakdown for the thesis, e.g.
        'Conviction 71.7/100 = technical 28.7 (6/8 × Moderate) + fundamental 28.0
        (score 7) + news +15 (Positive) - 0 penalty'."""
        penalty_txt = f"{self.penalty:g} penalty"
        if self.penalties:
            penalty_txt += f" ({'; '.join(self.penalties)})"
        return (
            f"Conviction {self.score:.1f}/100 = technical {self.technical:.1f} "
            f"({self.bullish_votes}/{TOTAL_VOTES} × {self.signal_confidence}) "
            f"+ fundamental {self.fundamental:.1f} (score {self.fundamental_score}) "
            f"+ news {self.news:+g} ({self.news_sentiment}) - {penalty_txt}"
        )


def normalize_sentiment(news_sentiment: str) -> str:
    """Return the canonical capitalized sentiment, or raise ValueError if unknown."""
    key = (news_sentiment or "").strip().lower()
    if key not in NEWS_ADJUSTMENT:
        raise ValueError(
            f"news_sentiment must be one of Positive, Mixed, Neutral, Negative — got "
            f"{news_sentiment!r}"
        )
    return key.capitalize()


def compute_conviction(
    bullish_votes: int,
    signal_confidence: str,
    fundamental_score: int,
    news_sentiment: str,
    reversal_alert: str = "None",
    rsi_divergence: str = "None",
    macd_divergence: str = "None",
    obv_divergence: str = "None",
) -> Conviction:
    """Blend every signal into a single 0–100 conviction score.

    conviction = technical (0–45) + fundamental (0–40) + news (−15..+15) − penalties,
    clamped to 0–100. Raises ValueError on out-of-range or unrecognized inputs so a
    malformed signal can never silently become a trade.
    """
    if not 0 <= bullish_votes <= TOTAL_VOTES:
        raise ValueError(f"bullish_votes must be 0–{TOTAL_VOTES} — got {bullish_votes}")
    if not 1 <= fundamental_score <= 10:
        raise ValueError(f"fundamental_score must be 1–10 — got {fundamental_score}")
    conf_key = (signal_confidence or "").strip().lower()
    if conf_key not in CONFIDENCE_MULTIPLIER:
        raise ValueError(
            f"signal_confidence must be High, Moderate, or Low — got {signal_confidence!r}"
        )
    sentiment = normalize_sentiment(news_sentiment)

    technical = (bullish_votes / TOTAL_VOTES) * TECHNICAL_MAX * CONFIDENCE_MULTIPLIER[conf_key]
    fundamental = (fundamental_score / 10.0) * FUNDAMENTAL_MAX
    news = NEWS_ADJUSTMENT[sentiment.lower()]

    penalty = 0.0
    reasons = []
    if reversal_alert == "Potential Bearish Reversal":
        penalty += PENALTY_BEARISH_REVERSAL
        reasons.append(f"bearish reversal -{PENALTY_BEARISH_REVERSAL:g}")
    if rsi_divergence == "Bearish Divergence" and macd_divergence == "Bearish Divergence":
        penalty += PENALTY_DOUBLE_DIVERGENCE
        reasons.append(f"double divergence -{PENALTY_DOUBLE_DIVERGENCE:g}")
    if obv_divergence == "Bearish":
        penalty += PENALTY_OBV_DIVERGENCE
        reasons.append(f"OBV divergence -{PENALTY_OBV_DIVERGENCE:g}")

    score = max(0.0, min(100.0, technical + fundamental + news - penalty))

    return Conviction(
        score=round(score, 1),
        technical=round(technical, 1),
        fundamental=round(fundamental, 1),
        news=news,
        penalty=penalty,
        bullish_votes=bullish_votes,
        signal_confidence=conf_key.capitalize(),
        fundamental_score=fundamental_score,
        news_sentiment=sentiment,
        penalties=reasons,
    )


def decide_action(conviction: Optional[float], held: bool, critical_risk: bool) -> tuple:
    """Map a conviction score to (action, reason).

    Critical risk is checked first and overrides the score. `conviction` may be
    None when a signal was unavailable — that can never produce a BUY or a
    score-driven SELL, only a HOLD (or the critical-risk SELL).
    """
    if critical_risk:
        if held:
            return "SELL", "CRITICAL RISK override — trimming the held position"
        return "HOLD", "CRITICAL RISK flagged — avoid; not held and no short selling"

    if conviction is None:
        return "HOLD", "conviction could not be scored (a signal was unavailable)"

    if conviction >= BUY_THRESHOLD:
        if not held:
            return "BUY", f"conviction {conviction:.1f} >= {BUY_THRESHOLD:g}"
        if conviction >= ADD_THRESHOLD:
            return "BUY", f"conviction {conviction:.1f} >= {ADD_THRESHOLD:g} (add to held position)"
        return "HOLD", (
            f"conviction {conviction:.1f} is below the {ADD_THRESHOLD:g} needed to add "
            f"to a held position"
        )

    if conviction <= SELL_THRESHOLD:
        if held:
            return "SELL", f"conviction {conviction:.1f} <= {SELL_THRESHOLD:g}"
        return "HOLD", f"conviction {conviction:.1f} <= {SELL_THRESHOLD:g} but not held — no short selling"

    return "HOLD", (
        f"conviction {conviction:.1f} is between {SELL_THRESHOLD:g} and {BUY_THRESHOLD:g}"
    )


def sell_quantity(held_qty: float) -> int:
    """Shares to sell on an agent SELL: half the position, at least one whole share."""
    if held_qty < 1:
        return 0
    return max(1, int(held_qty * SELL_FRACTION))


def risk_size_multiplier(ticker: str, sector: Optional[str], risk: dict) -> tuple:
    """Advisory BUY-size cut from the portfolio risk snapshot → (multiplier, reasons).

    Each condition that fires halves the size, and they stack (two conditions →
    one quarter). These only shrink a BUY; they never flip the action by themselves
    unless the result rounds to zero shares. `risk` is the dict returned by
    get_portfolio_risk_assessment(); missing sections simply don't fire.
    """
    multiplier = 1.0
    reasons = []

    for pos in risk.get("positions") or []:
        if pos.get("ticker") == ticker and pos.get("weight_pct", 0.0) >= HIGH_CONCENTRATION_PCT:
            multiplier *= 0.5
            reasons.append(f"HIGH CONCENTRATION ({ticker} is {pos['weight_pct']:.1f}% of equity)")
            break

    if sector:
        sector_pct = ((risk.get("sector_exposure") or {}).get(sector) or {}).get("pct", 0.0)
        if sector_pct >= SECTOR_CONCENTRATION_PCT:
            multiplier *= 0.5
            reasons.append(f"SECTOR CONCENTRATION ({sector} is {sector_pct:.1f}% of equity)")

    flags = risk.get("risk_flags") or []
    if any(f.startswith(("HEAVY EXPOSURE", "LOW CASH")) for f in flags):
        multiplier *= 0.5
        reasons.append("HEAVY EXPOSURE / LOW CASH")

    drawdown = (risk.get("risk_metrics") or {}).get("drawdown_from_peak", 0.0)
    if drawdown <= DEEP_DRAWDOWN_PCT:
        multiplier *= 0.5
        reasons.append(f"PORTFOLIO DRAWDOWN ({drawdown:.1f}% from peak)")

    return multiplier, reasons
