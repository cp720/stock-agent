"""
news_tools.py
Custom Agno Toolkit providing reliable financial news search.

Two tools:
  get_ticker_news(ticker)         — Alpaca News API (symbol-tagged, timestamped), with
                                    Yahoo Finance as the fallback
  search_financial_news(query)    — Google News RSS: macro and sector free-text queries

Alpaca news uses the existing market-data keys; Yahoo and Google News need no key.

The module also records, in code, whether any news was actually retrieved for each
ticker (news_data_status). News sentiment moves the conviction score by up to 15
points either way, so pm_agent.decide_and_execute() neutralizes a sentiment the model
reported when no news source returned anything for that ticker.
"""

import json
import re
import threading
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from typing import Optional

import yfinance as yf
from agno.tools import Toolkit

from config import ALPACA_API_KEY, ALPACA_SECRET_KEY
from logger import get_logger

logger = get_logger(__name__)

# --- Alpaca news ---
NEWS_LOOKBACK_DAYS = 10        # matches the analyst's "past 10 days" window
NEWS_FETCH_LIMIT = 50          # Alpaca's per-request maximum
# Alpaca tags each article with every symbol it mentions. An article tagged with many
# symbols is usually a market/sector piece that only name-checks the company, so
# articles tagged with at most this many symbols are ranked first as "focused".
FOCUSED_MAX_SYMBOLS = 3

# --- News evidence tracking (read by pm_agent.decide_and_execute) ---
NEWS_DATA_MAX_AGE_S = 1800     # one analysis run; an hours-old fetch doesn't count
_NEWS_FETCHES: dict = {}       # SYMBOL -> (monotonic timestamp, article count, feed)
_LOCK = threading.Lock()       # agno may run member tool calls concurrently

_news_client = None            # created lazily so importing this module never hits the network

_PLAIN_SYMBOL = re.compile(r"[A-Z]{1,5}(\.[A-Z]{1,2})?")


def _get_news_client():
    global _news_client
    if _news_client is None:
        from alpaca.data.historical.news import NewsClient
        _news_client = NewsClient(ALPACA_API_KEY, ALPACA_SECRET_KEY)
    return _news_client


def _norm(symbol: str) -> str:
    """Normalize a ticker across Alpaca ('BRK.B') and Yahoo ('BRK-B') spellings."""
    return (symbol or "").strip().upper().replace("-", ".")


def _alpaca_symbol(ticker: str) -> Optional[str]:
    """The ticker in Alpaca's spelling, or None for symbols Alpaca news can't take
    (indexes like '^GSPC', anything that isn't a plain equity/ETF symbol)."""
    sym = _norm(ticker)
    return sym if _PLAIN_SYMBOL.fullmatch(sym) else None


def _fetch_alpaca_news(symbol: str) -> list:
    """Articles tagged with `symbol` over the lookback window, newest first.

    Each item: title, summary, published (ISO), source, url, tickers_tagged.
    Raises on API failure — the caller decides whether to fall back.
    """
    from alpaca.data.requests import NewsRequest

    response = _get_news_client().get_news(NewsRequest(
        symbols=symbol,
        start=datetime.now(timezone.utc) - timedelta(days=NEWS_LOOKBACK_DAYS),
        limit=NEWS_FETCH_LIMIT,
        include_content=False,
    ))
    items = []
    for article in response.data.get("news", []):
        items.append({
            "title": article.headline or "",
            "summary": (article.summary or "")[:350],
            "published": article.created_at.isoformat() if article.created_at else "",
            "source": article.source or "",
            "url": article.url or "",
            "tickers_tagged": len(article.symbols or []),
        })
    return items


def rank_news(items: list, max_results: int) -> list:
    """Pick the most relevant articles: company-focused first, then newest.

    Drops repeated headlines (the feed carries the same story from several sources),
    then orders focused articles (tagged with <= FOCUSED_MAX_SYMBOLS symbols) ahead of
    broad multi-ticker pieces, newest first within each group.
    """
    seen = set()
    unique = []
    for item in items:
        key = item.get("title", "").strip().lower()
        if key and key in seen:
            continue
        seen.add(key)
        unique.append(item)
    unique.sort(key=lambda i: i.get("published", ""), reverse=True)              # newest first
    unique.sort(key=lambda i: i.get("tickers_tagged", 1) > FOCUSED_MAX_SYMBOLS)  # stable sort
    return unique[:max_results]


def _record_news_fetch(ticker: str, count: int, feed: Optional[str]) -> None:
    with _LOCK:
        _NEWS_FETCHES[_norm(ticker)] = (time.monotonic(), count, feed)


def news_data_status(symbol: str, max_age_s: float = NEWS_DATA_MAX_AGE_S) -> dict:
    """Whether any news was actually retrieved for `symbol` recently.

    Returns {'ok': bool, 'articles': int, 'feed': str | None, 'note': str}. 'ok' is
    True only when a get_ticker_news call for this symbol returned at least one
    article within max_age_s.
    """
    with _LOCK:
        hit = _NEWS_FETCHES.get(_norm(symbol))
    if hit is None or time.monotonic() - hit[0] > max_age_s:
        return {"ok": False, "articles": 0, "feed": None,
                "note": "the Market News Analyst made no company-news call for this ticker"}
    _, count, feed = hit
    if count <= 0:
        return {"ok": False, "articles": 0, "feed": None,
                "note": "no news source returned any article for this ticker"}
    return {"ok": True, "articles": count, "feed": feed,
            "note": f"{count} article(s) retrieved from {feed}"}


def _reset_for_tests() -> None:
    global _news_client
    with _LOCK:
        _NEWS_FETCHES.clear()
    _news_client = None


class StockNewsTools(Toolkit):
    """
    Financial news toolkit: Alpaca News API for ticker news (Yahoo Finance fallback)
    and Google News RSS for macro / sector free-text search.
    """

    def __init__(self):
        super().__init__(name="stock_news_tools")
        self.register(self.get_ticker_news)
        self.register(self.search_financial_news)

    def get_ticker_news(self, ticker: str, max_results: int = 8) -> str:
        """
        Get news articles from the last 10 days for a specific stock or ETF ticker.
        Use this for company-specific news (earnings, M&A, executive changes, etc.).
        Also accepts ETF/index symbols for sector or macro news:
          '^GSPC' or 'SPY' → broad S&P 500 / market news
          'XLK'            → technology sector news
          'XLE'            → energy sector news
          'QQQ'            → NASDAQ-100 / growth tech news

        Articles about the company itself are listed first. 'tickers_tagged' is how many
        symbols an article is tagged with: 1-3 means it is about this company; a larger
        number means a broad market or sector piece that only mentions it, so give those
        less weight.

        Args:
            ticker: Stock or ETF symbol (e.g. 'NVDA', 'SPY', 'XLK').
            max_results: Number of news items to return (default 8).

        Returns:
            JSON string with a list of news items, each containing:
            title, summary, published (ISO timestamp), source, url, and (when the
            article came from the Alpaca feed) tickers_tagged.
            An empty list means no articles were found. An object with an 'error' key
            means the news sources failed: report that, do not guess.
        """
        items: list = []
        feed = None
        errors = []

        # Primary: Alpaca's symbol-tagged feed.
        symbol = _alpaca_symbol(ticker)
        if symbol:
            try:
                items = rank_news(_fetch_alpaca_news(symbol), max_results)
                feed = "alpaca"
                logger.info("Alpaca news: %d items for %s", len(items), ticker)
            except Exception as exc:
                logger.warning("Alpaca news failed for %s: %s", ticker, exc)
                errors.append(f"alpaca: {exc}")

        # Fallback: Yahoo Finance (Alpaca failed, had nothing, or can't take the symbol).
        if not items:
            try:
                items = self._yahoo_news(ticker, max_results)
                feed = "yahoo"
                logger.info("yfinance news: %d items for %s", len(items), ticker)
            except Exception as exc:
                logger.warning("yfinance news failed for %s: %s", ticker, exc)
                errors.append(f"yahoo: {exc}")

        _record_news_fetch(ticker, len(items), feed if items else None)

        if not items and errors:
            return json.dumps({"error": "; ".join(errors), "ticker": ticker})
        return json.dumps(items, indent=2)

    @staticmethod
    def _yahoo_news(ticker: str, max_results: int) -> list:
        """Company news from Yahoo Finance in the toolkit's common item shape."""
        raw = yf.Ticker(ticker).get_news(count=max_results)
        raw = raw[:max_results]   # defensive cap — yfinance may return more than count
        results = []
        for item in raw:
            content = item.get("content", {})
            url_obj = (
                content.get("canonicalUrl")
                or content.get("clickThroughUrl")
                or {}
            )
            results.append({
                "title": content.get("title", ""),
                "summary": content.get("summary", "")[:350],
                "published": content.get("pubDate", ""),
                "source": content.get("provider", {}).get("displayName", ""),
                "url": url_obj.get("url", ""),
            })
        return results

    def search_financial_news(self, query: str, max_results: int = 8) -> str:
        """
        Search for financial news using Google News RSS. No API key required.
        Use this for macro-economic, sector-wide, or multi-stock queries
        that cannot be retrieved by ticker alone.

        Examples:
            'Federal Reserve interest rate decision March 2026'
            'semiconductor sector AI chip tariffs supply chain'
            'S&P 500 market sentiment rally correction'
            'NVDA AAPL quarterly earnings results'

        Args:
            query: Free-text search query.
            max_results: Number of results to return (default 8).

        Returns:
            JSON string with a list of news items, each containing:
            title, url, published (RFC 2822 timestamp), source, summary.
        """
        try:
            encoded = urllib.parse.quote(query)
            url = (
                f"https://news.google.com/rss/search"
                f"?q={encoded}&hl=en-US&gl=US&ceid=US:en"
            )
            req = urllib.request.Request(
                url, headers={"User-Agent": "Mozilla/5.0 (compatible)"}
            )
            with urllib.request.urlopen(req, timeout=10) as resp:
                content = resp.read().decode("utf-8")

            root = ET.fromstring(content)
            channel = root.find("channel")
            items = channel.findall("item") if channel is not None else []

            results = []
            for item in items[:max_results]:
                source_el = item.find("source")
                results.append({
                    "title": item.findtext("title", ""),
                    "url": item.findtext("link", ""),
                    "published": item.findtext("pubDate", ""),
                    "source": source_el.text if source_el is not None else "",
                    "summary": item.findtext("description", "")[:300],
                })

            logger.info("Google News RSS: %d results for query '%s'", len(results), query)
            return json.dumps(results, indent=2)
        except Exception as exc:
            logger.warning("Google News RSS failed for query '%s': %s", query, exc)
            return json.dumps({"error": str(exc), "query": query})
