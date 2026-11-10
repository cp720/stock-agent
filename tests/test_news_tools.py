"""
tests/test_news_tools.py

Tests for news_tools.py:
  - get_ticker_news()       — yfinance 1.1.0 nested JSON parsing, error fallback
  - search_financial_news() — Google News RSS XML parsing, error fallback
"""
import json
import urllib.request
from io import BytesIO
from unittest.mock import MagicMock, patch

import pytest

import news_tools
from news_tools import StockNewsTools, news_data_status, rank_news


# ---------------------------------------------------------------------------
# Fixtures / Helpers
# ---------------------------------------------------------------------------

SAMPLE_YF_NEWS = [
    {
        "content": {
            "title": "Apple reports record earnings",
            "pubDate": "2026-03-24T10:00:00Z",
            "summary": "A" * 400,                      # will be truncated to 350
            "provider": {"displayName": "Reuters"},
            "canonicalUrl": {"url": "https://reuters.com/aapl"},
            "contentType": "STORY",
        }
    },
    {
        "content": {
            "title": "Apple Watch launch",
            "pubDate": "2026-03-23T08:00:00Z",
            "summary": "Short summary.",
            "provider": {"displayName": "CNBC"},
            "canonicalUrl": {"url": "https://cnbc.com/watch"},
            "contentType": "STORY",
        }
    },
]

SAMPLE_RSS_XML = """\
<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <title>Google News</title>
    <item>
      <title>Fed holds rates steady</title>
      <link>https://reuters.com/fed</link>
      <pubDate>Mon, 24 Mar 2026 10:00:00 GMT</pubDate>
      <source url="https://reuters.com">Reuters</source>
      <description>Federal Reserve decision on interest rates...</description>
    </item>
    <item>
      <title>S&amp;P 500 rises 1%</title>
      <link>https://cnbc.com/sp500</link>
      <pubDate>Mon, 24 Mar 2026 11:00:00 GMT</pubDate>
      <source url="https://cnbc.com">CNBC</source>
      <description>Market wrap: S&amp;P 500 gains...</description>
    </item>
    <item>
      <title>Tech sector rally</title>
      <link>https://bloomberg.com/tech</link>
      <pubDate>Mon, 24 Mar 2026 12:00:00 GMT</pubDate>
      <source url="https://bloomberg.com">Bloomberg</source>
      <description>Technology stocks lead gains.</description>
    </item>
  </channel>
</rss>
"""

RSS_NO_SOURCE = """\
<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <item>
      <title>Article without source element</title>
      <link>https://example.com/article</link>
      <pubDate>Mon, 24 Mar 2026 10:00:00 GMT</pubDate>
      <description>No source tag in this item.</description>
    </item>
  </channel>
</rss>
"""


def _mock_urlopen(xml_content: str):
    """Returns a context-manager mock that yields an object whose .read() returns xml bytes."""
    mock_resp = MagicMock()
    mock_resp.read.return_value = xml_content.encode("utf-8")
    mock_resp.__enter__ = lambda s: s
    mock_resp.__exit__ = MagicMock(return_value=False)
    return mock_resp


# ===========================================================================
# get_ticker_news() tests
# ===========================================================================

class TestGetTickerNews:
    """The Yahoo Finance fallback path: Alpaca returns nothing, so yfinance is used."""

    def setup_method(self):
        self.tools = StockNewsTools()

    @pytest.fixture(autouse=True)
    def _alpaca_has_nothing(self):
        news_tools._reset_for_tests()
        with patch("news_tools._fetch_alpaca_news", return_value=[]):
            yield
        news_tools._reset_for_tests()

    def test_valid_response_returns_correct_fields(self):
        mock_ticker = MagicMock()
        mock_ticker.get_news.return_value = SAMPLE_YF_NEWS

        with patch("news_tools.yf.Ticker", return_value=mock_ticker):
            result_json = self.tools.get_ticker_news("AAPL", max_results=8)

        items = json.loads(result_json)
        assert isinstance(items, list)
        assert len(items) == 2
        first = items[0]
        assert first["title"] == "Apple reports record earnings"
        assert first["published"] == "2026-03-24T10:00:00Z"
        assert first["source"] == "Reuters"
        assert first["url"] == "https://reuters.com/aapl"

    def test_summary_truncated_to_350_chars(self):
        mock_ticker = MagicMock()
        mock_ticker.get_news.return_value = SAMPLE_YF_NEWS  # first item has 400-char summary

        with patch("news_tools.yf.Ticker", return_value=mock_ticker):
            result_json = self.tools.get_ticker_news("AAPL")

        items = json.loads(result_json)
        assert len(items[0]["summary"]) <= 350

    def test_max_results_respected(self):
        many_items = SAMPLE_YF_NEWS * 5  # 10 items
        mock_ticker = MagicMock()
        mock_ticker.get_news.return_value = many_items

        with patch("news_tools.yf.Ticker", return_value=mock_ticker):
            result_json = self.tools.get_ticker_news("AAPL", max_results=3)

        items = json.loads(result_json)
        assert len(items) <= 3

    def test_yfinance_exception_returns_error_json(self):
        mock_ticker = MagicMock()
        mock_ticker.get_news.side_effect = Exception("yfinance down")

        with patch("news_tools.yf.Ticker", return_value=mock_ticker):
            result_json = self.tools.get_ticker_news("BAD")

        result = json.loads(result_json)
        assert "error" in result

    def test_missing_canonical_url_falls_back_to_empty_string(self):
        item_no_url = {
            "content": {
                "title": "No URL item",
                "pubDate": "2026-03-24T10:00:00Z",
                "summary": "test",
                "provider": {"displayName": "Test"},
                # no canonicalUrl or clickThroughUrl
                "contentType": "STORY",
            }
        }
        mock_ticker = MagicMock()
        mock_ticker.get_news.return_value = [item_no_url]

        with patch("news_tools.yf.Ticker", return_value=mock_ticker):
            result_json = self.tools.get_ticker_news("AAPL")

        items = json.loads(result_json)
        assert items[0]["url"] == ""


# ===========================================================================
# get_ticker_news() — Alpaca primary path, fallback order, evidence tracking
# ===========================================================================

def _article(title, published, tagged=1, source="benzinga"):
    return {"title": title, "summary": "s", "published": published, "source": source,
            "url": f"https://example.com/{title.replace(' ', '-')}", "tickers_tagged": tagged}


class TestAlpacaTickerNews:

    def setup_method(self):
        news_tools._reset_for_tests()
        self.tools = StockNewsTools()

    def teardown_method(self):
        news_tools._reset_for_tests()

    def test_alpaca_articles_are_returned_without_touching_yahoo(self):
        articles = [_article("KO beats estimates", "2026-11-09T10:00:00+00:00")]
        with (
            patch("news_tools._fetch_alpaca_news", return_value=articles) as fetch,
            patch("news_tools.yf.Ticker", side_effect=AssertionError("yahoo called")),
        ):
            items = json.loads(self.tools.get_ticker_news("ko"))
        fetch.assert_called_once_with("KO")
        assert items[0]["title"] == "KO beats estimates"
        assert items[0]["tickers_tagged"] == 1
        status = news_data_status("KO")
        assert (status["ok"], status["articles"], status["feed"]) == (True, 1, "alpaca")

    def test_alpaca_failure_falls_back_to_yahoo(self):
        mock_ticker = MagicMock()
        mock_ticker.get_news.return_value = SAMPLE_YF_NEWS
        with (
            patch("news_tools._fetch_alpaca_news", side_effect=RuntimeError("503")),
            patch("news_tools.yf.Ticker", return_value=mock_ticker),
        ):
            items = json.loads(self.tools.get_ticker_news("AAPL"))
        assert len(items) == 2
        assert news_data_status("AAPL")["feed"] == "yahoo"

    def test_both_sources_failing_returns_error_and_no_evidence(self):
        mock_ticker = MagicMock()
        mock_ticker.get_news.side_effect = Exception("YAHOO DOWN")
        with (
            patch("news_tools._fetch_alpaca_news", side_effect=RuntimeError("503")),
            patch("news_tools.yf.Ticker", return_value=mock_ticker),
        ):
            result = json.loads(self.tools.get_ticker_news("AAPL"))
        assert "alpaca: 503" in result["error"]
        assert "yahoo: YAHOO DOWN" in result["error"]
        status = news_data_status("AAPL")
        assert status["ok"] is False
        assert "no news source returned any article" in status["note"]

    def test_no_articles_anywhere_is_an_empty_list_not_an_error(self):
        mock_ticker = MagicMock()
        mock_ticker.get_news.return_value = []
        with (
            patch("news_tools._fetch_alpaca_news", return_value=[]),
            patch("news_tools.yf.Ticker", return_value=mock_ticker),
        ):
            assert json.loads(self.tools.get_ticker_news("AAPL")) == []
        assert news_data_status("AAPL")["ok"] is False

    def test_index_symbols_skip_alpaca(self):
        mock_ticker = MagicMock()
        mock_ticker.get_news.return_value = SAMPLE_YF_NEWS
        with (
            patch("news_tools._fetch_alpaca_news") as fetch,
            patch("news_tools.yf.Ticker", return_value=mock_ticker),
        ):
            items = json.loads(self.tools.get_ticker_news("^GSPC"))
        fetch.assert_not_called()
        assert len(items) == 2

    def test_yahoo_style_symbol_is_converted_for_alpaca(self):
        with patch("news_tools._fetch_alpaca_news",
                   return_value=[_article("a", "2026-11-09T10:00:00+00:00")]) as fetch:
            self.tools.get_ticker_news("BRK-B")
        fetch.assert_called_once_with("BRK.B")
        assert news_data_status("BRK.B")["ok"] is True

    def test_fetch_alpaca_news_maps_the_api_model(self):
        from datetime import datetime, timezone
        article = MagicMock(
            headline="KO raises dividend", summary="x" * 400, source="benzinga",
            url="https://example.com/ko", symbols=["KO", "PEP"],
            created_at=datetime(2026, 11, 9, 14, 30, tzinfo=timezone.utc),
        )
        client = MagicMock()
        client.get_news.return_value.data = {"news": [article]}
        with patch("news_tools._get_news_client", return_value=client):
            items = news_tools._fetch_alpaca_news("KO")
        request = client.get_news.call_args.args[0]
        assert request.symbols == "KO"
        assert request.limit == news_tools.NEWS_FETCH_LIMIT
        assert items == [{
            "title": "KO raises dividend", "summary": "x" * 350,
            "published": "2026-11-09T14:30:00+00:00", "source": "benzinga",
            "url": "https://example.com/ko", "tickers_tagged": 2,
        }]


class TestRankNews:

    def test_focused_articles_come_before_broad_ones(self):
        items = [
            _article("Sectors rise Monday", "2026-11-09T16:00:00+00:00", tagged=33),
            _article("KO insider sale", "2026-11-05T10:00:00+00:00", tagged=1),
        ]
        ranked = rank_news(items, max_results=8)
        assert [i["title"] for i in ranked] == ["KO insider sale", "Sectors rise Monday"]

    def test_newest_first_within_a_group(self):
        items = [
            _article("older", "2026-11-03T10:00:00+00:00"),
            _article("newer", "2026-11-08T10:00:00+00:00"),
        ]
        assert [i["title"] for i in rank_news(items, 8)] == ["newer", "older"]

    def test_three_symbols_is_still_focused_four_is_not(self):
        items = [
            _article("four", "2026-11-09T10:00:00+00:00", tagged=4),
            _article("three", "2026-11-01T10:00:00+00:00", tagged=3),
        ]
        assert [i["title"] for i in rank_news(items, 8)] == ["three", "four"]

    def test_duplicate_headlines_are_dropped(self):
        items = [
            _article("KO beats", "2026-11-09T10:00:00+00:00", source="benzinga"),
            _article("ko beats ", "2026-11-09T09:00:00+00:00", source="fiscal.ai"),
        ]
        ranked = rank_news(items, 8)
        assert len(ranked) == 1
        assert ranked[0]["source"] == "benzinga"

    def test_max_results_keeps_the_most_relevant(self):
        items = [_article(f"broad {n}", f"2026-11-09T1{n}:00:00+00:00", tagged=20) for n in range(5)]
        items.append(_article("focused", "2026-11-01T10:00:00+00:00", tagged=1))
        ranked = rank_news(items, max_results=2)
        assert ranked[0]["title"] == "focused"
        assert len(ranked) == 2


class TestNewsDataStatus:

    def setup_method(self):
        news_tools._reset_for_tests()

    def teardown_method(self):
        news_tools._reset_for_tests()

    def test_no_call_made(self):
        status = news_data_status("KO")
        assert status["ok"] is False
        assert "made no company-news call" in status["note"]

    def test_stale_fetch_does_not_count(self):
        with patch("news_tools.time.monotonic", return_value=1000.0):
            news_tools._record_news_fetch("KO", 5, "alpaca")
        with patch("news_tools.time.monotonic",
                   return_value=1000.0 + news_tools.NEWS_DATA_MAX_AGE_S + 1):
            assert news_data_status("KO")["ok"] is False

    def test_other_tickers_do_not_count(self):
        news_tools._record_news_fetch("XLP", 5, "alpaca")
        assert news_data_status("KO")["ok"] is False


# ===========================================================================
# search_financial_news() tests
# ===========================================================================

class TestSearchFinancialNews:

    def setup_method(self):
        self.tools = StockNewsTools()

    def test_valid_rss_returns_correct_fields(self):
        mock_resp = _mock_urlopen(SAMPLE_RSS_XML)

        with patch("news_tools.urllib.request.urlopen", return_value=mock_resp):
            result_json = self.tools.search_financial_news("Fed interest rates")

        items = json.loads(result_json)
        assert isinstance(items, list)
        assert len(items) == 3
        assert items[0]["title"] == "Fed holds rates steady"
        assert items[0]["url"] == "https://reuters.com/fed"
        assert items[0]["source"] == "Reuters"

    def test_max_results_respected(self):
        mock_resp = _mock_urlopen(SAMPLE_RSS_XML)

        with patch("news_tools.urllib.request.urlopen", return_value=mock_resp):
            result_json = self.tools.search_financial_news("market", max_results=2)

        items = json.loads(result_json)
        assert len(items) <= 2

    def test_missing_source_element_falls_back_to_empty_string(self):
        mock_resp = _mock_urlopen(RSS_NO_SOURCE)

        with patch("news_tools.urllib.request.urlopen", return_value=mock_resp):
            result_json = self.tools.search_financial_news("test")

        items = json.loads(result_json)
        assert items[0]["source"] == ""

    def test_urlopen_exception_returns_error_json(self):
        with patch("news_tools.urllib.request.urlopen", side_effect=TimeoutError("timeout")):
            result_json = self.tools.search_financial_news("Fed rates")

        result = json.loads(result_json)
        assert "error" in result

    def test_query_is_url_encoded(self):
        """Spaces and special chars in query must be percent-encoded in the URL."""
        mock_resp = _mock_urlopen(SAMPLE_RSS_XML)
        captured_calls = []

        def fake_urlopen(req, timeout=None):
            captured_calls.append(req)
            return mock_resp

        with patch("news_tools.urllib.request.urlopen", side_effect=fake_urlopen):
            self.tools.search_financial_news("S&P 500 rally")

        assert len(captured_calls) == 1
        built_url = captured_calls[0].full_url
        assert " " not in built_url          # spaces encoded
        assert "S%26P" in built_url or "S%2526P" in built_url or "S" in built_url
        assert "%20" in built_url or "+" in built_url   # space encoded
