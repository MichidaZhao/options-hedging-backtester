"""Real-data adapter: Yahoo Finance option chains + underlying history.

US equity index/ETF options (SPY/SPX). SPY is American-exercise; near-month
ATM impact is minor for this study. Requires outbound network -- activate via
`default_source: yfinance` when network/MCP is available.
"""
import json
import urllib.request

CHART = "https://query1.finance.yahoo.com/v8/finance/chart/{ticker}?range={period}&interval={interval}"
OPT = "https://query1.finance.yahoo.com/v7/finance/options/{ticker}"


class YFinanceAdapter:
    def __init__(self, ticker="SPY"):
        self.ticker = ticker

    def _get(self, url):
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=10) as r:
            return json.load(r)

    def history(self, period="1y", interval="1d"):
        url = CHART.format(ticker=self.ticker, period=period, interval=interval)
        data = self._get(url)["chart"]["result"][0]
        ts = data["timestamp"]
        closes = data["indicators"]["quote"][0]["close"]
        return list(zip(ts, closes))

    def option_chain(self, date=None):
        url = OPT.format(ticker=self.ticker)
        if date:
            url += f"?date={date}"
        return self._get(url)["optionChain"]["result"][0]
