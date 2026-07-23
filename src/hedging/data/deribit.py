"""Real-data adapter: Deribit public REST API (genuinely European BTC/ETH options).

No API key required. Requires outbound network -- activate by setting
`default_source: deribit` once network/MCP is available. Falls back to
synthetic in the sandbox (no egress).
"""
import json
import urllib.request

BASE = "https://api.deribit.com/api/v2"


class DeribitAdapter:
    def __init__(self, currency="BTC", option_type="call"):
        self.currency = currency
        self.option_type = option_type

    def _get(self, path, params=None):
        url = BASE + path
        if params:
            url += "?" + "&".join(f"{k}={v}" for k, v in params.items())
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=10) as r:
            return json.load(r)["result"]

    def index_price(self):
        name = f"{self.currency.lower()}_usd"
        return float(self._get("/public/get_index_price", {"index_name": name})["index_price"])

    def instruments(self):
        return self._get("/public/get_instruments", {"currency": self.currency, "kind": "option"})

    def ticker(self, instrument_name):
        return self._get("/public/ticker", {"instrument_name": instrument_name})

    # Mapping to the engine's MarketData interface (paths/cost_params) is added
    # once live data is wired in; the engine stays source-agnostic.
