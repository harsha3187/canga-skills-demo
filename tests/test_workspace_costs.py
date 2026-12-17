"""Tests for the list-price estimate. Prices come from a synthetic catalog or a local server."""

import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest

from fraud_detection.workspace import costs
from fraud_detection.workspace.config import load_settings
from fraud_detection.workspace.costs import (
    PriceError,
    build_estimate,
    fetch_items,
    format_estimate,
    plan_lines,
    price_filter,
    prices_url,
    unit_price,
)

SETTINGS = Path(__file__).resolve().parents[1] / "azureml" / "workspace.toml"


@pytest.fixture
def settings():
    return load_settings(SETTINGS)


def _line(settings, label_start, region="eastus2"):
    return next(q for q in plan_lines(settings, region) if q.label.startswith(label_start))


@pytest.mark.parametrize(
    "fields",
    [
        (("armRegionName", "eastus2' or serviceName eq 'Storage"),),
        (("meterName", "D8s v3;"),),
        (("armRegionName", ""),),
        (("location", "East US 2"),),
    ],
)
def test_price_filter_refuses_values_and_fields_that_could_change_the_query(fields):
    with pytest.raises(PriceError):
        price_filter(fields)


def test_prices_url_round_trips_the_filter():
    fields = (("serviceName", "Bandwidth"), ("productName", "Rtn Preference: MGN"))

    query = parse_qs(urlsplit(prices_url("USD", fields)).query)

    assert query == {
        "currencyCode": ["'USD'"],
        "$filter": ["serviceName eq 'Bandwidth' and productName eq 'Rtn Preference: MGN'"],
    }


def test_estimate_prices_each_line_from_its_own_meter(settings, prices, synthetic_subtotal):
    estimate = build_estimate(settings, "eastus2", prices)

    lines = estimate.lines
    assert [line.category for line in lines] == [
        "compute",
        "compute",
        "compute",
        "hosting",
        "storage",
        "storage",
        "data",
    ]
    assert [line.quantity for line in lines] == pytest.approx(
        [34 + 34 * 300 / 3600 + 6, 30 * 24, 30 * 24, 2, 10, 30, 5]
    )
    assert [line.unit_price for line in lines] == pytest.approx(
        [1.0, 0.01, 0.005, 0.5, 0.02, 0.1, 0.08]
    )
    assert estimate.subtotal == pytest.approx(synthetic_subtotal)


def test_meter_checks_hold_when_the_api_ignores_the_filter(settings, catalog, synthetic_subtotal):
    everything = catalog(("eastus2", "westus3"))

    estimate = build_estimate(settings, "eastus2", lambda url: {"Items": everything})

    assert estimate.subtotal == pytest.approx(synthetic_subtotal)


def test_pages_are_followed_within_the_api(settings, catalog, make_prices):
    fake = make_prices(catalog(), page_size=1)

    assert unit_price(_line(settings, "Training"), "USD", fake) == 1.0
    assert len(fake.urls) == 4
    assert [urlsplit(url).netloc for url in fake.urls[1:]] == ["prices.azure.com:443"] * 3


@pytest.mark.parametrize(
    "link",
    [
        "https://example.com/api/retail/prices?x=1",
        "https://prices.azure.com/api/retail/prices/../other?x=1",
        "https://prices.azure.com:443/api/retail/prices/../other?x=1",
        "http://prices.azure.com/api/retail/prices?x=1",
        "https://prices.azure.com:8443/api/retail/prices?x=1",
        "https://prices.azure.com:0/api/retail/prices?x=1",
        "https://prices.azure.com:443:80/api/retail/prices?x=1",
        "https://prices.azure.com.example.com/api/retail/prices?x=1",
        "https://user@prices.azure.com/api/retail/prices?x=1",
        "https://[prices.azure.com]/api/retail/prices?x=1",
        "https://prices.azure.com/api/retail/prices?x=1#top",
        "https://prices.azure.com/api/retail/prices?x=1#",
        "https://prices.azure.com/api/retail/prices?x=1\r\nHost: example.com",
        "",
        False,
    ],
)
def test_next_page_links_outside_the_api_are_refused(link):
    with pytest.raises(PriceError, match="linked to a next page outside itself"):
        fetch_items(costs.PRICES_URL + "?a=1", lambda url: {"Items": [], "NextPageLink": link})


@pytest.mark.parametrize(
    ("page", "message"),
    [
        ({"Items": {}}, "without an Items list"),
        ({"Items": ["D8s v3"]}, "not an object"),
        (["Items"], "without an Items list"),
    ],
)
def test_unexpected_pages_are_refused(page, message):
    with pytest.raises(PriceError, match=message):
        fetch_items(costs.PRICES_URL + "?a=1", lambda url: page)


def test_paging_stops_at_the_page_cap():
    calls = []

    def endless(url):
        calls.append(url)
        return {"Items": [], "NextPageLink": costs.PRICES_URL + f"?page={len(calls)}"}

    with pytest.raises(PriceError, match="more than 20 pages"):
        fetch_items(costs.PRICES_URL + "?page=0", endless)
    assert len(calls) == costs.MAX_PAGES


REGISTRY_UNIT = "Standard Registry Unit"


def _change(items, **changes):
    return [{**item, **changes} if item["meterName"] == REGISTRY_UNIT else item for item in items]


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"unitOfMeasure": "1 Hour"}, "per 1/Day"),
        ({"retailPrice": float("nan")}, "not a number"),
        ({"retailPrice": -1}, "not a number"),
        ({"retailPrice": "0.1"}, "not a number"),
        ({"currencyCode": "EUR"}, "no list price"),
    ],
)
def test_registry_price_must_be_a_number_in_the_right_unit(
    settings, catalog, make_prices, changes, message
):
    fake = make_prices(_change(catalog(), **changes))

    with pytest.raises(PriceError, match=message):
        unit_price(_line(settings, "Container registry"), "USD", fake)


def test_vm_price_is_linux_pay_as_you_go_from_one_meter(settings, catalog, make_prices):
    # The catalog also has Windows, Spot, Low Priority and reservation prices for the same size.
    items = catalog()
    linux = next(item for item in items if item["productName"] == "Virtual Machines DSv3 Series")
    twin = {**linux, "productName": "Virtual Machines DSv3 Series Basic"}

    assert unit_price(_line(settings, "Training"), "USD", make_prices(items)) == 1.0
    with pytest.raises(PriceError, match="2 different meters"):
        unit_price(_line(settings, "Training"), "USD", make_prices([*items, twin]))
    with pytest.raises(PriceError, match="no list price"):
        unit_price(_line(settings, "Training", "westus3"), "USD", make_prices(items))


def test_format_names_the_subtotal_exclusions_and_privacy(settings, prices):
    estimate = build_estimate(settings, "eastus2", prices)

    text = format_estimate(estimate, fingerprint="abc123", what_if=False)
    what_if = format_estimate(estimate, fingerprint="abc123", what_if=True)

    assert "Cost estimate for eastus2 (fingerprint abc123)" in text
    assert f"Subtotal for modeled usage: {estimate.subtotal:.2f} USD" in text
    assert "Not included: Key Vault operations" in text
    assert "MCAPS" in text
    assert "Don't paste it into GitHub" in text
    assert "WHAT-IF" not in text
    assert "WHAT-IF: eastus2 is not the chosen region" in what_if


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        case = parse_qs(urlsplit(self.path).query)["case"][0]
        if case == "redirect":
            self.send_response(302)
            self.send_header("Location", "/api/retail/prices?case=ok")
            body = b""
        else:
            self.send_response(200)
            body = {"ok": b'{"Items": []}', "big": b" " * 64, "text": b"<html>"}[case]
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture
def local_api(monkeypatch):
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    monkeypatch.setattr(
        costs, "PRICES_URL", f"http://127.0.0.1:{server.server_port}/api/retail/prices"
    )
    monkeypatch.setattr(costs, "MAX_BYTES", 32)
    yield costs.PRICES_URL
    server.shutdown()
    server.server_close()
    thread.join()


def test_fetch_json_reads_one_capped_page_without_redirects(local_api):
    assert costs.fetch_json(f"{local_api}?case=ok") == {"Items": []}
    for case, message in [("redirect", "HTTP 302"), ("big", "too large"), ("text", "not JSON")]:
        with pytest.raises(PriceError, match=message):
            costs.fetch_json(f"{local_api}?case={case}")
    with pytest.raises(PriceError, match="outside"):
        costs.fetch_json("http://127.0.0.1:1/other?case=ok")
