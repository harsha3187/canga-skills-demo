"""Estimate the Phase 1 cost from public Azure list prices.

Prices come from the public Azure Retail Prices API, which needs no sign-in. The result is a
subtotal for the usage modeled here; the exclusions are printed with it. It names the region and
the plan's fingerprint, so keep it private and don't paste it into GitHub.
"""

from __future__ import annotations

import http.client
import json
import math
import re
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlencode, urlsplit

from fraud_detection.workspace.config import Settings

PRICES_URL = "https://prices.azure.com/api/retail/prices"
_DEFAULT_PORTS = {"http": 80, "https": 443}
MAX_PAGES = 20
MAX_BYTES = 5_000_000
TIMEOUT_SECONDS = 30

FILTER_FIELDS = (
    "serviceName",
    "armRegionName",
    "armSkuName",
    "productName",
    "skuName",
    "meterName",
    "priceType",
)
_FILTER_VALUE_RE = re.compile(r"[A-Za-z0-9 _.\-:()]+")
# The filter field priceType is returned as "type" on each price item.
_ITEM_KEYS = {"priceType": "type"}

EXCLUSIONS = (
    "Key Vault operations",
    "Application Insights and Log Analytics data ingestion",
    "storage transactions and other storage meters",
    "load balancer data processed",
    "container registry build tasks and storage above the included amount",
    "managed OS disks if billed separately",
    "taxes, support plans and any MCAPS or negotiated rates",
)

FetchJson = Callable[[str], Any]


class PriceError(RuntimeError):
    """A list price could not be fetched or did not match exactly one meter."""


@dataclass(frozen=True)
class MeterQuery:
    """One estimate line: how much is used and the exact list-price meter that bills it."""

    label: str
    category: str
    quantity: float
    unit: str
    fields: tuple[tuple[str, str], ...]
    exclude_product: tuple[str, ...] = ()
    exclude_sku: tuple[str, ...] = ()


@dataclass(frozen=True)
class LineItem:
    label: str
    category: str
    quantity: float
    unit: str
    unit_price: float

    @property
    def cost(self) -> float:
        return self.quantity * self.unit_price


@dataclass(frozen=True)
class Estimate:
    region: str
    currency: str
    lines: tuple[LineItem, ...]

    @property
    def subtotal(self) -> float:
        return math.fsum(line.cost for line in self.lines)


def price_filter(fields: tuple[tuple[str, str], ...]) -> str:
    """Build an OData filter from known fields and plain values, so nothing can be injected."""
    parts = []
    for field, value in fields:
        if field not in FILTER_FIELDS:
            raise PriceError(f"the price filter does not allow the field {field}")
        if not _FILTER_VALUE_RE.fullmatch(value):
            raise PriceError(
                f"the price filter value for {field} has characters that aren't allowed"
            )
        parts.append(f"{field} eq '{value}'")
    return " and ".join(parts)


def prices_url(currency: str, fields: tuple[tuple[str, str], ...]) -> str:
    query = urlencode({"currencyCode": f"'{currency}'", "$filter": price_filter(fields)})
    return f"{PRICES_URL}?{query}"


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _within_api(url: object) -> bool:
    """Whether url is PRICES_URL itself, with any query: same scheme, host, port and path.

    The parts are compared after parsing, because the API's next-page links add ":443". A user
    name, a "#", spaces or control characters are refused too, since urllib could read such a
    link differently from this check.
    """
    if not isinstance(url, str) or not url.isascii() or not url.isprintable():
        return False
    if " " in url or "#" in url:
        return False
    try:
        api, link = urlsplit(PRICES_URL), urlsplit(url)
        api_port, link_port = (
            _DEFAULT_PORTS.get(part.scheme) if part.port is None else part.port
            for part in (api, link)
        )
    except ValueError:
        return False
    return (
        link.scheme == api.scheme
        and link.hostname == api.hostname
        and link.username is None
        and link.password is None
        and link_port == api_port
        and link.path == api.path
    )


def fetch_json(url: str) -> Any:
    """GET one page from the price API, without redirects and with a size cap."""
    if not _within_api(url):
        raise PriceError("refusing a URL outside the Azure Retail Prices API")
    request = urllib.request.Request(
        url, headers={"Accept": "application/json", "User-Agent": "fraud-detection-estimate"}
    )
    opener = urllib.request.build_opener(_NoRedirect)
    try:
        with opener.open(request, timeout=TIMEOUT_SECONDS) as response:
            body = response.read(MAX_BYTES + 1)
    except urllib.error.HTTPError as error:
        error.close()
        raise PriceError(f"the price API answered HTTP {error.code}") from None
    except (OSError, http.client.HTTPException) as error:
        raise PriceError(f"the price API could not be reached ({type(error).__name__})") from None
    if len(body) > MAX_BYTES:
        raise PriceError("the price API returned a page that is too large")
    try:
        return json.loads(body)
    except ValueError:
        raise PriceError("the price API returned something that is not JSON") from None


def fetch_items(url: str, fetch: FetchJson) -> list[dict[str, Any]]:
    """Follow NextPageLink within the price API, up to MAX_PAGES pages, until it is null."""
    items: list[dict[str, Any]] = []
    for _ in range(MAX_PAGES):
        page = fetch(url)
        if not isinstance(page, dict) or not isinstance(page.get("Items"), list):
            raise PriceError("the price API returned a page without an Items list")
        if not all(isinstance(item, dict) for item in page["Items"]):
            raise PriceError("the price API returned an item that is not an object")
        items.extend(page["Items"])
        next_url = page.get("NextPageLink")
        if next_url is None:
            return items
        if not _within_api(next_url):
            raise PriceError("the price API linked to a next page outside itself")
        url = next_url
    raise PriceError(f"the price API returned more than {MAX_PAGES} pages")


def _matches(item: dict[str, Any], query: MeterQuery, currency: str) -> bool:
    if item.get("currencyCode") != currency:
        return False
    for field, value in query.fields:
        if item.get(_ITEM_KEYS.get(field, field)) != value:
            return False
    product = str(item.get("productName", ""))
    sku = str(item.get("skuName", ""))
    if any(word in product for word in query.exclude_product):
        return False
    return not any(word in sku for word in query.exclude_sku)


def unit_price(query: MeterQuery, currency: str, fetch: FetchJson) -> float:
    """The highest list price across the tiers of exactly one meter, in the expected unit."""
    items = fetch_items(prices_url(currency, query.fields), fetch)
    matches = [item for item in items if _matches(item, query, currency)]
    if not matches:
        raise PriceError(f"no list price was found for {query.label}")
    meters = {
        (item.get("productName"), item.get("skuName"), item.get("meterName")) for item in matches
    }
    if len(meters) != 1:
        raise PriceError(f"{query.label} matched {len(meters)} different meters, not exactly one")
    if any(item.get("unitOfMeasure") != query.unit for item in matches):
        raise PriceError(f"{query.label} is not priced per {query.unit}")
    prices = [item.get("retailPrice") for item in matches]
    if not all(
        isinstance(price, int | float)
        and not isinstance(price, bool)
        and math.isfinite(price)
        and price >= 0
        for price in prices
    ):
        raise PriceError(f"{query.label} has a list price that is not a number")
    return float(max(prices))


def _vm_fields(region: str, size: str) -> tuple[tuple[str, str], ...]:
    return (
        ("serviceName", "Virtual Machines"),
        ("armRegionName", region),
        ("armSkuName", size),
        ("priceType", "Consumption"),
    )


def plan_lines(settings: Settings, region: str) -> tuple[MeterQuery, ...]:
    """The modeled usage for one region, before prices are looked up."""
    compute = settings.compute
    jobs = settings.jobs
    hosting = settings.hosting
    inputs = settings.estimate
    idle_hours = jobs.planned_runs * compute.idle_time_before_scale_down / 3600
    linux_on_demand = {"exclude_product": ("Windows",), "exclude_sku": ("Spot", "Low Priority")}
    sku = inputs.registry_sku
    return (
        MeterQuery(
            f"Training nodes ({compute.size}): runs, idle tails and overhead",
            "compute",
            jobs.training_node_hours + idle_hours + inputs.overhead_node_hours,
            "1 Hour",
            _vm_fields(region, compute.size),
            **linux_on_demand,
        ),
        MeterQuery(
            "Cluster load balancer, all days",
            "compute",
            inputs.days * 24,
            "1 Hour",
            (
                ("serviceName", "Load Balancer"),
                ("armRegionName", "Global"),
                ("productName", "Load Balancer"),
                ("skuName", "Standard"),
                ("meterName", "Standard Included LB Rules and Outbound Rules"),
                ("priceType", "Consumption"),
            ),
        ),
        MeterQuery(
            "Cluster public IP allowance, all days",
            "compute",
            inputs.days * 24,
            "1 Hour",
            (
                ("serviceName", "Virtual Network"),
                ("armRegionName", region),
                ("productName", "IP Addresses"),
                ("skuName", "Standard"),
                ("meterName", "Standard IPv4 Static Public IP"),
                ("priceType", "Consumption"),
            ),
        ),
        MeterQuery(
            f"Online endpoint ({hosting.instance_count} x {hosting.instance_type})",
            "hosting",
            hosting.instance_count * hosting.max_hours,
            "1 Hour",
            _vm_fields(region, hosting.instance_type),
            **linux_on_demand,
        ),
        MeterQuery(
            "Workspace blob storage (Hot LRS)",
            "storage",
            inputs.storage_gb * inputs.days / 30,
            "1 GB/Month",
            (
                ("serviceName", "Storage"),
                ("armRegionName", region),
                ("productName", "General Block Blob v2"),
                ("skuName", "Hot LRS"),
                ("meterName", "Hot LRS Data Stored"),
                ("priceType", "Consumption"),
            ),
        ),
        MeterQuery(
            f"Container registry ({sku})",
            "storage",
            inputs.days,
            "1/Day",
            (
                ("serviceName", "Container Registry"),
                ("armRegionName", region),
                ("productName", "Container Registry"),
                ("skuName", sku),
                ("meterName", f"{sku} Registry Unit"),
                ("priceType", "Consumption"),
            ),
        ),
        MeterQuery(
            "Data transfer out to the internet",
            "data",
            inputs.egress_gb,
            "1 GB",
            (
                ("serviceName", "Bandwidth"),
                ("armRegionName", region),
                ("productName", "Rtn Preference: MGN"),
                ("skuName", "Standard"),
                ("meterName", "Standard Data Transfer Out"),
                ("priceType", "Consumption"),
            ),
        ),
    )


def build_estimate(settings: Settings, region: str, fetch: FetchJson = fetch_json) -> Estimate:
    currency = settings.estimate.currency
    lines = tuple(
        LineItem(
            query.label,
            query.category,
            query.quantity,
            query.unit,
            unit_price(query, currency, fetch),
        )
        for query in plan_lines(settings, region)
    )
    return Estimate(region, currency, lines)


def format_estimate(estimate: Estimate, *, fingerprint: str, what_if: bool) -> str:
    currency = estimate.currency
    out = [
        f"Cost estimate for {estimate.region} (fingerprint {fingerprint}), public list prices"
        f" in {currency}"
    ]
    if what_if:
        out.append(
            f"WHAT-IF: {estimate.region} is not the chosen region."
            " Don't use this to approve the plan."
        )
    label_width = max(len(line.label) for line in estimate.lines)
    out.append("")
    out.append(
        f"{'Item':<{label_width}}  {'Category':<8}  {'Quantity':>9}  {'Unit':<10}"
        f"  {'Unit price':>10}  {'Cost':>9}"
    )
    for line in estimate.lines:
        out.append(
            f"{line.label:<{label_width}}  {line.category:<8}  {line.quantity:>9.2f}"
            f"  {line.unit:<10}  {line.unit_price:>10.4f}  {line.cost:>9.2f}"
        )
    out.append("")
    out.append(f"Subtotal for modeled usage: {estimate.subtotal:.2f} {currency}")
    out.append("")
    out.append("Not included: " + "; ".join(EXCLUSIONS) + ".")
    out.append(
        "These are public list prices; an MCAPS subscription may be billed at other rates."
        " The highest price tier of each meter is used, so the subtotal leans high."
    )
    out.append("Keep this output private. Don't paste it into GitHub.")
    return "\n".join(out)
