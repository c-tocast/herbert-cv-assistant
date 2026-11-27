"""Token / cost accounting and the per-session budget gate (Anthropic only).

Prices are USD per million tokens and live in ONE table (PRICES). Cache read
= 0.1x input and cache write (5 min TTL) = 1.25x input unless the model has an
explicit price. Costs are only computed for Anthropic models; other providers
report tokens (when the API returns them) with cost 0.
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from typing import Any, Mapping

DEFAULT_BUDGET_USD = 0.50
MAX_BUDGET_USD = 100.0
CHARS_PER_TOKEN = 2.5  # conservative pre-estimate only (no count_tokens request)
CACHE_WRITE_MULT = 1.25  # worst case: the whole input is written to the cache


@dataclass(frozen=True)
class Price:
    input: float
    output: float
    cache_read: float | None = None  # None -> 0.1x input
    cache_write: float | None = None  # None -> 1.25x input (5 min)

    @property
    def read(self) -> float:
        return self.cache_read if self.cache_read is not None else self.input * 0.1

    @property
    def write(self) -> float:
        return self.cache_write if self.cache_write is not None else self.input * 1.25


# USD per MTok. THE price table.
PRICES: dict[str, Price] = {
    "claude-haiku-5-5": Price(0.10, 0.50),
    "claude-sonnet-5-5": Price(2.0, 10.0, cache_read=0.10),
    "claude-opus-5-5": Price(4.0, 20.0, cache_read=0.20),
}
# Unknown models are billed at the most expensive known price (fail safe).
_FALLBACK_PRICE = max(PRICES.values(), key=lambda p: p.output)


def price_for(model: str) -> Price:
    return PRICES.get(model, _FALLBACK_PRICE)


def normalise_usage(raw: Any) -> dict[str, int]:
    """Any usage object / mapping -> {input,output,cache_read,cache_write} ints.
    Accepts Anthropic names (input_tokens, output_tokens, cache_read_input_tokens,
    cache_creation_input_tokens) and OpenAI names (prompt_tokens,
    completion_tokens). Missing / invalid values count as 0."""

    def get(*names: str) -> int:
        for n in names:
            v = raw.get(n) if isinstance(raw, Mapping) else getattr(raw, n, None)
            if isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0:
                return int(v)
        return 0

    if raw is None:
        return {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0}
    return {
        "input": get("input_tokens", "prompt_tokens", "input"),
        "output": get("output_tokens", "completion_tokens", "output"),
        "cache_read": get("cache_read_input_tokens", "cache_read"),
        "cache_write": get("cache_creation_input_tokens", "cache_write"),
    }


def cost_usd(model: str, usage: Any) -> float:
    """Cost in USD of one call. `usage` as in normalise_usage()."""
    u = normalise_usage(usage)
    p = price_for(model)
    return (
        u["input"] * p.input + u["output"] * p.output
        + u["cache_read"] * p.read + u["cache_write"] * p.write
    ) / 1_000_000


def estimate_input_cost(model: str, chars: int) -> float:
    """Estimated input cost of a request of `chars` characters (uncached)."""
    return (chars / CHARS_PER_TOKEN) * price_for(model).input / 1_000_000


def worst_case_cost(model: str, chars: int, max_out: int, *, fallback: bool = False) -> float:
    """Conservative upper bound of one call (SEC-16): estimated input at the
    cache-WRITE price (1.25x input) plus max_out output tokens at the output
    price. With `fallback` (server-side model fallback: Sonnet / Opus) the call
    may be served by a different model, so the highest input and output prices
    of the whole table are used. An estimate, not a guarantee: the chars/token
    ratio is a heuristic."""
    if fallback:
        in_rate = max(max(p.input * CACHE_WRITE_MULT, p.write) for p in PRICES.values())
        out_rate = max(p.output for p in PRICES.values())
    else:
        p = price_for(model)
        in_rate = max(p.input * CACHE_WRITE_MULT, p.write)
        out_rate = p.output
    tokens_in = max(0, int(chars)) / CHARS_PER_TOKEN
    return (tokens_in * in_rate + max(0, int(max_out)) * out_rate) / 1_000_000


class BudgetExceeded(Exception):
    """The session budget (spent + reserved + worst case) would be exceeded."""


def _iteration_model(item: Any, response_model: Any, requested_model: str) -> str:
    """Model that served one iteration: iteration.model, else response.model,
    else the requested model (unknown names are priced as Opus by price_for)."""
    for cand in (getattr(item, "model", None) if not isinstance(item, Mapping) else item.get("model"),
                 response_model, requested_model):
        if isinstance(cand, str) and cand:
            return cand
    return requested_model


class UsageTracker:
    """Thread-safe per-session accumulator + budget."""

    def __init__(self, budget_usd: float = DEFAULT_BUDGET_USD) -> None:
        self._lock = threading.Lock()
        self.budget_usd = float(budget_usd)
        self.input_tokens = 0
        self.output_tokens = 0
        self.cache_read_tokens = 0
        self.cache_write_tokens = 0
        self.cost = 0.0
        self.requests = 0
        self.reserved = 0.0  # worst-case cost of calls currently in flight
        self.provider: str | None = None

    def add(self, provider: str, model: str, raw_usage: Any, *, priced: bool) -> dict[str, int]:
        u = normalise_usage(raw_usage)
        with self._lock:
            self.input_tokens += u["input"]
            self.output_tokens += u["output"]
            self.cache_read_tokens += u["cache_read"]
            self.cache_write_tokens += u["cache_write"]
            if priced:
                self.cost += cost_usd(model, u)
            self.requests += 1
            self.provider = provider
        return u

    def add_response(self, provider: str, requested_model: str, response: Any) -> dict[str, int]:
        """Account one Anthropic response (SEC-02). With `usage.iterations`
        (server-side fallback, tool loops) EVERY iteration is billed at the price
        of the model that served it; otherwise the top-level usage is billed at
        response.model, else the requested model. Returns the summed tokens."""
        usage = getattr(response, "usage", None)
        response_model = getattr(response, "model", None)
        iterations = (usage.get("iterations") if isinstance(usage, Mapping)
                      else getattr(usage, "iterations", None))
        parts: list[tuple[str, dict[str, int]]] = []
        if isinstance(iterations, (list, tuple)) and iterations:
            for item in iterations:
                parts.append((_iteration_model(item, response_model, requested_model),
                              normalise_usage(item)))
        else:
            parts.append((_iteration_model(None, response_model, requested_model),
                          normalise_usage(usage)))
        total = {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0}
        cost = 0.0
        for model, u in parts:
            cost += cost_usd(model, u)
            for k in total:
                total[k] += u[k]
        with self._lock:
            self.input_tokens += total["input"]
            self.output_tokens += total["output"]
            self.cache_read_tokens += total["cache_read"]
            self.cache_write_tokens += total["cache_write"]
            self.cost += cost
            self.requests += 1
            self.provider = provider
        return total

    def reserve(self, model: str, chars: int, max_out: int, *, fallback: bool = False) -> float:
        """Atomically reserve the worst case of a call (SEC-03). Raises
        BudgetExceeded when spent + already reserved + worst case > budget.
        The returned amount MUST be passed to release() in a `finally`."""
        worst = worst_case_cost(model, chars, max_out, fallback=fallback)
        with self._lock:
            if self.cost >= self.budget_usd or self.cost + self.reserved + worst > self.budget_usd:
                raise BudgetExceeded()
            self.reserved += worst
        return worst

    def book_estimate(self, amount: float) -> None:
        """Book an ESTIMATED cost as spent (SEC-16): used when a request was
        (possibly) sent but no usage came back (timeout / connection lost), as
        the provider may still have generated and billed it."""
        try:
            v = float(amount)
        except (TypeError, ValueError):
            return
        if not math.isfinite(v) or v <= 0:
            return
        with self._lock:
            self.cost += v

    def release(self, amount: float) -> None:
        with self._lock:
            self.reserved = max(0.0, self.reserved - float(amount))

    def set_budget(self, usd: float) -> None:
        with self._lock:
            self.budget_usd = float(usd)

    def check(self, model: str, chars: int = 0) -> bool:
        """True if a call may proceed: cost < budget and (when chars > 0) the
        estimated input cost still fits. Never makes a request."""
        with self._lock:
            if self.cost >= self.budget_usd:
                return False
            return self.cost + estimate_input_cost(model, chars) <= self.budget_usd

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens,
                "cache_read_tokens": self.cache_read_tokens,
                "cache_write_tokens": self.cache_write_tokens,
                "cost_usd": round(self.cost, 6),
                "budget_usd": self.budget_usd,
                "requests": self.requests,
                "provider": self.provider,
            }


def valid_budget(value: Any) -> float | None:
    """0 < usd <= 100 (finite number, not bool) -> float, else None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        v = float(value)
    except OverflowError:  # int too large for a float (QA-01)
        return None
    if not math.isfinite(v) or v <= 0 or v > MAX_BUDGET_USD:
        return None
    return v
