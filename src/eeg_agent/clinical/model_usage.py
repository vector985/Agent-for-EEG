"""Measured model usage for a turn and its persisted conversation totals."""

from math import isfinite


def _count(value):
    return value if type(value) is int and value >= 0 else None


def _positive(value):
    return type(value) in (int, float) and 0 < value < float("inf")


def _section(payload, key):
    value = payload.get(key) if isinstance(payload, dict) else None
    return value if isinstance(value, dict) else {}


class TurnUsage:
    def __init__(self):
        self.calls = 0
        self.counted_calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.cached_tokens = None
        self.timed_calls = 0
        self.generated_tokens = 0
        self.generation_ms = 0.0

    def observe(self, payload):
        self.calls += 1
        usage = _section(payload, "usage")
        timings = _section(payload, "timings")
        input_tokens = _count(usage.get("prompt_tokens"))
        output_tokens = _count(usage.get("completion_tokens"))
        if input_tokens is not None and output_tokens is not None:
            self.counted_calls += 1
            self.input_tokens += input_tokens
            self.output_tokens += output_tokens
        cached = _count(_section(usage, "prompt_tokens_details").get("cached_tokens"))
        if cached is None:
            cached = _count(timings.get("cache_n"))
        if cached is not None and input_tokens is not None and cached <= input_tokens:
            self.cached_tokens = (self.cached_tokens or 0) + cached

        generated = _count(timings.get("predicted_n")) or output_tokens
        duration = timings.get("predicted_ms")
        if generated and not _positive(duration):
            rate = timings.get("predicted_per_second")
            if _positive(rate):
                duration = generated * 1000 / rate
        if generated and _positive(duration):
            self.timed_calls += 1
            self.generated_tokens += generated
            self.generation_ms += duration

    def record(self, previous):
        speed = (
            self.generated_tokens * 1000 / self.generation_ms
            if self.calls and self.timed_calls == self.calls
            else None
        )
        last = {
            "calls": self.calls,
            "counted_calls": self.counted_calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cached_tokens": self.cached_tokens,
            "tokens_per_second": round(speed, 1) if speed is not None and isfinite(speed) else None,
        }
        old_total = (previous or {}).get("total", {})
        total = {
            key: old_total.get(key, 0) + last[key]
            for key in ("calls", "counted_calls", "input_tokens", "output_tokens")
        }
        return {"last": last, "total": total}
