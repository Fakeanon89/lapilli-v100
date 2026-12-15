"""(Lapilli) LoRA adapters: the engine's words for them.  A request's mix is a list of (adapter number, force) the handler
resolved; the engine gets it as ` lora=n:force,...` on the GEN line (src/program/serve/lora_book.hpp)."""
from __future__ import annotations

import math

# the engine-side key of a request: the resolved mix, [(number, force), ...]
REQUEST_KEY = "_lora"
# the most adapters an engine holds at once (kernels::lora::kAdapters) and mixes in one request (kMixed)
MOST_LOADED = 8
MOST_MIXED = 4
# the forces the engine takes
FORCE_MIN, FORCE_MAX = -10.0, 10.0


def engine_key(mix) -> str:
    """The engine protocol's ` lora=n:force,...` for a resolved mix (forces of 0 left out), or nothing."""
    if not mix:
        return ""
    items = [(int(n), float(f)) for n, f in mix if float(f) != 0.0]
    if not items:
        return ""
    return " lora=" + ",".join(f"{n}:{f!r}" for n, f in sorted(items))


def key_of(keys: str) -> str:
    """The ` lora=...` word of a GEN line's keys, or nothing (what PMATCH carries)."""
    at = keys.find(" lora=")
    if at < 0:
        return ""
    end = keys.find(" ", at + 1)
    return keys[at:] if end < 0 else keys[at:end]


def checked_force(value, what: str) -> float:
    """A force as the engine takes it: a finite number from -10 to 10; ValueError naming `what` otherwise."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) \
            or not FORCE_MIN <= value <= FORCE_MAX:
        raise ValueError(f"lora: the scale of {what} must be a number from -10 to 10")
    return float(value)
