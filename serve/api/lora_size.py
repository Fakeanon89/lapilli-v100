"""(Lapilli) The VRAM LoRA adapters take on the card, read from their files before the engine starts.

The count is the engine's (include/basalt/lora/adapter.hpp): each table it places is its FP16 A (rank x k) and B (n x rank),
the rank padded to 8, each part rounded up to 256 bytes (basalt::lora::table_bytes); the adapters share a scratch of
SCRATCH_ROWS rows of 16 x hr + 20 bytes (basalt::lora::kScratchRows), hr the widest stack one layer's group of matrices
reads at once (q, k and v; gate and up; any other matrix alone). Only the headers are read: a GGUF adapter's tensor infos,
a PEFT folder's adapter_model.safetensors header. A pair llama.cpp fused (attn_qkv_gate) or a checkpoint matrix the
converter splits (data/lora/names.json) becomes one table a part, each with its whole A: counted so. A file this module
cannot read has no size (None): the engine says what it is at LORA LOAD."""
from __future__ import annotations

import json
import re
import struct
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

# basalt::lora::kScratchRows: the rows of every scratch a model keeps for the adapters' kernels, at most
SCRATCH_ROWS = 4096
MIB = 1 << 20
NAMES = Path(__file__).resolve().parents[2] / "data" / "lora" / "names.json"

# the matrices of a layer whose tables one `down` launch reads together (their stacks add up in h): the engine's groups
_QKV = {"attn_q", "attn_k", "attn_v", "attn_qkv", "attn_qkv_gate", "q_proj", "k_proj", "v_proj", "qkv_proj"}
_GATE_UP = {"ffn_gate", "ffn_up", "ffn_gate_up", "gate_proj", "up_proj", "gate_up_proj"}


@dataclass(frozen=True)
class Size:
    tables: int      # bytes of the adapter's FP16 tables on the card
    hr: int          # the widest stack of one layer's group: the scratch's width the adapter needs


def round8(r: int) -> int:
    return (r + 7) // 8 * 8


def _aligned(b: int) -> int:
    return (b + 255) // 256 * 256


def table_bytes(rank: int, k: int, n: int) -> int:
    """basalt::lora::table_bytes: one table on the card."""
    r8 = round8(rank)
    return _aligned(2 * r8 * k) + _aligned(2 * n * r8)


def pair_bytes(rank: int, k: int, n: int, parts: int = 1) -> int:
    """A pair the engine places as `parts` tables, each with the whole A and its share of B's rows: a bound of their
    bytes (each share rounded up on its own)."""
    if parts <= 1:
        return table_bytes(rank, k, n)
    r8 = round8(rank)
    return parts * _aligned(2 * r8 * k) + _aligned(2 * n * r8) + 256 * (parts - 1)


def need_bytes(sizes) -> int:
    """What a set of adapters takes on the card: their tables and the scratch they share (0 for none). An adapter of
    unknown size counts nothing: the engine says what it is."""
    known = [s for s in sizes if s is not None]
    if not known:
        return 0
    return sum(s.tables for s in known) + SCRATCH_ROWS * (16 * max(s.hr for s in known) + 20)


def mib(b: int) -> int:
    """Bytes as MiB, rounded up."""
    return -(-b // MIB)


@lru_cache(maxsize=1)
def _names() -> tuple[dict, dict, dict]:
    """From data/lora/names.json: each family's fused GGUF pairs ({arch: {name: parts}}), the same for every family at
    once (a bound for an unknown arch), and the checkpoint matrices a converter splits ({module: parts})."""
    try:
        doc = json.loads(NAMES.read_text(encoding="utf-8"))
        families = doc["families"]
    except (OSError, ValueError, KeyError, TypeError):
        return {}, {}, {}
    by_arch, every, split = {}, {}, {}
    for fam in families.values():
        fused = {name: len(parts) for name, parts in (fam.get("fused") or {}).items() if isinstance(parts, list)}
        for arch in fam.get("archs") or []:
            by_arch[arch] = fused
        for name, parts in fused.items():
            every[name] = max(every.get(name, 1), parts)
        for module, entry in (fam.get("layer") or {}).items():
            if isinstance(entry, dict) and isinstance(entry.get("split"), list):
                split[module] = max(split.get(module, 1), len(entry["split"]))
    return by_arch, every, split


class _Short(ValueError):
    pass


class _Reader:
    """A file's header, read with bounds: anything that runs past the file or past reason is _Short."""

    def __init__(self, f, size: int):
        self.f, self.size = f, size

    def take(self, n: int) -> bytes:
        if n < 0 or self.f.tell() + n > self.size:
            raise _Short("past the end")
        b = self.f.read(n)
        if len(b) != n:
            raise _Short("short read")
        return b

    def skip(self, n: int) -> None:
        if n < 0 or self.f.tell() + n > self.size:
            raise _Short("past the end")
        self.f.seek(n, 1)

    def u32(self) -> int:
        return struct.unpack("<I", self.take(4))[0]

    def u64(self) -> int:
        return struct.unpack("<Q", self.take(8))[0]

    def string(self) -> str:
        n = self.u64()
        if n > 1 << 20:
            raise _Short("a string past reason")
        return self.take(n).decode("utf-8", "replace")


# GGUF value types: the bytes of each scalar one
_SCALAR = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
_STRING, _ARRAY = 8, 9


def _skip_value(r: _Reader, t: int, depth: int = 0) -> None:
    if t in _SCALAR:
        r.skip(_SCALAR[t])
    elif t == _STRING:
        r.skip(r.u64())
    elif t == _ARRAY and depth < 3:
        it, count = r.u32(), r.u64()
        if count > 1 << 32:
            raise _Short("an array past reason")
        if it in _SCALAR:
            r.skip(_SCALAR[it] * count)
        else:
            for _ in range(count):
                _skip_value(r, it, depth + 1)
    else:
        raise _Short(f"value type {t}")


def _gguf_pairs(path: Path) -> tuple[str | None, list[tuple[str, int, int, int]]]:
    """A GGUF adapter's arch and pairs: (base name, rank, k, n) of each `<base>.lora_a` [k, r] with its `<base>.lora_b`
    [r, n] (ggml's order of dimensions)."""
    size = path.stat().st_size
    with open(path, "rb") as f:
        r = _Reader(f, size)
        if r.take(4) != b"GGUF":
            raise _Short("not a GGUF file")
        if r.u32() < 2:
            raise _Short("a GGUF version before 2")
        n_tensors, n_kv = r.u64(), r.u64()
        if n_tensors > 1 << 20 or n_kv > 1 << 20:
            raise _Short("counts past reason")
        arch = None
        for _ in range(n_kv):
            key, t = r.string(), r.u32()
            if key == "general.architecture" and t == _STRING:
                arch = r.string()
            else:
                _skip_value(r, t)
        dims: dict[str, list[int]] = {}
        for _ in range(n_tensors):
            name, nd = r.string(), r.u32()
            if nd > 8:
                raise _Short("dimensions past reason")
            dims[name] = [r.u64() for _ in range(nd)]
            r.skip(4 + 8)                                   # its type and offset
    pairs = []
    for name, a in dims.items():
        if not name.endswith(".lora_a"):
            continue
        base = name[:-len(".lora_a")]
        b = dims.get(base + ".lora_b")
        if b is None or len(a) != 2 or len(b) != 2 or a[1] != b[0]:
            continue                                        # the engine refuses such a pair, with its sentence
        if (a[0] * a[1] + b[0] * b[1]) > size:              # (Lapilli) at least a byte a value (Q8_0): past the file
            raise _Short("a shape past the file")
        pairs.append((base, int(a[1]), int(a[0]), int(b[1])))
    return arch, pairs


_PEFT_KEY = re.compile(r"^(?P<base>.+)\.lora_(?P<ab>[AB])(?:\.[A-Za-z0-9_-]+)?\.weight$")


def _peft_pairs(path: Path) -> list[tuple[str, int, int, int]]:
    """A PEFT adapter's pairs from its safetensors header: (module, rank, k, n) of each lora_A [r, k] with its lora_B
    [n, r]."""
    file = path / "adapter_model.safetensors" if path.is_dir() else path
    size = file.stat().st_size
    with open(file, "rb") as f:
        r = _Reader(f, size)
        n = r.u64()
        if n > 100 * MIB:
            raise _Short("a header past reason")
        header = json.loads(r.take(n).decode("utf-8"))
    if not isinstance(header, dict):
        raise _Short("a header that is not an object")
    halves: dict[str, dict[str, list[int]]] = {}
    for key, entry in header.items():
        m = _PEFT_KEY.match(key)
        if m and isinstance(entry, dict) and isinstance(entry.get("shape"), list):
            halves.setdefault(m.group("base"), {})[m.group("ab")] = entry["shape"]
    pairs = []
    for base, h in halves.items():
        a, b = h.get("A"), h.get("B")
        if a is None or b is None or len(a) != 2 or len(b) != 2 or a[0] != b[1]:
            continue
        if not all(isinstance(d, int) and not isinstance(d, bool) and d >= 0 for d in (*a, *b)):
            raise _Short("a shape that is not whole numbers")       # (Lapilli) null, a list...: the engine says what it is
        if 2 * (a[0] * a[1] + b[0] * b[1]) > size:                    # (Lapilli) a header that promises more than the file
            raise _Short("a shape past the file")
        pairs.append((base, int(a[0]), int(a[1]), int(b[0])))
    return pairs


_LAYER = re.compile(r"(?:^|\.)(?:blk|layers)\.(\d+)\.")


def _matrix(base: str) -> str:
    """The matrix a pair changes, without its layer: attn_q of blk.3.attn_q.weight, q_proj of ...layers.3.self_attn.q_proj."""
    m = _LAYER.search(base)
    rest = base[m.end():] if m else base
    rest = rest[:-len(".weight")] if rest.endswith(".weight") else rest
    return rest


def _group(base: str) -> tuple:
    m = _LAYER.search(base)
    leaf = _matrix(base).rsplit(".", 1)[-1]
    kind = "qkv" if leaf in _QKV else "gate_up" if leaf in _GATE_UP else _matrix(base)
    return (int(m.group(1)) if m else None, kind)


def size_of(path) -> Size | None:
    """What one adapter (a GGUF file, a PEFT folder or its safetensors file) takes on the card; None when this module
    cannot read it (the engine then says what it is)."""
    p = Path(path)
    by_arch, every, split = _names()
    try:
        if p.is_dir() or p.suffix.lower() == ".safetensors":
            pairs = _peft_pairs(p)
            parts_of = lambda base: max((n for mod, n in split.items() if base.endswith(mod)), default=1)  # noqa: E731
        else:
            arch, pairs = _gguf_pairs(p)
            fused = by_arch.get(arch, every) if arch is not None else every
            parts_of = lambda base: fused.get(_matrix(base), 1)  # noqa: E731
    except (OSError, ValueError, UnicodeDecodeError, struct.error, TypeError, RecursionError, MemoryError):
        return None                                     # (Lapilli) whatever the file holds: unread, never an exception
    tables, stacks = 0, {}
    for base, rank, k, n in pairs:
        parts = parts_of(base)
        tables += pair_bytes(rank, k, n, parts)
        g = _group(base)
        stacks[g] = stacks.get(g, 0) + parts * round8(rank)
    return Size(tables, max(stacks.values(), default=0))
