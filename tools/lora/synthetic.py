"""Synthetic LoRA adapters for tests/lora/lora_reader_test.cpp: the same adapter as PEFT and as GGUF, and the rare cases.

    python3 tools/lora/synthetic.py --out build/lora_fixture

Deterministic: one seed drives every value. Writes <out>/cases.json (the small models, and for each case its file, the
model it is fitted to and what must come out) and one PEFT folder or GGUF file per case. Nothing is downloaded.

The files are written as their real producers write them, so that the reader is tested on their forms:
  PEFT   adapter_config.json and adapter_model.safetensors as PEFT's save_pretrained leaves them: the tensors under
         base_model.model., named <module>.lora_A.weight and .lora_B.weight, in the layout of the safetensors library
         (compact JSON header, __metadata__ first, tensors by dtype then name, the header padded with spaces to 8 bytes)
  GGUF   as llama.cpp's convert_lora_to_gguf.py writes them: general.type adapter, adapter.type lora, adapter.lora.alpha,
         <matrix>.weight.lora_a [k, rank] and .lora_b [rank, n]; for the Qwen 3.5 line the value heads in the order of
         llama.cpp's _reorder_v_heads, and its fused pairs (attn_qkv_gate, ssm_beta_alpha: A stacked, B block-diagonal
         and doubled, the rank doubled)
For an adapter written both ways, the case also carries the tables the fit must give, computed here from the checkpoint
order with numpy (the value-head order by reshaping, as llama.cpp does), so that the C++ fit is checked against code it
shares nothing with.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import struct
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from gguf_writer import GGUFWriter  # noqa: E402
import ggufq  # noqa: E402

SEED = 20261215
H = 64            # every small model's width

# ------------------------------------------------------------------ the small models (sites: name, k, n)
def gemma4_sites():
    s = []
    for l in range(3):
        b = f"blk.{l}."
        s += [(b + "attn_q.weight", H, 128), (b + "attn_k.weight", H, 64), (b + "attn_output.weight", 128, H),
              (b + "ffn_gate.weight", H, 96), (b + "ffn_up.weight", H, 96), (b + "ffn_down.weight", 96, H)]
        if l != 2:                       # the last layer reads its keys as values (no v), as Gemma 4's full layers
            s.append((b + "attn_v.weight", H, 64))
    return s + [("output.weight", H, 256)]


KH, VH, KD, VD = 2, 6, 8, 8                         # qwen35: 6 value heads over 2 key heads, as 48 over 16
KH4, VH4 = 2, 4                                     # qwen4exp: 4 over 2, as 32 over 16


def gdn_sites(l, kh, vh):
    b = f"blk.{l}."
    return [(b + "attn_qkv.weight", H, 2 * kh * KD + vh * VD), (b + "attn_gate.weight", H, vh * VD),
            (b + "ssm_alpha.weight", H, vh), (b + "ssm_beta.weight", H, vh), (b + "ssm_out.weight", vh * VD, H)]


def attn_sites(l, q=128):
    b = f"blk.{l}."
    return [(b + "attn_q.weight", H, q), (b + "attn_k.weight", H, 32), (b + "attn_v.weight", H, 32),
            (b + "attn_output.weight", q // 2, H)]


def qwen35_sites(drafter=False):
    s = []
    for l in range(4):
        s += gdn_sites(l, KH, VH) if l < 3 else attn_sites(l)
        s += [(f"blk.{l}.ffn_gate.weight", H, 96), (f"blk.{l}.ffn_up.weight", H, 96), (f"blk.{l}.ffn_down.weight", 96, H)]
    if drafter:
        s += [("mtp.attn_q.weight", H, 128), ("mtp.attn_output.weight", 128, H)]
    return s + [("output.weight", H, 256)]


def qwen4exp_sites():
    s = []
    for l in range(4):
        s += gdn_sites(l, KH4, VH4) if l < 3 else attn_sites(l) + [
            (f"blk.{l}.indexer.q_proj.weight", H, 32), (f"blk.{l}.indexer.k_proj.weight", H, 16)]
        s += [(f"blk.{l}.ffn_gate_shexp.weight", H, 48), (f"blk.{l}.ffn_up_shexp.weight", H, 48),
              (f"blk.{l}.ffn_down_shexp.weight", 48, H)]
    return s + [("output.weight", H, 256)]


def inkling2_sites():
    s = []
    for l in range(2):
        b = f"blk.{l}."
        s += [(b + "attn_q.weight", H, 96), (b + "attn_k.weight", H, 32), (b + "attn_v.weight", H, 32),
              (b + "attn_output.weight", 96, H), (b + "attn_rel.weight", H, 16), (b + "attn_gate.weight", H, 96),
              (b + "attn_sink.weight", H, 4)]
    return s + [("output.weight", H, 256)]


def deepseek41_sites():
    s = []
    for l in range(2):
        b = f"blk.{l}."
        s += [(b + "attn_q_a.weight", H, 32), (b + "attn_kv.weight", H, 48), (b + "attn_output_b.weight", 96, H),
              (b + "ffn_gate_shexp.weight", H, 48), (b + "ffn_up_shexp.weight", H, 48), (b + "ffn_down_shexp.weight", 48, H)]
    return s + [("output.weight", H, 256)]


MODELS = {
    "gemma4": {"family": "gemma4", "layers": 3, "sites": gemma4_sites()},
    "qwen35": {"family": "qwen35", "layers": 4, "sites": qwen35_sites(), "gdn": [KH, VH, KD, VD]},
    "qwen35-mtp": {"family": "qwen35", "layers": 4, "sites": qwen35_sites(True), "gdn": [KH, VH, KD, VD]},
    "qwen4exp": {"family": "qwen4exp", "layers": 4, "sites": qwen4exp_sites(), "gdn": [KH4, VH4, KD, VD]},
    # what a model could say wrongly: no head order, no indexer, recurrence sizes that disagree with its heads
    "qwen35-no-order": {"family": "qwen35", "layers": 4, "sites": qwen35_sites()},
    "qwen4exp-no-indexer": {"family": "qwen4exp", "layers": 4, "gdn": [KH4, VH4, KD, VD],
                            "sites": [s for s in qwen4exp_sites() if ".indexer." not in s[0]]},
    "qwen35-odd": {"family": "qwen35", "layers": 4, "gdn": [KH, VH, KD, VD],
                   "sites": [("blk.0.attn_qkv.weight", H, 88), ("blk.0.attn_gate.weight", H, 40), ("blk.0.ssm_alpha.weight", H, 7),
                             ("blk.0.ssm_out.weight", 40, H)]},
    "inkling2": {"family": "inkling2", "layers": 2, "sites": inkling2_sites()},
    "deepseek41": {"family": "deepseek41", "layers": 2, "sites": deepseek41_sites()},
}


def site_of(model, name):
    for s in MODELS[model]["sites"]:
        if s[0] == name:
            return s
    raise KeyError(f"{model}: no site {name}")


# ------------------------------------------------------------------ the value heads, as llama.cpp reorders them
def reorder_v_heads(t: np.ndarray, dim: int, num_k_heads: int, num_v_per_k: int, head_dim: int) -> np.ndarray:
    """llama.cpp's _LinearAttentionVReorderBase._reorder_v_heads, in numpy: grouped by key head -> tiled."""
    shape = list(t.shape)
    new_shape = shape[:dim] + [num_k_heads, num_v_per_k, head_dim] + shape[dim + 1:]
    perm = list(range(len(new_shape)))
    perm[dim], perm[dim + 1] = perm[dim + 1], perm[dim]
    return np.ascontiguousarray(t.reshape(new_shape).transpose(perm)).reshape(shape)


def pack_order(module: str, a: np.ndarray, b: np.ndarray, kh: int, vh: int):
    """A (rank x k) and B (n x rank) of a checkpoint-order pair, in the pack's order (llama.cpp's modify_tensors)."""
    per = vh // kh
    if module == "linear_attn.in_proj_qkv":
        q = kh * KD
        b = np.concatenate([b[:2 * q], reorder_v_heads(b[2 * q:], 0, kh, per, VD)])
    elif module == "linear_attn.in_proj_z":
        b = reorder_v_heads(b, 0, kh, per, VD)
    elif module in ("linear_attn.in_proj_a", "linear_attn.in_proj_b"):
        b = reorder_v_heads(b, 0, kh, per, 1)
    elif module == "linear_attn.out_proj":
        a = reorder_v_heads(a, 1, kh, per, VD)
    return a, b


# ------------------------------------------------------------------ writers
ST_DTYPE_ORDER = ["BOOL", "F4", "F6_E2M3", "F6_E3M2", "U8", "I8", "F8_E5M2", "F8_E4M3", "F8_E8M0", "I16", "U16", "F16",
                  "BF16", "I32", "U32", "F32", "F64", "I64", "U64"]


def bf16_bits(x: np.ndarray) -> np.ndarray:
    return ggufq.BF16.quantize(np.asarray(x, np.float32)).view(np.uint16).reshape(np.shape(x))


def raw_of(x: np.ndarray, dtype: str) -> bytes:
    if dtype == "F32":
        return np.ascontiguousarray(x, "<f4").tobytes()
    if dtype == "F16":
        return np.ascontiguousarray(x, "<f2").tobytes()
    if dtype == "BF16":
        return np.ascontiguousarray(bf16_bits(x), "<u2").tobytes()
    if dtype == "F64":
        return np.ascontiguousarray(x, "<f8").tobytes()
    raise ValueError(dtype)


def write_safetensors(path: pathlib.Path, tensors: list, metadata: dict | None = None, header_text: str | None = None) -> None:
    """tensors: (name, dtype, shape, raw bytes). The safetensors library's layout (serialize in its Rust core)."""
    order = sorted(tensors, key=lambda t: (-ST_DTYPE_ORDER.index(t[1]) if t[1] in ST_DTYPE_ORDER else 0, t[0]))
    head, off, data = {}, 0, bytearray()
    if metadata is not None:
        head["__metadata__"] = metadata
    for name, dtype, shape, raw in order:
        head[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [off, off + len(raw)]}
        off += len(raw)
        data += raw
    text = header_text if header_text is not None else json.dumps(head, separators=(",", ":"))
    hb = text.encode("utf-8")
    hb += b" " * ((-len(hb)) % 8)
    path.write_bytes(struct.pack("<Q", len(hb)) + hb + bytes(data))


def peft_config(r, alpha, **extra) -> dict:
    c = {"alpha_pattern": {}, "auto_mapping": None, "base_model_name_or_path": "synthetic", "bias": "none",
         "fan_in_fan_out": False, "inference_mode": True, "init_lora_weights": True, "layers_pattern": None,
         "layers_to_transform": None, "lora_alpha": alpha, "lora_dropout": 0.0, "modules_to_save": None, "peft_type": "LORA",
         "r": r, "rank_pattern": {}, "revision": None, "target_modules": ["q_proj"], "task_type": "CAUSAL_LM",
         "use_dora": False, "use_rslora": False}
    c.update(extra)
    return c


def write_peft(folder: pathlib.Path, config: dict, pairs: list, dtype: str = "F32", prefix: str = "base_model.model.",
               extra_tensors: list = (), suffix: str = ".weight") -> None:
    """pairs: (module path under the checkpoint root, A, B)."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "adapter_config.json").write_text(json.dumps(config, indent=2, sort_keys=True), encoding="utf-8")
    ts = []
    for module, a, b in pairs:
        ts.append((f"{prefix}{module}.lora_A{suffix}", dtype, a.shape, raw_of(a, dtype)))
        ts.append((f"{prefix}{module}.lora_B{suffix}", dtype, b.shape, raw_of(b, dtype)))
    ts += list(extra_tensors)
    write_safetensors(folder / "adapter_model.safetensors", ts, {"format": "pt"})


GGUF_TYPE = {"F32": 0, "F16": 1, "BF16": 30, "Q8_0": 8}


def write_gguf(path: pathlib.Path, arch: str, alpha, pairs: list, dtype: str = "F32", general_type: str = "adapter",
               adapter_type: str = "lora", extra_kv: dict | None = None, extra_tensors: list = ()) -> None:
    """pairs: (GGUF name with .weight, A rank x k, B n x rank), written lora_a then lora_b, in the given order."""
    w = GGUFWriter(alignment=32)
    w.add("general.architecture", arch)
    w.add("general.type", general_type)
    w.add("adapter.type", adapter_type)
    w.add("general.name", "synthetic")
    if alpha is not None:
        w.add("adapter.lora.alpha", float(alpha), "f32")
    for k, (v, t) in (extra_kv or {}).items():
        w.add(k, v, t)
    w.add("general.quantization_version", 2, "u32")
    for name, a, b in pairs:
        for suffix, m in ((".lora_a", a), (".lora_b", b)):
            rows, cols = m.shape
            if dtype == "Q8_0":   # m holds the blocks already: rows x (cols / 32 x 34 bytes)
                w.add_raw(name + suffix, [cols // 34 * 32, rows], "Q8_0", np.ascontiguousarray(m, np.uint8).tobytes())
            else:
                w.add_raw(name + suffix, [cols, rows], dtype, raw_of(m, dtype))
    for name, shape, tname, raw in extra_tensors:
        w.add_raw(name, shape, tname, raw)
    w.write(path)


# ------------------------------------------------------------------ the cases
class Cases:
    def __init__(self, out: pathlib.Path):
        self.out = out
        self.rng = np.random.default_rng(SEED)
        self.cases = []
        self.blob = bytearray()

    def values(self, shape, kind="F32"):
        x = self.rng.standard_normal(shape).astype(np.float32) * np.float32(0.05)
        if kind == "F16":
            x = x.astype(np.float16).astype(np.float32)   # values F16 holds exactly: written F16 or F32, read the same
        elif kind == "BF16":
            x = (bf16_bits(x).astype(np.uint32) << 16).view(np.float32)
        return x

    def pair(self, k, n, r, kind="F32"):
        return self.values((r, k), kind), self.values((n, r), kind)

    def tables(self, items):
        """The tables the fit must give: (site, row0, A rank x k, B n x rank, scale), stored in the shared blob."""
        out = []
        for site, row0, a, b, scale in items:
            a = np.ascontiguousarray(a, np.float32)
            b = np.ascontiguousarray(b, np.float32)
            out.append({"site": site, "row0": int(row0), "n": int(b.shape[0]), "k": int(a.shape[1]), "rank": int(a.shape[0]),
                        "scale": float(np.float32(scale)), "a": len(self.blob) // 4, "b": len(self.blob) // 4 + a.size})
            self.blob += a.tobytes() + b.tobytes()
        return out

    def add(self, name, path, model, expect="ok", **kw):
        c = {"name": name, "path": str(path), "model": model, "expect": expect}
        c.update(kw)
        self.cases.append(c)

    def write(self):
        (self.out / "tables.f32").write_bytes(bytes(self.blob))
        doc = {"seed": SEED, "models": MODELS, "cases": self.cases}
        (self.out / "cases.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")


def build(out: pathlib.Path) -> int:
    out.mkdir(parents=True, exist_ok=True)
    C = Cases(out)
    L = "model.language_model.layers."

    # --- Gemma 4: the attention's output on every layer (the form of public Gemma 4 adapters), F32 and BF16, PEFT and GGUF
    for kind in ("F32", "BF16"):
        pairs = [(l, *C.pair(128, H, 8, kind)) for l in range(3)]
        tag = f"gemma4-o-{kind.lower()}"
        write_peft(out / tag / "peft", peft_config(8, 16, target_modules=["o_proj"]),
                   [(f"model.language_model.layers.{l}.self_attn.o_proj", a, b) for l, a, b in pairs], kind)
        write_gguf(out / f"{tag}.gguf", "gemma4", 16, [(f"blk.{l}.attn_output.weight", a, b) for l, a, b in pairs], kind)
        ref = C.tables([(f"blk.{l}.attn_output.weight", 0, a, b, 16 / 8) for l, a, b in pairs])
        C.add(f"{tag}-peft", f"{tag}/peft", "gemma4", tables=ref)
        C.add(f"{tag}-gguf", f"{tag}.gguf", "gemma4", tables=ref, same_as=f"{tag}-peft")

    # --- Gemma 4: attention and MLP, F16 values in a GGUF F16 and a PEFT F32 (the v of layer 2 does not exist: left out)
    mods = [("self_attn.q_proj", "attn_q"), ("self_attn.k_proj", "attn_k"), ("self_attn.v_proj", "attn_v"),
            ("self_attn.o_proj", "attn_output"), ("mlp.gate_proj", "ffn_gate"), ("mlp.up_proj", "ffn_up"),
            ("mlp.down_proj", "ffn_down")]
    pp, gp, ref = [], [], []
    for l in range(3):
        for hf, gg in mods:
            if l == 2 and gg == "attn_v":
                continue
            _, k, n = site_of("gemma4", f"blk.{l}.{gg}.weight")
            a, b = C.pair(k, n, 4, "F16")
            pp.append((L + f"{l}.{hf}", a, b))
            gp.append((f"blk.{l}.{gg}.weight", a, b))
            ref.append((f"blk.{l}.{gg}.weight", 0, a, b, 8 / 4))
    write_peft(out / "gemma4-all" / "peft", peft_config(4, 8), pp, "F32")
    write_gguf(out / "gemma4-all.gguf", "gemma4", 8, gp, "F16")
    ref = C.tables(ref)
    C.add("gemma4-all-peft", "gemma4-all/peft", "gemma4", tables=ref)
    C.add("gemma4-all-gguf", "gemma4-all.gguf", "gemma4", tables=ref, same_as="gemma4-all-peft")

    # --- Qwen 3.5 (27B form): the recurrence's five matrices, the attention and the MLP; the GGUF in llama.cpp's head order
    gdn = [("linear_attn.in_proj_qkv", "attn_qkv"), ("linear_attn.in_proj_z", "attn_gate"), ("linear_attn.in_proj_a", "ssm_alpha"),
           ("linear_attn.in_proj_b", "ssm_beta"), ("linear_attn.out_proj", "ssm_out")]
    att = [("self_attn.q_proj", "attn_q"), ("self_attn.k_proj", "attn_k"), ("self_attn.v_proj", "attn_v"),
           ("self_attn.o_proj", "attn_output")]
    mlp = [("mlp.gate_proj", "ffn_gate"), ("mlp.up_proj", "ffn_up"), ("mlp.down_proj", "ffn_down")]
    pp, gp, ref = [], [], []
    for l in range(4):
        for hf, gg in (gdn if l < 3 else att) + mlp:
            _, k, n = site_of("qwen35", f"blk.{l}.{gg}.weight")
            a, b = C.pair(k, n, 8)
            pa, pb = pack_order(hf, a, b, KH, VH)
            pp.append((L + f"{l}.{hf}", a, b))
            gp.append((f"blk.{l}.{gg}.weight", pa, pb))
            ref.append((f"blk.{l}.{gg}.weight", 0, pa, pb, 16 / 8))
    a, b = C.pair(H, 256, 8)
    pp.append(("lm_head", a, b))
    gp.append(("output.weight", a, b))
    ref.append(("output.weight", 0, a, b, 16 / 8))
    write_peft(out / "qwen35-gdn" / "peft", peft_config(8, 16), pp, "F32")
    write_gguf(out / "qwen35-gdn.gguf", "qwen35", 16, gp, "F32")
    ref = C.tables(ref)
    C.add("qwen35-gdn-peft", "qwen35-gdn/peft", "qwen35", tables=ref)
    C.add("qwen35-gdn-gguf", "qwen35-gdn.gguf", "qwen35", tables=ref, same_as="qwen35-gdn-peft")

    # --- Qwen4: the recurrence, as llama.cpp fuses it (attn_qkv_gate; ssm_beta_alpha, beta first); B doubled, rank doubled
    pp, gp, ref = [], [], []
    for l in range(3):
        got = {}
        for hf, gg in gdn:
            _, k, n = site_of("qwen4exp", f"blk.{l}.{gg}.weight")
            a, b = C.pair(k, n, 4)
            pp.append((L + f"{l}.{hf}", a, b))
            got[gg] = pack_order(hf, a, b, KH4, VH4)
            ref.append((f"blk.{l}.{gg}.weight", 0, *got[gg], 8 / 4))
        for fused, first, second in (("attn_qkv_gate", "attn_qkv", "attn_gate"), ("ssm_beta_alpha", "ssm_beta", "ssm_alpha")):
            (a1, b1), (a2, b2) = got[first], got[second]
            a = np.concatenate([a1, a2])
            b = np.zeros((b1.shape[0] + b2.shape[0], 8), np.float32)
            b[:b1.shape[0], :4] = 2 * b1
            b[b1.shape[0]:, 4:] = 2 * b2
            gp.append((f"blk.{l}.{fused}.weight", a, b))
        gp.append((f"blk.{l}.ssm_out.weight", *got["ssm_out"]))
    write_peft(out / "qwen4exp-fused" / "peft", peft_config(4, 8), pp, "F32")
    write_gguf(out / "qwen4exp-fused.gguf", "qwen4exp", 8, gp, "F32")
    ref = C.tables(ref)
    C.add("qwen4exp-fused-peft", "qwen4exp-fused/peft", "qwen4exp", tables=ref)
    C.add("qwen4exp-fused-gguf", "qwen4exp-fused.gguf", "qwen4exp", same_as="qwen4exp-fused-peft")

    # --- Qwen4: the checkpoint's fused indexer projection, split into the pack's two matrices; the head; the shared expert
    pp, ref = [], []
    a, b = C.pair(H, 48, 4)
    pp.append((L + "3.self_attn.indexer.index_qk_proj", a, b))
    ref += [("blk.3.indexer.q_proj.weight", 0, a, b[:32], 2.0), ("blk.3.indexer.k_proj.weight", 0, a, b[32:], 2.0)]
    for hf, gg in (("mlp.shared_expert.gate_proj", "ffn_gate_shexp"), ("mlp.shared_expert.down_proj", "ffn_down_shexp")):
        _, k, n = site_of("qwen4exp", f"blk.1.{gg}.weight")
        a, b = C.pair(k, n, 4)
        pp.append((L + f"1.{hf}", a, b))
        ref.append((f"blk.1.{gg}.weight", 0, a, b, 2.0))
    write_peft(out / "qwen4exp-index" / "peft", peft_config(4, 8), pp, "F32")
    C.add("qwen4exp-index-peft", "qwen4exp-index/peft", "qwen4exp", tables=C.tables(ref))

    # --- Qwen4 head in Q8_0 (as DaisyRose's GGUF): rank 32 so that lora_b's rows are whole blocks
    def q8_blocks(rows, cols):
        nb = cols // 32
        d = (C.rng.uniform(0.0005, 0.002, (rows, nb))).astype(np.float16)
        q = C.rng.integers(-127, 128, (rows, nb, 32)).astype(np.int8)
        raw = np.concatenate([d.view(np.uint8).reshape(rows, nb, 2), q.view(np.uint8)], axis=2).reshape(rows, nb * 34)
        vals = ggufq.dequantize(raw.reshape(-1), ggufq.GGMLQuantizationType.Q8_0).reshape(rows, cols)
        return raw, vals
    ra, va = q8_blocks(32, H)
    rb, vb = q8_blocks(256, 32)
    write_gguf(out / "qwen4exp-q8.gguf", "qwen4exp", 64, [("output.weight", ra, rb)], "Q8_0")
    C.add("qwen4exp-q8-gguf", "qwen4exp-q8.gguf", "qwen4exp", tables=C.tables([("output.weight", 0, va, vb, 2.0)]))

    # --- Qwen 3.5, an export that adapts q, k and v apart (in_proj_q, _k, _v) and names the head unembed_tokens
    pp, ref = [], []
    q = KH * KD
    for part, n, row0 in (("q", q, 0), ("k", q, q), ("v", VH * VD, 2 * q)):
        a, b = C.pair(H, n, 4)
        pp.append((L + f"0.linear_attn.in_proj_{part}", a, b))
        ref.append(("blk.0.attn_qkv.weight", row0, a, reorder_v_heads(b, 0, KH, VH // KH, VD) if part == "v" else b, 2.0))
    a, b = C.pair(H, 256, 4)
    pp.append(("unembed_tokens", a, b))
    ref.append(("output.weight", 0, a, b, 2.0))
    write_peft(out / "qwen35-parts" / "peft", peft_config(4, 8), pp, "F32", prefix="")
    C.add("qwen35-parts-peft", "qwen35-parts/peft", "qwen35", tables=C.tables(ref))

    # --- Inkling: the transformers names in PEFT, llama.cpp's architecture name and its attn_sink_proj in the GGUF
    pp, gp, ref = [], [], []
    for l in range(2):
        for hf, gg, ll in (("self_attn.q_proj.linear", "attn_q", "attn_q"), ("self_attn.o_proj.linear", "attn_output", "attn_output"),
                           ("self_attn.sink_proj", "attn_sink", "attn_sink_proj"), ("self_attn.o_proj.gate_proj", "attn_gate", "attn_gate")):
            _, k, n = site_of("inkling2", f"blk.{l}.{gg}.weight")
            a, b = C.pair(k, n, 4)
            pp.append((f"{l}.{hf}", a, b))
            gp.append((f"blk.{l}.{ll}.weight", a, b))
            ref.append((f"blk.{l}.{gg}.weight", 0, a, b, 2.0))
    write_peft(out / "inkling2" / "peft", peft_config(4, 8), [("model.language_model.layers." + m, a, b) for m, a, b in pp], "F32")
    write_gguf(out / "inkling2.gguf", "inkling2_loop", 8, gp, "F32")
    ref = C.tables(ref)
    C.add("inkling2-peft", "inkling2/peft", "inkling2", tables=ref)
    C.add("inkling2-gguf", "inkling2.gguf", "inkling2", tables=ref, same_as="inkling2-peft")
    # the checkpoint's own names (attn.wq_du), under model.llm.
    a, b = C.pair(H, 96, 4)
    write_peft(out / "inkling2-native" / "peft", peft_config(4, 8), [("model.llm.layers.1.attn.wq_du", a, b)], "F32")
    C.add("inkling2-native-peft", "inkling2-native/peft", "inkling2", tables=C.tables([("blk.1.attn_q.weight", 0, a, b, 2.0)]))

    # --- DeepSeek: the transformers names (self_attn.wq_a, mlp.shared_experts.down_proj, lm_head) and the pack's
    pp, gp, ref = [], [], []
    for hf, gg in (("self_attn.wq_a", "attn_q_a"), ("self_attn.wo_b", "attn_output_b"), ("mlp.shared_experts.down_proj", "ffn_down_shexp")):
        _, k, n = site_of("deepseek41", f"blk.1.{gg}.weight")
        a, b = C.pair(k, n, 4)
        pp.append(("model.layers.1." + hf, a, b))
        gp.append((f"blk.1.{gg}.weight", a, b))
        ref.append((f"blk.1.{gg}.weight", 0, a, b, 2.0))
    a, b = C.pair(H, 256, 4)
    pp.append(("lm_head", a, b))
    gp.append(("output.weight", a, b))
    ref.append(("output.weight", 0, a, b, 2.0))
    write_peft(out / "deepseek41" / "peft", peft_config(4, 8), pp, "F32")
    write_gguf(out / "deepseek41.gguf", "deepseek41", 8, gp, "F32")
    ref = C.tables(ref)
    C.add("deepseek41-peft", "deepseek41/peft", "deepseek41", tables=ref)
    C.add("deepseek41-gguf", "deepseek41.gguf", "deepseek41", tables=ref, same_as="deepseek41-peft")

    # --- PEFT's scale rules: rank_pattern and alpha_pattern (first matching key, a regular expression's dot), rsLoRA
    pp, ref = [], []
    for l, r in ((0, 8), (1, 16), (2, 4)):
        a, b = C.pair(128, H, r)
        pp.append((L + f"{l}.self_attn.o_proj", a, b))
        alpha = {0: 16, 1: 16, 2: 2.5}[l]
        ref.append((f"blk.{l}.attn_output.weight", 0, a, b, np.float32(alpha / np.sqrt(r))))
    # layer 1: the first key; layer 2: the second (a suffix after a dot), its alpha by an anchored key; layer 0: r and lora_alpha
    cfg = peft_config(8, 16, use_rslora=True, rank_pattern={"layers.1.self_attn.o_proj": 16, "2.self_attn.o_proj": 4},
                      alpha_pattern={"^model.language_model.layers.2.self_attn.o_proj$": 2.5})
    write_peft(out / "patterns" / "peft", cfg, pp, "F32")
    C.add("patterns-peft", "patterns/peft", "gemma4", tables=C.tables(ref))

    # --- the forms a PEFT name takes: no base_model.model., a language_model. root, a LoRA on the weight parameter,
    #     the adapter name left in (lora_A.default)
    a, b = C.pair(128, H, 4)
    write_peft(out / "names-plain" / "peft", peft_config(4, 8), [("language_model.layers.0.self_attn.o_proj", a, b)], prefix="")
    write_peft(out / "names-param" / "peft", peft_config(4, 8), [("model.language_model.layers.0.self_attn.o_proj.weight", a, b)])
    write_peft(out / "names-default" / "peft", peft_config(4, 8), [("model.language_model.layers.0.self_attn.o_proj", a, b)], suffix=".default")
    ref = C.tables([("blk.0.attn_output.weight", 0, a, b, 2.0)])
    for t in ("plain", "param", "default"):
        C.add(f"names-{t}-peft", f"names-{t}/peft", "gemma4", tables=ref)

    # --- the drafter's layer: applied where the model has it, else left out and said
    a, b = C.pair(H, 128, 4)
    a2, b2 = C.pair(128, H, 4)
    write_peft(out / "drafter" / "peft", peft_config(4, 8),
               [(L + "0.mlp.down_proj", *C.pair(96, H, 4)), ("mtp.layers.0.self_attn.q_proj", a, b)], prefix="base_model.model.")
    C.add("drafter-left-peft", "drafter/peft", "qwen35", notes="the drafter's 1 matrices are left out")
    write_peft(out / "drafter2" / "peft", peft_config(4, 8), [("mtp.layers.0.self_attn.o_proj", a2, b2)])
    C.add("drafter-applied-peft", "drafter2/peft", "qwen35-mtp", tables=C.tables([("mtp.attn_output.weight", 0, a2, b2, 2.0)]))

    # --- a GGUF whose alpha is 0: the scale is 1, as llama.cpp's
    a, b = C.pair(128, H, 4)
    write_gguf(out / "alpha0.gguf", "gemma4", 0, [("blk.1.attn_output.weight", a, b)])
    C.add("alpha0-gguf", "alpha0.gguf", "gemma4", tables=C.tables([("blk.1.attn_output.weight", 0, a, b, 1.0)]))

    # --- an adapter whose B is zero (PEFT's starting point): taken as it is
    a = C.values((4, 128))
    b = np.zeros((H, 4), np.float32)
    write_peft(out / "zero" / "peft", peft_config(4, 8), [(L + "1.self_attn.o_proj", a, b)])
    C.add("zero-peft", "zero/peft", "gemma4", tables=C.tables([("blk.1.attn_output.weight", 0, a, b, 2.0)]))

    # --- the vision tower: refused, or left out with --lora-text-only
    a, b = C.pair(128, H, 4)
    va, vb = C.pair(32, 32, 4)
    vis = [(L + "0.self_attn.o_proj", a, b), ("model.vision_tower.encoder.layers.0.self_attn.q_proj", va, vb)]
    write_peft(out / "vision" / "peft", peft_config(4, 8), vis)
    C.add("vision-peft", "vision/peft", "gemma4", "lora: this adapter also changes the vision tower (vision_tower.encoder")
    C.add("vision-text-only-peft", "vision/peft", "gemma4", text_only=True, notes="the vision tower's 1 matrices are left out",
          tables=C.tables([("blk.0.attn_output.weight", 0, a, b, 2.0)]))

    refusals(C, out)
    C.write()
    print(f"lora fixtures: {len(C.cases)} cases in {out}")
    return 0


def refusals(C: Cases, out: pathlib.Path) -> None:
    """One case per refusal: a file that differs from a good one in the one thing refused."""
    L = "model.language_model.layers."
    a, b = C.pair(128, H, 4)
    good = [(L + "0.self_attn.o_proj", a, b)]

    def peft(tag, model, expect, config=None, pairs=None, **kw):
        write_peft(out / tag / "peft", config or peft_config(4, 8), pairs if pairs is not None else good, **kw)
        C.add(tag, f"{tag}/peft", model, expect)

    def gguf(tag, model, expect, arch="gemma4", pairs=None, **kw):
        write_gguf(out / f"{tag}.gguf", arch, 8, pairs if pairs is not None else [("blk.0.attn_output.weight", a, b)], **kw)
        C.add(tag, f"{tag}.gguf", model, expect)

    # the config's settings
    peft("dora", "gemma4", "lora: this adapter uses DoRA, which Lapilli does not run", peft_config(4, 8, use_dora=True))
    peft("dora-magnitude", "gemma4", "lora: this adapter uses DoRA", extra_tensors=[
        ("base_model.model." + L + "0.self_attn.o_proj.lora_magnitude_vector", "F32", (H,), raw_of(np.ones(H, np.float32), "F32"))])
    peft("alora", "gemma4", "lora: this adapter uses aLoRA", peft_config(4, 8, alora_invocation_tokens=[1, 2, 3]))
    peft("velora", "gemma4", "lora: this adapter uses VeLoRA", peft_config(4, 8, velora_config={"rank": 2}))
    peft("modules-to-save", "gemma4", "lora: this adapter replaces whole matrices (lm_head): merge it into the model",
         peft_config(4, 8, modules_to_save=["lm_head"]))
    peft("trainable-tokens", "gemma4", "lora: this adapter changes token embeddings (trainable_token_indices)",
         peft_config(4, 8, trainable_token_indices={"embed_tokens": [5]}))
    peft("embedding", "gemma4", "lora: this adapter changes token embeddings (base_model.model.model.language_model.embed_tokens",
         extra_tensors=[("base_model.model.model.language_model.embed_tokens.lora_embedding_A", "F32", (4, 256),
                         raw_of(np.ones((4, 256), np.float32), "F32"))])
    peft("bias-all", "gemma4", "lora: this adapter trains the model's biases (bias: all)", peft_config(4, 8, bias="all"))
    peft("lora-bias", "gemma4", "lora: this adapter has a bias in its lora_B matrices (lora_bias)", peft_config(4, 8, lora_bias=True))
    peft("fan-in-fan-out", "gemma4", "lora: adapter_config.json sets fan_in_fan_out", peft_config(4, 8, fan_in_fan_out=True))
    peft("pissa", "gemma4", "lora: this adapter was trained on base weights its initialization changed (init_lora_weights pissa_niter_4)",
         peft_config(4, 8, init_lora_weights="pissa_niter_4"))
    peft("layer-replication", "gemma4", "lora: this adapter repeats layers of the model (layer_replication)",
         peft_config(4, 8, layer_replication=[[0, 2], [1, 3]]))
    peft("unknown-setting", "gemma4", "lora: adapter_config.json sets use_magic, which Lapilli does not know",
         peft_config(4, 8, use_magic=True))
    peft("ia3", "gemma4", "lora: this adapter is IA3, not LoRA (peft_type)", peft_config(4, 8, peft_type="IA3"))
    peft("regex-pattern", "gemma4", "lora: adapter_config.json: the rank_pattern key q_proj|o_proj is a regular expression",
         peft_config(4, 8, rank_pattern={"q_proj|o_proj": 4}))
    peft("rank-config", "gemma4", "lora: adapter_model.safetensors: model.language_model.layers.0.self_attn.o_proj has rank 4, "
         "adapter_config.json says 8", peft_config(8, 8))
    # the tensors
    big_a, big_b = C.pair(128, H, 1024)
    peft("rank-too-big", "gemma4", "lora: rank 1024 at blk.0.attn_output.weight, the most is 512",
         peft_config(1024, 8), [(L + "0.self_attn.o_proj", big_a, big_b)])
    nan_b = b.copy()
    nan_b[3, 1] = np.nan
    peft("nan", "gemma4", "lora: adapter_model.safetensors: base_model.model.model.language_model.layers.0.self_attn.o_proj.lora_B.weight "
         "holds a value that is not a finite number", pairs=[(L + "0.self_attn.o_proj", a, nan_b)])
    peft("half", "gemma4", "lora: adapter_model.safetensors: model.language_model.layers.0.self_attn.o_proj has lora_A but no lora_B",
         pairs=[], extra_tensors=[("base_model.model." + L + "0.self_attn.o_proj.lora_A.weight", "F32", a.shape, raw_of(a, "F32"))])
    peft("full-weight", "gemma4", "is not a LoRA matrix (lora_A or lora_B)", extra_tensors=[
        ("base_model.model.lm_head.weight", "F32", (256, H), raw_of(np.ones((256, H), np.float32), "F32"))])
    peft("unknown-matrix", "gemma4", "lora: Lapilli does not know the matrix self_attn.foo_proj of this model family",
         pairs=[(L + "0.self_attn.foo_proj", a, b)])
    peft("rank-mismatch", "gemma4", "lora_A has rank 4 and lora_B 3", pairs=[(L + "0.self_attn.o_proj", a, b[:, :3])])
    peft("f64", "gemma4", "is stored as F64, which Lapilli does not read in an adapter", pairs=[(L + "0.self_attn.o_proj", a, b)], dtype="F64")
    dup = [("base_model.model." + L + "0.self_attn.o_proj.lora_A.default", "F32", a.shape, raw_of(a, "F32"))]
    peft("same-matrix-twice", "gemma4", "are the same matrix", extra_tensors=dup)
    peft("experts", "gemma4", "lora: this adapter changes the routed experts (mlp.experts.w1, mlp.experts.w2, 2 layers): not supported "
         "on this model yet", pairs=good + [(L + "0.mlp.experts.w1", *C.pair(H, 32, 4)), (L + "1.mlp.experts.w2", *C.pair(32, H, 4))])
    peft("absent-layer", "gemma4", "lora: blk.7.attn_output.weight is not in this model (3 layers)", pairs=[(L + "7.self_attn.o_proj", a, b)])
    peft("absent-matrix", "gemma4", "lora: blk.2.attn_v.weight is not a matrix of this model that an adapter can change",
         pairs=[(L + "2.self_attn.v_proj", *C.pair(H, 64, 4))])
    peft("wrong-k", "gemma4", "lora: blk.0.attn_output.weight reads 96 values, this model's matrix 128",
         pairs=[(L + "0.self_attn.o_proj", *C.pair(96, H, 4))])
    peft("wrong-n", "gemma4", "lora: blk.0.attn_q.weight writes 64 values, this model's matrix 128",
         pairs=[(L + "0.self_attn.q_proj", *C.pair(H, 64, 4))])
    peft("twice", "qwen35", "lora: blk.0.attn_qkv.weight is changed twice by this adapter",
         pairs=[(L + "0.linear_attn.in_proj_qkv", *C.pair(H, 80, 4)), (L + "0.linear_attn.in_proj_q", *C.pair(H, 16, 4))])
    peft("pickle", "gemma4", "lora: adapter_model.bin is a pickle file, which can run code: use safetensors or GGUF")
    (out / "pickle" / "peft" / "adapter_model.safetensors").unlink()
    (out / "pickle" / "peft" / "adapter_model.bin").write_bytes(b"\x80\x02}q\x00.")
    (out / "torch.pt").write_bytes(b"PK\x03\x04synthetic")
    C.add("pickle-file", "torch.pt", "gemma4", "lora: torch.pt is a pickle file, which can run code")
    (out / "empty-folder").mkdir(exist_ok=True)
    C.add("empty-folder", "empty-folder", "gemma4", "it has no adapter_model.safetensors")
    C.add("absent-file", "absent.gguf", "gemma4", "lora: no such file: ")
    peft("no-config", "gemma4", "lora: no such file: ")
    (out / "no-config" / "peft" / "adapter_config.json").unlink()
    peft("no-matrix", "gemma4", "holds no matrix", pairs=[])
    # GGUF
    gguf("wrong-family-gguf", "gemma4", "lora: wrong-family-gguf.gguf is made for qwen35, this model is gemma4", arch="qwen35")
    gguf("model-gguf", "gemma4", "lora: model-gguf.gguf is a model, not an adapter (general.type)", general_type="model")
    gguf("control-vector-gguf", "gemma4", "is not a LoRA adapter (adapter.type control_vector)", adapter_type="control_vector")
    gguf("alora-gguf", "gemma4", "lora: this adapter uses aLoRA", extra_kv={"adapter.alora.invocation_tokens": ([1, 2], "array:i32")})
    nan_g = b.astype(np.float16).copy()
    nan_g[0, 0] = np.inf
    gguf("inf-gguf", "gemma4", "holds a value that is not a finite number", pairs=[("blk.0.attn_output.weight", a, nan_g.astype(np.float32))],
         dtype="F16")
    gguf("half-gguf", "gemma4", "lora: half-gguf.gguf: blk.0.attn_output.weight has lora_a but no lora_b", pairs=[],
         extra_tensors=[("blk.0.attn_output.weight.lora_a", [128, 4], "F32", raw_of(a, "F32"))])
    gguf("norm-gguf", "gemma4", "lora: norm-gguf.gguf: blk.0.attn_norm.weight is a whole vector, not a low-rank pair",
         extra_tensors=[("blk.0.attn_norm.weight", [H], "F32", raw_of(np.ones(H, np.float32), "F32"))])
    gguf("not-transposed-gguf", "gemma4", "lora_a has rank 128 and lora_b 4", pairs=[],
         extra_tensors=[("blk.0.attn_output.weight.lora_a", [4, 128], "F32", raw_of(a, "F32")),
                        ("blk.0.attn_output.weight.lora_b", [4, H], "F32", raw_of(b, "F32"))])
    iq4 = bytes(18 * (128 // 32) * 4)
    gguf("iq4-gguf", "gemma4", "is stored as IQ4_NL; an adapter is read in F32, F16, BF16 or Q8_0", pairs=[],
         extra_tensors=[("blk.0.attn_output.weight.lora_a", [128, 4], "IQ4_NL", iq4),
                        ("blk.0.attn_output.weight.lora_b", [4, H], "F32", raw_of(b, "F32"))])
    gguf("experts-gguf", "gemma4", "lora: this adapter changes the routed experts (ffn_down_exps, 1 layer)", pairs=[],
         extra_tensors=[("blk.0.ffn_down_exps.weight.lora_a", [32, 4, 2], "F32", raw_of(np.ones((2, 4, 32), np.float32), "F32")),
                        ("blk.0.ffn_down_exps.weight.lora_b", [4, H, 2], "F32", raw_of(np.ones((2, H, 4), np.float32), "F32"))])
    gguf("embd-gguf", "gemma4", "lora: this adapter changes token embeddings (token_embd.weight)", pairs=[("token_embd.weight", a, b)])
    formats(C, out, a, b)


def formats(C: Cases, out: pathlib.Path, a: np.ndarray, b: np.ndarray) -> None:
    """The files' own defects: one safetensors or GGUF file per defect, its header written by hand."""
    A = "base_model.model.model.language_model.layers.0.self_attn.o_proj.lora_A.weight"
    B = A.replace("lora_A", "lora_B")
    da, db = raw_of(a, "F32"), raw_of(b, "F32")
    na, nb = len(da), len(db)

    def entry(name, shape, lo, hi, dtype="F32", extra=""):
        return f'"{name}":{{"dtype":"{dtype}","shape":{json.dumps(shape, separators=(",", ":"))},"data_offsets":[{lo},{hi}]{extra}}}'

    def st(tag, header, data, expect, length=None):
        d = out / tag / "peft"
        d.mkdir(parents=True, exist_ok=True)
        (d / "adapter_config.json").write_text(json.dumps(peft_config(4, 8)), encoding="utf-8")
        hb = header if isinstance(header, bytes) else header.encode("utf-8")
        (d / "adapter_model.safetensors").write_bytes(struct.pack("<Q", len(hb) if length is None else length) + hb + data)
        C.add(tag, f"{tag}/peft", "gemma4", expect)

    good = "{" + entry(A, [4, 128], 0, na) + "," + entry(B, [64, 4], na, na + nb) + "}"
    st("st-good-by-hand", good, da + db, "ok")
    st("st-gap", "{" + entry(A, [4, 128], 0, na) + "," + entry(B, [64, 4], na + 4, na + nb + 4) + "}", da + bytes(4) + db,
       "lora: adapter_model.safetensors: the tensor " + B + " leaves a gap before it")
    st("st-overlap", "{" + entry(A, [4, 128], 0, na) + "," + entry(B, [64, 4], na - 4, na + nb - 4) + "}", da[:-4] + db,
       "lora: adapter_model.safetensors: the tensor " + B + " overlaps the tensor before it")
    st("st-size", "{" + entry(A, [4, 127], 0, na) + "," + entry(B, [64, 4], na, na + nb) + "}", da + db,
       "the tensor " + A + " holds 2048 bytes, its shape and dtype need 2032")
    st("st-trailing", good, da + db + bytes(16), "lora: adapter_model.safetensors has 16 bytes after its last tensor")
    st("st-twice", "{" + entry(A, [4, 128], 0, na) + "," + entry(A, [64, 4], na, na + nb) + "}", da + db,
       "lora: adapter_model.safetensors: the tensor " + A + " is named twice")
    st("st-json", good[:-30], da + db, "lora: adapter_model.safetensors is not a valid safetensors file")
    st("st-dtype", "{" + entry(A, [4, 128], 0, na, dtype="F7") + "," + entry(B, [64, 4], na, na + nb) + "}", da + db,
       "has the dtype F7, which the format does not define")
    st("st-field", "{" + entry(A, [4, 128], 0, na, extra=',"foo":1') + "," + entry(B, [64, 4], na, na + nb) + "}", da + db,
       "has the field foo, which the format does not define")
    st("st-leading-zero", good.replace("[4,128]", "[4,0128]"), da + db, "a number with a leading zero")
    st("st-float", good.replace("[0,", "[0.0,"), da + db, "a number that is not an integer")
    st("st-negative", good.replace(f"[{na},", f"[-{na},"), da + db, "a non-negative integer expected")
    st("st-utf8", good.encode("utf-8").replace(b"o_proj.lora_A", b"o_pr\xffj.lora_A"), da + db, "its header is not UTF-8")
    st("st-surrogate", good.replace("o_proj.lora_A", "o_proj\\ud800.lora_A"), da + db, "a lone surrogate")
    st("st-metadata", '{"__metadata__":{"format":1},' + good[1:], da + db, "a string expected")
    st("st-not-object", "[]", b"", "its header is not a JSON object")
    st("st-big-header", "{}", b"", "lora: the header of adapter_model.safetensors is 65 MiB, the most is 64 MiB", length=65 << 20)
    st("st-cut-header", good, b"", "lora: adapter_model.safetensors is cut short: its header needs", length=len(good) + 100)
    st("st-cut-data", good, (da + db)[:3000], "lora: adapter_model.safetensors is cut short: its tensors need 3072 bytes of data, "
       "the file has 3000")

    # GGUF: a tensor placed elsewhere than where the one before it ends, a file cut in its data, another version
    def directory(raw: bytes):
        """The byte positions of each tensor's offset field in a GGUF's directory."""
        p, nt, nk = 8, *struct.unpack_from("<QQ", raw, 8)
        p = 24
        def s(p):
            n = struct.unpack_from("<Q", raw, p)[0]
            return p + 8 + n
        def val(p, t):
            if t == 8:
                return s(p)
            if t == 9:
                et, n = struct.unpack_from("<IQ", raw, p)
                p += 12
                for _ in range(n):
                    p = val(p, et)
                return p
            return p + {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}[t]
        for _ in range(nk):
            p = s(p)
            t = struct.unpack_from("<I", raw, p)[0]
            p = val(p + 4, t)
        at = []
        for _ in range(nt):
            p = s(p)
            nd = struct.unpack_from("<I", raw, p)[0]
            p += 4 + 8 * nd + 4
            at.append(p)
            p += 8
        return at
    write_gguf(out / "gguf-offset.gguf", "gemma4", 8, [("blk.0.attn_output.weight", a, b)])
    raw = bytearray((out / "gguf-offset.gguf").read_bytes())
    pos = directory(bytes(raw))[1]
    struct.pack_into("<Q", raw, pos, struct.unpack_from("<Q", raw, pos)[0] + 32)
    (out / "gguf-offset.gguf").write_bytes(bytes(raw) + bytes(32))
    C.add("gguf-offset", "gguf-offset.gguf", "gemma4", "lora: gguf-offset.gguf: blk.0.attn_output.weight.lora_b is not where the "
          "tensor before it ends")
    write_gguf(out / "gguf-cut.gguf", "gemma4", 8, [("blk.0.attn_output.weight", a, b)])
    raw = (out / "gguf-cut.gguf").read_bytes()
    (out / "gguf-cut.gguf").write_bytes(raw[:len(raw) - 600])
    C.add("gguf-cut", "gguf-cut.gguf", "gemma4", "lora: gguf-cut.gguf is cut short: blk.0.attn_output.weight.lora_b ends past the end")
    raw = bytearray((out / "gguf-offset.gguf").read_bytes())
    struct.pack_into("<I", raw, 4, 2)
    (out / "gguf-v2.gguf").write_bytes(bytes(raw))
    C.add("gguf-v2", "gguf-v2.gguf", "gemma4", "lora: gguf-v2.gguf is not a valid GGUF file: GGUF v2, this reader handles v3")
    # a tensor of a type GGUF does not define (99): its bytes cannot be counted
    write_gguf(out / "gguf-type.gguf", "gemma4", 8, [("blk.0.attn_output.weight", a, b)])
    raw = bytearray((out / "gguf-type.gguf").read_bytes())
    struct.pack_into("<I", raw, directory(bytes(raw))[0] - 4, 99)
    (out / "gguf-type.gguf").write_bytes(bytes(raw))
    C.add("gguf-type", "gguf-type.gguf", "gemma4", "lora: gguf-type.gguf: blk.0.attn_output.weight.lora_a has a type or a shape "
          "Lapilli does not read")
    more(C, out, a, b, st, entry, na, nb, da, db, A, B)


def more(C: Cases, out: pathlib.Path, a, b, st, entry, na, nb, da, db, A, B) -> None:
    """The rest of the refusals: one file each."""
    L = "model.language_model.layers."
    good = [(L + "0.self_attn.o_proj", a, b)]

    def peft(tag, model, expect, config=None, pairs=None, **kw):
        write_peft(out / tag / "peft", config if config is not None else peft_config(4, 8), pairs if pairs is not None else good, **kw)
        C.add(tag, f"{tag}/peft", model, expect)

    def raw_config(tag, text, expect):
        write_peft(out / tag / "peft", peft_config(4, 8), good)
        (out / tag / "peft" / "adapter_config.json").write_text(text, encoding="utf-8")
        C.add(tag, f"{tag}/peft", "gemma4", expect)

    def gguf(tag, expect, pairs=(), arch="gemma4", alpha=8, extra_kv=None, extra_tensors=(), model="gemma4"):
        write_gguf(out / f"{tag}.gguf", arch, alpha, list(pairs), extra_kv=extra_kv, extra_tensors=list(extra_tensors))
        C.add(tag, f"{tag}.gguf", model, expect)

    # the config
    for key, name in (("monteclora_config", "MonteCLoRA"), ("use_bdlora", "BD-LoRA"), ("arrow_config", "Arrow"), ("kasa_config", "KaSA"),
                      ("use_qalora", "QA-LoRA")):
        peft(f"variant-{name.lower()}", "gemma4", f"lora: this adapter uses {name}, which Lapilli does not run",
             peft_config(4, 8, **{key: True if key.startswith("use_") else {"x": 1}}))
    peft("init-mica", "gemma4", "lora: this adapter uses MiCA", peft_config(4, 8, init_lora_weights="mica"))
    peft("init-unknown", "gemma4", "lora: adapter_config.json: init_lora_weights magic is not one Lapilli knows",
         peft_config(4, 8, init_lora_weights="magic"))
    peft("init-number", "gemma4", "lora: adapter_config.json: init_lora_weights is neither true, false nor a name",
         peft_config(4, 8, init_lora_weights=3))
    peft("pattern-list", "gemma4", "lora: adapter_config.json: rank_pattern is not an object", peft_config(4, 8, rank_pattern=["q_proj"]))
    peft("pattern-value", "gemma4", "lora: adapter_config.json: the rank_pattern value of o_proj is not a positive integer",
         peft_config(4, 8, rank_pattern={"o_proj": 0}))
    peft("r-zero", "gemma4", "lora: adapter_config.json: r is not a positive integer", peft_config(0, 8))
    peft("alpha-text", "gemma4", "lora: adapter_config.json: lora_alpha is not a finite number", peft_config(4, "16"))
    peft("rslora-text", "gemma4", "lora: adapter_config.json: use_rslora is not true or false", peft_config(4, 8, use_rslora="yes"))
    peft("scale-overflow", "gemma4", "lora: adapter_model.safetensors: the scale of model.language_model.layers.0.self_attn.o_proj is "
         "not a finite number", peft_config(4, 1e300))
    peft("config-large", "gemma4", "lora: adapter_config.json is larger than 1 MiB", peft_config(4, 8, revision="x" * (1 << 20)))
    raw_config("config-json", '{"peft_type": "LORA", "r": 4,', "lora: adapter_config.json is not valid JSON")
    raw_config("config-array", "[]", "lora: adapter_config.json is not a JSON object")
    raw_config("config-twice", '{"peft_type": "LORA", "r": 4, "lora_alpha": 8, "r": 8}', "lora: adapter_config.json names r twice")
    raw_config("config-no-type", '{"r": 4, "lora_alpha": 8}', "lora: adapter_config.json is not a PEFT adapter's config: it has no "
               "peft_type")
    # the tensors' names and shapes
    peft("embedding-elsewhere", "gemma4", "lora: this adapter changes token embeddings (base_model.model.model.language_model.layers.0."
         "self_attn.o_proj.lora_embedding_A)", pairs=[], extra_tensors=[
             ("base_model.model." + L + "0.self_attn.o_proj.lora_embedding_A", "F32", (4, 128), raw_of(a, "F32"))])
    peft("embed-lora-a", "gemma4", "lora: this adapter changes token embeddings (base_model.model.model.language_model.embed_tokens."
         "lora_A.weight)", pairs=[("model.language_model.embed_tokens", a, b)])
    peft("suffix", "gemma4", "is not a LoRA matrix (lora_A or lora_B)", pairs=[], extra_tensors=[
        ("base_model.model." + L + "0.self_attn.o_proj.lora_A.extra", "F32", (4, 128), raw_of(a, "F32"))])
    peft("layer-number", "gemma4", "lora: adapter_model.safetensors: the tensor base_model.model.model.language_model.layers.01.self_"
         "attn.o_proj.lora_A.weight has no layer number Lapilli reads", pairs=[(L + "01.self_attn.o_proj", a, b)])
    peft("unknown-global", "gemma4", "lora: Lapilli does not know the matrix score of this model family", pairs=[("score", a, b)])
    peft("three-dims", "gemma4", "lora: adapter_model.safetensors: model.language_model.layers.0.self_attn.o_proj is not two matrices",
         pairs=[(L + "0.self_attn.o_proj", a.reshape(4, 2, 64), b)])
    peft("empty-matrix", "gemma4", "lora: adapter_model.safetensors: model.language_model.layers.0.self_attn.o_proj has an empty matrix",
         pairs=[(L + "0.self_attn.o_proj", np.zeros((4, 0), np.float32), b)])
    peft("drafter-only", "qwen35", "lora: peft changes no matrix of this model",
         pairs=[("mtp.layers.0.self_attn.q_proj", *C.pair(H, 128, 4))])
    (out / "notes.txt").write_text("not an adapter\n", encoding="utf-8")
    C.add("neither", "notes.txt", "gemma4", "lora: notes.txt is neither a GGUF file nor a PEFT adapter (adapter_model.safetensors)")
    # the fit against what a model says of itself
    q, z, al, o = C.pair(H, 80, 4), C.pair(H, 48, 4), C.pair(H, 6, 4), C.pair(48, H, 4)
    gdn = [(L + "0.linear_attn.in_proj_qkv", *q), (L + "0.linear_attn.in_proj_z", *z), (L + "0.linear_attn.in_proj_a", *al),
           (L + "0.linear_attn.out_proj", *o)]
    peft("no-order", "qwen35-no-order", "lora: blk.0.ssm_alpha.weight needs the recurrence's head order, which this model does not give",
         pairs=gdn)
    peft("odd-qkv", "qwen35-odd", "lora: blk.0.attn_qkv.weight is not the recurrence's q, k and v rows (88 values)",
         pairs=[(L + "0.linear_attn.in_proj_qkv", *C.pair(H, 88, 4))])
    peft("odd-part", "qwen35-odd", "lora: blk.0.attn_qkv.weight is not the recurrence's q, k and v rows (88 values)",
         pairs=[(L + "0.linear_attn.in_proj_k", *C.pair(H, 16, 4))])
    peft("odd-z", "qwen35-odd", "lora: blk.0.attn_gate.weight does not hold a row block per value head (40 values)",
         pairs=[(L + "0.linear_attn.in_proj_z", *C.pair(H, 40, 4))])
    peft("odd-heads", "qwen35-odd", "lora: blk.0.ssm_alpha.weight does not hold a row block per value head (7 values)",
         pairs=[(L + "0.linear_attn.in_proj_a", *C.pair(H, 7, 4))])
    peft("odd-out", "qwen35-odd", "lora: blk.0.ssm_out.weight does not read a column block per value head (40 values)",
         pairs=[(L + "0.linear_attn.out_proj", *C.pair(40, H, 4))])
    peft("part-size", "qwen35", "lora: model.language_model.layers.0.linear_attn.in_proj_q writes 20 values, this model's part of "
         "blk.0.attn_qkv.weight 16", pairs=[(L + "0.linear_attn.in_proj_q", *C.pair(H, 20, 4))])
    peft("no-indexer", "qwen4exp-no-indexer", "lora: blk.3.indexer.q_proj.weight is not a matrix of this model that an adapter can change",
         pairs=[(L + "3.self_attn.indexer.index_qk_proj", *C.pair(H, 48, 4))])
    fa, fb = C.pair(H, 60, 8)
    gguf("fused-size", "lora: blk.0.attn_qkv_gate.weight writes 60 values, this model's blk.0.attn_qkv.weight + blk.0.attn_gate.weight 96",
         pairs=[("blk.0.attn_qkv_gate.weight", fa, fb)], arch="qwen4exp", model="qwen4exp")
    # GGUF names and shapes
    gguf("gguf-alpha-text", "lora: gguf-alpha-text.gguf: adapter.lora.alpha is not a number", pairs=[("blk.0.attn_output.weight", a, b)],
         alpha=None, extra_kv={"adapter.lora.alpha": ("sixteen", "string")})
    gguf("gguf-full-weight", "lora: gguf-full-weight.gguf: blk.0.attn_output.weight is not a low-rank pair (lora_a, lora_b)",
         extra_tensors=[("blk.0.attn_output.weight", [128, H], "F32", raw_of(np.ones((H, 128), np.float32), "F32"))])
    gguf("gguf-layer", "lora: gguf-layer.gguf: blk.x.attn_output.weight has no layer number Lapilli reads",
         pairs=[("blk.x.attn_output.weight", a, b)])
    gguf("gguf-three-dims", "lora: gguf-three-dims.gguf: blk.0.attn_output.weight is not two matrices (lora_a, lora_b)",
         extra_tensors=[("blk.0.attn_output.weight.lora_a", [128, 2, 2], "F32", raw_of(a, "F32")),
                        ("blk.0.attn_output.weight.lora_b", [4, H], "F32", raw_of(b, "F32"))])
    ra, rb = C.pair(32, H, 520)
    gguf("gguf-rank", "lora: rank 520 at blk.0.attn_output.weight, the most is 512", pairs=[("blk.0.attn_output.weight", ra, rb)])
    # the safetensors header's own grammar
    two = lambda field: "{" + entry(A, [4, 128], 0, na, extra="," + field) + "," + entry(B, [64, 4], na, na + nb) + "}"
    st("st-two-dtypes", two('"dtype":"F32"'), da + db, "has two dtypes")
    st("st-two-shapes", two('"shape":[4,128]'), da + db, "has two shapes")
    st("st-two-offsets", two('"data_offsets":[0,' + str(na) + "]"), da + db, "has two data_offsets")
    st("st-nine-dims", "{" + entry(A, [1, 1, 1, 1, 1, 1, 1, 4, 128], 0, na) + "," + entry(B, [64, 4], na, na + nb) + "}", da + db,
       "has more than 8 dimensions")
    st("st-no-shape", "{" + f'"{A}":{{"dtype":"F32","data_offsets":[0,{na}]}}' + "," + entry(B, [64, 4], na, na + nb) + "}", da + db,
       "lacks its dtype, shape or data_offsets")
    st("st-backwards", "{" + entry(A, [4, 128], na, 0) + "," + entry(B, [64, 4], na, na + nb) + "}", da + db, "ends before it begins")
    st("st-two-metadata", '{"__metadata__":{},"__metadata__":{},' + good_header(entry, A, B, na, nb)[1:], da + db,
       "has two __metadata__ entries")
    st("st-huge", "{" + entry(A, [1 << 31, 1 << 31, 1 << 31], 0, na) + "," + entry(B, [64, 4], na, na + nb) + "}", da + db,
       "has too many values")
    # 2^57 values: each dimension passes, the bits of the F64s would not fit the count
    st("st-huge-bits", "{" + entry(A, [1 << 28, 1 << 29], 0, na, dtype="F64") + "," + entry(B, [64, 4], na, na + nb) + "}", da + db,
       "has too many values")
    st("st-bits", "{" + entry(A, [3], 0, 2, dtype="F4") + "," + entry(B, [64, 4], 2, 2 + nb) + "}", bytes(2) + db,
       "is not a whole number of bytes")
    d = out / "st-short" / "peft"
    d.mkdir(parents=True, exist_ok=True)
    (d / "adapter_config.json").write_text(json.dumps(peft_config(4, 8)), encoding="utf-8")
    (d / "adapter_model.safetensors").write_bytes(b"{}")
    C.add("st-short", "st-short/peft", "gemma4", "lora: adapter_model.safetensors is cut short: 2 bytes, not even a header's length")


def good_header(entry, A, B, na, nb):
    return "{" + entry(A, [4, 128], 0, na) + "," + entry(B, [64, 4], na, na + nb) + "}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=pathlib.Path, required=True)
    return build(ap.parse_args().out)


if __name__ == "__main__":
    sys.exit(main())
