"""data/lora/names.json: how an adapter's matrices are named in each model family, taken from the converters.

    python3 tools/lora/names.py            # writes data/lora/names.json
    python3 tools/lora/names.py --check    # exit 1 when the file and the converters disagree

A PEFT adapter names a matrix as the checkpoint does (`model.language_model.layers.3.self_attn.o_proj`), a GGUF
adapter as the pack does (`blk.3.attn_output.weight`). The converters under tools/convert hold that correspondence
for every model family; this program reads it from their syntax trees (nothing of theirs is imported or run) and
keeps the matrices: the projections a LoRA can target, not the norms, convolutions or vectors.

For each family the file gives:
  archs     the GGUF `general.architecture` values an adapter for the family may carry
  layer     module after `layers.N.` -> GGUF name after `blk.N.`, with the converter's reordering when there is one
            (vrows, zrows, vcols, heads: the recurrence's value heads in the pack's order) or the matrices whose
            rows a fused checkpoint matrix splits into (split)
  global    module outside the layers -> GGUF name
  fused     GGUF adapter matrices llama.cpp writes fused: the pack's matrices whose rows they hold, in order
  rename    GGUF names llama.cpp gives a matrix that the pack names otherwise
  extra     the other writings public adapters use for the same matrices (an export's own names, the parts of a
            matrix the checkpoint fuses); each one leads to a GGUF name the converter's table has
"""
from __future__ import annotations

import argparse
import ast
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
CONVERT = ROOT / "tools" / "convert"
OUT = ROOT / "data" / "lora" / "names.json"

# the checkpoint roots a name starts with, as PEFT adapters write them (base_model.model. removed first)
ROOTS = ["model.language_model.", "language_model.model.", "model.llm.", "language_model.", "model.", ""]
# the converter transforms that only move rows or columns (a LoRA follows them); "id" keeps the order
ORDERS = {"id", "vrows", "zrows", "vcols", "heads"}

# The writings the converters do not hold. Each value is a GGUF name of the family's table (checked below), or a
# part of the recurrence's fused projection: its q, k or v rows (an export that adapts the three apart).
TM_PARTS = {
    "linear_attn.in_proj_q": {"gguf": "attn_qkv", "part": "q"},
    "linear_attn.in_proj_k": {"gguf": "attn_qkv", "part": "k"},
    "linear_attn.in_proj_v": {"gguf": "attn_qkv", "part": "v"},
}
EXTRA = {
    "gemma4": {"global": {"lm_head": {"gguf": "output"}}},   # the head is the tied embedding; a LoRA on it, the head's
    "qwen35": {"layer": dict(TM_PARTS), "global": {"unembed_tokens": {"gguf": "output"}}},
    "qwen35moe": {"layer": dict(TM_PARTS), "global": {"unembed_tokens": {"gguf": "output"}}},
    "qwen4exp": {"layer": dict(TM_PARTS), "global": {"unembed_tokens": {"gguf": "output"}}},
    "inkling2": {
        "layer": {
            "self_attn.q_proj.linear": {"gguf": "attn_q"},
            "self_attn.k_proj.linear": {"gguf": "attn_k"},
            "self_attn.v_proj.linear": {"gguf": "attn_v"},
            "self_attn.o_proj.linear": {"gguf": "attn_output"},
            "self_attn.relative_position_bias.linear": {"gguf": "attn_rel"},
            "self_attn.o_proj.gate_proj": {"gguf": "attn_gate"},
            "self_attn.sink_proj": {"gguf": "attn_sink"},
            "self_attn.k_proj.sconv.weight_proj": {"gguf": "attn_k_conv_proj"},
            "self_attn.v_proj.sconv.weight_proj": {"gguf": "attn_v_conv_proj"},
        },
        "global": {"lm_head": {"gguf": "output"}},
    },
    "deepseek41": {
        "layer": {
            # the transformers checkpoint's names: `self_attn` for `attn` (filled in from the table below), and the
            # shared experts' projections by role
            "mlp.shared_experts.gate_proj": {"gguf": "ffn_gate_shexp"},
            "mlp.shared_experts.up_proj": {"gguf": "ffn_up_shexp"},
            "mlp.shared_experts.down_proj": {"gguf": "ffn_down_shexp"},
        },
        "global": {"lm_head": {"gguf": "output"}},
    },
}
ARCHS = {
    "gemma4": ["gemma4"],
    "qwen35": ["qwen35"],
    "qwen35moe": ["qwen35moe"],
    "qwen4exp": ["qwen4exp"],
    "inkling2": ["inkling2", "inkling2_loop"],
    "deepseek41": ["deepseek41"],
    "hy4flash": ["hy_v4_flash"],
}
# llama.cpp's fused matrices (rows of the first, then rows of the second), which tools/convert/arch/qwen4exp.py takes apart
# for a pack. llama.cpp's converter fuses the recurrence's two pairs for every model of the Qwen 3.5 line (the 27B's GGUF holds
# attn_qkv_gate and ssm_beta_alpha): those two hold for qwen35 and qwen35moe too.
GDN_FUSED = ("attn_qkv_gate", "ssm_beta_alpha")


class Problem(Exception):
    pass


def tree(name: str) -> ast.Module:
    return ast.parse((CONVERT / name).read_text(encoding="utf-8"), filename=name)


def assigned(mod: ast.Module, name: str) -> ast.AST:
    """The value of the module-level `name = ...`."""
    for node in mod.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return node.value
    raise Problem(f"no module-level {name}")


def literal(mod: ast.Module, name: str):
    try:
        return ast.literal_eval(assigned(mod, name))
    except ValueError as e:
        raise Problem(f"{name} is no longer a literal: {e}") from e


def drop_weight(name: str) -> str:
    return name[: -len(".weight")] if name.endswith(".weight") else name


def strip_root(name: str) -> str:
    for r in ROOTS:
        if name.startswith(r):
            return name[len(r):]
    return name


def from_rules(rules: dict, forms: set) -> dict:
    """The matrices of a converter table `checkpoint suffix -> (GGUF name, form, transform)`."""
    out = {}
    for src, (dst, form, how) in rules.items():
        if form not in forms or how not in ORDERS or not dst.endswith(".weight"):
            continue
        e = {"gguf": drop_weight(dst)}
        if how != "id":
            e["order"] = how
        out[drop_weight(src)] = e
    return out


def from_globals(rules: dict) -> dict:
    """The head: the global matrix the pack calls output.weight."""
    out = {}
    for src, v in rules.items():
        dst = v[0] if isinstance(v, tuple) else v
        if dst == "output.weight":
            out[strip_root(drop_weight(src))] = {"gguf": "output"}
    return out


def qwen4exp() -> dict:
    m = tree("checkpoint.py")
    layer = from_rules(literal(m, "LAYER"), {"MAT", "BF16"})
    qk = literal(m, "INDEXER_QK")
    if not isinstance(qk, str):
        raise Problem("INDEXER_QK is no longer a name")
    layer[drop_weight(qk)] = {"split": ["indexer.q_proj", "indexer.k_proj"]}
    return {"layer": layer, "global": from_globals(literal(m, "GLOBAL"))}


def qwen35() -> dict:
    m = tree("checkpoint_qwen35.py")
    return {"layer": from_rules(literal(m, "LAYER"), {"Q8", "FP4", "BF16"}), "global": from_globals(literal(m, "GLOBAL"))}


def qwen35moe() -> dict:
    q = tree("checkpoint_qwen35.py")
    m = tree("checkpoint_qwen35moe.py")
    # MOE_RULES = {k: v for k, v in Q.LAYER.items() if not k.startswith("mlp.")}, then MOE_RULES.update({...})
    comp = assigned(m, "MOE_RULES")
    want = ast.unparse(ast.parse("{k: v for k, v in Q.LAYER.items() if not k.startswith('mlp.')}", mode="eval").body)
    if ast.unparse(comp) != want:
        raise Problem(f"MOE_RULES is no longer `{want}`")
    rules = {k: v for k, v in literal(q, "LAYER").items() if not k.startswith("mlp.")}
    updates = [n for n in m.body if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)
               and ast.unparse(n.value.func) == "MOE_RULES.update"]
    if len(updates) != 1:
        raise Problem("MOE_RULES.update is no longer one call")
    rules.update(ast.literal_eval(updates[0].value.args[0]))
    return {"layer": from_rules(rules, {"Q8", "FP4", "BF16"}), "global": from_globals(literal(q, "GLOBAL"))}


def inkling2() -> dict:
    m = tree("checkpoint_inkling2.py")
    return {"layer": from_rules(literal(m, "LAYER"), {"Q8", "BF16"}), "global": from_globals(literal(m, "GLOBAL"))}


def deepseek41() -> dict:
    m = tree("checkpoint_deepseek41.py")
    layer = {}
    for src, dst in literal(m, "LAYER").items():
        # the projections: `.weight` on both sides and not a norm (DeepSeek's table names no form)
        if src.endswith(".weight") and dst.endswith(".weight") and "norm" not in dst:
            layer[drop_weight(src)] = {"gguf": drop_weight(dst)}
    return {"layer": layer, "global": from_globals(literal(m, "GLOBAL"))}


def fused() -> dict:
    """The halves table of the qwen4exp GGUF source: fused name -> its parts' names, in row order."""
    m = tree("arch/qwen4exp.py")
    for node in ast.walk(m):
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "halves" for t in node.targets):
            if not isinstance(node.value, ast.Dict):
                raise Problem("halves is no longer a dict")
            out = {}
            for k, v in zip(node.value.keys, node.value.values):
                parts = [ast.literal_eval(e.elts[0]) for e in v.elts] if isinstance(v, ast.Tuple) else None
                if not parts or not all(isinstance(p, str) for p in parts):
                    raise Problem("halves no longer maps a name to (part, rows) pairs")
                out[ast.literal_eval(k)] = parts
            return out
    raise Problem("no halves in arch/qwen4exp.py")


def renames() -> dict:
    """llama.cpp's names the Inkling GGUF source renames for the pack (suffix after blk.N.)."""
    m = tree("inkling2_gguf.py")
    return {drop_weight(k): drop_weight(v) for k, v in literal(m, "RENAME_SUFFIX").items()}


def gemma4() -> dict:
    """Gemma 4's plan names its matrices in calls: self._f8(b + "attn_q.weight", L + "self_attn.q_proj.weight", ...)."""
    m = tree("checkpoint_gemma4.py")
    plan = next((n for n in m.body if isinstance(n, ast.ClassDef) and n.name == "Plan"), None)
    init = next((n for n in plan.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"), None) if plan else None
    if init is None:
        raise Problem("no Plan.__init__")
    layer = {}
    for node in ast.walk(init):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in ("_f8", "_fp4")):
            continue
        dst, src = node.args[0], node.args[1]
        if not (isinstance(dst, ast.BinOp) and isinstance(src, ast.BinOp) and ast.unparse(dst.left) == "b"
                and ast.unparse(src.left) == "L"):
            raise Problem(f"line {node.lineno}: {ast.unparse(node)[:80]} is not `b + name, L + name`")
        g, s = ast.literal_eval(dst.right), ast.literal_eval(src.right)
        layer[drop_weight(s)] = {"gguf": drop_weight(g)}
    if not layer:
        raise Problem("no matrix found in Plan.__init__")
    return {"layer": layer, "global": {}}


FAMILIES = {"gemma4": gemma4, "qwen35": qwen35, "qwen35moe": qwen35moe, "qwen4exp": qwen4exp, "inkling2": inkling2,
            "deepseek41": deepseek41, "hy4flash": lambda: {"layer": {}, "global": {}}}
SOURCES = {"gemma4": "checkpoint_gemma4.py", "qwen35": "checkpoint_qwen35.py",
           "qwen35moe": "checkpoint_qwen35.py, checkpoint_qwen35moe.py", "qwen4exp": "checkpoint.py",
           "inkling2": "checkpoint_inkling2.py", "deepseek41": "checkpoint_deepseek41.py", "hy4flash": ""}


def build() -> dict:
    fams = {}
    halves = fused()
    fused_of = {"qwen4exp": halves, "qwen35": {k: halves[k] for k in GDN_FUSED}, "qwen35moe": {k: halves[k] for k in GDN_FUSED}}
    rename_of = {"inkling2": renames()}
    for fam, make in FAMILIES.items():
        got = make()
        layer, glob = dict(sorted(got["layer"].items())), dict(sorted(got["global"].items()))
        targets = {e["gguf"] for e in layer.values() if "gguf" in e} | {g for e in layer.values() for g in e.get("split", [])}
        extra = {"layer": {}, "global": {}}
        if fam == "deepseek41":
            for src, e in layer.items():
                if src.startswith("attn."):
                    extra["layer"]["self_attn." + src[len("attn."):]] = dict(e)
        for part in ("layer", "global"):
            extra[part].update(EXTRA.get(fam, {}).get(part, {}))
        for part in ("layer", "global"):
            for src, e in extra[part].items():
                known = targets if part == "layer" else {g["gguf"] for g in glob.values()} | {"output"}
                if e["gguf"] not in known:
                    raise Problem(f"{fam}: the extra writing {src} leads to {e['gguf']}, which the converter does not name")
                if src in (layer if part == "layer" else glob):
                    raise Problem(f"{fam}: the extra writing {src} is already the converter's")
        for name, parts in fused_of.get(fam, {}).items():
            if any(p not in targets for p in parts):
                raise Problem(f"{fam}: the fused {name} holds {parts}, which the converter does not all name")
        for src, dst in rename_of.get(fam, {}).items():
            if dst not in targets:
                raise Problem(f"{fam}: llama.cpp's {src} is renamed {dst}, which the converter does not name")
        fams[fam] = {
            "archs": ARCHS[fam],
            "converter": SOURCES[fam],
            "layer": layer,
            "global": glob,
            "fused": dict(sorted(fused_of.get(fam, {}).items())),
            "rename": dict(sorted(rename_of.get(fam, {}).items())),
            "extra": {k: dict(sorted(v.items())) for k, v in extra.items() if v},
        }
    return {"about": "Generated by tools/lora/names.py from the converters' tables (tools/convert); do not edit by hand.",
            "roots": ROOTS, "families": fams}


def text(doc: dict) -> str:
    return json.dumps(doc, indent=1, ensure_ascii=True) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true", help="compare data/lora/names.json with the converters")
    ap.add_argument("--out", type=pathlib.Path, default=OUT)
    a = ap.parse_args()
    try:
        want = text(build())
    except (Problem, OSError, SyntaxError) as e:
        print(f"lora names: {e}", file=sys.stderr)
        return 1
    if a.check:
        have = a.out.read_text(encoding="utf-8") if a.out.exists() else ""
        if have != want:
            print(f"lora names: {a.out} differs from the converters' tables: run tools/lora/names.py", file=sys.stderr)
            return 1
        print(f"lora names: {a.out} matches the converters ({sum(len(f['layer']) for f in json.loads(want)['families'].values())} "
              "layer matrices)")
        return 0
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(want, encoding="utf-8")
    print(f"lora names: wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
