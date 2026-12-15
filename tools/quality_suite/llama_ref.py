"""A reference file from `llama_project reference`: the conversations, roles and scored rows of an existing reference (the one
make_req.py made the request from), each row's distribution replaced by the GGUF model's own, cut as extract.py cuts vLLM's
(descending until the probability reaches 1 - 1e-6, at most 256 ids, the rest as the leftover). Run llama_project with an
adapter (--lora, --lora-scaled) and this is the reference of the model with that adapter: Lapilli with the same adapter at the
same scale is scored against it (basalt-bench --quality OUT --lora FILE --lora-scale SCALE).
  llama_ref.py REF.safetensors LLAMA_OUT.bin OUT.safetensors --model-name TEXT [--smoke]
REF and --smoke must be those of make_req.py. The rows of the conversations the request left out (outside the smoke slice) stay
empty, so the file keeps the reference's conversations and positions, and its smoke slice is the same."""
import argparse
import json
import os
import sys

import numpy as np
from safetensors import safe_open
from safetensors.numpy import load_file, save_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import smoke_convs  # noqa: E402

CUM_STOP, CAP = 1 - 1e-6, 256


def assemble(ref_path, llama_out, smoke=False):
    """The reference tensors of `ref_path` with each requested row read from `llama_out` (llama_project reference: per row
    int32 k, int32 ids[k], float32 lp[k], float32 leftover, in the order make_req.py wrote the rows). ValueError when the file
    is not that output for that request."""
    t = load_file(ref_path)
    off, ro, n = t["conv_off"], t["row_off"], len(t["tokens"])
    raw = np.fromfile(llama_out, dtype=np.uint8)
    pos = 0

    def words(count, dtype):
        nonlocal pos
        end = pos + 4 * count
        if end > len(raw):
            raise ValueError(f"{llama_out}: ends at byte {len(raw)}, inside a row: not the output of this request (or cut short)")
        w = raw[pos:end].view(dtype).copy()
        pos = end
        return w

    lens, left, ids_out, lp_out = np.zeros(n, np.int64), np.zeros(n, np.float32), [], []
    convs = smoke_convs(off) if smoke else range(len(off) - 1)
    for c in convs:
        for i in range(int(off[c]), int(off[c + 1])):
            if ro[i + 1] <= ro[i]:
                continue
            k = int(words(1, np.int32)[0])
            if not 1 <= k <= CAP:
                raise ValueError(f"{llama_out}: row {i} holds {k} ids, a reference row 1 to {CAP}: not the output of this request")
            ids, lp, lf = words(k, np.int32), words(k, np.float32), float(words(1, np.float32)[0])
            if not (np.all(np.isfinite(lp)) and np.all(np.diff(lp) <= 0) and 0.0 <= lf <= 1.0):
                raise ValueError(f"{llama_out}: row {i} is not a descending distribution and its leftover")
            ids_out.append(ids)
            lp_out.append(lp)
            lens[i], left[i] = k, lf
    if pos != len(raw):
        raise ValueError(f"{llama_out}: {len(raw) - pos} bytes after the last row: made from another request (--smoke?)")
    out = dict(t)
    out["row_off"] = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
    out["topk_ids"] = np.concatenate(ids_out) if ids_out else np.zeros(0, np.int32)
    out["topk_lp"] = np.concatenate(lp_out) if lp_out else np.zeros(0, np.float32)
    out["leftover"] = left
    return out, int((lens > 0).sum())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("ref", help="the reference make_req.py read")
    ap.add_argument("llama_out", help="llama_project reference's output for that request")
    ap.add_argument("out", help="the new reference file")
    ap.add_argument("--model-name", required=True,
                    help="what the new reference is, recorded as its model: the GGUF, llama.cpp's version, the adapters and their scales")
    ap.add_argument("--smoke", action="store_true", help="the request was made with make_req.py --smoke")
    a = ap.parse_args(argv)
    for what, path in (("REF", a.ref), ("LLAMA_OUT", a.llama_out)):
        if not os.path.isfile(path):
            ap.error(f"{what} {path}: no such file")
    try:
        tensors, rows = assemble(a.ref, a.llama_out, a.smoke)
    except ValueError as e:
        sys.exit(str(e))
    src = dict(safe_open(a.ref, "np").metadata() or {})
    meta = {k: v for k, v in src.items() if k in ("format", "row_semantics", "roles", "n_convs", "ids", "sources")}
    meta.update(format=src.get("format", "basalt-quality-v2-reference"), model=a.model_name,
                corpus_from=json.dumps(dict(file=os.path.basename(a.ref), model=src.get("model", ""),
                                            model_index_sha256=src.get("model_index_sha256", ""))),
                settings=json.dumps(dict(engine="llama.cpp, llama_project reference", cum_stop=CUM_STOP, cap=CAP,
                                         smoke=a.smoke, logprobs="log-softmax of the full vocabulary")))
    save_file(tensors, a.out, metadata=meta)
    print(f"LLAMA_REF_DONE rows={rows} entries={len(tensors['topk_ids'])} mean_k={len(tensors['topk_ids']) / max(1, rows):.1f} "
          f"model={a.model_name!r}")


if __name__ == "__main__":
    main()
