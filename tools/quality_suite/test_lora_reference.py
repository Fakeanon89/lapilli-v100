"""Tests for the quality suite with a LoRA adapter: llama_ref.py (a reference from llama_project's `reference` output) and
basalt_score.py's --lora (the adapter placed once, every stream running it), on a toy reference and a scripted engine. CPU
only; neither llama.cpp nor a model is needed (llama_project's own output format is written here as the tool writes it)."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file, save_file

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common  # noqa: E402
import llama_ref  # noqa: E402

# 21 conversations (0 and 20 make the smoke slice), each a BOS and words; rows where the next token is the assistant's
rng = np.random.default_rng(5)
CONVS = [np.concatenate([[2], rng.integers(10, 60, int(n) - 1)]).astype(np.int32) for n in rng.integers(6, 14, 21)]
TOKENS = np.concatenate(CONVS)
CONV_OFF = np.concatenate([[0], np.cumsum([len(c) for c in CONVS])]).astype(np.int64)
ROLES = np.ones(len(TOKENS), np.uint8)
ROLES[CONV_OFF[:-1]] = 0
ROWS = [i for i in range(len(TOKENS) - 1) if ROLES[i + 1] == 1]


def write_reference(path):
    """A reference with two stored ids per row (the next token and id 3), as extract.py's layout."""
    n = len(TOKENS)
    lens = np.zeros(n, np.int64)
    lens[ROWS] = 2
    ids = np.array([[TOKENS[i + 1], 3] for i in ROWS], np.int32).ravel()
    lp = np.tile(np.log([0.7, 0.2]).astype(np.float32), len(ROWS))
    left = np.zeros(n, np.float32)
    left[ROWS] = 0.1
    save_file(dict(tokens=TOKENS, roles=ROLES, conv_off=CONV_OFF, row_off=np.concatenate([[0], np.cumsum(lens)]).astype(np.int64),
                   topk_ids=ids, topk_lp=lp, leftover=left), str(path),
              metadata=dict(format="basalt-quality-v2-reference", model="toy (BF16)", ids=json.dumps([f"c{c}" for c in range(21)])))


def own_row(i):
    """The model's own row at position i, as llama_project reference cuts it: descending, the cut, the leftover."""
    k = 1 + i % 4
    ids = np.array([(TOKENS[i + 1] + j) % 60 for j in range(k)], np.int32)
    p = np.array([0.5 / (j + 1) for j in range(k)])
    return ids, np.log(p).astype(np.float32), np.float32(max(0.0, 1.0 - p.sum()))


def write_llama_out(path, convs, rows=None):
    """llama_project reference's output for the rows of `convs`: per row int32 k, int32 ids[k], float32 lp[k], float32 leftover."""
    out = bytearray()
    for c in convs:
        for i in range(int(CONV_OFF[c]), int(CONV_OFF[c + 1])):
            if i not in ROWS:
                continue
            ids, lp, left = rows(i) if rows else own_row(i)
            out += np.int32(len(ids)).tobytes() + ids.tobytes() + lp.tobytes() + left.tobytes()
    Path(path).write_bytes(bytes(out))


class LlamaRefTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.d = Path(self.dir.name)
        self.ref = self.d / "ref.safetensors"
        write_reference(self.ref)

    def tearDown(self):
        self.dir.cleanup()

    def test_every_row_becomes_the_models_own(self):
        write_llama_out(self.d / "out.bin", range(21))
        llama_ref.main([str(self.ref), str(self.d / "out.bin"), str(self.d / "new.safetensors"), "--model-name", "toy + adapter at 1"])
        t = load_file(str(self.d / "new.safetensors"))
        for name in ("tokens", "roles", "conv_off"):
            np.testing.assert_array_equal(t[name], load_file(str(self.ref))[name])
        self.assertEqual(sorted(np.nonzero(np.diff(t["row_off"]))[0].tolist()), ROWS)
        for i in ROWS:
            ids, lp, left = own_row(i)
            a, b = t["row_off"][i], t["row_off"][i + 1]
            np.testing.assert_array_equal(t["topk_ids"][a:b], ids)
            np.testing.assert_array_equal(t["topk_lp"][a:b], lp)
            self.assertEqual(t["leftover"][i], left)

    def test_the_metadata_names_the_new_model_and_keeps_the_corpus(self):
        write_llama_out(self.d / "out.bin", range(21))
        llama_ref.main([str(self.ref), str(self.d / "out.bin"), str(self.d / "new.safetensors"), "--model-name", "toy + a at 1"])
        from safetensors import safe_open
        meta = safe_open(str(self.d / "new.safetensors"), "np").metadata()
        self.assertEqual(meta["model"], "toy + a at 1")
        self.assertEqual(json.loads(meta["corpus_from"])["model"], "toy (BF16)")
        self.assertEqual(meta["ids"], json.dumps([f"c{c}" for c in range(21)]))

    def test_the_smoke_slice_fills_its_rows_and_keeps_the_others_empty(self):
        smoke = common.smoke_convs(CONV_OFF)
        self.assertEqual(smoke, [0, 20])
        write_llama_out(self.d / "out.bin", smoke)
        t, rows = llama_ref.assemble(str(self.ref), str(self.d / "out.bin"), smoke=True)
        filled = set(np.nonzero(np.diff(t["row_off"]))[0].tolist())
        self.assertEqual(filled, {i for i in ROWS if np.searchsorted(CONV_OFF, i, side="right") - 1 in smoke})
        self.assertEqual(rows, len(filled))

    def test_an_output_of_another_request_is_refused(self):
        write_llama_out(self.d / "smoke.bin", common.smoke_convs(CONV_OFF))
        with self.assertRaisesRegex(ValueError, "ends at byte"):
            llama_ref.assemble(str(self.ref), str(self.d / "smoke.bin"))
        write_llama_out(self.d / "all.bin", range(21))
        with self.assertRaisesRegex(ValueError, "bytes after the last row"):
            llama_ref.assemble(str(self.ref), str(self.d / "all.bin"), smoke=True)
        cut = (self.d / "all.bin").read_bytes()[:-3]
        (self.d / "cut.bin").write_bytes(cut)
        with self.assertRaisesRegex(ValueError, "ends at byte"):
            llama_ref.assemble(str(self.ref), str(self.d / "cut.bin"))

    def test_rows_that_are_not_a_distribution_are_refused(self):
        for bad, said in ((lambda i: (np.zeros(0, np.int32), np.zeros(0, np.float32), np.float32(1)), "holds 0 ids"),
                          (lambda i: (np.array([1, 2], np.int32), np.log([0.2, 0.5]).astype(np.float32), np.float32(0.3)), "not a descending"),
                          (lambda i: (np.array([1], np.int32), np.log([0.5]).astype(np.float32), np.float32(2.0)), "not a descending")):
            with self.subTest(said=said):
                write_llama_out(self.d / "bad.bin", range(21), bad)
                with self.assertRaisesRegex(ValueError, said):
                    llama_ref.assemble(str(self.ref), str(self.d / "bad.bin"))

    def test_the_scorer_reads_the_new_reference(self):
        """A test that is the reference itself scores a zero KLD and the same top-1 on every row."""
        write_llama_out(self.d / "out.bin", range(21))
        llama_ref.main([str(self.ref), str(self.d / "out.bin"), str(self.d / "new.safetensors"), "--model-name", "x"])
        t = load_file(str(self.d / "new.safetensors"))
        test = bytearray()
        for i in ROWS:
            a, b = t["row_off"][i], t["row_off"][i + 1]
            test += t["topk_lp"][a:b].tobytes() + t["leftover"][i].tobytes() + np.int32(t["topk_ids"][a]).tobytes()
        (self.d / "test.bin").write_bytes(bytes(test))
        r = subprocess.run([sys.executable, str(HERE / "score.py"), str(self.d / "new.safetensors"), str(self.d / "test.bin"),
                            "--boot", "20", "--json", str(self.d / "s.json")], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        s = json.load(open(self.d / "s.json"))["single"]["stats"]
        self.assertAlmostEqual(s["KLD"][0], 0.0, places=9)
        self.assertEqual(s["top1"][0], 1.0)


ENGINE = r'''#!/usr/bin/env python3
# A scripted engine for basalt_score.py: READY, then every line it gets written to the log the test reads; LORA LOAD answers as
# the engine does (or refuses, with REFUSE in the environment); GEN writes a row to --ppl-out and answers DONE.
import os, sys
rows = sys.argv[sys.argv.index("--ppl-out") + 1]
log = open(os.environ["ENGINE_LOG"], "a")
log.write("ARGS " + " ".join(sys.argv[1:]) + "\n"); log.flush()
print("INFO lora=8", flush=True)
print("READY", flush=True)
for line in sys.stdin:
    log.write(line); log.flush()
    if line.startswith("LORA LOAD"):
        print("ERR lora: adapter.gguf is made for qwen35, this model is gemma4" if os.environ.get("REFUSE") else
              "LORA 0 rank=8 tables=25 bytes=3145728 fingerprint=00000000000000aa", flush=True)
    elif line.startswith("GEN"):
        open(rows, "a").write("0 1 -0.1 0.0 1:-0.1\n")
        print("DONE 1 0 0", flush=True)
    elif line.startswith("QUIT"):
        break
'''


@unittest.skipIf(os.name == "nt", "the scripted engine is a script run by its shebang")
class BasaltScoreLoraTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.d = Path(self.dir.name)
        write_reference(self.d / "ref.safetensors")
        (self.d / "pack.basalt").write_bytes(b"x")
        (self.d / "a.gguf").write_bytes(b"x")
        self.engine = self.d / "engine"
        self.engine.write_text(ENGINE)
        self.engine.chmod(0o755)
        self.log = self.d / "engine.txt"

    def tearDown(self):
        self.dir.cleanup()

    def run_score(self, *extra, refuse=False):
        env = dict(os.environ, ENGINE_LOG=str(self.log), **({"REFUSE": "1"} if refuse else {}))
        return subprocess.run([sys.executable, str(HERE / "basalt_score.py"), "--pack", str(self.d / "pack.basalt"), "--ref",
                               str(self.d / "ref.safetensors"), "--out", str(self.d / "out"), "--engine", str(self.engine), "--limit", "2",
                               *extra], capture_output=True, text=True, env=env, cwd=self.d, timeout=120)

    def lines(self, start):
        return [l.strip() for l in self.log.read_text().splitlines() if l.startswith(start)]

    def test_the_adapter_is_placed_once_and_every_stream_runs_it(self):
        r = self.run_score("--lora", "a.gguf", "--lora-scale", "0.5", "--lora-vram-mib", "64")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(self.lines("LORA"), [f"LORA LOAD 0 0 {self.d / 'a.gguf'}"])
        gens = self.lines("GEN")
        self.assertEqual(len(gens), 2)
        self.assertTrue(all(" lora=0:0.5 " in g for g in gens), gens)
        self.assertIn("--lora-vram-mib 64", self.lines("ARGS")[0])

    def test_at_scale_0_the_adapter_is_placed_and_no_stream_runs_it(self):
        r = self.run_score("--lora", "a.gguf", "--lora-scale", "0")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(len(self.lines("LORA")), 1)
        self.assertFalse(any("lora=" in g for g in self.lines("GEN")))

    def test_without_an_adapter_nothing_changes(self):
        r = self.run_score()
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(self.lines("LORA"), [])
        self.assertFalse(any("lora=" in g for g in self.lines("GEN")))
        self.assertNotIn("--lora-vram-mib", self.lines("ARGS")[0])

    def test_the_engines_refusal_ends_the_run_with_its_sentence(self):
        r = self.run_score("--lora", "a.gguf", refuse=True)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("made for qwen35, this model is gemma4", r.stderr)
        self.assertEqual(self.lines("GEN"), [])

    def test_bad_options_are_refused_before_the_engine_starts(self):
        for extra, said in ((("--lora-scale", "1"), "need --lora"), (("--lora", "a.gguf", "--lora-scale", "11"), "from -10 to 10"),
                            (("--lora", "none.gguf"), "no such file")):
            with self.subTest(said=said):
                r = self.run_score(*extra)
                self.assertEqual(r.returncode, 2)
                self.assertIn(said, r.stderr)
        self.assertFalse(self.log.exists())


if __name__ == "__main__":
    unittest.main()
