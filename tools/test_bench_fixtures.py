"""The decode fixtures are one prompt each, ending where the model starts answering.

    python3 -m unittest tools.test_bench_fixtures
"""
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_serve  # noqa: E402

BENCH = Path(__file__).resolve().parent.parent / "data" / "bench"
TEXT = BENCH / "serve"      # (Lapilli) tools/bench_serve.py's prompts: text for any engine's HTTP API, not a model's token ids
# DeepSeek-V4.1 chat mode (thinking off): BOS, <User>, the text, <Assistant>, </think>; no end-of-sentence token
DEEPSEEK_BOS, DEEPSEEK_USER, DEEPSEEK_ASSISTANT, DEEPSEEK_THINK_END, DEEPSEEK_EOS = 0, 128803, 128804, 128822, 1


def ids(path: Path) -> list[int]:
    lines = [l for l in path.read_text().splitlines() if l.strip()]
    assert len(lines) == 1, f"{path}: one prompt per file"
    return [int(x) for x in lines[0].split(",")]


class Fixtures(unittest.TestCase):
    def test_every_decode_fixture_is_one_prompt_of_token_ids(self):
        for d in [BENCH, *sorted(p for p in BENCH.iterdir() if p.is_dir() and p != TEXT)]:
            for name in ("conv", "struct", "prose"):
                with self.subTest(dir=d.name, fixture=name):
                    self.assertTrue(all(i >= 0 for i in ids(d / f"{name}.ids")))

    def test_deepseek_fixtures_end_at_the_generation_header(self):
        for name in ("conv", "struct", "prose"):
            with self.subTest(fixture=name):
                t = ids(BENCH / "deepseek41" / f"{name}.ids")
                self.assertEqual(t[:2], [DEEPSEEK_BOS, DEEPSEEK_USER])
                self.assertEqual(t[-2:], [DEEPSEEK_ASSISTANT, DEEPSEEK_THINK_END])
                self.assertNotIn(DEEPSEEK_EOS, t)

    def test_the_http_clients_prompts_make_requests(self):
        for f in ("decode.jsonl", "prefill.jsonl"):
            prompts = [json.loads(l) for l in (TEXT / f).read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertEqual(len({p["id"] for p in prompts}), len(prompts), f)
            for p in prompts:
                with self.subTest(file=f, prompt=p["id"]):
                    asked = bench_serve.request_body(p, "", "nonce", TEXT)
                    self.assertTrue(asked["messages"][0]["content"].strip())
                    self.assertGreater(asked["max_tokens"], 0)


if __name__ == "__main__":
    unittest.main()
