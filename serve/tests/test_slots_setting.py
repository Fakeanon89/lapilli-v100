"""(Lapilli, v0.16) "Answers at once" in the page: --max-running, one by default since Basalt 0.7.2 (Linux too). Which models are
offered what, the start's order (the user's flag first, then the page's choice), the change applied by a restart through the route,
and the refusals."""
import json
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from serve.engine import settings as page
from serve.tests import test_engine_settings as base

SLOTS = page.CHOICES["slots"]
OURS = ("deepseek41", "gemma4", "hy4flash", "inkling2", "qwen35", "qwen35moe", "qwen4exp")


class Offered(unittest.TestCase):
    def test_the_seven_families_and_no_other(self):
        """The counts measured on V100s (v016/vitesses/groupes-073b) for every family that batches: up to eight on one card (27B,
        DaisyRose, Qwen3.6, Gemma 4, Inkling), four for the Qwen4 family, two for DeepSeek and Hy4 (two cards and the CPU)."""
        self.assertEqual(SLOTS.flag, "--max-running")
        self.assertEqual(sorted(SLOTS.values), sorted(OURS))
        for arch in ("qwen35", "qwen35moe", "gemma4", "inkling2"):
            self.assertEqual(SLOTS.values[arch], ("1", "2", "4", "8"))
        self.assertEqual(SLOTS.values["qwen4exp"], ("1", "2", "4"))
        self.assertEqual((SLOTS.values["deepseek41"], SLOTS.values["hy4flash"]), (("1", "2"), ("1", "2")))
        for one_slot in ("ernie55", "glm5next", None):
            self.assertNotIn(one_slot, SLOTS.values)

    def test_what_runs_and_the_rewrite(self):
        self.assertEqual(page.choice_of(["--model", "m"], SLOTS, "qwen35"), "1")          # the engine's own default
        self.assertEqual(page.choice_of(["--max-running", "4"], SLOTS, "qwen35"), "4")
        self.assertEqual(page.choice_of(["--max-running=8"], SLOTS, "gemma4"), "8")
        self.assertEqual(page.with_choice(["--max-running", "2", "--model", "m"], SLOTS, "4"), ["--model", "m", "--max-running", "4"])
        # one is the engine's own default: the flag goes (an explicit 1 made the server say "1 asked, the engine runs one")
        self.assertEqual(page.with_choice(["--max-running", "4", "--model", "m"], SLOTS, "1"), ["--model", "m"])

    def test_kept_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / page.FILE
            page.save(p, {"slots": "4", "cache": "int8"})
            self.assertEqual(page.load(p), {"slots": "4", "cache": "int8"})


class StartOrder(unittest.TestCase):
    def settings_for(self, arch, saved=None, file_engine=(), cli_engine=(), kv_pool=True):
        from serve import server
        with tempfile.TemporaryDirectory() as d:
            store = Path(d)
            if saved is not None:
                page.save(store / page.FILE, saved)
            meta = {"gguf_kv": {"x.context_length": 65536, "general.architecture": arch}}
            mf = types.SimpleNamespace(read=lambda name: json.dumps(meta), sections={})
            a = types.SimpleNamespace(model="m.basalt", kv_pool=kv_pool, max_running=0, vision=None, advised=set())
            fe, ce = list(file_engine), list(cli_engine)
            with mock.patch("serve.engine.modelfile.ModelFile", return_value=mf), mock.patch("serve.engine.modelfile.cache_dir", return_value=store):
                _, ps = server.page_settings_for(a, fe, ce)
            return ps, fe, ce

    def test_default_adds_nothing(self):
        ps, fe, ce = self.settings_for("qwen35")
        self.assertEqual(ps["choices"]["slots"], {"source": "default"})
        self.assertNotIn("--max-running", fe + ce)

    def test_the_page_s_choice(self):
        ps, fe, ce = self.settings_for("qwen35moe", {"slots": "4"})
        self.assertEqual(ps["choices"]["slots"], {"source": "page"})
        self.assertEqual(page.choice_of(fe + ce, SLOTS, "qwen35moe"), "4")

    def test_the_user_s_flag_wins(self):
        for fe, ce in ((["--max-running", "2"], []), ([], ["--max-running", "8"])):
            ps, fe2, ce2 = self.settings_for("gemma4", {"slots": "4"}, fe, ce)
            self.assertEqual(ps["choices"]["slots"], {"source": "command line"})
            self.assertEqual(page.choice_of(fe2 + ce2, SLOTS, "gemma4"), (fe + ce)[1])

    def test_a_count_it_does_not_offer_is_not_kept(self):
        ps, fe, ce = self.settings_for("qwen35", {"slots": "3"})
        self.assertEqual(ps["choices"]["slots"], {"source": "default"})
        self.assertNotIn("--max-running", fe + ce)

    def test_without_the_pool_the_page_does_not_choose(self):
        """--no-kv-pool: each slot holds the whole context, so their count is the command line's (the engine refuses it with one)."""
        ps, fe, ce = self.settings_for("qwen35", {"slots": "4"}, kv_pool=False)
        self.assertEqual(ps["choices"]["slots"], {"source": "command line"})
        self.assertNotIn("--max-running", fe + ce)

    def test_a_count_not_measured_for_the_family_is_not_kept(self):
        ps, fe, ce = self.settings_for("deepseek41", {"slots": "4"})
        self.assertEqual(ps["choices"]["slots"], {"source": "default"})
        self.assertNotIn("--max-running", fe + ce)

    def test_one_slot_models_have_none(self):
        self.assertNotIn("slots", self.settings_for("ernie55", {"slots": "4"})[0]["choices"])


class Applied(base.Applied):
    """Through the route, as the page sends it."""

    def setUp(self):
        super().setUp()
        self.svc.page_settings.update({"arch": "qwen35", "choices": {"slots": {"source": "default"}}})

    def test_four_then_back_to_one(self):
        code, body = self.request("/api/engine-settings")
        self.assertEqual((code, body["slots"]), (200, {"value": "1", "choices": ["1", "2", "4", "8"], "source": "default"}))
        code, body = self.request("/api/engine-settings", {"slots": "4"})
        self.assertEqual((code, body["status"], body["slots"]), (202, "pending", "4"))
        self.assertEqual(self.wait_state("ok", "failed")["status"], "ok")
        self.assertEqual(self.engine.starts[-1], ["--model", "m.basalt", "--max-context", "32768", "--vision", "--max-running", "4"])
        self.assertEqual(page.load(self.svc.page_settings["path"]), {"slots": "4"})
        self.assertEqual(self.request("/api/engine-settings")[1]["slots"], {"value": "4", "choices": ["1", "2", "4", "8"], "source": "page"})
        run = {r["flag"]: r for r in self.svc.engine_running()}
        self.assertEqual((run["--max-running"]["value"], run["--max-running"]["source"]), ("4", "page"))
        self.request("/api/engine-settings", {"slots": "1"})
        self.assertEqual(self.wait_state("ok", "failed")["status"], "ok")
        self.assertNotIn("--max-running", self.engine.starts[-1])
        self.assertEqual(page.load(self.svc.page_settings["path"]), {"slots": "1"})
        self.assertEqual(self.svc.engine_settings()["state"]["slots"], "1")

    def test_refusals(self):
        for body, why in (({"slots": "3"}, "slots: 1 or 2 or 4 or 8"), ({"slots": 4}, "slots: 1 or 2 or 4 or 8"), ({"slots": "16"}, "slots: 1 or 2 or 4 or 8")):
            code, out = self.request("/api/engine-settings", body)
            self.assertEqual(code, 400, body)
            self.assertIn(why, json.dumps(out))
        self.svc.page_settings["choices"]["slots"]["source"] = "command line"
        code, out = self.request("/api/engine-settings", {"slots": "4"})
        self.assertEqual(code, 400)
        self.assertIn("--max-running", json.dumps(out))
        self.assertEqual((page.load(self.svc.page_settings["path"]), self.engine.starts), ({}, []))

    # the parent's own tests run in their own class
    test_get_tells_what_runs_and_what_the_page_may_offer = None
    test_a_new_context_restarts_the_engine_and_is_kept = None
    test_vision_off_then_on = None
    test_a_context_that_does_not_start_goes_back = None
    test_when_the_previous_settings_fail_too_the_state_says_so = None


if __name__ == "__main__":
    unittest.main()
