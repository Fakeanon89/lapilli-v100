"""(Lapilli, v0.14) The settings that only some models have, from the page: the format of the conversation's cache, the same text run
after run, the lookup table in RAM. Which models are offered what, the start's order (the user's flags first, then the page's choice,
then what the models catalog advises), the change applied by a restart, and the refusals."""
import json
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from serve.engine import settings as page
from serve.tests import test_engine_settings as base

CACHE, STEADY = page.CHOICES["cache"], page.CHOICES["steady"]
TABLE = page.Choice("--ple-io", {"qwen4exp": ("direct", "ram"), "hy4flash": ("direct", "ram")})        # as under Linux


class KeptAndRewritten(unittest.TestCase):
    def test_kept_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / page.FILE
            page.save(p, {"cache": "int8", "steady": "on", "other": "x"})
            self.assertEqual(page.load(p), {"cache": "int8", "steady": "on"})
            p.write_text(json.dumps({"cache": 8, "steady": True}), encoding="utf-8")
            self.assertEqual(page.load(p), {})

    def test_argument_rewrites(self):
        a = ["--model", "m", "--kv", "fp16", "--spec", "8"]
        self.assertEqual(page.with_choice(a, CACHE, "int8"), ["--model", "m", "--spec", "8", "--kv", "int8"])
        self.assertEqual(page.with_choice(["--kv=fp16", "--model", "m"], CACHE, "int8"), ["--model", "m", "--kv", "int8"])
        self.assertEqual(page.with_choice(["--model", "m"], STEADY, "on"), ["--model", "m", "--adapt-fixed"])
        self.assertEqual(page.with_choice(["--adapt-fixed", "--model", "m"], STEADY, "on"), ["--model", "m", "--adapt-fixed"])
        self.assertEqual(page.with_choice(["--adapt-fixed", "--model", "m"], STEADY, "off"), ["--model", "m"])

    def test_what_runs(self):
        self.assertEqual(page.choice_of(["--model", "m"], CACHE, "inkling2"), "fp16")            # what the engine does without it
        self.assertEqual(page.choice_of(["--kv", "fp16", "--kv=int8"], CACHE, "inkling2"), "int8")
        self.assertEqual(page.choice_of(["--model", "m"], STEADY, "qwen4exp"), "off")
        self.assertEqual(page.choice_of(["--adapt-fixed"], STEADY, "qwen4exp"), "on")
        self.assertIsNone(page.choice_of(["--model", "m"], CACHE, "gemma4"))

    def test_what_is_offered(self):
        """Only what was measured on a V100; the table only where the engine reads it from the drive itself."""
        self.assertEqual(CACHE.values, {"inkling2": ("fp16", "int8")})
        self.assertEqual(STEADY.values, {"qwen4exp": ("off", "on")})
        import os
        self.assertEqual(sorted(page.CHOICES["table"].values), [] if os.name == "nt" else ["deepseek41", "hy4flash", "qwen4exp"])


class StartOrder(unittest.TestCase):
    """page_settings_for on a model file it can read: what the engine is started with, and where each choice comes from."""

    def settings_for(self, arch, saved=None, file_engine=(), cli_engine=(), advised=(), sections=None):
        from serve import server
        with tempfile.TemporaryDirectory() as d:
            store = Path(d)
            if saved is not None:
                page.save(store / page.FILE, saved)
            meta = {"gguf_kv": {"x.context_length": 65536, "general.architecture": arch}}
            mf = types.SimpleNamespace(read=lambda name: json.dumps(meta), sections=sections or {})
            a = types.SimpleNamespace(model="m.basalt", kv_pool=True, max_running=0, vision=None, advised=set(advised))
            fe, ce = list(file_engine), list(cli_engine)
            with mock.patch("serve.engine.modelfile.ModelFile", return_value=mf), mock.patch.dict(page.CHOICES, {"table": TABLE}), \
                    mock.patch("serve.engine.modelfile.cache_dir", return_value=store):
                _, ps = server.page_settings_for(a, fe, ce)
            ps["choices"].pop("slots", None)            # (v0.16) the answers at once, offered to every family: test_slots_setting.py
            return ps, fe, ce

    def test_default_adds_nothing(self):
        ps, fe, ce = self.settings_for("inkling2")
        self.assertEqual((ps["arch"], ps["choices"]), ("inkling2", {"cache": {"source": "default"}}))
        self.assertNotIn("--kv", fe + ce)

    def test_the_page_s_choice(self):
        ps, fe, ce = self.settings_for("inkling2", {"cache": "int8"})
        self.assertEqual(ps["choices"], {"cache": {"source": "page"}})
        self.assertEqual(page.choice_of(fe + ce, CACHE, "inkling2"), "int8")
        ps, fe, ce = self.settings_for("qwen4exp", {"steady": "on", "cache": "int8"})     # this one offers no cache: the kept one waits
        self.assertEqual((ps["choices"]["steady"], "cache" in ps["choices"]), ({"source": "page"}, False))
        self.assertIn("--adapt-fixed", fe + ce)
        self.assertNotIn("--kv", fe + ce)

    def test_the_user_s_flag_wins(self):
        for fe, ce in ((["--kv", "fp16"], []), ([], ["--kv=fp16"])):
            ps, fe, ce = self.settings_for("inkling2", {"cache": "int8"}, fe, ce)
            self.assertEqual(ps["choices"], {"cache": {"source": "command line"}})
            self.assertEqual(page.choice_of(fe + ce, CACHE, "inkling2"), "fp16")

    def test_the_catalog_only_advises(self):
        ps, fe, ce = self.settings_for("inkling2", {"cache": "int8"}, ["--vram-reserve-mib", "700", "--kv", "fp16"], advised={"--kv"})
        self.assertEqual(ps["choices"], {"cache": {"source": "page"}})
        self.assertEqual(fe, ["--vram-reserve-mib", "700", "--kv", "int8"])               # in its place, once
        ps, fe, ce = self.settings_for("inkling2", None, ["--kv", "fp16"], advised={"--kv"})
        self.assertEqual((ps["choices"], fe), ({"cache": {"source": "default"}}, ["--kv", "fp16"]))

    def test_no_choice_to_make(self):
        self.assertEqual(self.settings_for("gemma4", {"cache": "int8", "steady": "on"})[0]["choices"], {})

    def test_what_the_table_takes(self):
        ps, _, _ = self.settings_for("hy4flash", sections={"engram": (0, 59 << 30, b""), "gguf": (0, 7 << 30, b"")})
        self.assertEqual(ps["choices"]["table"], {"source": "default", "gib": 59.0})
        ps, _, _ = self.settings_for("qwen4exp", sections={"gguf": (0, 23 << 30, b"")})
        self.assertEqual(ps["choices"]["table"]["gib"], 23.0)

    def test_a_pack_of_the_folder(self):
        """config.catalog_settings says which flags are the catalog's own."""
        from serve.config import build_parser, catalog_settings
        a, _, words, _ = catalog_settings(build_parser(), [], {"model": "/m/Inkling.basalt", "alias": "inkling-2-mini", "kv": "fp16", "gpu": "0"}, None)
        self.assertEqual(words, ["--kv", "fp16"])
        self.assertIn("--kv", a.advised)


class Applied(base.Applied):
    arch, choices = "inkling2", {"cache": {"source": "default"}}

    def setUp(self):
        super().setUp()
        self.svc.page_settings.update({"arch": self.arch, "choices": {k: dict(v) for k, v in self.choices.items()}})

    def test_the_cache_there_and_back(self):
        self.assertEqual(self.request("/api/engine-settings")[1]["cache"], {"value": "fp16", "choices": ["fp16", "int8"], "source": "default"})
        code, body = self.request("/api/engine-settings", {"cache": "int8"})
        self.assertEqual((code, body["status"], body["cache"]), (202, "pending", "int8"))
        self.assertEqual(self.wait_state("ok", "failed")["status"], "ok")
        self.assertEqual(self.engine.starts[-1], ["--model", "m.basalt", "--max-context", "32768", "--vision", "--kv", "int8"])
        self.assertEqual(page.load(self.svc.page_settings["path"]), {"cache": "int8"})
        self.assertEqual(self.svc.engine_settings()["cache"], {"value": "int8", "choices": ["fp16", "int8"], "source": "page"})
        run = {r["flag"]: r for r in self.svc.engine_running()}
        self.assertEqual((run["--kv"]["value"], run["--kv"]["source"]), ("int8", "page"))
        self.request("/api/engine-settings", {"cache": "fp16", "context": 16384})        # with another, one restart
        self.assertEqual(self.wait_state("ok", "failed")["status"], "ok")
        self.assertEqual((len(self.engine.starts), self.svc.engine_settings()["cache"]["value"]), (2, "fp16"))

    def test_refusals(self):
        for body, why in (({"cache": "nvfp4"}, "cache: fp16 or int8"), ({"cache": True}, "cache: fp16 or int8"), ({"steady": "on"}, "no such setting")):
            code, out = self.request("/api/engine-settings", body)
            self.assertEqual(code, 400)
            self.assertIn(why, json.dumps(out))
        self.svc.page_settings["choices"]["cache"]["source"] = "command line"
        code, out = self.request("/api/engine-settings", {"cache": "int8"})
        self.assertEqual(code, 400)
        self.assertIn("--kv", json.dumps(out))
        self.assertEqual((page.load(self.svc.page_settings["path"]), self.engine.starts), ({}, []))

    # the parent's own tests run in their own class
    test_get_tells_what_runs_and_what_the_page_may_offer = None
    test_a_new_context_restarts_the_engine_and_is_kept = None
    test_vision_off_then_on = None
    test_a_context_that_does_not_start_goes_back = None
    test_when_the_previous_settings_fail_too_the_state_says_so = None


class AMixture(base.Applied):
    def setUp(self):
        super().setUp()
        p = mock.patch.dict(page.CHOICES, {"table": TABLE})
        p.start()
        self.addCleanup(p.stop)
        self.svc.page_settings.update({"arch": "qwen4exp", "choices": {"steady": {"source": "default"}, "table": {"source": "default", "gib": 23.0}}})

    def test_the_same_text_run_after_run(self):
        self.request("/api/engine-settings", {"steady": "on"})
        self.assertEqual(self.wait_state("ok", "failed")["status"], "ok")
        self.assertIn("--adapt-fixed", self.engine.starts[-1])
        self.assertEqual(self.svc.engine_settings()["steady"], {"value": "on", "choices": ["off", "on"], "source": "page"})
        self.request("/api/engine-settings", {"steady": "off"})
        self.assertEqual(self.wait_state("ok", "failed")["status"], "ok")
        self.assertNotIn("--adapt-fixed", self.engine.starts[-1])
        self.assertEqual(page.load(self.svc.page_settings["path"]), {"steady": "off"})

    def test_the_table_only_when_the_ram_holds_it(self):
        with mock.patch("serve.service._ram_free_gib", return_value=25.0):
            code, out = self.request("/api/engine-settings", {"table": "ram"})
        self.assertEqual((code, self.engine.starts), (400, []))
        self.assertIn("up to 23 GB of RAM, and 25 GB are free", json.dumps(out))
        with mock.patch("serve.service._ram_free_gib", return_value=60.0):
            self.request("/api/engine-settings", {"table": "ram"})
            self.assertEqual(self.wait_state("ok", "failed")["status"], "ok")
        self.assertEqual(self.engine.starts[-1][-2:], ["--ple-io", "ram"])
        with mock.patch("serve.service._ram_free_gib", return_value=1.0):                 # back costs none
            self.request("/api/engine-settings", {"table": "direct"})
            self.assertEqual(self.wait_state("ok", "failed")["status"], "ok")

    test_get_tells_what_runs_and_what_the_page_may_offer = None
    test_a_new_context_restarts_the_engine_and_is_kept = None
    test_vision_off_then_on = None
    test_a_context_that_does_not_start_goes_back = None
    test_when_the_previous_settings_fail_too_the_state_says_so = None
    test_refusals = None


if __name__ == "__main__":
    unittest.main()
