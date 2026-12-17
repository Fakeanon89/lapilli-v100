"""(Lapilli, v0.16) The LoRA adapters in the page: About, Engine settings, LoRA adapters. Through the route the page uses
(GET and POST /api/engine-settings, the real handler, a scripted engine that takes adapters): what the page is told (whether
the model takes adapters, the adapters folder's files judged once by the server, what serves), each refusal with its status
and its sentence, the change applied by a restart and kept, the restart that goes back when the engine refuses an adapter,
and the server's start: the command line's adapters before the page's, and a page's adapter whose file is gone left out,
never the model."""
from __future__ import annotations

import contextlib
import io
import json
import shutil
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

from serve.api.lora import (LOCKED_COMMAND_LINE, LOCKED_POOL, REQUEST_KEY, Adapters, LoraError, check_page,
                            folder_entries, refused_file)
from serve.api.lora_size import mib, need_bytes, size_of
from serve.engine import settings as page
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.router import Router
from serve.service import Service
from serve.tests import test_engine_settings as base
from serve.tests.test_lora import write_adapter, synthetic
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = ROOT / "serve" / "chat_template.jinja"


class PageEngine(base.SpawnEngine):
    """The settings tests' engine (its restarts read their arguments), with adapters as an engine says INFO lora=8 takes
    them (`places`: another count, None for an engine that says nothing of them): LORA LOAD and LORA DROP recorded, a file
    whose name ends in `refused.gguf` refused with the engine's own sentence."""

    def __init__(self, tok, args, places=8):
        super().__init__(tok, args)
        self.places = places
        self.info = self.info_now()
        self.commands: list[str] = []

    def info_now(self):
        return {"context": 4096, **({} if self.places is None else {"lora": self.places})}

    def restart(self, tries=None):
        super().restart(tries)
        self.info = self.info_now()

    def lora(self, command: str, timeout: float = 120.0) -> dict:
        self.commands.append(command)
        words = command.split(maxsplit=4)
        n = int(words[2])
        if words[1] == "DROP":
            return {"number": n, "dropped": True}
        if words[4].endswith("refused.gguf"):
            raise ValueError("lora: refused.gguf is made for qwen35, this model is gemma4")
        return {"number": n, "rank": 8, "tables": 25, "bytes": 3 << 20, "fingerprint": f"{n:016x}"}


def adapters_folder(root: Path) -> Path:
    """An adapters folder as a user fills it: two Gemma 4 adapters (a GGUF, a PEFT folder), one the fake engine refuses, and
    what the engine refuses for certain: a pickle file, a model's GGUF, an adapter made for another model."""
    import numpy as np
    folder = root / "lora"
    folder.mkdir()
    shutil.move(str(write_adapter(root, "gguf")), folder / "hotdogs.gguf")
    shutil.move(str(write_adapter(root, "peft")), folder / "style")
    shutil.copy(folder / "hotdogs.gguf", folder / "refused.gguf")
    (folder / "old.bin").write_bytes(b"\x80\x04K\x00.")
    syn = synthetic()
    a, b = np.ones((8, 64), np.float32), np.ones((64, 8), np.float32)
    syn.write_gguf(folder / "qwen.gguf", "qwen35", 16.0, [("blk.0.attn_q.weight", a, b)])
    syn.write_gguf(folder / "model.gguf", "gemma4", 16.0, [("blk.0.attn_q.weight", a, b)], general_type="model")
    (folder / "notes.txt").write_text("not an adapter", encoding="utf-8")
    return folder


def block(adapters=(("hotdogs", "hotdogs.gguf", 1.0),), names=None, model_alone=False, without=False) -> dict:
    return {"adapters": [{"name": n, "file": f, "scale": s} for n, f, s in adapters], "model_alone": model_alone,
            "without_image_part": without, "names": names or {}}


class Route:
    """GET and POST through the real handler, as the page sends them, and the state of the change."""

    def request(self, path, body=None, headers=None):
        data = None if body is None else json.dumps(body).encode()
        h = {"Content-Type": "application/json"} if body is not None else {}
        h.update(headers or {})
        req = urllib.request.Request(self.base + path, data=data, headers=h, method="POST" if body is not None else "GET")
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read() or b"{}")

    def wait_state(self, svc, *done, timeout=20.0):
        t0 = time.time()
        while time.time() - t0 < timeout:
            st = svc.engine_settings()["state"]
            if st.get("status") in done:
                return st
            time.sleep(0.02)
        self.fail(f"state still {svc.engine_settings()['state']}")

    def lora_view(self):
        code, body = self.request("/api/engine-settings")
        self.assertEqual(code, 200)
        return body["lora"]


def page_settings(root: Path, folder: Path, **lora) -> dict:
    return {"path": str(root / page.FILE), "native_context": 65536, "context_source": "default", "vision_source": "default",
            "vision_available": False, "drafts_source": "default", "arch": "gemma4", "choices": {},
            "lora": {"source": "none", "folder": str(folder), "kept": None, "places": None, "pool": False, "left_out": [],
                     "room_given": None, "room_flag": True, **lora}}


class Applied(Route, unittest.TestCase):
    """One Gemma 4 that runs, with the adapters folder beside its file."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.root = Path(self.dir.name)
        self.folder = adapters_folder(self.root)
        tok = ByteTokenizer()
        self.engine = PageEngine(tok, ["--model", str(self.root / "m.basalt"), "--max-context", "32768"])
        self.engine.model_path = str(self.root / "m.basalt")
        self.svc = Service(self.engine, tok, ChatTemplate.from_file(TEMPLATE), model_name="m")
        self.svc.page_settings = page_settings(self.root, self.folder)
        self.serve(self.svc)

    def serve(self, target):
        self.httpd = serve(target, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.dir.cleanup()

    def apply(self, body, done=("ok", "failed")):
        code, out = self.request("/api/engine-settings", {"lora": body})
        self.assertEqual((code, out.get("status")), (202, "pending"), out)
        return self.wait_state(self.svc, *done)

    def refused(self, body, status, message, **extra):
        state, kept = self.svc.engine_settings()["state"], page.load(self.svc.page_settings["path"])
        code, out = self.request("/api/engine-settings", {"lora": body}, **extra)
        self.assertEqual((code, out["error"]["message"]), (status, message))
        self.assertEqual(self.svc.engine_settings()["state"], state)                   # nothing queued
        self.assertEqual(page.load(self.svc.page_settings["path"]), kept)               # nothing kept

    # ---- what the page is told
    def test_the_page_is_told_what_the_model_takes_and_what_the_folder_holds(self):
        view = self.lora_view()
        self.assertEqual({k: view[k] for k in ("available", "why_not", "source", "locked", "folder", "kept")},
                         {"available": True, "why_not": None, "source": "none", "locked": None, "folder": str(self.folder),
                          "kept": None})
        hot = mib(size_of(self.folder / "hotdogs.gguf").tables)
        self.assertEqual(view["files"], [
            {"file": "hotdogs.gguf", "kind": "gguf", "mib": hot, "rank": 24, "refused": None},
            {"file": "model.gguf", "kind": "gguf", "mib": None, "rank": 8,
             "refused": "lora: model.gguf is a model, not an adapter (general.type)"},
            {"file": "old.bin", "kind": "pickle", "mib": None, "rank": None,
             "refused": "lora: old.bin is a pickle file, which can run code: use safetensors or GGUF"},
            {"file": "qwen.gguf", "kind": "gguf", "mib": None, "rank": 8,
             "refused": "lora: qwen.gguf is made for qwen35, this model is gemma4"},
            {"file": "refused.gguf", "kind": "gguf", "mib": hot, "rank": 24, "refused": None},
            {"file": "style", "kind": "peft", "mib": mib(size_of(self.folder / "style").tables), "rank": 24, "refused": None}])
        self.assertEqual(view["serving"], {"adapters": [], "names": [], "set_aside_mib": 0, "left_out": []})

    def test_a_model_that_takes_no_adapters_says_so_and_offers_nothing(self):
        for places, said in ((0, "lora: this model takes no adapters: Lapilli applies them to Gemma 4 for now"),
                             (None, "lora: this engine cannot apply adapters")):
            with self.subTest(places=places):
                self.engine.places = places
                self.engine.info = self.engine.info_now()
                view = self.lora_view()
                self.assertEqual((view["available"], view["why_not"], view["files"]), (False, said, []))
                self.refused(block(), 400, said)

    def test_before_its_first_load_the_model_is_not_judged(self):
        self.engine.loaded_now = False
        view = self.lora_view()
        self.assertEqual((view["available"], view["why_not"], view["files"]), (None, None, []))
        self.refused(block(), 400, "lora: what this model takes is known once it has loaded: load it first")
        # what an earlier start said is kept: known while the engine does not run, and after the server restarts
        self.svc.page_settings["lora"]["places"] = 8
        self.assertIs(self.lora_view()["available"], True)

    def test_each_start_keeps_what_the_engine_says(self):
        self.engine.loaded_now = False
        self.svc.load()
        self.assertEqual(page.load(self.svc.page_settings["path"]), {"lora_places": 8})
        self.engine.places = 0
        self.engine.unload()
        self.svc.load()
        self.assertEqual(page.load(self.svc.page_settings["path"]), {"lora_places": 0})

    # ---- applied by a restart, and kept
    def test_one_adapter_applied_by_a_restart_and_kept(self):
        st = self.apply(block())
        self.assertEqual(st["status"], "ok", st)
        real = str((self.folder / "hotdogs.gguf").resolve())
        need = mib(need_bytes([size_of(real)]))
        self.assertEqual(self.engine.starts[-1][-2:], ["--lora-vram-mib", str(need)])
        self.assertEqual(self.engine.commands, [f"LORA LOAD 0 0 {real}"])
        self.assertEqual(page.load(self.svc.page_settings["path"]), {"lora": block(), "lora_places": 8})
        view = self.lora_view()
        self.assertEqual((view["source"], view["kept"]), ("page", block()))
        self.assertEqual(view["serving"], {"adapters": [{"name": "hotdogs", "file": "hotdogs.gguf", "scale": 1.0, "rank": 8,
                                                         "vram_mib": 3, "from": "page"}],
                                           "names": [], "set_aside_mib": need, "left_out": []})
        # every request that chooses none gets it, as the command line's --lora
        self.assertEqual(self.svc.lora.mix(None, None), [(0, 1.0)])
        # emptied: no adapter, no room kept, and the page keeps the empty choice
        st = self.apply(block(adapters=()))
        self.assertEqual(st["status"], "ok", st)
        self.assertNotIn("--lora-vram-mib", self.engine.starts[-1])
        self.assertIsNone(self.svc.lora)
        self.assertEqual(page.load(self.svc.page_settings["path"])["lora"], block(adapters=()))

    def test_other_model_names_as_nebod99_asks(self):
        """The model alone for the requests that choose no adapter, and a second name that answers with the adapter."""
        st = self.apply(block(names={"m-lora": {"hotdogs": 1.0}}, model_alone=True, without=True))
        self.assertEqual(st["status"], "ok", st)
        real = str((self.folder / "hotdogs.gguf").resolve())
        self.assertEqual(self.engine.commands, [f"LORA LOAD 0 1 {real}"])            # without the image part: 1
        self.assertEqual(self.svc.lora.mix(None, None), [])
        self.assertEqual(self.svc.lora.mix(None, "m-lora"), [(0, 1.0)])
        code, models = self.request("/v1/models")
        self.assertEqual(code, 200)
        self.assertIn("m-lora", [m["id"] for m in models["data"]])
        self.assertEqual(self.lora_view()["serving"]["names"], [{"name": "m-lora", "adapters": ["hotdogs"]}])
        code, body = self.request("/v1/chat/completions", {"model": "m-lora", "max_tokens": 2,
                                                           "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(code, 200, body)
        # a name the page no longer gives answers a 404 that says so, never the model alone in its place
        st = self.apply(block(model_alone=True))
        self.assertEqual(st["status"], "ok", st)
        code, body = self.request("/v1/chat/completions", {"model": "m-lora", "max_tokens": 2,
                                                           "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(code, 404)
        self.assertEqual(body["error"]["message"], "lora: the model name m-lora is not served (the page no longer gives this "
                                                   "name): see About, Engine settings, LoRA adapters")

    def test_a_peft_folder_and_two_adapters(self):
        st = self.apply(block(adapters=(("hotdogs", "hotdogs.gguf", 0.5), ("style", "style", -1.0))))
        self.assertEqual(st["status"], "ok", st)
        self.assertEqual([c.rsplit("/", 1)[-1] for c in self.engine.commands], ["hotdogs.gguf", "style"])
        need = mib(need_bytes([size_of(self.folder / "hotdogs.gguf"), size_of(self.folder / "style")]))
        self.assertEqual(self.engine.starts[-1][-2:], ["--lora-vram-mib", str(need)])
        self.assertEqual(self.svc.lora.mix(None, None), [(0, 0.5), (1, -1.0)])

    def test_the_apis_adapters_stay(self):
        # started with room for loads by the API (--lora-vram-mib on the command line): the page's Apply keeps that number
        self.engine.spawn[1].extend(["--lora-vram-mib", "64"])
        self.svc.page_settings["lora"]["room_given"] = "64"
        hot = self.request("/v1/load_lora_adapter", {"lora_name": "hot", "lora_path": "style"})
        self.assertEqual(hot[0], 200, hot)
        st = self.apply(block())
        self.assertEqual(st["status"], "ok", st)
        self.assertEqual([(a["name"], a["from"]) for a in self.lora_view()["serving"]["adapters"]],
                         [("hotdogs", "page"), ("hot", "api")])
        self.assertIn("hot", self.svc.served_names())
        self.assertEqual(self.engine.starts[-1][-2:], ["--lora-vram-mib", "64"])
        self.assertEqual([c.rsplit("/", 1)[-1] for c in self.engine.commands[-2:]], ["hotdogs.gguf", "style"])
        self.refused(block(adapters=(("hot", "hotdogs.gguf", 1.0),)), 409, "lora: the name hot is taken")
        self.refused(block(names={"hot": {"hotdogs": 1.0}}), 409, "lora: the name hot is taken")

    # ---- going back
    def test_an_adapter_the_engine_refuses_goes_back_to_what_ran(self):
        self.assertEqual(self.apply(block())["status"], "ok")
        before = (list(self.engine.spawn[1]), self.svc.lora)
        st = self.apply(block(adapters=(("bad", "refused.gguf", 1.0),), names={"m-bad": {"bad": 1.0}}))
        self.assertEqual(st["status"], "failed")
        self.assertEqual(st["error"], "lora: refused.gguf is made for qwen35, this model is gemma4")
        self.assertIs(st["restored"], True)
        self.assertEqual((list(self.engine.spawn[1]), self.svc.lora), before)
        self.assertTrue(self.engine.loaded_now)
        self.assertEqual(self.engine.commands[-1].rsplit("/", 1)[-1], "hotdogs.gguf")    # placed again, as before
        self.assertNotIn("m-bad", self.svc.served_names())
        self.assertEqual(page.load(self.svc.page_settings["path"])["lora"], block())       # what was kept stays

    def test_a_file_gone_since_the_post_restarts_nothing(self):
        job = {"lora": check_page(block())}
        self.svc.settings_queued = job
        (self.folder / "hotdogs.gguf").unlink()
        st = self.svc._apply_engine_settings(job, 0)
        self.assertEqual((st["status"], st["restored"]), ("failed", True))
        self.assertTrue(st["error"].startswith("lora: no such file: hotdogs.gguf in "), st)
        self.assertEqual(self.engine.starts, [])
        self.assertIsNone(self.svc.lora)

    def test_while_the_model_is_unloaded_it_is_kept_for_its_load(self):
        self.svc.page_settings["lora"]["places"] = 8
        self.engine.loaded_now = False
        st = self.apply(block())
        self.assertEqual(st["status"], "ok", st)
        self.assertEqual(self.engine.starts, [])
        self.assertEqual(page.load(self.svc.page_settings["path"])["lora"], block())
        self.svc.load()
        self.assertEqual(self.engine.commands[-1].rsplit("/", 1)[-1], "hotdogs.gguf")

    def test_a_restart_that_refuses_an_adapter_of_the_page_leaves_it_out(self):
        """At a start that is not the page's Apply (an idle unload, a crash): the model starts without it, and its names say why."""
        self.assertEqual(self.apply(block(names={"m-lora": {"hotdogs": 1.0}}))["status"], "ok")
        self.svc.lora.adapters()[0].path = str(self.folder / "refused.gguf")    # the file changed under it
        self.engine.unload()
        self.svc.load()
        self.assertTrue(self.engine.loaded_now)
        self.assertEqual(self.svc.lora.adapters(), [])
        left = self.lora_view()["serving"]["left_out"]
        self.assertEqual(left, [{"name": "hotdogs", "why": "refused.gguf is made for qwen35, this model is gemma4"},
                                {"name": "m-lora", "why": "it applies hotdogs, which was left out"}])
        code, body = self.request("/v1/chat/completions", {"model": "m-lora", "max_tokens": 2,
                                                           "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual((code, body["error"]["message"]), (404, "lora: the model name m-lora is not served (it applies "
                                                                  "hotdogs, which was left out): see About, Engine settings, LoRA adapters"))

    # ---- the refusals, each with its status and its sentence, before anything is queued
    def test_files(self):
        folder = str(self.folder)
        self.refused(block(adapters=(("x", "nope.gguf", 1.0),)), 404, f"lora: no such file: nope.gguf in {folder}")
        for outside in ("../m.basalt", str(self.folder / "hotdogs.gguf"), "C:\\lora\\a.gguf"):
            with self.subTest(outside=outside):
                self.refused(block(adapters=(("x", outside, 1.0),)), 400,
                             f"lora: {outside} is not inside the adapters folder {folder}")
        self.refused(block(adapters=(("x", "old.bin", 1.0),)), 400,
                     "lora: old.bin is a pickle file, which can run code: use safetensors or GGUF")
        self.refused(block(adapters=(("x", "model.gguf", 1.0),)), 400,
                     "lora: model.gguf is a model, not an adapter (general.type)")
        self.refused(block(adapters=(("x", "qwen.gguf", 1.0),)), 400, "lora: qwen.gguf is made for qwen35, this model is gemma4")

    def test_names_scales_and_counts(self):
        self.refused(block(adapters=(("two words", "hotdogs.gguf", 1.0),)), 400,
                     "lora: the adapter name 'two words' is not a name: letters, digits, '.', '_' and '-', 64 at most")
        self.refused(block(adapters=(("a", "hotdogs.gguf", 1.0), ("a", "style", 1.0))), 400,
                     "lora: two adapters are named a: give each its own")
        self.refused(block(adapters=(("a", "hotdogs.gguf", 11.0),)), 400, "lora: the scale of a must be a number from -10 to 10")
        self.refused(block(adapters=[(f"a{i}", "hotdogs.gguf", 0.0) for i in range(9)]), 400, "lora: 9 adapters, the most is 8")
        self.refused(block(adapters=[(f"a{i}", "hotdogs.gguf", 1.0) for i in range(5)]), 400,
                     "lora: at most 4 adapters apply at once: give some a scale of 0, or keep the model alone for the requests "
                     "that choose no adapter")
        self.refused(block(names={"m-x": {"nope": 1.0}}), 400, "lora: the model name m-x applies nope, which the list does not load")
        self.refused(block(names={"m-x": {}}), 400, "lora: the model name m-x applies no adapter")
        self.refused(block(names={"m": {"hotdogs": 1.0}}), 409, "lora: the name m is taken")             # the model's own
        self.refused(block(names={"m.basalt": {"hotdogs": 1.0}}), 409, "lora: the name m.basalt is taken")   # its file's
        self.refused({"adapters": [], "extra": 1}, 400, "lora: unexpected key 'extra'")
        self.refused([], 400, 'lora: send an object: {"adapters": [...], "names": {...}}')

    def test_where_the_page_cannot_change_them(self):
        lp = self.svc.page_settings["lora"]
        lp["source"] = "command line"
        self.assertEqual((self.lora_view()["locked"], self.lora_view()["files"]), (LOCKED_COMMAND_LINE, []))
        self.refused(block(), 400, f"lora: {LOCKED_COMMAND_LINE}")
        lp["source"], lp["pool"] = "none", True
        self.assertEqual(self.lora_view()["locked"], LOCKED_POOL)
        self.refused(block(), 400, f"lora: {LOCKED_POOL}")
        lp["pool"] = False
        code, _ = self.request("/api/engine-settings", {"lora": block()}, headers={"Origin": "http://evil.example"})
        self.assertEqual(code, 403)                                         # only from the server's own page

    def test_the_room_the_command_line_keeps(self):
        need = mib(need_bytes([size_of(self.folder / "hotdogs.gguf")]))
        self.svc.page_settings["lora"]["room_given"] = str(need - 1)
        self.refused(block(), 400, f"lora: these adapters need {need} MiB of VRAM, --lora-vram-mib {need - 1} keeps less: "
                                   f"give --lora-vram-mib {need} or more on the command line")
        self.svc.page_settings["lora"]["room_given"] = str(need)
        self.engine.spawn[1].extend(["--lora-vram-mib", str(need)])
        self.assertEqual(self.apply(block())["status"], "ok")
        self.assertEqual(self.engine.starts[-1].count("--lora-vram-mib"), 1)          # the user's, untouched

    def test_a_name_another_model_has(self):
        other = Service(PageEngine(ByteTokenizer(), ["--model", "o.basalt"]), ByteTokenizer(),
                        ChatTemplate.from_file(TEMPLATE), model_name="other")
        self.httpd.shutdown()
        self.httpd.server_close()
        router = Router([self.svc, other])
        router.lenient = True
        self.serve(router)
        self.refused(block(names={"other": {"hotdogs": 1.0}}), 409, "lora: the name other is taken")


class PageSentences(unittest.TestCase):
    """The page shows the server's two reasons for "no adapters" in its own language: it finds them by their exact words, so
    those words are read here from the producer itself (cannot_apply), never copied (v0.16, the page's LoRA adapters)."""

    def test_the_page_knows_each_reason_cannot_apply_gives(self):
        from serve.api.lora import cannot_apply
        page_js = (Path(__file__).resolve().parents[1] / "web" / "lapilli.js").read_text(encoding="utf-8")
        reasons = {cannot_apply({}), cannot_apply({"lora": "0"}), cannot_apply({"lora": 0})}
        self.assertEqual(len(reasons), 2, reasons)
        for why in reasons:
            self.assertTrue(json.dumps(why) + ":" in page_js, f"the page no longer recognises: {why}")   # not the whole page in the message
        self.assertIsNone(cannot_apply({"lora": "8"}))


class KeptFile(unittest.TestCase):
    def test_round_trip(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / page.FILE
            kept = block(names={"m-lora": {"hotdogs": 1.0}}, model_alone=True)
            page.save(p, {"lora": kept, "lora_places": 8, "max_context": 8192})
            self.assertEqual(page.load(p), {"lora": kept, "lora_places": 8, "max_context": 8192})
            page.save(p, {"lora": block(adapters=()), "lora_places": 0})
            self.assertEqual(page.load(p), {"lora": block(adapters=()), "lora_places": 0})
            # a block the rules refuse is dropped whole, the rest stays
            p.write_text(json.dumps({"lora": {"adapters": [{"name": "a b", "file": "x"}]}, "lora_places": -1, "vision": "off"}))
            self.assertEqual(page.load(p), {"lora_places": -1, "vision": "off"})
            p.write_text(json.dumps({"lora": block(names={"x": {"nope": 1}}), "lora_places": -2}))
            self.assertEqual(page.load(p), {})

    def test_the_engines_certain_refusals_are_its_own_sentences(self):
        """The server refuses only what the engine refuses for certain, in its words: src/lora/read.cpp and gguf.cpp."""
        read = (ROOT / "src" / "lora" / "read.cpp").read_text(encoding="utf-8")
        gguf = (ROOT / "src" / "lora" / "gguf.cpp").read_text(encoding="utf-8")
        self.assertIn('" is a pickle file, which can run code: use safetensors or GGUF"', read)
        for ext in (".bin", ".pt", ".pth", ".ckpt", ".pkl", ".pickle"):
            self.assertIn(f'ends_with(s, "{ext}")', read)
        for said in ('" is not an adapter: it has no general.type"', '", not an adapter (general.type)"',
                     '" is not a LoRA adapter (adapter.type "', '" does not say which model it is made for (general.architecture)"',
                     '" is made for " + shown(*arch) + ", this model is " + family'):
            self.assertIn(said, gguf)
        with tempfile.TemporaryDirectory() as d:
            folder = adapters_folder(Path(d))
            self.assertIsNone(refused_file(folder / "hotdogs.gguf", "gemma4"))
            self.assertIsNone(refused_file(folder / "style", "gemma4"))           # a PEFT folder: the engine's to judge
            self.assertIsNone(refused_file(folder / "qwen.gguf", None))           # an unknown family: the engine's too
            junk = folder / "junk.gguf"
            junk.write_bytes(b"GGUF\x03\x00")                                     # a header it cannot read: never refused here
            self.assertIsNone(refused_file(junk, "gemma4"))
            self.assertEqual([e["file"] for e in folder_entries(folder, "gemma4")],
                             ["hotdogs.gguf", "junk.gguf", "model.gguf", "old.bin", "qwen.gguf", "refused.gguf", "style"])
            self.assertEqual(folder_entries(Path(d) / "absent", "gemma4"), [])


class Start(unittest.TestCase):
    """The server's start (server.main over a config of one model, as test_lora.Room.start, with the model file's page
    settings read): the command line's adapters before the page's, and a page's adapter whose file is gone left out."""

    def start(self, entry: dict, kept: dict | None, root: Path, more=(), served=None, catalog=None):
        """(v0.16) `more`: other models of the config (each with a settings file of its own), `served`: the name a pack
        serves, by file name, when its file's meta gives one (else its alias or its file's name), `catalog`: a pack of the
        models catalog in the models folder (--models-dir), which the server offers after the listed models. All the slots:
        self.slots."""
        from serve import server
        err, out, made = io.StringIO(), io.StringIO(), []

        class Spy(server.Registry):
            def __init__(self, *a):
                super().__init__(*a)
                made.append(self)
        real_sleep, real_thread, checks = time.sleep, threading.Thread, []

        def thread(*a, **k):
            th = real_thread(*a, **k)
            if k.get("name") == "register":
                checks.append(th)
            return th

        def sleep(seconds):
            if threading.current_thread() is not threading.main_thread():
                return real_sleep(seconds)
            if made and made[0].done:
                if checks:
                    checks[0].join(30)
                raise KeyboardInterrupt
            real_sleep(0.01)

        def config(spec, binary):
            return {"args": ["--model", spec.path, *spec.engine_words], "engine_bin": binary, "log": str(root / "engine.log"),
                    "tokenizer": {"vocab.json": b"{}", "merges.txt": b"", "token_type.json": b"[]"},
                    "model_name": spec.alias or (served or {}).get(Path(spec.path).name) or Path(spec.path).name}
        store = root / "store"
        store.mkdir(exist_ok=True)
        if kept is not None:
            page.save(store / page.FILE, kept)
        meta = {"gguf_kv": {"general.architecture": "gemma4", "gemma4.context_length": 65536}}

        def model_file(path):
            mf = mock.MagicMock()
            mf.read.side_effect = lambda name: json.dumps(meta)
            mf.sections, mf.name = {}, Path(path).name
            return mf

        def cache(mf):
            if mf.name == "m.basalt":
                return store
            own = root / f"store-{mf.name}"
            own.mkdir(exist_ok=True)
            return own
        for x in more:
            (root / x["model"]).write_bytes(b"")
        eng = root / "eng"
        eng.write_bytes(b"")
        (root / "m.basalt").write_bytes(b"")
        conf = root / "c.json"
        conf.write_text(json.dumps({"version": 2, "models": [{"model": "m.basalt", "alias": "m", **entry}, *more]}))
        args = ["server", "--config", str(conf), "--engine-bin", str(eng), "--lazy", "--port", "0"]
        pack = contextlib.nullcontext()
        if catalog is not None:
            # the catalog's own entry; only the size it records is that of the small file written here (the folder knows a
            # pack by its exact name and size: not 18 GB written for a test)
            from serve import models_catalog
            (root / "models").mkdir(exist_ok=True)
            (root / "models" / models_catalog.MODELS[catalog]["pack"]["name"]).write_bytes(b"\0" * 16)
            pack = mock.patch.dict(models_catalog.MODELS[catalog]["pack"], {"size": 16})
            args += ["--models-dir", str(root / "models")]
        with pack, mock.patch.object(sys, "argv", args), mock.patch.object(sys, "stderr", err), mock.patch.object(sys, "stdout", out), \
                mock.patch("serve.engine.modelfile.model_config", side_effect=config), \
                mock.patch("serve.engine.modelfile.ModelFile", side_effect=model_file), \
                mock.patch("serve.engine.modelfile.cache_dir", side_effect=cache), \
                mock.patch.object(server, "model_plan", side_effect=lambda *a: {"devices": "0", "cards": [{"smi": 0}]}), \
                mock.patch.object(server, "pool_plans", side_effect=lambda *a: [{"devices": str(i), "cards": [{"smi": i}]}
                                                                               for i in (0, 1)]), \
                mock.patch.object(server, "flag_refused", side_effect=lambda *a: False), \
                mock.patch.object(server, "engine_flags_of", return_value={"--lora-vram-mib", "--max-context"}), \
                mock.patch.object(server, "Registry", Spy), mock.patch.object(server.threading, "Thread", thread), \
                mock.patch.object(server.time, "sleep", sleep), \
                mock.patch.object(server, "serve", side_effect=lambda *a, **k: mock.MagicMock()):
            try:
                server.main()
            except SystemExit:
                pass
        if not made:
            self.fail("no model was registered: " + (out.getvalue() + err.getvalue())[-3000:])
        self.slots = made[0].slots
        return made[0].slots[0], out.getvalue() + err.getvalue()

    def test_the_pages_adapters_start_with_their_room(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            folder = adapters_folder(root)
            slot, said = self.start({}, {"lora": block(names={"m-lora": {"hotdogs": 1.0}}, model_alone=True)}, root)
            self.assertEqual(slot.state, "ready", (said, slot.error))
            svc = slot.svc
            real = str((folder / "hotdogs.gguf").resolve())
            self.assertEqual([(a.name, a.path, a.scale, a.page) for a in svc.lora.adapters()], [("hotdogs", real, 0.0, True)])
            words = svc.engine.spawn[1]
            self.assertEqual(words[words.index("--lora-vram-mib") + 1], str(mib(need_bytes([size_of(real)]))))
            self.assertEqual(svc.page_settings["lora"]["source"], "page")
            self.assertIn("m-lora", svc.served_names())

    def test_the_command_line_wins_over_all_the_pages(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            folder = adapters_folder(root)
            slot, said = self.start({"lora": {"domain": str(folder / "style")}},
                                    {"lora": block(names={"m-lora": {"hotdogs": 1.0}})}, root)
            self.assertEqual(slot.state, "ready", (said, slot.error))
            svc = slot.svc
            self.assertEqual([(a.name, a.page) for a in svc.lora.adapters()], [("domain", False)])
            self.assertNotIn("m-lora", svc.served_names())
            lp = svc.page_settings["lora"]
            self.assertEqual((lp["source"], lp["kept"]), ("command line", None))
            self.assertEqual(svc.page_lora_view()["locked"], LOCKED_COMMAND_LINE)

    def test_a_pages_adapter_whose_file_is_gone_is_left_out_not_the_model(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            folder = adapters_folder(root)
            (folder / "hotdogs.gguf").unlink()
            kept = block(adapters=(("hotdogs", "hotdogs.gguf", 1.0), ("style", "style", 0.5)), names={"m-lora": {"hotdogs": 1.0}})
            slot, said = self.start({}, {"lora": kept}, root)
            self.assertEqual(slot.state, "ready", (said, slot.error))
            svc = slot.svc
            self.assertEqual([a.name for a in svc.lora.adapters()], ["style"])
            self.assertNotIn("m-lora", svc.served_names())
            gone = f"no such file: hotdogs.gguf in {folder}"
            self.assertEqual(svc.page_settings["lora"]["left_out"],
                             [{"name": "hotdogs", "why": gone}, {"name": "m-lora", "why": "it applies hotdogs, which was left out"}])
            self.assertIn(f"[server] warning: lora: the page's hotdogs is left out: {gone}", said)
            self.assertEqual(svc.lora.gone_reason("m-lora"), "lora: the model name m-lora is not served (it applies hotdogs, "
                                                             "which was left out): see About, Engine settings, LoRA adapters")
            words = svc.engine.spawn[1]                    # the room counts what is left
            self.assertEqual(words[words.index("--lora-vram-mib") + 1], str(mib(need_bytes([size_of(folder / "style")]))))
            # through the route: the page is told, and the name answers a 404 that says why
            httpd = serve(Router([svc]), port=0)
            try:
                base_url = f"http://127.0.0.1:{httpd.server_address[1]}"
                with urllib.request.urlopen(base_url + "/api/engine-settings", timeout=20) as r:
                    view = json.loads(r.read())["lora"]
                self.assertEqual(view["serving"]["left_out"][0], {"name": "hotdogs", "why": gone})
                req = urllib.request.Request(base_url + "/v1/chat/completions", method="POST",
                                             data=json.dumps({"model": "m-lora", "messages": [{"role": "user", "content": "hi"}]}).encode(),
                                             headers={"Content-Type": "application/json"})
                with self.assertRaises(urllib.error.HTTPError) as e:
                    urllib.request.urlopen(req, timeout=20)
                with e.exception:
                    self.assertEqual(e.exception.code, 404)
            finally:
                httpd.shutdown()
                httpd.server_close()

    def test_a_room_the_command_line_keeps_too_small_leaves_them_out(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            adapters_folder(root)
            slot, said = self.start({"lora-vram-mib": 1}, {"lora": block()}, root)
            self.assertEqual(slot.state, "ready", (said, slot.error))
            self.assertIsNone(slot.svc.lora)
            left = slot.svc.page_settings["lora"]["left_out"]
            self.assertEqual([x["name"] for x in left], ["hotdogs"])
            self.assertTrue(left[0]["why"].startswith("the adapters of the start need "), left)

    def test_a_name_another_model_serves_from_its_file_is_left_out_not_that_model(self):
        # (v0.16) q.basalt has no --alias: it serves the name its file's meta gives, Qwen4-35B-A3B, which the page gives m
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            adapters_folder(root)
            slot, said = self.start({}, {"lora": block(names={"Qwen4-35B-A3B": {"hotdogs": 1.0}, "m-lora": {"hotdogs": 1.0}})}, root,
                                    more=[{"model": "q.basalt"}], served={"q.basalt": "Qwen4-35B-A3B"})
            self.assertEqual([(s.state, s.error) for s in self.slots], [("ready", None), ("ready", None)], said)
            self.assertEqual(self.slots[1].svc.model, "Qwen4-35B-A3B")
            self.assertEqual(slot.svc.lora.alias_names(), ["m-lora"])
            self.assertIn({"name": "Qwen4-35B-A3B", "why": "another model of this server has the name"},
                          slot.svc.page_settings["lora"]["left_out"])

    def test_a_catalog_pack_in_the_models_folder_starts_beside_the_listed_model(self):
        # (v0.16) the server offers the catalog's packs that the models folder holds after the listed models: the names the
        # page's adapters may not take are read from each one's settings (names_of_others), with or without page settings
        for kept in (None, {"lora": block(names={"m-lora": {"hotdogs": 1.0}})}):
            with self.subTest(page=kept is not None), tempfile.TemporaryDirectory() as d:
                root = Path(d)
                adapters_folder(root)
                slot, said = self.start({}, kept, root, catalog="gemma-4-26b-a4b")
                self.assertNotIn("the model checks crashed", said)
                self.assertEqual([(s.name, s.state, s.error) for s in self.slots],
                                 [("m", "ready", None), ("gemma-4-26b-a4b", "ready", None)], said[-1500:])

    def test_a_pool_takes_its_adapters_from_its_command_line_only(self):
        # (v0.16) the page kept adapters for m; m now runs on several engines (--gpu-mode pool): they stay kept, unused, and
        # the page says why, as it does
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            adapters_folder(root)
            slot, said = self.start({"gpu": "0,1", "gpu-mode": "pool"}, {"lora": block(names={"m-lora": {"hotdogs": 1.0}})}, root)
            self.assertEqual(slot.state, "ready", (said, slot.error))
            svc = slot.svc
            self.assertIsNone(svc.lora)
            self.assertNotIn("m-lora", svc.served_names())
            self.assertNotIn("--lora-vram-mib", svc.engine.spawn[1])
            lp = svc.page_settings["lora"]
            self.assertEqual((lp["source"], lp["pool"], lp["kept"]["names"]), ("none", True, {"m-lora": {"hotdogs": 1.0}}))
            self.assertEqual(svc.page_lora_view()["locked"], LOCKED_POOL)

    def test_a_name_another_model_has_is_left_out(self):
        from serve.server import drop_taken_page_names
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            folder = adapters_folder(root)
            s = Service(PageEngine(ByteTokenizer(), ["--model", "m.basalt"]), ByteTokenizer(), ChatTemplate.from_file(TEMPLATE),
                        model_name="m")
            s.page_settings = page_settings(root, folder, source="page")
            s.lora, _ = Adapters.from_page(check_page(block(names={"other": {"hotdogs": 1.0}, "m-lora": {"hotdogs": 1.0}})), folder)
            other = Service(PageEngine(ByteTokenizer(), ["--model", "o.basalt"]), ByteTokenizer(),
                            ChatTemplate.from_file(TEMPLATE), model_name="other")
            drop_taken_page_names(s, [other], [])
            self.assertEqual(s.lora.alias_names(), ["m-lora"])
            self.assertEqual(s.page_settings["lora"]["left_out"], [{"name": "other", "why": "another model of this server has the name"}])



class AfterAnApply(unittest.TestCase):
    """(v0.16) A request whose adapters were resolved before an Apply that took them all away, and the settings file's other
    writers while the engine starts."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.root = Path(self.dir.name)
        self.folder = adapters_folder(self.root)
        tok = ByteTokenizer()
        self.engine = PageEngine(tok, ["--model", str(self.root / "m.basalt"), "--max-context", "32768"])
        self.svc = Service(self.engine, tok, ChatTemplate.from_file(TEMPLATE), model_name="m")
        self.svc.page_settings = page_settings(self.root, self.folder, source="page", places=8)

    def test_a_mix_resolved_before_an_apply_that_takes_every_adapter_away_is_refused(self):
        from serve.api.lora import CHECK_KEY
        self.svc.lora, _ = self.svc._page_adapters(block(), [])
        mix, check = self.svc.lora.resolve(None, None)               # hotdogs for everyone, resolved as the request came
        self.assertEqual(mix, [(0, 1.0)])
        self.svc.lora, _ = self.svc._page_adapters(block(adapters=()), [])   # the Apply: no adapter, no name
        self.assertIsNone(self.svc.lora)
        with self.assertRaises(LoraError) as e:                     # the server's refusal, not the engine's error
            self.svc._lora_recheck({REQUEST_KEY: mix, CHECK_KEY: check}, settle=False)
        self.assertEqual(str(e.exception), "lora: adapter 0 changed while this request waited: send it again")
        self.svc._lora_recheck({}, settle=False)                    # a request without adapters goes on

    def test_a_request_that_settles_reads_the_adapters_the_apply_left(self):
        # (v0.16, the third review) a request counted as running while an Apply holds the turn (run_raw on an engine of
        # several places: settle) reads the adapters once that Apply has ended, whichever way it ends. It read them first:
        # refused on the Apply's None though the Apply went back to them, or it found them, waited, and fell on the None
        from serve.api.lora import CHECK_KEY
        self.svc.lora, _ = self.svc._page_adapters(block(), [])
        before = self.svc.lora
        mix, check = before.resolve(None, None)
        sampling = {REQUEST_KEY: mix, CHECK_KEY: check}
        for left, want in ((before, None), (None, "lora: adapter 0 changed while this request waited: send it again")):
            with self.subTest(left="the adapters" if left else "none"):
                got = []

                def recheck():
                    try:
                        self.svc._lora_recheck(sampling, settle=True)
                        got.append(None)
                    except Exception as e:                       # LoraError: the refusal; anything else: a crash
                        got.append(str(e) if isinstance(e, LoraError) else repr(e))
                self.svc.fifo.acquire()                          # the Apply holds the turn
                self.svc.lora = None if left is before else before   # what the request finds: the other state
                th = threading.Thread(target=recheck)
                th.start()
                th.join(0.3)                                     # the request is at its recheck
                self.svc.lora = left                             # the Apply ends: back to them, or none left
                self.svc.fifo.release()
                th.join(10)
                self.assertEqual(got, [want])

    def test_the_answer_defaults_and_the_engines_count_never_undo_each_other(self):
        path = self.svc.page_settings["path"]
        page.save(path, {"lora": block()})
        real, loaded = page.load, threading.Event()

        def slow_load(p):                                           # the first reader waits for the other one to read too
            got = real(p)
            if threading.current_thread().name == "engine-start":
                loaded.wait(1.0)
            else:
                loaded.set()
            return got
        self.engine.info = {"context": 4096, "lora": 6}
        with mock.patch.object(page, "load", side_effect=slow_load):
            th = threading.Thread(target=self.svc._note_lora_places, name="engine-start")
            th.start()
            time.sleep(0.1)
            self.svc.set_answer_defaults({"temperature": 0.5})
            th.join(10)
        kept = real(path)
        self.assertEqual((kept.get("lora_places"), kept.get("defaults")), (6, {"temperature": 0.5}))
        self.assertEqual(kept["lora"], block())

NODE = shutil.which("node")
# (v0.16) the page's own LoRA edits: lapilli-langue.js and lapilli.js run in node over a stub DOM (each element a stub that
# keeps its listeners; the globals the page's other scripts define are stubs too), the block set as the server sends it,
# then the real handlers fired as the browser fires them (one field element for all its keystrokes). Prints the block the
# page keeps (the rows) and the one it would send (loraVers).
PAGE_HARNESS = r"""
const fs = require("fs"), path = require("path"), vm = require("vm");
const [web, stepText] = process.argv.slice(-2), step = JSON.parse(stepText);
function stub() {
  const listen = {}, f = function () { return stub(); };
  return new Proxy(f, {
    get(t, k) {
      if (k === "addEventListener") return (type, fn) => { (listen[type] = listen[type] || []).push(fn); };
      if (k === "_listen") return listen;
      if (k === Symbol.toPrimitive) return () => "";
      if (k === "then") return undefined;
      if (k === Symbol.iterator) return function* () {};
      if (k === "length") return 0;
      if (!(k in t)) t[k] = stub();
      return t[k];
    },
    set(t, k, v) { t[k] = v; return true; },
  });
}
const elements = {}, document = stub();
document.getElementById = (id) => elements[id] || (elements[id] = stub());
document.documentElement = {lang: "en", dataset: {}, classList: {add() {}, remove() {}, toggle() {}, contains() { return false; }}};
const base = {document, console, navigator: {language: "en-US", languages: ["en-US"], userAgent: "node"},
  location: {search: "", hash: "", pathname: "/", href: "http://x/"}, localStorage: {getItem: () => null, setItem() {}, removeItem() {}},
  sessionStorage: {getItem: () => null, setItem() {}, removeItem() {}}, matchMedia: () => ({matches: false, addEventListener() {}, addListener() {}}),
  fetch: () => new Promise(() => {}), setTimeout: () => 0, clearTimeout() {}, setInterval: () => 0, clearInterval() {},
  requestAnimationFrame: () => 0, cancelAnimationFrame() {}, addEventListener() {}, removeEventListener() {},
  ResizeObserver: function () { return {observe() {}, disconnect() {}}; }, IntersectionObserver: function () { return {observe() {}, disconnect() {}}; },
  MutationObserver: function () { return {observe() {}, disconnect() {}}; }, getComputedStyle: () => stub(), performance: {now: () => 0},
  CSS: {escape: (s) => s}, Event: function () {}, CustomEvent: function () {}, HTMLElement: function () {},
  AbortController: function () { return {abort() {}, signal: {}}; }, marked: stub(), hljs: stub(), EventSource: function () { return stub(); },
  WebSocket: function () { return stub(); }, history: {replaceState() {}, pushState() {}, state: null}, innerWidth: 1280, innerHeight: 800,
  devicePixelRatio: 1, screen: {width: 1280, height: 800}};
const src = ["lapilli-langue.js", "lapilli.js"].map((f) => fs.readFileSync(path.join(web, f), "utf8")).join("\n;\n");
let ctx = null;
for (const others = []; !ctx && others.length < 40;) {      // the page's other scripts' globals, as stubs
  const c = vm.createContext({...base, ...Object.fromEntries(others.map((m) => [m, stub()]))});
  c.window = c; c.globalThis = c; c.self = c;
  try { vm.runInContext(src, c); ctx = c; }
  catch (e) { const m = /^(\w+) is not defined/.exec(e.message); if (!m) throw e; others.push(m[1]); }
}
const run = (s) => vm.runInContext(s, ctx);
run(`reglagesMoteur = {supported: true, lora: ${JSON.stringify(step.lora)}}; choixMoteur = null;`);   // the card drawn, as the page draws it
const fields = {};
for (const [list, type, row, pair, value, cls] of step.events) {
  const key = [list, row, pair, cls].join(":");
  const target = fields[key] || (fields[key] = {classList: {contains: (k) => k === cls}, matches: () => true,
    closest: (s) => s === ".lora__ligne" ? {dataset: {i: String(row)}} : s === ".lora__ligne--nom" ? {dataset: {n: String(row)}}
      : s === ".lora__paire" ? {dataset: {j: String(pair)}} : null});
  target.value = value;
  for (const fn of elements[list]._listen[type] || []) fn({target});
}
console.log(JSON.stringify({rows: JSON.parse(run("JSON.stringify(choixMoteur.lora)")), sent: JSON.parse(run("JSON.stringify(loraVers(choixMoteur.lora))")),
  twice: JSON.parse(run("JSON.stringify(typeof lorasDoubles === 'function' ? lorasDoubles(choixMoteur.lora) : null)")),
  apply_off: elements["m-appliquer"].disabled === true}));
"""


@unittest.skipUnless(NODE, "node is not installed")
class PageEdits(unittest.TestCase):
    """(v0.16) The page's own edits of the block, by its real handlers: what it keeps is what it sends."""

    def edit(self, kept: dict, events: list) -> dict:
        import subprocess
        lora = {"available": True, "locked": "", "files": [{"file": f"{a['name']}.gguf", "kind": "gguf"} for a in kept["adapters"]],
                "kept": kept}
        r = subprocess.run([NODE, "-e", PAGE_HARNESS, "--", str(ROOT / "serve" / "web"), json.dumps({"lora": lora, "events": events})],
                           capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr[-2000:])
        return json.loads(r.stdout.strip().splitlines()[-1])

    def test_renaming_an_adapter_moves_only_its_own_names(self):
        # fr2 renamed fr-v2 by backspacing over its 2: its name is "fr" for a moment, the name of the other adapter
        kept = block(adapters=(("fr", "fr.gguf", 1.0), ("fr2", "fr2.gguf", 1.0)), names={"francais": {"fr": 1.0}, "autre": {"fr2": 1.0}})
        got = self.edit(kept, [["m-lora-liste", "input", 1, 0, v, "lora__nom"] for v in ("fr", "fr-", "fr-v", "fr-v2")])
        self.assertEqual([a["name"] for a in got["rows"]["adapters"]], ["fr", "fr-v2"])
        self.assertEqual(got["sent"]["names"], {"francais": {"fr": 1.0}, "autre": {"fr-v2": 1.0}})

    def test_a_rename_that_leaves_the_field_on_another_adapters_name(self):
        # (v0.16, the second review) fr2 back to fr, the field left there (a click elsewhere), then -v2: the lines follow the
        # adapter itself, by its key, whatever its name was when the field lost the focus
        kept = block(adapters=(("fr", "fr.gguf", 1.0), ("fr2", "fr2.gguf", 1.0)), names={"francais": {"fr": 1.0}, "autre": {"fr2": 1.0}})
        events = [["m-lora-liste", "input", 1, 0, "fr", "lora__nom"], ["m-lora-liste", "focusout", 1, 0, "", "lora__nom"],
                  *[["m-lora-liste", "input", 1, 0, v, "lora__nom"] for v in ("fr-", "fr-v", "fr-v2")]]
        got = self.edit(kept, events)
        self.assertEqual(got["sent"]["names"], {"francais": {"fr": 1.0}, "autre": {"fr-v2": 1.0}})

    def test_a_name_two_adapters_share_is_said_at_once_and_waits(self):
        # the page says it on the adapters' rows (the server's own refusal) and Apply waits until each has its own
        kept = block(adapters=(("fr", "fr.gguf", 1.0), ("fr2", "fr2.gguf", 1.0)), names={"francais": {"fr": 1.0}, "autre": {"fr2": 1.0}})
        twice = self.edit(kept, [["m-lora-liste", "input", 1, 0, "fr", "lora__nom"]])
        self.assertEqual((twice["twice"], twice["apply_off"]), (["fr"], True))
        own = self.edit(kept, [["m-lora-liste", "input", 1, 0, v, "lora__nom"] for v in ("fr", "fr-", "fr-v", "fr-v2")])
        self.assertEqual((own["twice"], own["apply_off"]), ([], False))

    def test_a_names_two_lines_never_hold_the_same_adapter(self):
        # the second line of "mix" chooses fr, which its first line has: the two lines swap, and both are sent
        kept = block(adapters=(("fr", "fr.gguf", 1.0), ("fr2", "fr2.gguf", 1.0)), names={"mix": {"fr": 1.0, "fr2": 0.5}})
        got = self.edit(kept, [["m-lora-noms", "change", 0, 1, "fr", "lora__paire-adaptateur"]])
        rows = got["rows"]["names"][0]["mix"]
        self.assertEqual([x["adapter"] for x in rows], ["fr2", "fr"])
        self.assertEqual(len(got["sent"]["names"]["mix"]), len(rows))
        self.assertEqual(got["sent"]["names"]["mix"], {"fr2": 1.0, "fr": 0.5})


class Unchanged(unittest.TestCase):
    """What an adapter of the command line does is what it did: the page's rules touch none of it."""

    def test_the_command_lines_adapter_still_stops_the_start(self):
        from serve.engine.errors import EngineStartError
        e = PageEngine(ByteTokenizer(), ["--model", "m.basalt"])
        s = Service(e, ByteTokenizer(), ChatTemplate.from_file(TEMPLATE))
        s.lora = Adapters([("domain", "lora/refused.gguf", 1.0)])
        with self.assertRaisesRegex(EngineStartError, "^lora: refused.gguf is made for qwen35, this model is gemma4$"):
            s._lora_place()
        with self.assertRaises(LoraError):
            check_page({"adapters": [{"name": "x", "file": "", "scale": 1}]})
        self.assertEqual(REQUEST_KEY, "_lora")


if __name__ == "__main__":
    unittest.main()
