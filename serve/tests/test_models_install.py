"""(Lapilli) About > Models (serve/models_install.py, serve/models_catalog.py): the catalog's packs in the model folder, the
"Download" of a ready pack or of a pack built here by the converter, and what a catalog pack takes from the command line
(serve/config.py: server_words, catalog_settings). The downloads come from a local server standing for Hugging Face; the
converter is a stand-in script with the real one's command line."""
from __future__ import annotations

import ast
import hashlib
import http.server
import importlib.util
import json
import os
import re
import shutil
import socketserver
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from collections import namedtuple
from pathlib import Path
from unittest import mock

from serve import models_catalog as C
from serve import models_install as M
from serve.config import build_parser, catalog_settings, config_from_raw, server_words

Usage = namedtuple("Usage", "total used free")
ROOT = Path(__file__).resolve().parents[2]


def converter_files(root: Path = ROOT) -> list[Path]:
    """The converter as the release ships it (tools/package_release.py): every file of tools/convert but its tests, and the
    modules of tools/ they import."""
    files = {p for p in (root / "tools" / "convert").rglob("*")
             if p.is_file() and "__pycache__" not in p.parts and not p.name.startswith("test_")}
    todo = [p for p in files if p.suffix == ".py"]
    while todo:
        for n in ast.walk(ast.parse(todo.pop().read_bytes())):
            if isinstance(n, ast.Import):
                names = [a.name for a in n.names]
            elif isinstance(n, ast.ImportFrom) and n.module and not n.level:
                names = [n.module]
            else:
                continue
            for m in names:
                f = root / "tools" / (m.split(".")[0] + ".py")
                if f.is_file() and f not in files:
                    files.add(f)
                    todo.append(f)
    return sorted(files, key=lambda p: p.relative_to(root).as_posix())


def converter_fingerprint(root: Path = ROOT) -> str:
    """SHA-256 of converter_files, their line ends read as LF (a Windows checkout gives the same)."""
    h = hashlib.sha256()
    for p in converter_files(root):
        h.update(p.relative_to(root).as_posix().encode() + b"\0"
                 + hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).digest())
    return h.hexdigest()


def blob(n: int, seed: int) -> bytes:
    return bytes((i * 37 + seed) % 251 for i in range(n))


class Files(http.server.BaseHTTPRequestHandler):
    """Serves /<repo>/<rev>/<path> from .data (keyed by that whole path); honors Range (its end too) but for the keys of
    .whole, sent whole as some servers do; .slow between chunks."""
    data, slow, seen, whole = {}, 0.0, [], set()

    def log_message(self, *a):
        pass

    def do_GET(self):
        key = self.path.lstrip("/")
        Files.seen.append((key, self.headers.get("Range")))
        if key not in Files.data:
            self.send_response(404)
            self.end_headers()
            return
        body, start = Files.data[key], 0
        end = len(body)
        rng = self.headers.get("Range")
        if rng and key not in Files.whole:
            first, _, last = rng.split("=")[1].partition("-")
            start, end = int(first), (int(last) + 1 if last else len(body))
            self.send_response(206)
        else:
            self.send_response(200)
        part = body[start:end]
        self.send_header("Content-Length", str(len(part)))
        self.end_headers()
        for i in range(0, len(part), 4096):
            self.wfile.write(part[i:i + 4096])
            if Files.slow:
                time.sleep(Files.slow)


class Threads(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        pass


# the stand-in converter: the real one's command line; its "pack" is a digest of what it read, so a wrong source or a
# wrong argument gives another pack. --into appends the drafter's digest; FAIL in a source's name: exit 3 with a message
CONVERTER = r'''
import hashlib, os, sys, time
from pathlib import Path
a = sys.argv[1:]
def val(flag):
    return a[a.index(flag) + 1] if flag in a else None
def digest(paths):
    h = hashlib.sha256()
    for p in paths:
        h.update(Path(p).name.encode() + b"\0" + Path(p).read_bytes())
    return h.digest()
print("stand-in converter", ascii(" ".join(a)), flush=True)
if "--into" in a:
    # (v0.16) --dspark FILE, or --drafter DIR (the Qwen4's DFlash 2: its folder's files); FAIL in a name: refused
    src = [val("--dspark")] if val("--dspark") else sorted(str(p) for p in Path(val("--drafter")).iterdir())
    if any("FAIL" in Path(x).name for x in src):
        print("error: a source the stand-in refuses", flush=True)
        sys.exit(3)
    with open(val("--into"), "ab") as f:
        f.write(b"drafter:" + digest(src))
    sys.exit(0)
srcs = []
for flag in ("--checkpoint", "--drafter", "--experts-from"):
    if val(flag):
        srcs += sorted(str(p) for p in Path(val(flag)).iterdir())
for flag in ("--gguf", "--mmproj", "--sections-from"):
    if val(flag):
        srcs.append(val(flag))
if any("FAIL" in Path(s).name for s in srcs):
    print("error: a source the stand-in refuses", flush=True)
    sys.exit(3)
# as convert.py: the new pack in the file that converter's own stage_pack names, moved at its end (GRAFT in the name: under
# <out>.partial, as experts_graft.py and dflash2_graft.py write theirs); SLOW in the name: in ten pieces, 0.15 s apart (a
# pack that grows as a build's does)
data = b"pack:" + (val("--name") or "").encode() + b":" + digest(srcs) * 64
part = val("--out") + ".partial"
if "GRAFT" not in (val("--name") or ""):
    sys.path.insert(0, {tools!r})
    from model_sections import stage_pack
    part, w = stage_pack(Path(val("--out")))
    w.f.close()
with open(part, "wb") as f:
    if "SLOW" in (val("--name") or ""):
        k = len(data) // 10
        for i in range(10):
            f.write(data[i * k:(i + 1) * k] if i < 9 else data[i * k:])
            f.flush()
            time.sleep(0.15)
    else:
        f.write(data)
os.replace(part, val("--out"))
print("done: 1 sections ->", val("--out"), flush=True)      # the real one's last line too: it names the pack, once it is whole
'''


def converter_pack(files: list, name: str, drafter: bytes | None = None) -> bytes:
    """What the stand-in writes for these sources ([(name, bytes)], in its order; a name may come twice)."""
    h = hashlib.sha256()
    for n, b in files:
        h.update(n.encode() + b"\0" + b)
    out = b"pack:" + name.encode() + b":" + h.digest() * 64
    if drafter is not None:
        d = hashlib.sha256()
        d.update(b"dspark.gguf\0" + drafter)
        out += b"drafter:" + d.digest()
    return out


class CatalogTest(unittest.TestCase):
    """The real catalog: what the page offers and the server serves must be whole and consistent."""

    def test_models_are_whole(self):
        self.assertEqual(len(C.MODELS), 13)
        ap = build_parser()
        for k, m in C.MODELS.items():
            with self.subTest(model=k):
                for key in ("label", "description", "needs", "settings", "licenses"):
                    self.assertIn(key, m)
                for lic in m["licenses"]:
                    self.assertIn(lic, C.LICENSES)
                files = m["build"]["sources"] if "build" in m else [m["source"]]
                for e in files:
                    self.assertRegex(e["rev"], r"^[0-9a-f]{40}$")       # a fixed revision, never a branch
                    self.assertRegex(e["sha256"], r"^[0-9a-f]{64}$")
                    self.assertGreater(e["size"], 0)
                if m["pack"] is not None:
                    self.assertRegex(m["pack"]["sha256"], r"^[0-9a-f]{64}$")
                    self.assertTrue(m["pack"]["name"].endswith(".basalt"))
                if "source" in m:
                    self.assertEqual(m["source"]["size"], m["pack"]["size"])
                    self.assertEqual(m["source"]["sha256"], m["pack"]["sha256"])
                # its settings read as a config entry by the server's own rules
                cfg = config_from_raw({"version": 2, "models": [{"model": "/x/" + (m["pack"] or {"name": "p.basalt"})["name"],
                                                                 "alias": k, **m["settings"]}]}, Path("/x"), ap)
                self.assertEqual(len(cfg.models), 1)

    def test_the_french_page_translates_every_description(self):
        """(Lapilli) The French page (serve/web/lapilli-langue.js) has the French text of each description of the catalog: two
        were missing in v0.11 (the Qwen3.6-35B-A3B and Inkling 2 Mini with DFlash 2 read in English there)."""
        js = (ROOT / "serve" / "web" / "lapilli-langue.js").read_text(encoding="utf-8")
        texts = [re.compile(r) for r in re.findall(r"^  \[/(\^.+?\$)/,$", js, flags=re.M)]
        self.assertGreater(len(texts), 10)
        for k, m in C.MODELS.items():
            with self.subTest(model=k):
                self.assertTrue(any(r.match(m["description"]) for r in texts), m["description"])

    def test_build_arguments_name_their_sources(self):
        for k, m in C.MODELS.items():
            if "build" not in m:
                continue
            with self.subTest(model=k):
                dirs = {e["dir"] for e in m["build"]["sources"]}
                names = {f"{e['dir']}/{M.file_name(e)}" for e in m["build"]["sources"]}
                for s in m["build"]["steps"]:
                    for arg in s["args"]:
                        if arg.startswith("{src:"):
                            ref = arg[5:-1]
                            self.assertTrue(ref in dirs or ref in names, ref)
                        elif arg.startswith("{pack:"):
                            self.assertIn(arg[6:-1], C.MODELS)
                for u in m["build"].get("uses", ()):
                    self.assertIn("source", C.MODELS[u])        # a pack it uses is a ready one

    def test_measured_recipes(self):
        """The commands that made the packs measured (DaisyRose's, the DeepSeek Coder's, Tinfield's)."""
        dr = C.MODELS["daisyrose-27b"]["build"]["steps"][0]["args"]
        self.assertEqual(dr[dr.index("--name") + 1], "DaisyRose-27B NVFP4")
        # the converter writes the checkpoint's and the drafter's folder names into the pack's meta: those of the measured pack
        self.assertEqual((dr[dr.index("--checkpoint") + 1], dr[dr.index("--drafter") + 1]), ("{src:nvfp4}", "{src:dflash2}"))
        self.assertEqual(dr[dr.index("--workers") + 1], "8")
        ds = C.MODELS["deepseek-coder"]["build"]
        self.assertEqual([s["what"] for s in ds["steps"]], ["pack", "drafter"])
        engram = [e for e in ds["sources"] if e["path"].endswith("Engram-IQ4_NL.gguf")]
        self.assertEqual(M.file_name(engram[0]), "DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-00006-of-00006.gguf")
        tf = C.MODELS["tinfield-1"]["build"]["steps"][0]["args"]
        self.assertIn("--compat-bf16", tf)
        self.assertEqual(tf[tf.index("--sections-from") + 1], "{pack:flash-next}")
        self.assertEqual(C.MODELS["tinfield-1"]["build"]["uses"], ["flash-next"])
        d2 = C.MODELS["inkling-2-mini-dflash2"]["build"]   # the drafter's folder name goes into the pack's meta
        self.assertEqual(d2["uses"], ["inkling-2-mini"])
        self.assertEqual(d2["steps"][0]["args"][:6], ["--sections-from", "{pack:inkling-2-mini}", "--dflash2", "{src:dflash2}", "--out", "{pack}"])
        self.assertEqual(C.MODELS["inkling-2-mini-dflash2"]["settings"], C.MODELS["inkling-2-mini"]["settings"])
        # (v0.12) the Qwen4 with GPTQ experts: the published pack with three parts of the newer one (its header, experts, meta)
        gp = C.MODELS["qwen4-35b-a3b-gptq"]["build"]
        self.assertEqual(gp["uses"], ["qwen4-35b-a3b"])
        self.assertEqual(gp["steps"], [{"what": "pack", "args": ["--sections-from", "{pack:qwen4-35b-a3b}", "--experts-from", "{src:gptq}",
                                                                 "--out", "{pack}"]}])
        parts = {e["name"]: e for e in gp["sources"]}
        self.assertEqual(sorted(parts), ["experts.section", "header.bin", "meta.section"])
        self.assertEqual({e["dir"] for e in gp["sources"]}, {"gptq"})
        self.assertEqual(len({(e["repo"], e["rev"], e["path"]) for e in gp["sources"]}), 1)      # one file, three parts of it
        # (v0.16) the Qwen4 with DFlash 2: the Qwen4 pack copied, then the command that made the pack measured (paquet-df2-qwen4.ps1),
        # the drafter's folder named dflash2 (its name goes into the pack's meta), its four files; started with that drafter, on one card
        q2 = C.MODELS["qwen4-35b-a3b-dflash2"]
        self.assertEqual(q2["build"]["uses"], ["qwen4-35b-a3b"])
        self.assertEqual(q2["build"]["steps"], [{"what": "copy", "args": ["{pack:qwen4-35b-a3b}", "{pack}"]},
                                                {"what": "drafter", "args": ["--drafter", "{src:dflash2}", "--into", "{pack}", "--undo-dir", "{undo}"]}])
        self.assertEqual(sorted(e["path"] for e in q2["build"]["sources"]), ["LICENSE", "README.md", "config.json", "model.safetensors"])
        self.assertEqual({(e["repo"], e["rev"], e["dir"]) for e in q2["build"]["sources"]},
                         {("RadixArk/Qwen4-35B-A3B-Dflash2", "162f0a55c9d0649a91eaf7d4514df15f6c5c95c8", "dflash2")})
        self.assertEqual((q2["settings"], q2["needs"]), ({"gpu": "0", "drafter": "dflash2"}, {"gpus": 1, "ram_gib": 0}))
        # its SHA-256 is the pack made from the Qwen4 pack of this list (the converter's proof, the same bytes on two builds), not the one
        # measured, made from Basalt's first upload of it, whose meta named another license
        self.assertEqual((q2["pack"]["size"], q2["pack"]["sha256"][:16]), (45937527267, "0ce02827e41671f8"))
        self.assertEqual((parts["header.bin"]["offset"], parts["header.bin"]["size"]), (0, 64 << 10))
        self.assertLess(parts["experts.section"]["offset"] + parts["experts.section"]["size"], parts["meta.section"]["offset"])
        self.assertNotEqual(gp["sources"][0]["rev"], C.MODELS["qwen4-35b-a3b"]["source"]["rev"])   # the newer pack
        self.assertEqual(C.MODELS["qwen4-35b-a3b-gptq"]["settings"], C.MODELS["qwen4-35b-a3b"]["settings"])

    def test_built_packs_were_proven_with_this_converter(self):
        """A built pack's SHA-256 holds for the converter that made it: upstream's b5984918 (#740) writes the same meta in
        another key order, and the DeepSeek Coder built here then missed the SHA-256 of its pack measured before. A converter
        changed since CONVERTER builds the packs again, and their SHA-256 and its own are written here."""
        self.assertEqual(converter_fingerprint(), C.CONVERTER["sha256"],
                         "the converter changed since the built packs' SHA-256 were proven (CONVERTER in "
                         "serve/models_catalog.py): rebuild with it DaisyRose, Tinfield, the DeepSeek Coder, "
                         "Inkling 2 Mini with DFlash 2 and Qwen4-35B-A3B GPTQ, then write "
                         "their SHA-256 and this fingerprint there")
        self.assertEqual(len(converter_files()), C.CONVERTER["files"])

    def test_the_release_ships_what_the_converter_imports(self):
        spec = importlib.util.spec_from_file_location("package_release", ROOT / "tools" / "package_release.py")
        rel = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(rel)
        outside = [p.relative_to(ROOT).as_posix() for p in converter_files() if "convert" not in p.relative_to(ROOT).parts]
        self.assertTrue(outside)
        for f in outside:
            self.assertIn(f, rel.TOOLS)
        self.assertIn("tools/convert", rel.TREES)

    def test_hf_endpoint(self):
        e = C.MODELS["qwen3.8-27b"]["source"]
        self.assertTrue(M.hf_url(e).startswith("https://huggingface.co/jesdga/Qwen3.8-27B-Basalt/resolve/"))
        with mock.patch.dict(os.environ, {"HF_ENDPOINT": "https://mirror.example/"}):
            self.assertTrue(M.hf_url(e).startswith("https://mirror.example/jesdga/Qwen3.8-27B-Basalt/resolve/"))


class SettingsTest(unittest.TestCase):
    """What a catalog pack takes from the command line: its server options, never another model's settings."""

    def test_server_words(self):
        ap = build_parser()
        cli = ["--model", "x.basalt", "--engine-bin", "b.exe", "--gpu", "0", "--kv", "int8", "--port", "8090",
               "--api-key", "k", "--vision", "dynamic", "--mmap-experts", "--idle-unload", "60", "--host=0.0.0.0",
               "--alias", "mine", "--images-server", "off", "--no-kv-pool"]
        self.assertEqual(server_words(ap, cli), ["--engine-bin", "b.exe", "--port", "8090", "--api-key", "k",
                                                 "--host=0.0.0.0", "--images-server", "off"])
        self.assertEqual(server_words(ap, ["--vision", "--port", "1"]), ["--port", "1"])     # a bare --vision

    def test_catalog_settings_alone(self):
        ap = build_parser()
        here = Path(tempfile.gettempdir()).resolve()       # an absolute path on this system (Windows reads "/m" on the current drive)
        entry = {"model": str(here / "Qwen3.8-FN-UD-Q4_K_XL.basalt"), "alias": "flash-next", **C.MODELS["flash-next"]["settings"]}
        a, argv, file_words, cli_words = catalog_settings(
            ap, ["--model", str(here / "other.basalt"), "--gpu", "1", "--kv", "fp16", "--port", "8091", "--engine-bin", "b"], entry, None)
        self.assertEqual((a.model, a.alias, a.gpu, a.port, a.engine_bin), (entry["model"], "flash-next", "0,1", 8091, "b"))
        self.assertIn("--mmap-experts", file_words)
        self.assertEqual(file_words[file_words.index("--kv") + 1], "int8")      # its own, not the command line's fp16
        self.assertNotIn("--kv", cli_words)

    def test_catalog_settings_under_a_config(self):
        ap = build_parser()
        tmp = Path(tempfile.mkdtemp(prefix="lapilli-cfg-"))
        self.addCleanup(shutil.rmtree, tmp)
        cfg = tmp / "models.json"
        cfg.write_text(json.dumps({"version": 2, "server": {"port": 8093},
                                   "engine": {"conversation-cache-disk-mib": 4096, "kv": "fp16"},
                                   "models": [{"model": "a.basalt"}]}), encoding="utf-8")
        entry = {"model": str(tmp / "Qwen3.8-27B-QUASAR-NVFP4.basalt"), "alias": "qwen3.8-27b", **C.MODELS["qwen3.8-27b"]["settings"]}
        refused = mock.Mock(return_value=False)
        a, argv, file_words, cli_words = catalog_settings(ap, ["--config", str(cfg)], entry, str(cfg), refused)
        self.assertEqual(a.port, 8093)
        self.assertIn("--conversation-cache-disk-mib", file_words)              # the file's top level, for every model
        self.assertEqual(file_words[file_words.index("--kv") + 1], "int8")       # the entry's own value wins
        self.assertNotIn("--kv", file_words[file_words.index("--kv") + 2:])
        refused.side_effect = lambda path, group: group[0] == "--conversation-cache-disk-mib"
        a, _, file_words, _ = catalog_settings(ap, [], entry, str(cfg), refused)
        self.assertNotIn("--conversation-cache-disk-mib", file_words)            # a flag the model lacks: skipped
        self.assertEqual(a.skipped, ["--conversation-cache-disk-mib"])


class PaceTest(unittest.TestCase):
    """A build's or a check's speed and the time left: over its last minute, measured, never guessed."""

    @staticmethod
    def feed(pace, rates, total, t=0.0, done=0):
        """rates: [(seconds, bytes per second)], a reading each second; the last (speed, left), the time, the bytes."""
        out = (None, None)
        for secs, rate in rates:
            for _ in range(secs):
                t, done = t + 1.0, done + rate
                out = pace.note(done, total, now=t)
        return out, t, done

    def test_nothing_before_it_is_measured(self):
        self.assertEqual(M.Pace(0, now=0.0).note(10_000_000, 10**9, now=M.PACE_FIRST - 1), (None, None))   # its first seconds
        self.assertEqual(M.Pace(0, now=0.0).note(0, 10**9, now=30.0), (None, None))                        # nothing written
        with mock.patch.object(M, "PACE_FIRST", 0.0):
            self.assertEqual(M.Pace(0, now=10.0).note(5, 10, now=10.0), (None, None))                      # no time between

    def test_a_steady_speed(self):
        (speed, left), t, done = self.feed(M.Pace(0, now=0.0), [(90, 10_000_000)], 2 * 10**9)
        self.assertEqual((t, done), (90.0, 900_000_000))
        self.assertAlmostEqual(speed, 10_000_000)
        self.assertAlmostEqual(left, 110.0)

    def test_the_time_left_waits_for_a_minute(self):
        """DaisyRose's converter on a hard disk: 18 MB in its first 30 s, then 50 MB/s. At 25 s, a time left at
        that speed said 9 hours: the speed is said, the time left waits for a whole minute of measure."""
        (speed, left), _, _ = self.feed(M.Pace(0, now=0.0), [(1, 18_000_000), (24, 0)], 23_750_000_000)
        self.assertAlmostEqual(speed, 18_000_000 / 25)
        self.assertIsNone(left)
        (speed, left), _, done = self.feed(M.Pace(0, now=0.0), [(1, 18_000_000), (29, 0), (60, 50_000_000)], 23_750_000_000)
        self.assertAlmostEqual(speed, 50_000_000)
        self.assertAlmostEqual(left, (23_750_000_000 - done) / 50_000_000)

    def test_the_last_minute_counts(self):
        """The DeepSeek Coder's build on a hard disk went at 30 MB/s, then 50: the time left follows the speed of now."""
        (speed, left), t, done = self.feed(M.Pace(0, now=0.0), [(120, 10_000_000), (70, 50_000_000)], 6 * 10**9)
        self.assertEqual(done, 4_700_000_000)
        self.assertAlmostEqual(speed, 50_000_000)
        self.assertAlmostEqual(left, 26.0)

    def test_a_pause_of_a_minute_says_nothing(self):
        (speed, _), t, done = self.feed(M.Pace(0, now=0.0), [(30, 10_000_000), (61, 0)], 10**9)
        self.assertIsNone(speed)
        (speed, _), _, _ = self.feed(M.Pace(0, now=0.0), [(30, 10_000_000), (59, 0)], 10**9)
        self.assertAlmostEqual(speed, 10_000_000 / 60)                 # a pause shorter than the minute: its last second of writing

    def test_one_reading_a_beat(self):
        pace = M.Pace(0, now=0.0)
        for i in range(1, 1001):                                     # a hash reads its chunks faster than that
            pace.note(i * 1000, 10**9, now=i * 0.001)
        self.assertLessEqual(len(pace.seen), 1 + int(1.0 / M.BEAT))


class InstallTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.http = Threads(("127.0.0.1", 0), Files)
        threading.Thread(target=cls.http.serve_forever, daemon=True).start()
        cls.base = f"http://127.0.0.1:{cls.http.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.http.shutdown()

    def setUp(self):
        Files.data, Files.slow, Files.seen, Files.whole = {}, 0.0, [], set()
        self.tmp = Path(tempfile.mkdtemp(prefix="lapilli-models-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.folder = self.tmp / "models"
        self.root = self.tmp / "root"
        (self.root / "tools" / "convert").mkdir(parents=True)
        (self.root / "tools" / "convert" / "convert.py").write_text(
            CONVERTER.replace("{tools!r}", repr(str(ROOT / "tools" / "convert"))), encoding="utf-8")

        def serve(repo, path, data):
            Files.data[f"{repo}/{'1' * 40}/{path}"] = data
            return {"repo": repo, "rev": "1" * 40, "path": path, "size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        ready = blob(700_000, 1)
        base = blob(500_000, 2)
        ck = {"config.json": blob(900, 3), "README.md": blob(400, 4), "model.safetensors": blob(300_000, 5)}
        dr = {"README.md": blob(500, 6), "model.safetensors": blob(200_000, 7)}
        gg = {"p-00001.gguf": blob(250_000, 8), "p-00002.gguf": blob(260_000, 9)}
        dspark = blob(90_000, 10)
        self.catalog = {
            "ready": {"label": "Ready", "description": "", "pack": {"name": "Ready.basalt", "size": len(ready),
                                                                     "sha256": hashlib.sha256(ready).hexdigest()},
                      "source": serve("j/ready", "Ready.basalt", ready), "needs": {"gpus": 1, "ram_gib": 0},
                      "settings": {"gpu": "0"}, "licenses": ["apache-2.0"]},
            "base": {"label": "Base", "description": "", "pack": {"name": "Base.basalt", "size": len(base),
                                                                   "sha256": hashlib.sha256(base).hexdigest()},
                     "source": serve("j/base", "Base.basalt", base), "needs": {"gpus": 2, "ram_gib": 90},
                     "settings": {"gpu": "0,1"}, "licenses": ["apache-2.0"]},
        }
        # built from a checkpoint and a drafter folder (two README.md: one name in two folders)
        pack = converter_pack([(n, ck[n]) for n in sorted(ck)] + [(n, dr[n]) for n in sorted(dr)], "Built NVFP4")
        self.catalog["built"] = {
            "label": "Built", "description": "", "pack": {"name": "Built.basalt", "size": len(pack),
                                                         "sha256": hashlib.sha256(pack).hexdigest()},
            "build": {"sources": [{**serve("r/ck", n, b), "dir": "checkpoint"} for n, b in ck.items()]
                                 + [{**serve("z/dr", n, b), "dir": "drafter"} for n, b in dr.items()],
                      "steps": [{"what": "pack", "args": ["--checkpoint", "{src:checkpoint}", "--drafter", "{src:drafter}",
                                                          "--out", "{pack}", "--name", "Built NVFP4"]}]},
            "needs": {"gpus": 1, "ram_gib": 0}, "settings": {"gpu": "0"}, "licenses": ["apache-2.0"]}
        # built in two steps from GGUF parts (one renamed) and a pack of another model it uses
        two = converter_pack([("p-00001.gguf", gg["p-00001.gguf"]), ("Base.basalt", base)], "Two", drafter=dspark)
        self.catalog["two"] = {
            "label": "Two", "description": "", "pack": {"name": "Two.basalt", "size": len(two), "sha256": hashlib.sha256(two).hexdigest()},
            "build": {"sources": [{**serve("i/gg", "IQ/p-00001.gguf", gg["p-00001.gguf"]), "dir": "gguf", "name": "p-00001.gguf"},
                                  {**serve("i/gg", "p-00002.gguf", gg["p-00002.gguf"]), "dir": "gguf"},
                                  {**serve("u/ds", "dspark.gguf", dspark), "dir": "drafter"}],
                      "uses": ["base"],
                      "steps": [{"what": "pack", "args": ["--gguf", "{src:gguf/p-00001.gguf}", "--sections-from", "{pack:base}",
                                                          "--out", "{pack}", "--name", "Two"]},
                                {"what": "drafter", "args": ["--dspark", "{src:drafter/dspark.gguf}", "--into", "{pack}",
                                                             "--undo-dir", "{undo}"]}]},
            "needs": {"gpus": 2, "ram_gib": 90}, "settings": {"gpu": "0,1"}, "licenses": ["mit"]}
        # (v0.14) neither the cards nor the disk of the machine that runs the tests: a model that asks for two cards is not added on one that
        # shows fewer, and an install wants 8 GB free
        self.patches = [mock.patch.object(C, "MODELS", self.catalog), mock.patch.object(C, "HF", self.base + "/{repo}/{rev}/{path}"),
                        mock.patch("serve.images_install.CHUNK", 16384), mock.patch.object(M, "_machine", self.NOT_READ),
                        mock.patch("serve.models_install.shutil.disk_usage", return_value=Usage(1 << 40, 0, 1 << 39))]
        for p in self.patches:
            p.start()
            self.addCleanup(p.stop)
        self.folder_obj = M.ModelsFolder(str(self.folder), self.root, python=sys.executable)
        self.added, self.states_when_added = [], []

        def added(model):                 # the router's add: the job says "adding" then, "done" only once it returns
            self.states_when_added.append((self.folder_obj.installer.view() or {}).get("state"))
            self.added.append(model)
        self.folder_obj.on_installed = added

    def wait(self, timeout: float = 30.0) -> dict:
        t = time.time() + timeout
        while self.folder_obj.installer.running() and time.time() < t:
            time.sleep(0.02)
        self.assertFalse(self.folder_obj.installer.running(), "the install did not end")
        return self.folder_obj.installer.view()

    def test_ready_pack(self):
        st = self.folder_obj.state()
        row = next(r for r in st["models"] if r["id"] == "ready")
        self.assertEqual((row["state"], row["install"]["files"], row["install"]["download"]), ("absent", 1, 700_000))
        self.folder_obj.install("ready", True)
        j = self.wait()
        self.assertEqual((j["state"], j["error"], j["stages"]), ("done", None, ["download"]))
        p = self.folder / "Ready.basalt"
        self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(), self.catalog["ready"]["pack"]["sha256"])
        self.assertEqual(self.added, ["ready"])
        self.assertEqual(self.states_when_added, ["adding"])
        self.assertFalse((self.folder / ".install").exists())
        self.assertEqual(self.folder_obj.present(), ["ready"])
        row = next(r for r in self.folder_obj.state()["models"] if r["id"] == "ready")
        self.assertEqual(row["state"], "installed")                 # in the folder; "served" once the server adds it

    def test_licenses_and_refusals(self):
        with self.assertRaisesRegex(ValueError, "Accept the licenses"):
            self.folder_obj.install("ready", None)
        with self.assertRaisesRegex(ValueError, "unknown model"):
            self.folder_obj.install("nope", True)
        self.folder.mkdir(parents=True)
        (self.folder / "Ready.basalt").write_bytes(b"another file")
        row = next(r for r in self.folder_obj.state()["models"] if r["id"] == "ready")
        self.assertIn("Another file named Ready.basalt", row["install"]["blocked"])
        with self.assertRaisesRegex(ValueError, "Another file named"):
            self.folder_obj.install("ready", True)

    def test_disk_room(self):
        with mock.patch("serve.models_install.shutil.disk_usage", return_value=Usage(1 << 40, 0, 4 << 30)):
            plan = self.folder_obj.installer.plan("built")
        self.assertRegex(plan["blocked"], r"^It needs [\d.]+ GB free on this disk; 4\.0 GB are free\.$")
        self.assertEqual(plan["disk"], sum(e["size"] for e in self.catalog["built"]["build"]["sources"])
                         + self.catalog["built"]["pack"]["size"])

    def test_built_pack(self):
        self.folder_obj.install("built", True)
        j = self.wait()
        self.assertEqual((j["state"], j["error"]), ("done", None), j)
        self.assertEqual(j["stages"], ["download", "build", "check"])
        p = self.folder / "Built.basalt"
        self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(), self.catalog["built"]["pack"]["sha256"])
        self.assertFalse((self.folder / ".install").exists())       # the sources, the log, the parts: gone
        self.assertEqual(self.added, ["built"])

    def test_a_folder_outside_the_code_page(self):
        """Windows' Python writes a file or a pipe in the machine's code page. The converter's last line names the pack: in a
        folder with a character that page lacks it ended there with an error, the pack whole, and the pack was removed."""
        self.folder = self.tmp / "mod\u00e8les \u6a21\u578b"
        self.folder_obj = M.ModelsFolder(str(self.folder), self.root, python=sys.executable)
        with mock.patch.dict(os.environ, {"PYTHONIOENCODING": "cp1252", "PYTHONUTF8": "0"}):       # what Windows' Python does by itself
            self.folder_obj.install("built", True)
            j = self.wait()
        self.assertEqual((j["state"], j["error"]), ("done", None), j)
        p = self.folder / "Built.basalt"
        self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(), self.catalog["built"]["pack"]["sha256"])

    def test_two_steps_and_a_pack_it_uses(self):
        plan = self.folder_obj.installer.plan("two")
        self.assertEqual([u["model"] for u in plan["uses"]], ["base"])
        self.assertEqual(plan["files"], 4)                          # the Base pack, two parts, the drafter
        self.folder_obj.install("two", True)
        j = self.wait()
        self.assertEqual((j["state"], j["error"]), ("done", None), j)
        self.assertEqual(self.added, ["base", "two"])                # the pack it uses is served first, as a model
        self.assertEqual(hashlib.sha256((self.folder / "Two.basalt").read_bytes()).hexdigest(),
                         self.catalog["two"]["pack"]["sha256"])
        self.assertTrue((self.folder / "Base.basalt").is_file())
        self.assertFalse((self.folder / ".install").exists())

    def df2(self, drafter: dict) -> bytes:
        """(v0.16) The Qwen4 with DFlash 2's recipe: the pack of the model it uses copied whole, then convert.py --drafter DIR --into
        the copy (the base pack itself never changes). Returns the base pack's bytes."""
        base = blob(500_000, 2)
        h = hashlib.sha256()
        for n in sorted(drafter):
            h.update(n.encode() + b"\0" + drafter[n])
        pack = base + b"drafter:" + h.digest()
        self.catalog["df2"] = {
            "label": "DF2", "description": "", "pack": {"name": "DF2.basalt", "size": len(pack), "sha256": hashlib.sha256(pack).hexdigest()},
            "build": {"sources": [{**self.served("r/df2", n, b), "dir": "dflash2"} for n, b in drafter.items()],
                      "uses": ["base"],
                      "steps": [{"what": "copy", "args": ["{pack:base}", "{pack}"]},
                                {"what": "drafter", "args": ["--drafter", "{src:dflash2}", "--into", "{pack}", "--undo-dir", "{undo}"]}]},
            "needs": {"gpus": 1, "ram_gib": 0}, "settings": {"gpu": "0", "drafter": "dflash2"}, "licenses": ["apache-2.0"]}
        return base

    def served(self, repo, path, data):
        Files.data[f"{repo}/{'1' * 40}/{path}"] = data
        return {"repo": repo, "rev": "1" * 40, "path": path, "size": len(data), "sha256": hashlib.sha256(data).hexdigest()}

    def test_a_copy_of_a_pack_it_uses_then_its_drafter(self):
        base = self.df2({"config.json": blob(700, 21), "model.safetensors": blob(120_000, 22), "README.md": blob(300, 23)})
        plan = self.folder_obj.installer.plan("df2")
        self.assertEqual(([u["model"] for u in plan["uses"]], plan["files"], plan["steps"]), (["base"], 4, 6))
        self.assertEqual(plan["disk"], len(base) + 121_000 + self.catalog["df2"]["pack"]["size"])     # the copy counts
        self.folder_obj.install("df2", True)
        j = self.wait()
        self.assertEqual((j["state"], j["error"]), ("done", None), j)
        self.assertEqual(self.added, ["base", "df2"])
        self.assertEqual(hashlib.sha256((self.folder / "DF2.basalt").read_bytes()).hexdigest(), self.catalog["df2"]["pack"]["sha256"])
        self.assertEqual((self.folder / "Base.basalt").read_bytes(), base)              # the pack it was copied from, as it was
        self.assertFalse((self.folder / ".install").exists())

    def test_a_drafter_that_fails_leaves_the_pack_it_uses(self):
        base = self.df2({"config.json": blob(700, 21), "FAIL.safetensors": blob(1000, 24)})
        self.folder_obj.install("df2", True)
        j = self.wait()
        self.assertEqual(j["state"], "failed", j)
        self.assertIn("The converter stopped (exit code 3)", j["error"])
        self.assertEqual((self.folder / "Base.basalt").read_bytes(), base)
        self.assertFalse((self.folder / "DF2.basalt").exists())

    def test_a_stop_during_the_copy_removes_it(self):
        base = self.df2({"config.json": blob(700, 21), "model.safetensors": blob(1000, 22)})
        self.folder_obj.install("base", True)
        self.wait()
        seen = threading.Event()
        real = M.PackInstaller._copy_piece

        def slow(installer, a, b):                       # the copy's pieces, one at a time: the stop comes after the first
            n = real(a, b)
            seen.set()
            time.sleep(0.05)
            return n
        with mock.patch.object(M, "COPY_CHUNK", 50_000), mock.patch.object(M.PackInstaller, "_copy_piece", slow):
            self.folder_obj.install("df2", True)
            self.assertTrue(seen.wait(10))
            self.folder_obj.cancel()
            j = self.wait()
        self.assertEqual(j["state"], "cancelled", j)
        self.assertEqual((self.folder / "Base.basalt").read_bytes(), base)
        self.assertEqual([f.name for f in self.folder.iterdir() if f.name.startswith("DF2")], [])

    def plus(self) -> bytes:
        """(Lapilli) A model built from three parts of one newer remote pack (its header, experts and meta, as B+ takes
        them) and the pack of another model it uses; returns the newer pack's bytes."""
        newer = blob(400_000, 11)
        Files.data[f"j/newer/{'1' * 40}/Newer.basalt"] = newer
        parts = [("header.bin", 0, 65536), ("experts.section", 100_000, 250_000), ("meta.section", 360_000, 40_000)]
        pack = converter_pack([(n, newer[o:o + k]) for n, o, k in sorted(parts)] + [("Base.basalt", blob(500_000, 2))], "")
        self.catalog["plus"] = {
            "label": "Plus", "description": "", "pack": {"name": "Plus.basalt", "size": len(pack),
                                                        "sha256": hashlib.sha256(pack).hexdigest()},
            "build": {"sources": [{"repo": "j/newer", "rev": "1" * 40, "path": "Newer.basalt", "offset": o, "size": k,
                                   "sha256": hashlib.sha256(newer[o:o + k]).hexdigest(), "dir": "gptq", "name": n}
                                  for n, o, k in parts],
                      "uses": ["base"],
                      "steps": [{"what": "pack", "args": ["--sections-from", "{pack:base}", "--experts-from", "{src:gptq}",
                                                          "--out", "{pack}"]}]},
            "needs": {"gpus": 1, "ram_gib": 0}, "settings": {"gpu": "0"}, "licenses": ["apache-2.0"]}
        return newer

    def test_parts_of_a_newer_pack_and_a_pack_it_uses(self):
        self.plus()
        plan = self.folder_obj.installer.plan("plus")
        self.assertEqual((plan["files"], plan["download"]), (4, 500_000 + 65536 + 250_000 + 40_000))   # the parts, not the file
        self.folder_obj.install("plus", True)
        j = self.wait()
        self.assertEqual((j["state"], j["error"]), ("done", None), j)
        self.assertEqual(self.added, ["base", "plus"])
        self.assertEqual(hashlib.sha256((self.folder / "Plus.basalt").read_bytes()).hexdigest(),
                         self.catalog["plus"]["pack"]["sha256"])
        asked = [r for k, r in Files.seen if k.startswith("j/newer/")]
        self.assertEqual(asked, ["bytes=0-65535", "bytes=100000-349999", "bytes=360000-399999"])
        self.assertFalse((self.folder / ".install").exists())

    def test_a_part_resumes_where_it_stopped(self):
        self.plus()
        (self.folder / ".install").mkdir(parents=True)
        (self.folder / "Base.basalt").write_bytes(blob(500_000, 2))   # the pack it uses, already here
        Files.slow = 0.002
        self.folder_obj.install("plus", True)
        part = self.folder / ".install" / "plus" / "gptq" / "experts.section.part"
        t = time.time() + 10
        while time.time() < t and (part.stat().st_size if part.exists() else 0) < 60_000:
            time.sleep(0.01)
        self.folder_obj.cancel()
        self.assertEqual(self.wait()["state"], "cancelled")
        kept = part.stat().st_size
        self.assertGreater(kept, 0)
        Files.slow, Files.seen = 0.0, []
        self.folder_obj.install("plus", True)
        j = self.wait()
        self.assertEqual((j["state"], j["error"]), ("done", None), j)
        asked = [r for k, r in Files.seen if k.startswith("j/newer/")]
        self.assertIn(f"bytes={100_000 + kept}-349999", asked)        # from where it stopped, to the part's end
        self.assertEqual(hashlib.sha256((self.folder / "Plus.basalt").read_bytes()).hexdigest(),
                         self.catalog["plus"]["pack"]["sha256"])

    def test_a_server_that_sends_the_whole_file_is_refused(self):
        self.plus()
        Files.whole.add(f"j/newer/{'1' * 40}/Newer.basalt")
        self.folder_obj.install("plus", True)
        j = self.wait()
        self.assertEqual(j["state"], "failed")
        self.assertIn("header.bin: the server sent the whole file, not the part asked for.", j["error"])
        self.assertFalse((self.folder / "Plus.basalt").exists())

    def test_converter_failure(self):
        self.catalog["built"]["build"]["sources"][0] = {**self.catalog["built"]["build"]["sources"][0], "name": "FAIL.json"}
        self.folder_obj.install("built", True)
        j = self.wait()
        self.assertEqual(j["state"], "failed")
        self.assertIn("The converter stopped (exit code 3): error: a source the stand-in refuses", j["error"])
        self.assertFalse((self.folder / "Built.basalt").exists())
        kept = self.folder_obj.installer.kept()
        self.assertEqual([k["model"] for k in kept], ["built"])     # the sources stay for a resume
        self.folder_obj.clear("built")
        self.assertEqual(self.folder_obj.installer.kept(), [])
        self.assertFalse((self.folder / ".install").exists())

    def test_another_pack_than_the_measured_one(self):
        self.catalog["built"]["pack"] = {**self.catalog["built"]["pack"], "sha256": "0" * 64}
        self.folder_obj.install("built", True)
        j = self.wait()
        self.assertEqual(j["state"], "failed")
        self.assertIn("not the one measured", j["error"])
        self.assertFalse((self.folder / "Built.basalt").exists())
        self.assertEqual(self.added, [])

    def test_cancel_then_resume(self):
        Files.slow = 0.002
        self.folder_obj.install("built", True)
        t = time.time() + 10
        while time.time() < t and (self.folder_obj.installer.view() or {}).get("step", 0) < 3:
            time.sleep(0.01)
        self.folder_obj.cancel()
        j = self.wait()
        self.assertEqual(j["state"], "cancelled")
        kept = self.folder_obj.installer.kept()
        self.assertTrue(kept and kept[0]["model"] == "built" and kept[0]["bytes"] > 0)
        Files.slow, Files.seen = 0.0, []
        plan = self.folder_obj.installer.plan("built")
        self.assertGreater(plan["kept"], 0)                         # what is there counts against the room needed
        self.folder_obj.install("built", True)
        j = self.wait()
        self.assertEqual((j["state"], j["error"]), ("done", None), j)
        self.assertEqual(self.folder_obj.installer.job["_checked"], plan["kept"])   # the check of what was kept: one bar, to its end
        fetched = [k for k, _ in Files.seen]
        self.assertNotIn(f"r/ck/{'1' * 40}/config.json", fetched)   # a finished source is not downloaded again

    def test_stop_keeps_the_part_of_a_pack(self):
        """A pack of 159 GB stopped at 140 must not start again from nothing: Stop keeps its part, the resume asks the rest."""
        Files.slow = 0.003
        self.folder_obj.install("ready", True)
        t = time.time() + 10
        while time.time() < t and (self.folder_obj.installer.view() or {}).get("done", 0) < 100_000:
            time.sleep(0.01)
        self.folder_obj.cancel()
        j = self.wait()
        self.assertEqual(j["state"], "cancelled")
        part = self.folder / ".install" / "Ready.basalt.part"
        self.assertTrue(part.is_file() and part.stat().st_size > 0)
        kept = self.folder_obj.installer.kept()
        self.assertEqual([(k["model"], k["bytes"]) for k in kept], [("ready", part.stat().st_size)])
        plan = self.folder_obj.installer.plan("ready")
        self.assertEqual(plan["kept"], part.stat().st_size)          # the card's "Already here"
        n = part.stat().st_size
        Files.slow, Files.seen = 0.0, []
        self.folder_obj.install("ready", True)
        j = self.wait()
        self.assertEqual((j["state"], j["error"]), ("done", None), j)
        self.assertIn((f"j/ready/{'1' * 40}/Ready.basalt", f"bytes={n}-"), Files.seen)     # the rest, not the whole
        self.assertEqual(hashlib.sha256((self.folder / "Ready.basalt").read_bytes()).hexdigest(), self.catalog["ready"]["pack"]["sha256"])
        self.assertEqual(self.folder_obj.installer.kept(), [])

    def slow_build(self, more: str = ""):
        """The built model, its converter slow (half its pack, a pause, the rest), its expected pack rewritten to match; `more`
        ends its name."""
        b = self.catalog["built"]["build"]["steps"][0]["args"]
        b[b.index("--name") + 1] = "Built SLOW" + more
        ck = {e["path"]: Files.data[f"r/ck/{'1' * 40}/{e['path']}"] for e in self.catalog["built"]["build"]["sources"] if e["dir"] == "checkpoint"}
        dr = {e["path"]: Files.data[f"z/dr/{'1' * 40}/{e['path']}"] for e in self.catalog["built"]["build"]["sources"] if e["dir"] == "drafter"}
        pack = converter_pack([(n, ck[n]) for n in sorted(ck)] + [(n, dr[n]) for n in sorted(dr)], "Built SLOW" + more)
        self.catalog["built"]["pack"] = {"name": "Built.basalt", "size": len(pack), "sha256": hashlib.sha256(pack).hexdigest()}

    def test_build_progress_reads_the_partial_pack(self):
        """The converter writes a new pack under another name until it is whole: the card's bar reads that file's size while
        it grows, whichever of the converter's two ways names it."""
        for more in ("", " GRAFT"):
            with self.subTest(more=more):
                self.slow_build(more)
                self.folder_obj.install("built", True)
                seen, t = [], time.time() + 20
                while time.time() < t and self.folder_obj.installer.running():
                    j = self.folder_obj.installer.view() or {}
                    if j.get("state") == "building" and j.get("build"):
                        seen.append(j["build"]["done"])
                    time.sleep(0.05)
                j = self.wait()
                self.assertEqual((j["state"], j["error"]), ("done", None), j)
                total = self.catalog["built"]["pack"]["size"]
                self.assertTrue(any(0 < n < total for n in seen), seen[-5:])   # a size between nothing and the whole pack
                self.folder_obj.remove("built")

    def test_the_build_says_its_speed_and_time_left(self):
        """Under the bar during a build: its speed and the time left, measured on the pack as it grows. The catalog's fixed
        minutes said "about 11 min in all" while the DeepSeek Coder's build took 77 on a hard disk."""
        self.slow_build()
        self.assertNotIn("minutes", self.folder_obj.installer.plan("built"))
        with mock.patch.object(M, "PACE_FIRST", 0.1), mock.patch.object(M, "PACE", 0.5):   # a minute, as 0.5 s
            self.folder_obj.install("built", True)
            seen, t = [], time.time() + 20
            while time.time() < t and self.folder_obj.installer.running():
                j = self.folder_obj.installer.view() or {}
                if j.get("state") == "building" and j.get("build"):
                    seen.append(j["build"])
                time.sleep(0.05)
            j = self.wait()
        self.assertEqual((j["state"], j["error"]), ("done", None), j)
        self.assertTrue(seen and all("minutes" not in b for b in seen), seen[-3:])
        measured = [b for b in seen if b["speed"] and b["left_s"] is not None]
        self.assertTrue(measured, seen[-3:])                         # the stand-in writes its pack in ten pieces, over 1.5 s
        total = self.catalog["built"]["pack"]["size"]
        for b in measured:                                           # one reading: its size, its speed, its time left
            self.assertAlmostEqual(b["left_s"], (total - b["done"]) / b["speed"], places=6)

    def test_what_an_earlier_install_left_is_checked_as_one(self):
        """A resume hashes what an earlier install left, file after file: one bar over all of it, one speed and one time
        left (the DeepSeek Coder's kept sources: 191.7 GB in 8 files, 27 min on a hard disk); the pack just built, alone."""
        inst = self.folder_obj.installer
        a, b = self.tmp / "a.bin", self.tmp / "b.bin"
        a.write_bytes(blob(300_000, 11))
        b.write_bytes(blob(200_000, 12))
        inst.job = {"state": "downloading", "check": None, "_kept": 500_000, "_checked": 0, "_pace": None}
        calls, ends = [], []

        def note(pace, done, total, now=None):                       # what Pace measures, fixed: the plumbing alone
            calls.append((done, total))
            return 2e6, (total - done) / 2e6
        real_set = inst._set

        def spy(**kw):                                               # the check as it stands when it ends
            if "check" in kw and kw["check"] is None:
                ends.append({**inst.job["check"], "state": inst.job["state"]})
            real_set(**kw)
        with mock.patch.object(M.Pace, "note", note), mock.patch.object(inst, "_set", spy):
            self.assertEqual(inst._hash(a), hashlib.sha256(a.read_bytes()).hexdigest())
            inst._hash(b)
            inst._hash(a, state="verifying")
        self.assertEqual(ends, [
            {"state": "checking", "done": 300_000, "total": 500_000, "speed": 2e6, "left_s": 0.1},
            {"state": "checking", "done": 500_000, "total": 500_000, "speed": 2e6, "left_s": 0.0},
            {"state": "verifying", "done": 300_000, "total": 300_000, "speed": 2e6, "left_s": 0.0}])
        checking = [d for d, t in calls if t == 500_000]
        self.assertEqual(checking, sorted(checking))                 # the second file goes on from the first
        self.assertIn(300_000, checking)
        self.assertEqual(inst.job["_checked"], 500_000)

    def test_stop_during_the_build_removes_the_partial_pack(self):
        work = self.folder / ".install" / "built"

        def parts():
            return [p.name for p in work.glob("*") if p.name.endswith(".partial")]
        for more in ("", " GRAFT"):
            with self.subTest(more=more):
                self.slow_build(more)
                self.folder_obj.install("built", True)
                t = time.time() + 20
                while time.time() < t and not parts():
                    time.sleep(0.02)
                self.assertEqual(len(parts()), 1, "the converter never wrote its partial pack")
                self.folder_obj.cancel()
                j = self.wait()
                self.assertEqual(j["state"], "cancelled")
                self.assertEqual(parts(), [])                        # as big as the pack: never left behind
                self.assertFalse((work / "Built.basalt").exists())
                self.assertTrue((work / "checkpoint").is_dir())      # its sources stay for a resume

    def test_a_build_removes_what_a_killed_one_left(self):
        """(Lapilli) The server or the machine stopped during a build: the converter's file, up to the pack's size, stayed
        for good, and every try added one."""
        work = self.folder / ".install" / "built"
        work.mkdir(parents=True)
        for name in (".Built.basalt.0123abcd.partial", ".Built.basalt.89ef4567.partial", "Built.basalt.partial", "Built.basalt"):
            (work / name).write_bytes(b"old" * 100)
        (work / ".Other.basalt.0123abcd.partial").write_bytes(b"another pack's")
        self.folder_obj.installer._drop(work / "Built.basalt")
        self.assertEqual([p.name for p in work.iterdir()], [".Other.basalt.0123abcd.partial"])

    SMI = [{"index": 0, "uuid": "GPU-aaaa-1", "name": "Tesla V100-SXM2-32GB", "mib": 32768},
           {"index": 1, "uuid": "GPU-bbbb-2", "name": "Tesla V100-SXM2-32GB", "mib": 32768}]
    ONE_SEEN = {"gpus": [SMI[1]], "known": True, "ram_total": 96 << 30}       # CUDA_VISIBLE_DEVICES=1
    NOT_READ = {"gpus": [], "known": False, "ram_total": None}

    def test_machine_fit(self):
        two_cards = {"gpus": self.SMI, "known": True, "ram_total": 96 << 30}
        one_card = {**two_cards, "gpus": [self.SMI[0]], "ram_total": 64 << 30}
        self.assertIsNone(M.fits(self.catalog["base"], two_cards))
        self.assertEqual(M.fits(self.catalog["base"], one_card),
                         "It was measured on two 32 GB V100s; this server sees one such card.")
        self.assertEqual(M.fits(self.catalog["base"], {**two_cards, "ram_total": 64 << 30}),
                         "It needs 96 GB of RAM; this machine has 64 GB.")
        self.assertIsNone(M.fits(self.catalog["ready"], one_card))
        self.assertIsNone(M.fits(self.catalog["base"], self.NOT_READ))                     # nothing read: nothing said

    def test_the_cards_the_engine_sees(self):
        """CUDA_VISIBLE_DEVICES read as the engine reads it (src/program/gpu_select.cpp, visible_gpus)."""
        def seen(env):
            return [g["index"] for g in M.visible_cards(self.SMI, env)]
        self.assertEqual(seen(None), [0, 1])
        self.assertEqual(seen("0"), [0])
        self.assertEqual(seen(" 1 , 0"), [1, 0])                   # its order, each entry trimmed
        self.assertEqual(seen("GPU-bbbb"), [1])                    # the start of a UUID
        self.assertEqual(seen("1,-1,0"), [1])                      # up to "-1"
        self.assertEqual(seen("0,,1"), [0])                        # or up to an empty entry
        self.assertEqual(seen(""), [])
        self.assertEqual(seen("0,7"), [0, None])                   # an entry naming no card counts, without its memory
        self.assertEqual(M.visible_cards(self.SMI, "0,7")[1]["mib"], 0)

    def test_machine_reads_nvidia_smi_through_cuda_visible_devices(self):
        out = "0, GPU-aaaa-1, Tesla V100-SXM2-32GB, 32768\n1, GPU-bbbb-2, Tesla V100-SXM2-32GB, 32768\n"
        run = mock.Mock(return_value=mock.Mock(stdout=out, returncode=0))
        for env, cards in ((None, [0, 1]), ("1", [1])):
            with self.subTest(env=env), mock.patch.object(M, "_machine", None), mock.patch.object(M.subprocess, "run", run), \
                    mock.patch.dict(os.environ, {} if env is None else {"CUDA_VISIBLE_DEVICES": env}):
                if env is None:
                    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
                m = M.machine()
                self.assertEqual(([g["index"] for g in m["gpus"]], m["known"]), (cards, True))
                self.assertEqual(run.call_args[0][0][1], "--query-gpu=index,uuid,name,memory.total")
        with mock.patch.object(M, "_machine", None), mock.patch.object(M.subprocess, "run", side_effect=OSError("no nvidia-smi")):
            self.assertEqual((M.machine()["gpus"], M.machine()["known"]), ([], False))

    def test_short_of_cards(self):
        self.assertEqual(M.short_of_cards(self.catalog["base"], self.ONE_SEEN), "it was measured on two cards; this server sees one")
        self.assertEqual(M.short_of_cards(self.catalog["base"], {**self.ONE_SEEN, "gpus": []}),
                         "it was measured on two cards; this server sees none")
        self.assertIsNone(M.short_of_cards(self.catalog["ready"], self.ONE_SEEN))
        self.assertIsNone(M.short_of_cards(self.catalog["base"], {**self.ONE_SEEN, "gpus": self.SMI}))
        self.assertIsNone(M.short_of_cards(self.catalog["base"], self.NOT_READ))             # the engine judges

    def test_a_download_the_server_cannot_run_is_not_added(self):
        """(ModelsFolder._done) as at start: a pack whose settings name two cards, downloaded on a server that sees one, stays
        in the folder with that reason; the router is never asked."""
        with mock.patch.object(M, "_machine", self.ONE_SEEN):
            self.folder_obj.install("base", True)
            j = self.wait()
            self.assertEqual((j["state"], self.added), ("done", []))
            row = next(r for r in self.folder_obj.state()["models"] if r["id"] == "base")
            self.assertEqual((row["state"], row["unavailable"]), ("installed", "it was measured on two cards; this server sees one"))

    def test_remove_a_pack_of_the_folder(self):
        """(ModelsFolder.remove) About > Models' "Remove": a catalog pack of the model folder goes from the disk; its row is
        then absent, and Download brings it back."""
        self.folder.mkdir(parents=True)
        pack = self.folder / "Ready.basalt"
        pack.write_bytes(b"x" * self.catalog["ready"]["pack"]["size"])
        rows = {r["id"]: r for r in self.folder_obj.state()["models"]}
        self.assertEqual((rows["ready"]["state"], rows["ready"]["removable"], rows["ready"]["remove_why"]), ("installed", True, None))
        self.assertEqual((rows["base"]["state"], rows["base"]["removable"], rows["base"]["remove_why"]), ("absent", False, None))
        out = self.folder_obj.remove("ready")
        self.assertEqual(out, {"removed": "ready", "label": "Ready", "freed": self.catalog["ready"]["pack"]["size"]})
        self.assertFalse(pack.exists())
        rows = {r["id"]: r for r in self.folder_obj.state()["models"]}
        self.assertEqual((rows["ready"]["state"], rows["ready"]["removable"]), ("absent", False))

    def test_remove_refusals(self):
        """What the page never deletes: a model it does not know, a pack not in the folder, one the config names, a link at
        the pack's name out of the folder, anything while a download runs."""
        self.folder.mkdir(parents=True)
        pack = self.folder / "Ready.basalt"
        pack.write_bytes(b"x" * self.catalog["ready"]["pack"]["size"])
        with self.assertRaisesRegex(ValueError, "Unknown model"):
            self.folder_obj.remove("nope")
        with self.assertRaisesRegex(ValueError, "not in the model folder"):
            self.folder_obj.remove("base")
        self.folder_obj.configured["ready"] = "my-ready"
        rows = {r["id"]: r for r in self.folder_obj.state()["models"]}
        self.assertEqual((rows["ready"]["removable"], rows["ready"]["remove_why"]), (False, None))     # no Remove on the page
        with self.assertRaisesRegex(ValueError, "config names it"):
            self.folder_obj.remove("ready")
        self.folder_obj.configured.clear()
        # a link at the pack's name, out of the folder: refused, and neither the link nor its target goes
        elsewhere = self.tmp / "elsewhere"
        elsewhere.mkdir()
        target = elsewhere / "Ready.basalt"
        pack.replace(target)
        pack.symlink_to(target)
        with self.assertRaisesRegex(ValueError, "a link out of the model folder"):
            self.folder_obj.remove("ready")
        self.assertTrue(pack.is_symlink() and target.exists())
        pack.unlink()
        target.replace(pack)
        with mock.patch.object(self.folder_obj.installer, "running", return_value=True):
            row = next(r for r in self.folder_obj.state()["models"] if r["id"] == "ready")
            self.assertEqual((row["removable"], row["remove_why"]), (False, "a download is running: wait for it to end"))
            with self.assertRaisesRegex(ValueError, "download is running"):
                self.folder_obj.remove("ready")
        self.assertTrue(pack.exists())

    def test_remove_asks_the_router_first(self):
        """A pack the router serves: the router lets go of it before the file goes; when it refuses (here the model in
        service), the file stays and the model stays served."""
        self.folder.mkdir(parents=True)
        pack = self.folder / "Ready.basalt"
        pack.write_bytes(b"x" * self.catalog["ready"]["pack"]["size"])
        self.folder_obj.served["ready"] = "ready"
        asked = []

        def refuse(model):
            asked.append(model)
            raise M.InstallError("ready is the model in service: switch to another model, or unload it, first.")
        self.folder_obj.on_removed = refuse
        with self.assertRaisesRegex(ValueError, "model in service"):
            self.folder_obj.remove("ready")
        self.assertEqual((asked, pack.exists(), self.folder_obj.served), (["ready"], True, {"ready": "ready"}))
        self.folder_obj.on_removed = asked.append
        self.assertEqual(self.folder_obj.remove("ready")["removed"], "ready")
        self.assertEqual((asked, pack.exists(), self.folder_obj.served), (["ready", "ready"], False, {}))

    def test_the_catalog_number_changes(self):
        """(ModelsFolder.rev, in /metrics as models_rev) it changes when a download starts, ends, is stopped or its files
        cleared, and when a pack is removed: every page open on About reads the catalog again then; never with the progress."""
        seen = [self.folder_obj.rev]

        def changed():
            self.assertNotEqual(self.folder_obj.rev, seen[-1])
            seen.append(self.folder_obj.rev)
        self.folder_obj.install("ready", True)
        changed()
        self.wait()
        changed()                                                   # the end (the model added)
        self.assertEqual(self.folder_obj.remove("ready")["removed"], "ready")
        changed()
        Files.slow = 0.002
        self.folder_obj.install("built", True)
        changed()
        t = time.time() + 10
        while time.time() < t and (self.folder_obj.installer.view() or {}).get("step", 0) < 2:
            time.sleep(0.01)
        during = self.folder_obj.rev
        time.sleep(0.2)
        self.assertEqual(self.folder_obj.rev, during)               # the progress alone: no change
        self.folder_obj.cancel()
        self.wait()
        changed()
        self.folder_obj.clear("built")
        changed()
        self.assertEqual(len(set(seen)), len(seen))

    def test_remove_through_the_route(self):
        """POST /api/models/remove through the server (serve.handler) and serve.server.remove_from_router: from the server's
        own page only; the model in service is refused and keeps its file; else the router lets go of the model, its totals
        file is free again, then its file goes; a second time the server says why not."""
        from serve.engine.mock import MockEngine
        from serve.frontend import ChatTemplate
        from serve.handler import serve
        from serve.router import Router
        from serve.server import remove_from_router
        from serve.service import Service
        from serve.util.text import ByteTokenizer
        tok = ByteTokenizer()
        tpl = ChatTemplate.from_file(ROOT / "serve/chat_template.jinja")
        svcs = [Service(MockEngine(tok, ["Hello."], max_context=4096), tok, tpl, model_name=n) for n in ("main", "ready")]
        router = Router(svcs)
        router.models_folder = self.folder_obj
        svcs[1].totals_path = str(self.tmp / "totals-ready.json")
        owners = {svcs[1].totals_path: "ready"}
        self.folder_obj.on_removed = lambda model: remove_from_router(router, self.folder_obj, model, owners)
        self.folder.mkdir(parents=True)
        pack = self.folder / "Ready.basalt"
        pack.write_bytes(blob(700_000, 1))
        self.folder_obj.served["ready"] = "ready"
        httpd = serve(router, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"

        def post(body, origin=None):
            h = {"Content-Type": "application/json", **({"Origin": origin} if origin else {})}
            r = urllib.request.Request(base + "/api/models/remove", data=json.dumps(body).encode(), headers=h)
            try:
                with urllib.request.urlopen(r, timeout=30) as resp:
                    return resp.status, json.loads(resp.read())
            except urllib.error.HTTPError as e:
                with e:
                    return e.code, json.loads(e.read())

        def rows():
            with urllib.request.urlopen(base + "/api/models", timeout=30) as resp:
                return {r["id"]: r for r in json.loads(resp.read())["models"]}

        self.assertEqual(post({"model": "ready"}, "http://evil.example")[0], 403)
        self.assertTrue(pack.exists())
        router.current = svcs[1]
        code, body = post({"model": "ready"})
        self.assertEqual((code, body["error"]["message"]), (400, "ready is the model in service: switch to another model, or unload it, first."))
        self.assertTrue(pack.exists())
        router.current = None
        r = rows()["ready"]
        self.assertEqual((r["state"], r["name"], r["removable"], r["remove_why"]), ("served", "ready", True, None))
        with urllib.request.urlopen(base + "/metrics", timeout=30) as resp:
            rev = json.loads(resp.read())["models_rev"]
        code, body = post({"model": "ready"})
        self.assertEqual((code, body), (200, {"removed": "ready", "label": "Ready", "freed": 700_000}))
        with urllib.request.urlopen(base + "/metrics", timeout=30) as resp:
            self.assertNotEqual(json.loads(resp.read())["models_rev"], rev)     # every page open on About reads it again
        self.assertFalse(pack.exists())
        self.assertEqual(([s.model for s in router.services], self.folder_obj.served, owners), (["main"], {}, {}))
        code, body = post({"model": "ready"})
        self.assertEqual((code, body["error"]["message"]), (400, "It is not in the model folder."))
        r = rows()["ready"]
        self.assertEqual((r["state"], r["removable"], r["remove_why"]), ("absent", False, None))

    def test_served_and_configured(self):
        self.folder.mkdir(parents=True)
        (self.folder / "Ready.basalt").write_bytes(b"x" * self.catalog["ready"]["pack"]["size"])
        self.assertEqual(self.folder_obj.match(str(self.folder / "Ready.basalt")), "ready")
        self.assertIsNone(self.folder_obj.match(str(self.folder / "Other.basalt")))
        self.folder_obj.configured["ready"] = "my-ready"
        rows = {r["id"]: r for r in self.folder_obj.state()["models"]}
        self.assertEqual((rows["ready"]["state"], rows["ready"]["name"]), ("served", "my-ready"))
        with self.assertRaisesRegex(ValueError, "already on this server"):
            self.folder_obj.install("ready", True)

    def test_plans_read_what_is_kept_while_a_source_downloads(self):
        """A plan reads what is kept in each model's own folder under .install/, wherever the part being downloaded sits
        meanwhile (a source's part lives in its source's folder while it downloads: the page reads the plans every second)."""
        inst = self.folder_obj.installer
        e = next(s for s in self.catalog["built"]["build"]["sources"] if s["dir"] == "checkpoint" and s["path"] == "model.safetensors")
        part = self.folder / ".install" / "built" / "checkpoint" / "model.safetensors.part"
        part.parent.mkdir(parents=True)
        part.write_bytes(b"x" * 1000)
        self.assertLess(1000, e["size"])
        self.assertEqual(inst.plan("built")["kept"], 1000)
        inst.parts_for(self.folder / ".install" / "two" / "gguf")      # another model's source downloading
        self.addCleanup(inst.parts_for, None)
        self.assertEqual(inst.plan("built")["kept"], 1000)
        self.assertEqual(inst.plan("built")["_files"][0][2].parent, self.folder / ".install" / "built" / "checkpoint")

    def test_a_part_renamed_while_the_page_reads(self):
        """The page reads GET /api/models every second while a download goes, and each file's part is renamed once whole.
        Its plan asked is_file() then stat(): in a real test the rename fell in between, FileNotFoundError,
        and the server dropped the connection without an answer. Here the part is there when asked, gone when read."""
        real = Path.is_file

        def is_file(p):
            return True if p.name.endswith((".part", ".basalt")) else real(p)
        with mock.patch.object(Path, "is_file", is_file):
            self.assertEqual(self.folder_obj.installer.plan("built")["kept"], 0)
            self.assertFalse(self.folder_obj.installer.installed("ready"))
            st = self.folder_obj.state()                             # what GET /api/models answers
        self.assertEqual({r["id"]: r["state"] for r in st["models"]}, {k: "absent" for k in self.catalog})
        self.assertEqual(st["kept"], [])

    def test_a_pack_that_cannot_be_served_never_stops_the_start(self):
        """(server.catalog_models) each pack of the folder that cannot be served here is left out with its reason, which its
        row shows; the start goes on and the others are offered to the router."""
        from serve import server as S
        self.folder.mkdir(parents=True)
        for m in self.catalog.values():
            (self.folder / m["pack"]["name"]).write_bytes(b"x" * m["pack"]["size"])
        listed = (mock.Mock(model=str(self.tmp / "Mine.basalt")),)
        cfg = {"model_name": "ready"}                      # the user's own model goes by the name of the "ready" pack

        def settings(ap, argv, entry, config, refused):
            if Path(entry["model"]).name == "Built.basalt":
                raise SystemExit(2)                        # argparse refused one of its values
            return mock.Mock(model=entry["model"], alias=entry["alias"]), [], [], []

        def check(a, *rest):
            if Path(a.model).name == "Base.basalt":
                raise S.ModelError("Base.basalt: the engine sees one card; this model needs two")
            return {"model_name": a.alias}
        with mock.patch.object(S, "catalog_settings", side_effect=settings), mock.patch.object(S, "check_alone", side_effect=check), \
                mock.patch.object(sys, "argv", ["basalt", "serve"]), mock.patch.object(M, "_machine", self.NOT_READ):
            out = S.catalog_models(None, self.folder_obj, [listed], [cfg], set(), None, None)
        self.assertEqual([k for k, *_ in out], ["two"])
        self.assertEqual(self.folder_obj.unavailable, {
            "ready": "a model of this server is already named ready",
            "base": "Base.basalt: the engine sees one card; this model needs two",
            "built": "its settings were refused"})
        rows = {r["id"]: r for r in self.folder_obj.state()["models"]}
        self.assertEqual({k: (r["state"], r["unavailable"]) for k, r in rows.items()}, {
            "ready": ("installed", "a model of this server is already named ready"),
            "base": ("installed", "Base.basalt: the engine sees one card; this model needs two"),
            "built": ("installed", "its settings were refused"),
            "two": ("installed", None)})

    def test_a_pack_measured_on_more_cards_than_the_server_sees(self):
        """(server.catalog_models) a pack of the folder whose settings name two cards, on a server that sees one, is left out
        with that reason before the engine is asked; on a server that sees two, it is offered."""
        from serve import server as S
        self.folder.mkdir(parents=True)
        for m in self.catalog.values():
            (self.folder / m["pack"]["name"]).write_bytes(b"x" * m["pack"]["size"])
        asked = []

        def settings(ap, argv, entry, config, refused):
            return mock.Mock(model=entry["model"], alias=entry["alias"]), [], [], []

        def check(a, *rest):
            asked.append(Path(a.model).name)
            return {"model_name": a.alias}
        for seen, offered in ((self.ONE_SEEN, ["built", "ready"]), ({**self.ONE_SEEN, "gpus": self.SMI}, ["base", "built", "ready", "two"])):
            asked.clear()
            self.folder_obj.unavailable.clear()
            with self.subTest(cards=len(seen["gpus"])), mock.patch.object(S, "catalog_settings", side_effect=settings), \
                    mock.patch.object(S, "check_alone", side_effect=check), mock.patch.object(sys, "argv", ["basalt", "serve"]), \
                    mock.patch.object(M, "_machine", seen):
                out = S.catalog_models(None, self.folder_obj, [], [], set(), None, None)
                self.assertEqual(sorted(k for k, *_ in out), offered)
                self.assertEqual(sorted(asked), sorted(self.catalog[k]["pack"]["name"] for k in offered))
                short = {} if len(offered) == 4 else {k: "it was measured on two cards; this server sees one" for k in ("base", "two")}
                self.assertEqual(self.folder_obj.unavailable, short)
                rows = {r["id"]: r for r in self.folder_obj.state()["models"]}
                self.assertEqual({k: rows[k]["unavailable"] for k in short}, short)


class RouterTest(unittest.TestCase):
    """A model joins the router at run time; a server started for one model keeps answering names it does not know."""

    def svc(self, name):
        s = mock.Mock()
        s.model = name
        s.served_names.return_value = [name, name + ".basalt"]
        return s

    def test_add_and_lenient_names(self):
        from serve.router import Router
        a, b = self.svc("mine"), self.svc("gemma-4-26b-a4b")
        r = Router([a])
        self.assertIs(r.service_for("anything"), None)              # the handler serves it with the one model (#456)
        self.assertIs(r.service_for(None), a)
        r.add(b)
        self.assertTrue(r.multi)
        self.assertIs(r.service_for("gemma-4-26b-a4b"), b)
        self.assertIs(r.service_for(None), None)                    # several models: name one (a --config server)
        r.lenient = True                                            # started for one model on the command line
        self.assertIs(r.service_for(None), a)                       # the model in service answers
        self.assertIs(r.service_for("gemma-4-26b-a4b.basalt"), b)


if __name__ == "__main__":
    unittest.main()
