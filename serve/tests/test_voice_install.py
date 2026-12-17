"""(Lapilli, v0.14, the voice) The downloads of the Voice card: files checked and put in their place, archives opened once and
whole, what two items share kept, a damaged or hostile archive refused, Remove."""
import hashlib
import io
import os
import shutil
import tarfile
import tempfile
import time
import unittest
import zipfile
from pathlib import Path
from unittest import mock

from serve import voice_catalog as C
from serve.images_install import InstallError
from serve.voice_install import VoiceInstaller


def sha(b):
    return hashlib.sha256(b).hexdigest()


def a_zip(files):
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        for name, data in files.items():
            z.writestr(name, data)
    return b.getvalue()


def a_tar(files):
    b = io.BytesIO()
    with tarfile.open(fileobj=b, mode="w:gz") as t:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size, info.mode = len(data), 0o755
            t.addfile(info, io.BytesIO(data))
    return b.getvalue()


class Web:
    """The network, made of {address: bytes}; what was asked is kept."""

    def __init__(self, files):
        self.files, self.asked = files, []

    def __call__(self, req, timeout=None):
        self.asked.append(req.full_url)
        data = self.files[req.full_url]
        r = io.BytesIO(data)
        r.status = 200
        return r


PROGRAM = a_tar({"prog/run": b"#!/bin/sh\n", "prog/LICENSE": b"MIT"})
WHEEL = a_zip({"pack/__init__.py": "x = 1\n", "pack/lib.so": "binary"})
MODEL, VOICE_A, VOICE_B = b"m" * 5000, b"a" * 300, b"b" * 400
WEB = {"https://x/prog.tar.gz": PROGRAM, "https://x/pack.whl": WHEEL, "https://x/fr": MODEL, "https://x/a": VOICE_A, "https://x/b": VOICE_B}


def item(key, *files):
    return C.Item(key, "voice", key, ("mit",), tuple(
        C.File(u.rsplit("/", 1)[1], u, len(WEB.get(u, b"?")), sha(WEB.get(u, b"?")), dest, unpack) for u, dest, unpack in files))


ITEMS = {"fr": item("fr", ("https://x/prog.tar.gz", "programs/p", True), ("https://x/fr", "fr/model", False), ("https://x/a", "fr/voices/a", False)),
         "en": item("en", ("https://x/prog.tar.gz", "programs/p", True), ("https://x/pack.whl", "packages", True), ("https://x/b", "en/voices/b", False))}


class Case(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.dir = Path(d.name) / "voice"
        self.web = Web(dict(WEB))
        patcher = mock.patch("serve.voice_catalog.items", lambda plat=None, speech=True: dict(ITEMS))
        patcher.start()
        self.addCleanup(patcher.stop)
        patcher = mock.patch("serve.voice_install.MARGIN", 0)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.i = VoiceInstaller(str(self.dir), opener=self.web)

    def get(self, keys, **kw):
        self.i.start(keys, True, **kw)
        self.i.thread.join(10)
        return self.i.view()

    def test_an_item(self):
        self.assertFalse(self.i.installed("fr"))
        plan = self.i.plan("fr")
        self.assertEqual((plan["files"], plan["download"], plan["blocked"]), (3, len(PROGRAM) + 5300, None))
        seen = []
        job = self.get("fr", done=lambda: seen.append(1))
        self.assertEqual((job["state"], job["done"], job["total"]), ("done", job["total"], plan["download"]))
        self.assertEqual(seen, [1])
        self.assertTrue(self.i.installed("fr"))
        self.assertEqual((self.dir / "fr/model").read_bytes(), MODEL)
        if os.name != "nt":
            self.assertTrue((self.dir / "programs/p/prog/run").stat().st_mode & 0o100)     # still a program
        self.assertFalse((self.dir / ".install").exists())                             # nothing left behind
        self.assertEqual(self.i.plan("fr")["files"], 0)
        with self.assertRaises(InstallError):
            self.i.start("fr", True)

    def test_two_items_share_their_program(self):
        both = len(PROGRAM) + 5300 + len(WHEEL) + 400
        plan = self.i.plan(["fr", "en"])
        self.assertEqual((plan["files"], plan["download"], len(plan["licenses"])), (5, both, 1))       # the program counts once
        # (v0.16) the disk as read once: every reading below sees the same free space, so another process that writes on the
        # same disk between two of them (the suite runs its modules side by side) never decides; the plan still reads it
        seen = shutil.disk_usage(self.dir.parent)
        with mock.patch("serve.voice_install.shutil.disk_usage", return_value=seen):
            room = self.i.plan("fr")["free"]
            self.assertEqual(room, seen.free)
            with mock.patch("serve.voice_install.MARGIN", room - self.i.plan("fr")["disk"] - 10):       # each fits, not both
                self.assertIsNone(self.i.plan("fr")["blocked"])
                with self.assertRaisesRegex(InstallError, "free on this disk"):
                    self.i.start(["fr", "en"], True)
        job = self.get(["fr", "en"])
        self.assertEqual((job["state"], job["steps"]), ("done", 5))
        self.assertEqual(self.web.asked.count("https://x/prog.tar.gz"), 1)
        self.assertEqual((self.dir / "packages/pack/__init__.py").read_text(), "x = 1\n")
        self.i.remove("fr")
        self.assertFalse(self.i.installed("fr"))
        self.assertFalse((self.dir / "fr").exists())                                   # its folders went with it
        self.assertTrue(self.i.installed("en"))                                        # the shared program stayed
        self.i.remove("en")
        self.assertEqual([p for p in self.dir.rglob("*") if p.is_file()], [])

    def test_a_damaged_file_is_refused(self):
        self.web.files["https://x/a"] = b"z" * 300
        job = self.get("fr")
        self.assertEqual(job["state"], "failed")
        self.assertIn("damaged", job["error"])
        self.assertFalse((self.dir / "fr/voices/a").exists())
        self.web.files["https://x/a"] = VOICE_A
        self.assertEqual(self.get("fr")["state"], "done")
        self.assertEqual(self.web.asked.count("https://x/fr"), 1)                      # what was right was not asked again

    def test_an_archive_opened_halfway_is_opened_again(self):
        self.get("fr")
        self.i._mark(ITEMS["fr"].files[0]).unlink()                                    # the server died before the mark
        self.assertFalse(self.i.installed("fr"))
        self.assertEqual(self.get("fr")["state"], "done")
        self.assertTrue(self.i.installed("fr"))

    def test_an_archive_that_leaves_its_folder_is_refused(self):
        for bad, url in ((a_zip({"../evil": "x"}), "https://x/bad.zip"), (a_tar({"../evil": b"x"}), "https://x/bad.tar.gz")):
            with self.subTest(url):
                self.web.files[url] = bad
                f = C.File("bad", url, len(bad), sha(bad), "bad", True)
                self.i.items["bad"] = C.Item("bad", "voice", "bad", ("mit",), (f,))
                v = self.get("bad")
                self.assertEqual(v["state"], "failed")
                if url.endswith(".zip"):           # the tar is refused by its own filter, in its words
                    self.assertTrue(v["error"].startswith("The archive bad holds a file outside its folder ('../evil')"), v["error"])
                self.assertFalse((self.dir.parent / "evil").exists())
                self.assertFalse((self.dir / "evil").exists())

    def test_refusals(self):
        for keys, accept in (("nothing", True), ([], True), (None, True), ({"fr": 1}, True), ("fr", False), ("fr", "yes")):
            with self.assertRaises(InstallError, msg=(keys, accept)):
                self.i.start(keys, accept)
        with mock.patch("serve.voice_install.MARGIN", 1 << 60):
            with self.assertRaisesRegex(InstallError, "free on this disk"):
                self.i.start("fr", True)
        with self.assertRaises(InstallError):
            self.i.remove("nothing")

    def test_remove_never_follows_a_link(self):
        self.get("fr")
        outside = self.dir.parent / "mine"
        outside.mkdir()
        (outside / "keep").write_text("x")
        import shutil
        shutil.rmtree(self.dir / "programs/p")
        (self.dir / "programs/p").symlink_to(outside, target_is_directory=True)
        with self.assertRaisesRegex(InstallError, r"^The folder \S+ is not this server's own: it was left as it is\.$"):
            self.i.remove("fr")
        self.assertTrue((outside / "keep").exists())

    def test_cancel(self):
        class Slow(io.BytesIO):
            status = 200

            def read(self, n=-1):
                time.sleep(0.02)
                return super().read(16)
        self.web.files["https://x/fr"] = MODEL
        self.i.open = lambda req, timeout=None: Slow(WEB[req.full_url])
        self.i.start("fr", True)
        time.sleep(0.1)
        self.i.cancel()
        self.i.thread.join(5)
        self.assertEqual(self.i.view()["state"], "cancelled")
        self.assertFalse(self.i.installed("fr"))


if __name__ == "__main__":
    unittest.main()
