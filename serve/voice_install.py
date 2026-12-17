"""(Lapilli, v0.14, the voice) The Voice card's "Download": an item of serve/voice_catalog.py into the voice folder, with the
Images tab's downloader (serve/images_install.py): one item at a time, each file hashed as it comes and put in its place only
when its size and its SHA-256 are right, a cut connection resumed, Cancel at any time. Nothing but the catalog's files is ever
downloaded: a request names an item, never an address.

What this adds: archives (the listening companion's own Python, its packages, Pocket TTS's program) are opened where they go and
marked with the SHA-256 they came from, so that "installed" means "opened whole"; files two items share (the program, between
two languages) come once, and stay until the last item that needs them is removed."""
from __future__ import annotations

import os
import shutil
import stat
import tarfile
import threading
import time
import zipfile
from pathlib import Path

from serve import voice_catalog as C
from serve.images_install import MARGIN, Cancelled, Installer, InstallError, _gb

OPENED = 4                      # an opened archive weighs at most about this many times the archive (measured: 2.8 and 3.3)


class VoiceInstaller(Installer):
    KEEP_PART_ON_CANCEL = False

    def __init__(self, folder: str, plat: str | None = None, opener=None, speech: bool = True):
        super().__init__(folder, opener=opener)
        self.folder = self.models                        # the voice folder, under the name this module uses
        self.items = C.items(plat, speech)

    # ------------------------------------------------------------------------------------------------ what is there
    def _mark(self, f: C.File) -> Path:
        return self.folder / f.dest / f".opened-{f.sha256[:16]}"

    def has(self, f: C.File) -> bool:
        try:
            if f.unpack:
                return self._mark(f).is_file()
            return (self.folder / f.dest).stat().st_size == f.size
        except OSError:
            return False

    def installed(self, key: str) -> bool:
        item = self.items.get(key)
        return item is not None and all(self.has(f) for f in item.files)

    def missing(self, keys: list) -> list[C.File]:
        """The files of these items that are not here, each once: an ear and a voice may share their program."""
        return [f for f in {(f.dest, f.sha256): f for k in keys for f in self.items[k].files}.values() if not self.has(f)]

    def plan(self, keys) -> dict | None:
        """What Download would do for an item, or for several at once: how many files, how much to download, whether it can; None: no
        such item."""
        keys = [keys] if isinstance(keys, str) else list(keys)
        if not keys or any(k not in self.items for k in keys):
            return None
        missing = self.missing(keys)
        download = sum(f.size for f in missing)
        need = download + sum(f.size * (OPENED - 1) for f in missing if f.unpack)
        free = shutil.disk_usage(self._existing(self.folder)).free
        why = None
        if missing and free < need + MARGIN:
            why = f"It needs {_gb(need + MARGIN)} free on this disk; {_gb(free)} are free."
        return {"files": len(missing), "download": download, "disk": need, "free": free, "blocked": why,
                "licenses": [{"name": C.LICENSES[x][0], "url": C.LICENSES[x][1]} for x in dict.fromkeys(x for k in keys for x in self.items[k].licenses)]}

    # -------------------------------------------------------------------------------------------------- the install
    def start(self, keys, accept, done=None) -> dict:
        """Start downloading items, one after the other (an ear and a voice in one click), or say why not (InstallError)."""
        if self.running():
            raise InstallError("Another download is running: wait for it, or stop it.")
        keys = [keys] if isinstance(keys, str) else keys
        if not isinstance(keys, list) or not keys or not all(isinstance(k, str) and k in self.items for k in keys):
            raise InstallError("These voice files cannot be downloaded from the page.")
        if accept is not True:
            raise InstallError("Accept the licenses first.")
        blocked = self.plan(keys)["blocked"]
        if blocked:
            raise InstallError(blocked)
        files = self.missing(keys)
        if not files:
            raise InstallError("These files are already here.")
        self.cancel_flag.clear()
        self.job = {"items": keys, "label": ", ".join(self.items[k].label for k in keys), "state": "starting", "file": None,
                    "step": 0, "steps": len(files), "done": 0, "total": sum(f.size for f in files), "speed": None, "left_s": None,
                    "error": None, "started": time.time(), "finished": None}
        self.thread = threading.Thread(target=self._fetch, args=(files, done), name="voice-install", daemon=True)
        self.thread.start()
        return self.view()

    def _fetch(self, files: list, done) -> None:
        try:
            self.parts.mkdir(parents=True, exist_ok=True)
            for step, f in enumerate(files, 1):
                e = {"size": f.size, "sha256": f.sha256, "part": f.sha256[:16]}
                dest = self.parts / f"{f.sha256[:16]}.archive" if f.unpack else self.folder / f.dest
                self._download(f.name, e, dest, step, url=f.url)
                if f.unpack:
                    self._set(state="extracting", file=f.name)
                    self._open(f, dest)
            self._set(state="done", file=None, speed=None, left_s=None, finished=time.time())
        except Cancelled:
            self._set(state="cancelled", speed=None, left_s=None, finished=time.time())
        except (InstallError, OSError, zipfile.BadZipFile, tarfile.TarError) as e:
            self._set(state="failed", error=str(e) or type(e).__name__, speed=None, left_s=None, finished=time.time())
        else:
            if done:
                done()
        try:
            self.parts.rmdir()                             # when nothing is left in it
        except OSError:
            pass

    def _open(self, f: C.File, archive: Path) -> None:
        """Open an archive in its folder, then mark it: without its mark, it is opened again."""
        target = self.folder / f.dest
        target.mkdir(parents=True, exist_ok=True)
        if f.url.endswith((".zip", ".whl")):
            with zipfile.ZipFile(archive) as z:
                for name in z.namelist():
                    if name.startswith(("/", "\\")) or ".." in name.replace("\\", "/").split("/") or ":" in name:
                        raise InstallError(f"The archive {f.name} holds a file outside its folder ({name!r}): it was not opened.")
                z.extractall(target)
        else:
            with tarfile.open(archive) as t:
                if hasattr(tarfile, "data_filter"):
                    t.extractall(target, filter="data")    # nothing outside, no device, no link out
                else:                                      # a Python 3.10 before its 12th release
                    raise InstallError("Python 3.10.12 or later is needed to open this archive.")
        self._mark(f).write_text(f.url + "\n", encoding="utf-8")
        archive.unlink(missing_ok=True)

    # --------------------------------------------------------------------------------------------------- the remove
    def remove(self, key: str) -> None:
        """Delete an item's files, except those another installed item needs; InstallError when it cannot."""
        item = self.items.get(key)
        if item is None:
            raise InstallError("There are no such voice files.")
        if self.running():
            raise InstallError("A download is running: wait for it, or stop it.")
        kept = {f.dest for k, i in self.items.items() if k != key and self.installed(k) for f in i.files}
        root = self.folder.resolve()
        for f in item.files:
            path = self.folder / f.dest
            if f.dest in kept or not os.path.lexists(path):
                continue
            # exactly what Download put there: a link, or a path that leaves the voice folder, is left alone
            if path.is_symlink() or root not in path.resolve().parents:
                raise InstallError(f"The folder {f.dest} is not this server's own: it was left as it is.")
            if f.unpack:
                shutil.rmtree(path, onerror=_writable)
            else:
                path.unlink()
            for parent in path.parents:                     # the folders this leaves empty, up to the voice folder
                if parent == self.folder or self.folder not in parent.parents:
                    break
                try:
                    parent.rmdir()
                except OSError:
                    break


def _writable(func, path, _exc) -> None:
    """Windows refuses to delete a read-only file: an archive can hold some."""
    os.chmod(path, stat.S_IWRITE)
    func(path)
