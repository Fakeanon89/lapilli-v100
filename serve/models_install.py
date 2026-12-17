"""(Lapilli) About > Models: the chat models of the catalog (serve/models_catalog.py) that the model folder holds, and the
"Download" of the others. A pack of the catalog found in the folder, at its exact name and size, is served by the router with
its measured settings (serve/server.py); a model downloaded from the page joins the router without a restart. One install at
a time, in its own thread; the page follows it through GET /api/models.

* The downloads are the Images tab's (serve/images_install.py, reused as it is): each file under <folder>/.install/,
  hashed as it arrives, put in place only when its size and its SHA-256 are right; a cut connection is resumed; after a
  restart the part already there is hashed again, then continued.
* A model published as a ready pack is that one file. A model built here has its sources under .install/<model>/, then
  tools/convert/convert.py runs with the very command that made the pack measured, at low priority. On Windows it runs in a
  job object, which holds every process it starts (the converter's workers) and ends them all if the server goes, and each
  of them gets a hard cap of its working set (the converter reads its sources memory-mapped: uncapped, a 190 GB read took
  the machine's available RAM down to 3 GB), the first one before it runs. While it runs the available RAM is watched:
  under RAM_FLOOR the build is stopped. The pack built must be the one the catalog names (size and SHA-256: the pack this
  converter makes), else it is removed; then the sources go (all at the end: the peak is the end of the first step either way, and a resume finds them).
* The disk must hold the peak (what is still to download, the pack being made) and a margin before anything starts.
* Each step says its speed and the time it still needs, measured as it goes (the download's over its last second, as the
  Images tab's; a build's and a check's over their last minute, Pace): a hard disk builds several times slower than an SSD.
* Cancel stops the install; a pack half made goes; what was downloaded (the part being downloaded too) stays for a resume
  ("kept"), and the page offers to remove it.
* The licenses come with the request (accept: true), as for the images."""
from __future__ import annotations

import collections
import itertools
import os
import shutil
import stat
import subprocess
import sys
import threading
import time
from glob import escape
from pathlib import Path

from serve import models_catalog as C
from serve.images_install import Cancelled, Installer, InstallError, _gb

MARGIN = 8 << 30               # room kept free on the disk beyond the peak
RAM_FLOOR = 4 << 30            # a build is stopped when the machine's available RAM drops under this
CAP = 6 << 30                  # Windows: each converter process's working set, at most (what the measured builds ran with)
BEAT = 0.25                    # the build's watch: the processes capped, the RAM, the cancel, the pack's size
PACE = 60.0                    # a build's or a check's speed: over its last minute (Pace); its time left: once a minute is measured
PACE_FIRST = 5.0               # its speed: once it has been measured that long
COPY_CHUNK = 64 << 20          # (v0.16) a copy step reads the pack it copies in pieces this big: its progress and a stop between two
WINDOWS = os.name == "nt"
PROCESS_SET_QUOTA, PROCESS_QUERY_INFORMATION = 0x0100, 0x0400


def hf_url(e: dict) -> str:
    """A file's address on Hugging Face, or on the mirror HF_ENDPOINT names."""
    host = (os.environ.get("HF_ENDPOINT") or "https://huggingface.co").rstrip("/")
    return C.HF.replace("https://huggingface.co", host).format(**e)


def file_name(e: dict) -> str:
    """The name a source is kept under (the DeepSeek's Engram table is its sixth part)."""
    return e.get("name") or e["path"].rsplit("/", 1)[-1]


def size_of(p: Path) -> int | None:
    """A file's size, None when it is not there: read in one go. The page reads the plans every second while a download
    goes, and each file's part is renamed once whole: is_file() then stat() raced that rename in a real
    test, and GET /api/models dropped its connection."""
    try:
        st = os.stat(p)
    except OSError:
        return None
    return st.st_size if stat.S_ISREG(st.st_mode) else None


class Pace:
    """The speed of a long disk job (a pack being built, files being hashed) over its last minute, and the time still left
    at that speed. Measured, never guessed: the catalog once gave a build its minutes, measured on an NVMe SSD; on a
    hard disk the DeepSeek Coder's build took 77 min where it said 12, and its check 29. The time left
    waits for a whole minute of measure: a build's first seconds may write next to nothing (DaisyRose's converter wrote
    18 MB in its first 30 s, then 50 MB/s; at 25 s, a time left at that speed said 9 hours)."""

    def __init__(self, done: int = 0, now: float | None = None):
        self.seen = collections.deque([(time.time() if now is None else now, done)])

    def note(self, done: int, total: int, now: float | None = None) -> tuple[float | None, float | None]:
        """(bytes per second, seconds left): None while it is not measured yet (the speed: its first seconds, a pause; the
        time left: its first minute)."""
        now = time.time() if now is None else now
        seen = self.seen
        if now - seen[-1][0] >= BEAT:
            seen.append((now, done))
        while len(seen) > 2 and now - seen[1][0] >= PACE:   # the oldest kept: the last one a minute old or more
            seen.popleft()
        t0, n0 = seen[0]
        if now - t0 < PACE_FIRST or now <= t0 or done <= n0:
            return None, None
        speed = (done - n0) / (now - t0)
        return speed, max(0.0, (total - done) / speed) if now - t0 >= PACE else None


_machine: dict | None = None
WORDS = {0: "no", 1: "one", 2: "two"}


def visible_cards(smi: list[dict], env: str | None) -> list[dict]:
    """The cards the engine sees, read by its own rule (src/program/gpu_select.cpp, visible_gpus, which is CUDA's): every card
    nvidia-smi lists; with CUDA_VISIBLE_DEVICES set, its entries up to the first empty one or "-1", an entry of up to four
    digits being an nvidia-smi number and any other the start of a card's UUID. An entry that names no card still counts,
    without its memory."""
    if env is None:
        return list(smi)
    out = []
    for w in (x.strip() for x in env.split(",")):
        if not w or w == "-1":
            break
        if w.isdigit() and len(w) <= 4:
            card = next((g for g in smi if g["index"] == int(w)), None)
        else:
            card = next((g for g in smi if g.get("uuid", "").startswith(w)), None)
        out.append(card or {"index": None, "uuid": "", "name": "", "mib": 0})
    return out


def machine() -> dict:
    """The cards this server's engines see (nvidia-smi's: index, UUID, name, MiB, as CUDA_VISIBLE_DEVICES narrows them) and
    the machine's RAM, read once; "known" false when nvidia-smi could not be read."""
    global _machine
    if _machine is None:
        gpus, known = [], False
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,name,memory.total", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=10, stdin=subprocess.DEVNULL)
            for line in out.stdout.splitlines():
                i, uuid, name, mib = [x.strip() for x in line.split(",")]
                gpus.append({"index": int(i), "uuid": uuid, "name": name, "mib": int(float(mib))})
            known = out.returncode == 0 and bool(gpus)
        except (OSError, ValueError, subprocess.SubprocessError):
            gpus = []
        try:
            import psutil
            ram = psutil.virtual_memory().total
        except Exception:                                  # noqa: BLE001 (no psutil: the RAM is not told)
            ram = None
        _machine = {"gpus": visible_cards(gpus, os.environ.get("CUDA_VISIBLE_DEVICES")) if known else [], "known": known,
                    "ram_total": ram}
    return _machine


def short_of_cards(model: dict, m: dict) -> str | None:
    """Why a pack cannot run here with its measured settings: they name more cards than this server's engines see. None when
    it has them, or when the cards could not be read (the engine then judges)."""
    need, seen = model["needs"]["gpus"], len(m["gpus"])
    if not m["known"] or seen >= need:
        return None
    return (f"it was measured on {WORDS.get(need, str(need))} card{'' if need == 1 else 's'}; "
            f"this server sees {'none' if seen == 0 else WORDS.get(seen, str(seen))}")


def fits(model: dict, m: dict) -> str | None:
    """None when this server has what the model was measured with, else what it lacks (shown, never blocking)."""
    need = model["needs"]
    cards = [g for g in m["gpus"] if g["mib"] >= 30000]          # a 32 GB V100 shows 32,768 MiB
    if m["known"] and len(cards) < need["gpus"]:
        have = len(cards)
        return (f"It was measured on {WORDS[need['gpus']]} 32 GB V100{'s' if need['gpus'] > 1 else ''}; "
                f"this server sees {WORDS.get(have, str(have))} such card{'' if have == 1 else 's'}.")
    if need["ram_gib"] and m["ram_total"] and m["ram_total"] < need["ram_gib"] << 30:
        return f"It needs 96 GB of RAM; this machine has {m['ram_total'] / (1 << 30):.0f} GB."
    return None


class _Job:
    """Windows: a job object for the converter. Every process it starts stays in it (and ends with it when the server
    goes) and gets the job's working-set cap from its creation, a hard one (measured on a V100 machine: a child
    that touched 1.5 GB stayed at 256 MB of working set under a 256 MB job cap); the venv's python.exe is a launcher that
    starts the real interpreter, which the job holds from its first instruction. Each process's own hard cap is set too
    (SetProcessWorkingSetSizeEx, what the measured builds ran with), the first one before it runs."""

    def __init__(self, cap: int):
        import ctypes
        from ctypes import wintypes
        self.ctypes, self.cap = ctypes, cap
        self.k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        self.k32.CreateJobObjectW.restype = wintypes.HANDLE
        self.k32.OpenProcess.restype = wintypes.HANDLE
        self.handle = self.k32.CreateJobObjectW(None, None)
        if not self.handle:
            raise OSError(ctypes.get_last_error(), "CreateJobObject")

        class Basic(ctypes.Structure):
            _fields_ = [("PerProcessUserTimeLimit", ctypes.c_longlong), ("PerJobUserTimeLimit", ctypes.c_longlong),
                        ("LimitFlags", ctypes.c_uint32), ("MinimumWorkingSetSize", ctypes.c_size_t),
                        ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", ctypes.c_uint32),
                        ("Affinity", ctypes.c_size_t), ("PriorityClass", ctypes.c_uint32), ("SchedulingClass", ctypes.c_uint32)]

        class Extended(ctypes.Structure):
            _fields_ = [("Basic", Basic), ("Io", ctypes.c_ulonglong * 6), ("ProcessMemoryLimit", ctypes.c_size_t),
                        ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t),
                        ("PeakJobMemoryUsed", ctypes.c_size_t)]
        info = Extended()
        info.Basic.LimitFlags = 0x2000 | 0x20 | 0x1        # KILL_ON_JOB_CLOSE | PRIORITY_CLASS | WORKINGSET
        info.Basic.PriorityClass = 0x4000                  # BELOW_NORMAL_PRIORITY_CLASS
        info.Basic.MinimumWorkingSetSize, info.Basic.MaximumWorkingSetSize = 1 << 20, cap
        if not self.k32.SetInformationJobObject(wintypes.HANDLE(self.handle), 9, ctypes.byref(info), ctypes.sizeof(info)):
            raise OSError(ctypes.get_last_error(), "SetInformationJobObject")
        self.capped: set[int] = set()

    def start(self, proc: subprocess.Popen) -> None:
        """`proc` was created suspended: in the job, capped, then resumed."""
        from ctypes import wintypes
        if not self.k32.AssignProcessToJobObject(wintypes.HANDLE(self.handle), wintypes.HANDLE(int(proc._handle))):
            raise OSError(self.ctypes.get_last_error(), "AssignProcessToJobObject")
        self.cap_all()
        if proc.pid not in self.capped:
            raise OSError("the converter's working-set cap could not be set")
        import psutil
        psutil.Process(proc.pid).resume()

    def pids(self) -> list[int]:
        ctypes = self.ctypes
        from ctypes import wintypes

        class Ids(ctypes.Structure):
            _fields_ = [("Assigned", ctypes.c_uint32), ("Listed", ctypes.c_uint32), ("Ids", ctypes.c_size_t * 256)]
        ids = Ids()
        if not self.k32.QueryInformationJobObject(wintypes.HANDLE(self.handle), 3, ctypes.byref(ids), ctypes.sizeof(ids), None):
            return []
        return [int(ids.Ids[i]) for i in range(min(ids.Listed, 256))]

    def cap_all(self) -> None:
        """Every process of the job: its working set capped (again: a cap a process lowers is put back)."""
        ctypes = self.ctypes
        from ctypes import wintypes
        for pid in self.pids():
            h = self.k32.OpenProcess(PROCESS_SET_QUOTA | PROCESS_QUERY_INFORMATION, False, pid)
            if not h:
                continue
            try:
                if self.k32.SetProcessWorkingSetSizeEx(wintypes.HANDLE(h), ctypes.c_size_t(1 << 20), ctypes.c_size_t(self.cap),
                                                       0x2 | 0x4):        # MIN_DISABLE | MAX_ENABLE: a hard cap
                    if pid not in self.capped:
                        print(f"[models] converter process {pid}: working set capped at {_gb(self.cap)}", flush=True)
                    self.capped.add(pid)
            finally:
                self.k32.CloseHandle(wintypes.HANDLE(h))

    def stop(self) -> None:
        from ctypes import wintypes
        self.k32.TerminateJobObject(wintypes.HANDLE(self.handle), 1)

    def close(self) -> None:
        from ctypes import wintypes
        if self.handle:
            self.k32.CloseHandle(wintypes.HANDLE(self.handle))       # KILL_ON_JOB_CLOSE: whatever is left ends
            self.handle = None


class PackInstaller(Installer):
    """The Images tab's installer (its downloads, resume, hashes, cancel) for the packs of the models catalog. Its Cancel keeps
    the part being downloaded: a pack of 159 GB stopped at 140 must not start again from nothing."""
    KEEP_PART_ON_CANCEL = True

    def __init__(self, folder: str, root: Path, python: str | None = None, opener=None):
        super().__init__(folder, sd_cli=None, cap=None, opener=opener)
        self.root = Path(root)
        self.python = python or sys.executable
        self.job_object: _Job | None = None

    # ----------------------------------------------------------------------------------------------- what is needed
    def converter(self) -> Path:
        return self.root / "tools" / "convert" / "convert.py"

    def pack_path(self, model: str) -> Path:
        return self.models / C.MODELS[model]["pack"]["name"]

    def installed(self, model: str) -> bool:
        return size_of(self.pack_path(model)) == C.MODELS[model]["pack"]["size"]

    def work(self, model: str) -> Path:
        """A model's own folder under .install/ (its sources, its build): fixed, whatever folder the part being downloaded
        sits in meanwhile (parts_for)."""
        return self.models / ".install" / model

    def plan(self, model: str) -> dict | None:
        """What Download would do for a model: its files, the bytes to download, the disk's peak and free room, the
        licenses, and why it cannot start (None when it can)."""
        spec = C.MODELS.get(model)
        if spec is None or spec["pack"] is None:
            return None
        files: list[tuple] = []                # (model it belongs to, catalog file, where it goes)
        uses = [u for u in spec.get("build", {}).get("uses", ()) if not self.installed(u)]
        for u in uses:
            files.append((u, C.MODELS[u]["source"], self.pack_path(u)))
        build = spec.get("build")
        if build:
            for e in build["sources"]:
                files.append((model, e, self.work(model) / e["dir"] / file_name(e)))
        else:
            files.append((model, spec["source"], self.pack_path(model)))
        download = sum(e["size"] for _, e, _ in files)
        have = 0                               # what is here already: whole files, and the part a stop kept
        for _, e, dest in files:
            if size_of(dest) == e["size"]:
                have += e["size"]
            else:
                n = size_of((self.models / ".install" if dest.parent == self.models else dest.parent) / (file_name(e) + ".part"))
                if n is not None and n <= e["size"]:
                    have += n
        need = download - have + (spec["pack"]["size"] if build else 0)
        free = shutil.disk_usage(self._existing(self.models)).free
        target = self.pack_path(model)
        why = None
        if target.exists() and not self.installed(model):
            why = f"Another file named {target.name} is in the model folder: move or rename it first."
        elif build and not self.converter().is_file():
            why = "This copy of Lapilli has no converter (tools/convert): build the pack by hand as the README says."
        elif free < need + MARGIN:
            why = f"It needs {_gb(need + MARGIN)} free on this disk; {_gb(free)} are free."
        steps = len(files) + (len(build["steps"]) if build else 0)
        return {"files": len(files), "steps": steps, "download": download, "kept": have, "disk": need, "margin": MARGIN, "free": free,
                "licenses": [{"name": C.LICENSES[k][0], "url": C.LICENSES[k][1]} for k in spec["licenses"]],
                "uses": [{"model": u, "label": C.MODELS[u]["label"], "size": C.MODELS[u]["pack"]["size"]} for u in uses],
                "build": bool(build), "blocked": why, "_files": files}

    # ----------------------------------------------------------------------------------------------- the install
    def start(self, model: str, label: str, plan: dict, accept: bool, done=None) -> dict:
        """Start installing a model, or say why not (InstallError). done(model): called for each model put in place (the
        Flash-Next Tinfield uses, then Tinfield)."""
        if self.running():
            raise InstallError("Another download is running: wait for it, or stop it.")
        if plan is None:
            raise InstallError(f"{model}: this model cannot be downloaded from the page.")
        if accept is not True:
            raise InstallError("Accept the licenses first.")
        if plan["blocked"]:
            raise InstallError(plan["blocked"])
        if self.installed(model):
            raise InstallError(f"{label} is already in the model folder.")
        self.cancel_flag.clear()
        stages = ["download", "build", "check"] if plan["build"] else ["download"]
        # _kept: the bytes an earlier install left, all hashed before the download goes on (one bar and one time left over
        # them all, _checked so far: a resume of the DeepSeek Coder read 191.7 GB, 27 min on a hard disk, in 8 files)
        self.job = {"model": model, "label": label, "state": "starting", "stage": "download", "stages": stages,
                    "file": None, "step": 0, "steps": plan["files"], "done": 0, "total": plan["download"], "speed": None,
                    "left_s": None, "build": None, "check": None, "error": None, "started": time.time(), "finished": None,
                    "_kept": plan["kept"], "_checked": 0, "_pace": None}
        self.thread = threading.Thread(target=self._run, args=(plan, done), name="models-install", daemon=True)
        self.thread.start()
        return self.view()

    def cancel(self) -> dict | None:
        if not self.running():
            return self.view()
        self.cancel_flag.set()
        j = self.job_object
        if j is not None:
            j.stop()                                       # the converter and every process it started
        p = self.proc
        if p is not None and p.poll() is None:
            if WINDOWS:
                p.terminate()
            else:
                try:
                    os.killpg(p.pid, 15)                   # its session: the workers too
                except OSError:
                    p.terminate()
        return self.view()

    def view(self) -> dict | None:
        with self.lock:
            if not self.job:
                return None
            # its parts copied under the lock: a build's size, speed and time left read together
            return {**{k: dict(v) if isinstance(v, dict) else v for k, v in self.job.items() if not k.startswith("_")},
                    "now": time.time()}

    def _run(self, plan: dict, done) -> None:
        model = self.job["model"]
        spec = C.MODELS[model]
        try:
            self.parts.mkdir(parents=True, exist_ok=True)
            step = 0
            for owner, e, dest in plan["_files"]:
                step += 1
                ready = dest.parent == self.models            # a pack, put straight in the folder (its part under .install)
                self.parts_for(None if ready else dest.parent)
                self._download(file_name(e), e, dest, step, url=hf_url(e))
                if ready and owner != model and done:      # a pack the model uses (the Flash-Next for Tinfield): served now
                    done(owner)
            self.parts_for(None)
            build = spec.get("build")
            if build:
                self._build(model, spec, build)
            # the model into the router's list before the job says done: the page's next reading finds it there, with its name
            self._set(state="adding", stage="ready", file=None, speed=None, left_s=0, check=None, build=None)
            print(f"[models] installed: {self.job['label']}", flush=True)
            if done:
                done(model)
            self._set(state="done", stage="done", finished=time.time())
        except Cancelled:
            self._set(state="cancelled", finished=time.time(), speed=None, left_s=None)
            print(f"[models] download stopped: {self.job['label']}", flush=True)
        except Exception as e:                            # noqa: BLE001 (any failure is the install's, shown to the page)
            # the Images tab's words for its button ("Install"), said here without a button: this card's shows Resume when the model
            # kept something (a part, a build's folder) and Download when not, and either can follow these two failures
            why = (str(e) or type(e).__name__).replace("; Install downloads it again.", "; the next download fetches it again.").replace(
                ": Install goes on from there.", ": the next download goes on from there.")
            self._set(state="failed", finished=time.time(), error=why, speed=None, left_s=None)
            print(f"[models] download failed: {self.job['label']}: {why}", flush=True)
        finally:
            self.proc = None
            self.parts_for(None)
            for d in (self.work(model), self.parts):       # only when empty: what is kept for a resume stays
                try:
                    d.rmdir()
                except OSError:
                    pass

    def parts_for(self, folder: Path | None) -> None:
        """Where the part being downloaded lives: .install/ for a pack, its own folder for a source (two sources may share
        a name: the checkpoint's README.md and the drafter's)."""
        self.parts = self.models / ".install" if folder is None else folder
        self.parts.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------------------------------------- the build
    @staticmethod
    def _partials(pack: Path) -> list[Path]:
        """Where the converter writes a new pack until it is whole, moved to its name at the end: a hidden file of its own
        beside it (tools/convert/model_sections.py stage_pack; a converter that was killed left its own there), or
        <out>.partial (experts_graft.py, dflash2_graft.py)."""
        return [*pack.parent.glob(f".{escape(pack.name)}.*.partial"), pack.with_name(pack.name + ".partial")]

    def _drop(self, pack: Path) -> None:
        """A pack half made goes, and the converter's partial files (each up to the pack's size) with it."""
        for f in (pack, *self._partials(pack)):
            f.unlink(missing_ok=True)

    def _build(self, model: str, spec: dict, build: dict) -> None:
        work = self.work(model)
        pack = work / spec["pack"]["name"]
        undo = work / "undo"
        log = work / "build.log"
        self._drop(pack)                                   # a pack half made by an earlier try
        if undo.exists():
            shutil.rmtree(undo)
        total = spec["pack"]["size"]
        pace = Pace()                                      # one for all the steps: the same file grows, step after step
        for i, s in enumerate(build["steps"], 1):
            args = [self._arg(a, model, work, pack, undo) for a in s["args"]]
            done = pack.stat().st_size if pack.exists() else 0
            speed, left = pace.note(done, total)
            self._set(state="building", stage="build", file=None, speed=None, left_s=None,
                      build={"what": s["what"], "index": i, "count": len(build["steps"]), "done": done, "total": total,
                             "speed": speed, "left_s": left, "started": time.time()})
            if s["what"] == "copy":                       # (v0.16) the pack of the model it uses, copied as it is
                self._copy_step(args, log, pack, total, pace)
            else:
                self._convert_step(args, log, pack, total, pace)
        self._set(state="verifying", stage="check", build=None)
        if not pack.is_file() or pack.stat().st_size != spec["pack"]["size"] or self._hash(pack, state="verifying") != spec["pack"]["sha256"]:
            self._drop(pack)
            raise InstallError(f"The pack built here is not the one measured (another converter?): it was removed; see {log}.")
        os.replace(pack, self.pack_path(model))
        shutil.rmtree(work, ignore_errors=True)            # its sources, the log, what --undo-dir kept

    def _arg(self, a: str, model: str, work: Path, pack: Path, undo: Path) -> str:
        if a == "{pack}":
            return str(pack)
        if a == "{undo}":
            return str(undo)
        if a.startswith("{pack:"):
            return str(self.pack_path(a[6:-1]))
        if a.startswith("{src:"):
            return str(work / a[5:-1])
        return a

    def _copy_step(self, args: list[str], log: Path, pack: Path, total: int, pace: Pace) -> None:
        """(v0.16) `copy {pack:MODEL} {pack}`: the installed pack of the model it uses, copied whole, for a converter step that adds to
        a pack that exists (convert.py --drafter --into: the Qwen4 with DFlash 2 starts from the Qwen4 pack, which must stay as it is).
        Read in pieces, its progress as a converter step's; a stop or a failure removes the copy."""
        src, dst = Path(args[0]), Path(args[1])
        if dst != pack:
            raise InstallError(f"A copy step writes the pack being made, not {dst}.")
        with open(log, "ab") as f:
            f.write(("\n$ copy " + " ".join(args) + "\n").encode("utf-8", "replace"))
        done = 0
        try:
            with open(src, "rb") as a, open(pack, "wb") as b:
                while True:
                    if self.cancel_flag.is_set():
                        raise Cancelled()
                    n = self._copy_piece(a, b)
                    if not n:
                        break
                    done += n
                    speed, left = pace.note(done, total)
                    with self.lock:
                        j = self.job.get("build")
                        if j:
                            j["done"], j["speed"], j["left_s"] = done, speed, left
        except BaseException:
            self._drop(pack)
            raise
        if done != src.stat().st_size:
            self._drop(pack)
            raise InstallError(f"The copy of {src.name} stopped at {_gb(done)}.")

    @staticmethod
    def _copy_piece(a, b) -> int:
        piece = a.read(COPY_CHUNK)
        b.write(piece)
        return len(piece)

    def _convert_step(self, args: list[str], log: Path, pack: Path, total: int, pace: Pace) -> None:
        cmd = [self.python, "-B", str(self.converter()), *args]
        # its lines name the pack: in UTF-8, as the log is read back, whatever the machine's code page (a folder it cannot
        # write ended the converter on its last line, with the pack whole)
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8:replace")
        with open(log, "ab") as f:
            f.write(("\n$ " + " ".join(cmd) + "\n").encode("utf-8", "replace"))
            f.flush()
            if WINDOWS:
                self.job_object = _Job(CAP)
                self.proc = subprocess.Popen(cmd, cwd=self.root, env=env, stdin=subprocess.DEVNULL, stdout=f,
                                             stderr=subprocess.STDOUT, creationflags=0x4 | 0x4000)   # SUSPENDED | BELOW_NORMAL
                try:
                    self.job_object.start(self.proc)
                except Exception:
                    self.proc.kill()
                    raise
            else:
                self.proc = subprocess.Popen(cmd, cwd=self.root, env=env, stdin=subprocess.DEVNULL, stdout=f,
                                             stderr=subprocess.STDOUT, start_new_session=True)
                try:                                       # low priority, before it starts its workers (they inherit it)
                    os.setpriority(os.PRIO_PROCESS, self.proc.pid, 10)
                except (OSError, AttributeError):
                    pass
        try:
            code = self._watch(pack, total, pace)
        finally:
            if self.job_object is not None:
                self.job_object.close()
                self.job_object = None
        self.proc = None
        if self.cancel_flag.is_set():
            self._drop(pack)
            raise Cancelled()
        if code != 0:
            self._drop(pack)
            raise InstallError(f"The converter stopped (exit code {code}): {self._last_line(log)}")

    def _watch(self, pack: Path, total: int, pace: Pace) -> int:
        """Until the converter ends: its processes capped, the RAM watched, the pack's size as the progress, its speed and
        the time left measured on it."""
        try:
            import psutil
        except ImportError:
            psutil = None
        while True:
            code = self.proc.poll()
            if code is not None:
                return code
            if self.job_object is not None:
                self.job_object.cap_all()
            if psutil is not None:
                avail = psutil.virtual_memory().available
                if avail < RAM_FLOOR:
                    self.cancel_flag.set()
                    self.cancel()
                    self.proc.wait()
                    self._drop(pack)
                    raise InstallError(f"The machine ran short of memory ({_gb(avail)} available): the build was stopped.")
            for f in (*self._partials(pack), pack):        # a new pack grows there; a drafter step adds to the pack itself
                try:
                    n = f.stat().st_size
                except OSError:
                    continue
                speed, left = pace.note(n, total)
                with self.lock:
                    b = self.job.get("build")
                    if b:
                        b["done"], b["speed"], b["left_s"] = n, speed, left
                break
            time.sleep(BEAT)

    @staticmethod
    def _last_line(log: Path) -> str:
        try:
            lines = [x.strip() for x in log.read_text(encoding="utf-8", errors="replace").splitlines() if x.strip()]
            return lines[-1][:300] if lines else f"see {log}"
        except OSError:
            return f"see {log}"

    def _hash(self, path: Path, keep: bool = False, state: str = "checking"):
        """The Images installer's hash, with its progress, its speed and the time left (a 190 GB pack takes half an hour
        on a hard disk). "checking", what an earlier install left: one bar over all of it (_kept), file after file;
        "verifying", the pack just built: that file."""
        import hashlib
        from serve.images_install import CHUNK
        size = path.stat().st_size
        with self.lock:
            j = self.job
            if state == "checking":
                base = j["_checked"]
                total = max(j["_kept"], base + size)
                if j["_pace"] is None:
                    j["_pace"] = Pace(base)
                pace = j["_pace"]
            else:
                base, total, pace = 0, size, Pace()
        speed, left = pace.note(base, total)
        self._set(state=state, check={"done": base, "total": total, "speed": speed, "left_s": left})
        h = hashlib.sha256()
        n = 0
        with open(path, "rb") as f:
            while b := f.read(CHUNK):
                h.update(b)
                n += len(b)
                speed, left = pace.note(base + n, total)
                with self.lock:
                    c = self.job["check"]
                    c["done"], c["speed"], c["left_s"] = base + n, speed, left
                if self.cancel_flag.is_set():
                    raise Cancelled()
        if state == "checking":
            with self.lock:
                self.job["_checked"] = base + n
        self._set(check=None)
        return h if keep else h.hexdigest()

    # --------------------------------------------------------------------------------------------- what is kept
    def kept(self) -> list[dict]:
        """The sources an earlier install left under .install/ (for a resume), by model."""
        out = []
        if self.running():
            return out
        base = self.models / ".install"
        for model in C.MODELS:
            d = base / model
            if d.is_dir():
                try:
                    n = sum(size_of(p) or 0 for p in d.rglob("*"))
                except OSError:                            # removed meanwhile (Remove, from another request)
                    continue
                out.append({"model": model, "label": C.MODELS[model]["label"], "bytes": n})
        for model, spec in C.MODELS.items():
            src = spec.get("source")
            n = size_of(base / (src["path"] + ".part")) if src else None
            if n is not None:
                out.append({"model": model, "label": spec["label"], "bytes": n})
        return out

    def clear(self, model: str) -> list[dict]:
        """Remove what an earlier install of `model` left (its folder under .install/, its part)."""
        if self.running():
            raise InstallError("A download is running: stop it first.")
        if model not in C.MODELS:
            raise InstallError(f"unknown model: {model!r}")
        base = self.models / ".install"
        d = base / model
        if d.is_dir():
            shutil.rmtree(d)
        src = C.MODELS[model].get("source")
        if src:
            (base / (src["path"] + ".part")).unlink(missing_ok=True)
        try:
            base.rmdir()
        except OSError:
            pass
        return self.kept()


class ModelsFolder:
    """The catalog against the model folder and the router: what /api/models shows, and the installs."""

    def __init__(self, folder: str, root: Path, opener=None, python: str | None = None):
        self.folder = Path(folder)
        self.installer = PackInstaller(folder, root, python=python, opener=opener)
        self.served: dict[str, str] = {}       # catalog model -> the name the router serves it under
        self.configured: dict[str, str] = {}   # catalog model the user's config (or command line) serves -> that name
        self.unavailable: dict[str, str] = {}  # catalog model in the folder that cannot be served here -> why
        self.on_installed = None               # on_installed(model): the server adds it to the router
        self.on_removed = None                 # on_removed(model): the server takes it out of the router, or raises why not
        # (Lapilli) the server checks the folder's packs after it listens (server.register): neither an install nor a Remove
        # until it has, as they read and change the folder it reads
        self.starting = False
        self._gate = threading.Lock()          # an install starts or a pack is removed, one at a time
        # (Lapilli) a number that changes with what /api/models says beyond a download's progress (one started, ended,
        # stopped or cleared, a pack removed): /metrics carries it, and every page open on About reads the catalog again at
        # once, not at its next reading 20 s later (a second window showed a removed model in neither list meanwhile)
        self._revs = itertools.count(1)
        self.rev = 0

    def present(self) -> list[str]:
        """The catalog's packs in the folder, at their exact name and size."""
        return [k for k, m in C.MODELS.items() if m["pack"] and self.installer.installed(k)]

    def entry(self, model: str) -> dict:
        """The config entry the server builds a catalog pack's service from."""
        return {"model": str(self.installer.pack_path(model)), "alias": model, **C.MODELS[model]["settings"]}

    def short_of_cards(self, model: str) -> str | None:
        """Why the catalog's `model` cannot run here with its measured settings (short_of_cards), before the engine is asked."""
        return short_of_cards(C.MODELS[model], machine())

    def match(self, path: str) -> str | None:
        """The catalog model a configured file is (same name and size), if any."""
        p = Path(path)
        for k, m in C.MODELS.items():
            if m["pack"] and p.name == m["pack"]["name"]:
                try:
                    if p.stat().st_size == m["pack"]["size"]:
                        return k
                except OSError:
                    return None
        return None

    def state(self) -> dict:
        job = self.installer.view()
        mach = machine()
        rows = []
        for k, m in C.MODELS.items():
            if k in self.configured or k in self.served:
                state = "served"
            elif m["pack"] and self.installer.installed(k):
                state = "installed"
            else:
                state = "absent"
            plan = self.installer.plan(k) if state == "absent" else None
            rows.append({"id": k, "label": m["label"], "description": m["description"],
                         "name": self.configured.get(k) or self.served.get(k), "state": state,
                         "unavailable": self.unavailable.get(k) if state == "installed" else None,
                         "size": m["pack"]["size"] if m["pack"] else None, "needs": m["needs"], "fits": fits(m, mach),
                         "build": "build" in m,
                         "install": None if plan is None else {x: y for x, y in plan.items() if not x.startswith("_")},
                         "measured": m["pack"] is not None,
                         # (Lapilli) About > Models' "Remove": whether the page may delete its pack, else why not
                         **self._remove_view(k, state)})
        return {"folder": str(self.folder), "free": shutil.disk_usage(self.installer._existing(self.folder)).free,
                "machine": {"gpus": len(mach["gpus"]), "ram_total": mach["ram_total"]},
                "models": rows, "install_job": job, "kept": self.installer.kept(), "now": time.time()}

    def install(self, model: str, accept) -> dict:
        if model not in C.MODELS:
            raise InstallError(f"unknown model: {model!r}")
        if model in self.configured or model in self.served:
            raise InstallError(f"{C.MODELS[model]['label']} is already on this server.")
        if self.starting:
            raise InstallError("The server is still checking its models: try again in a moment.")
        with self._gate:            # (Lapilli) never while a pack is being removed: a build may read another model's pack
            job = self.installer.start(model, C.MODELS[model]["label"], self.installer.plan(model), accept, done=self._done)
            self.rev = next(self._revs)
            return job

    def cancel(self) -> dict | None:
        out = self.installer.cancel()
        self.rev = next(self._revs)
        return out

    def clear(self, model: str) -> list[dict]:
        out = self.installer.clear(model)
        self.rev = next(self._revs)
        return out

    # (Lapilli) About > Models' "Remove": a catalog pack this model folder holds goes from the disk, after the router lets go of
    # it. Never a file the user's config names (even in this folder) nor one a link points out of the folder: the page deletes
    # only what it may have put there. Not while a download runs (its disk counts and its "uses" read the folder).
    def removable(self, model: str) -> str | None:
        """Why `model`'s pack cannot be removed from the page, or None. The model in service is the router's to refuse."""
        m = C.MODELS.get(model)
        if m is None or not m["pack"]:
            return f"unknown model: {model!r}"
        if self.starting:
            return "the server is still checking its models: try again in a moment"
        if model in self.configured:
            return "the server's config names it: remove it there"
        if not self.installer.installed(model):
            return "it is not in the model folder"
        pack = self.installer.pack_path(model)
        if pack.is_symlink() or pack.resolve().parent != self.folder.resolve():
            return "its file is a link out of the model folder: the page leaves it"
        if self.installer.running():
            return "a download is running: wait for it to end"
        return None

    def _remove_view(self, model: str, state: str) -> dict:
        """What a row says of Remove: {"removable", "remove_why"}; both empty for a model the page never deletes (not in the
        folder, or one the config names): the page offers no Remove there."""
        if state == "absent" or model in self.configured:
            return {"removable": False, "remove_why": None}
        why = self.removable(model)
        return {"removable": why is None, "remove_why": why}

    def remove(self, model: str) -> dict:
        """Remove `model`'s pack: the router lets go of it first (on_removed raises InstallError when it is loaded, waited
        for, the first or the only model), then the file goes. {"removed": model, "label", "freed": bytes}."""
        with self._gate:
            why = self.removable(model)
            if why:
                raise InstallError(why[0].upper() + why[1:] + ".")
            pack = self.installer.pack_path(model)
            if model in self.served:
                if self.on_removed is None:
                    raise InstallError("This server cannot take a model out of its list.")
                self.on_removed(model)
                self.served.pop(model, None)
            size = pack.stat().st_size
            try:
                pack.unlink()       # the pack only: what a download keeps under .install/ has its own Remove
            except OSError as e:    # the router let go of it: the row says "In the model folder", with Remove again
                raise InstallError(f"Its file could not be deleted: {e.strerror or e}.") from None
            self.unavailable.pop(model, None)
            self.rev = next(self._revs)
        print(f"[models] {model} removed: {pack} ({size} bytes)", flush=True)
        return {"removed": model, "label": C.MODELS[model]["label"], "freed": size}

    def _done(self, model: str) -> None:
        try:
            self._add(model)
        finally:
            self.rev = next(self._revs)

    def _add(self, model: str) -> None:
        if self.on_installed is not None and model not in self.served and model not in self.configured:
            short = self.short_of_cards(model)          # as at start (server.catalog_models): never asked of the engine
            if short:
                self.unavailable[model] = short
                print(f"[models] {model} could not be added: {short}", flush=True)
                return
            try:
                self.on_installed(model)
            except Exception as e:                        # noqa: BLE001 (the row says why it could not be added)
                self.unavailable[model] = str(e) or type(e).__name__
                print(f"[models] {model} could not be added: {e}", flush=True)
