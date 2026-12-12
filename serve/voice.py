"""(Lapilli, v0.14) The voice: talk to the model of this server and hear it answer, all on this machine.

Around the chat model, unchanged: something listens, writes down what was said, and says the answer. This module holds the
settings (the page's, kept beside its others; the command line and --config win), decides which ear and where from what is
installed and what is free (serve/voice_place.py), starts the companions when a conversation needs them and stops them when
nobody has spoken for a while (serve/voice_companions.py). The conversation itself is serve/voice_session.py's; its words reach
the model as typed ones do, by the page, so the engine, its speed and its answers are what they were.

Off, the default, nothing runs and nothing is loaded. Not on the chat model's cards unless the user says so: a model that
loads on a card an ear sits on finds it free (leave(), which the service calls first)."""
from __future__ import annotations

import collections
import contextlib
import json
import os
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from serve import voice_catalog as C
from serve.page_conversations import _write
from serve.util import vram
from serve.voice_companions import CompanionError, CpuEar, Detectors, PocketServer, WhisperServer
from serve.voice_install import VoiceInstaller
from serve.voice_place import ENGINES, Card, Place, place, place_ear

IDLE_S = 600.0                               # the companions stop after this long without a conversation
SESSIONS_MAX = 4                             # conversations at once: each microphone, the ear and the voice are shared
MOUTHS_MAX = 2                               # voices kept started: the one in use, and the one before (or another language's)
STYLE_MAX = 2000
SAMPLES = {"fr": "Bonjour ! Je suis la voix de ton assistant. De quoi veux-tu parler ?",
           "en": "Hello! I am your assistant's voice. What would you like to talk about?"}
DEFAULTS = {
    "on": False,
    "language": "auto",                      # or one of C.LANGUAGES: an ear that is told the language hears it better
    "voice": {lang: C.default_voice(lang) for lang in C.LANGUAGES},
    "ear": "auto",                           # or one of C.EARS
    "ear_place": "auto",                     # "auto", "cpu", "card:N"
    "voice_place": "auto",
    "hands_free": True,                      # the end of a sentence is heard; False: a button held down
    "patience": 2.0,                         # seconds of silence that end a sentence left in the air
    "thinking": False,                       # whether the model thinks before a spoken answer
    "https": False,                          # https on the server's address too, for the microphones of other devices (serve/tls.py)
    "style": None,                           # what the model is told for a spoken answer; None: the page's own sentence
}


# the sounds people make while they listen or look for a word (hum, mmh, mm-hmm, uh-huh, euh, heu, ah, oh, um): no message, and no
# reason to stop the voice
_HUM, _GAP = r"(?:h+u*m+|m+h*m*|h*e+u+h*|h*u+h+|u+m+|[aeo]+h+)", r"[\s.,;:!?…-]"
HUMS = re.compile(rf"{_HUM}(?:{_GAP}+{_HUM})*{_GAP}*", re.IGNORECASE)


class VoiceError(ValueError):
    """What the voice refuses or cannot do: a sentence, and a code the page says in its language."""

    def __init__(self, message: str, code: str = "", about: dict | None = None):
        super().__init__(message)
        self.code, self.about = code, about or {}


@dataclass
class VoiceConfig:
    folder: str                                              # where Download puts its files: models/voice
    whisper: str | list = ""                                 # whisper-server's program; "": no ear on a card
    fixed: dict = field(default_factory=dict)                # the settings the command line or --config gives


def check(key: str, value, cards=None):
    """A setting as it is kept; VoiceError says why not. cards: the numbers of this machine's (None: not checked)."""
    if key in ("on", "hands_free", "thinking", "https"):
        if not isinstance(value, bool):
            raise VoiceError(f"{key}: true or false")
        return value
    if key == "language":
        if value != "auto" and value not in C.LANGUAGES:
            raise VoiceError(f"language: auto, {', '.join(C.LANGUAGES)}")
        return value
    if key == "voice":
        if not isinstance(value, dict) or not value:
            raise VoiceError('voice: {"fr": "pocket:estelle", ...}')
        for lang, v in value.items():
            try:
                C.voice_item(v if isinstance(v, str) else "", lang)
            except ValueError as e:
                raise VoiceError(str(e)) from None
        return dict(value)
    if key == "ear":
        if value != "auto" and value not in C.EARS:
            raise VoiceError(f"ear: auto, {', '.join(C.EARS)}")
        return value
    if key in ("ear_place", "voice_place"):
        ok = value in ("auto", "cpu") or (isinstance(value, str) and value.startswith("card:") and value[5:].isdecimal()
                                          and value[5:].isascii() and (cards is None or int(value[5:]) in cards))
        if not ok:
            raise VoiceError(f"{key}: auto, cpu, or card:N for a card of this machine")
        return value
    if key == "patience":
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0.5 <= value <= 5.0:
            raise VoiceError("patience: from 0.5 to 5 seconds")
        return round(float(value), 1)
    if key == "style":
        if value is not None and (not isinstance(value, str) or len(value) > STYLE_MAX):
            raise VoiceError(f"style: at most {STYLE_MAX} characters")
        return value
    raise VoiceError(f"{key}: not a setting of the voice")


class Voice:
    def __init__(self, cfg: VoiceConfig, router, keep: Path, installer: VoiceInstaller | None = None):
        self.cfg, self.router, self.keep = cfg, router, Path(keep)
        self.folder = Path(os.path.abspath(cfg.folder))      # the companions run from another folder
        self.installer = installer or VoiceInstaller(str(self.folder))
        self.installer.folder = self.installer.models = self.folder
        self.rev = int(time.time() * 1000)                   # moves with every change: the open pages read the state again
        self.kept = self._load()
        # one lock a companion: starting the ear does not hold the voice back
        self._locks = {"listen": threading.Lock(), "ear": threading.Lock(), "mouth": threading.Lock()}
        self.detectors: Detectors | None = None
        self.ear_now: tuple | None = None                    # (what it was chosen from, its Place, its process)
        self.mouths: collections.OrderedDict = collections.OrderedDict()      # (language, voice) -> its process
        self.sessions: set = set()
        self._sessions_lock = threading.Lock()
        self.used = time.monotonic()
        self._caps: dict[int, str | None] = {}
        self._closing = threading.Event()
        threading.Thread(target=self._watch, name="voice-idle", daemon=True).start()

    # ------------------------------------------------------------------------------------------------ the settings
    def _load(self) -> dict:
        try:
            data = json.loads(self.keep.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        out = {}
        for k, v in (data.items() if isinstance(data, dict) else ()):
            try:
                out[k] = check(k, v)
            except VoiceError:                               # a value of another version: its default
                pass
        return out

    @property
    def settings(self) -> dict:
        out = {**DEFAULTS, **self.kept, **self.cfg.fixed}
        out["voice"] = {**DEFAULTS["voice"], **self.kept.get("voice", {}), **self.cfg.fixed.get("voice", {})}
        return out

    @property
    def on(self) -> bool:
        return self.settings["on"]

    def change(self, want: dict) -> dict:
        """Change settings from the page: all of them or none, kept on disk, applied at the next sentence."""
        if not want:
            raise VoiceError("no setting given")
        new, cards = dict(self.kept), {c.index for c in self.cards()}
        for k, v in want.items():
            v = check(k, v, cards)
            if k in self.cfg.fixed and v != self.cfg.fixed[k]:
                raise VoiceError(f"{k}: set when the server was started (the command line or its configuration file)", "fixed")
            new[k] = {**self.kept.get("voice", {}), **v} if k == "voice" else v
        if "https" in want:
            self._https(want["https"])
        self.keep.parent.mkdir(parents=True, exist_ok=True)
        _write(self.keep, (json.dumps(new, indent=1, ensure_ascii=False) + "\n").encode("utf-8"))
        self.kept = new
        self.touch()
        if not self.on:
            for s in list(self.sessions):
                s.end("off")
            self.stop()
        return self.state()

    def _https(self, on: bool) -> None:
        door = getattr(self.router, "door", None)
        if not on:
            if door is not None:
                door.close()
        elif door is None:
            raise VoiceError("this server cannot answer https", "https")
        elif door.context is None:
            try:
                door.open()
            except (OSError, ValueError) as e:
                raise VoiceError(f"https could not be turned on: {e}", "https") from None

    def touch(self) -> None:
        self.rev = max(self.rev + 1, int(time.time() * 1000))

    # ------------------------------------------------------------------------------------------- what is here, what is free
    def ears_here(self) -> set[str]:
        return {k for k in C.EARS if self.installer.installed(f"ear:{k}") and (k != "whisper" or self.cfg.whisper)}

    def _held(self) -> set[int]:
        """The cards this server's engines hold or will want back: the chat model shown (loaded or not: it loads at the next
        question), any other that is loaded, and the images' card once an image model is there."""
        held: set[int] = set()
        if self.router.engines:                              # none yet: the models are still being checked
            shown = self.router.replicas_for(self.router.shown())
            for s in list(self.router.engines):
                if s.loaded() or s.loading or any(s is r for r in shown):
                    held.update(getattr(s, "gpu_indices", None) or ())
        images = getattr(self.router, "images", None)
        if images is not None and images.files():
            held.add(images.cfg.card)
        return held

    def _v100(self, index: int) -> bool:
        """Lapilli runs on V100 cards only, its companions too; a card that cannot be asked is left out."""
        if index not in self._caps:
            from serve.images import card_compute_cap
            self._caps[index] = card_compute_cap(index)
        return self._caps[index] == "7.0"

    def cards(self) -> list[Card]:
        held, out = self._held(), []
        mine = self.ear_now[1] if self.ear_now and self.ear_now[2].alive() else None
        for i in range(vram.gpu_count()):
            free = vram.free_mib(i)
            if free is None or not self._v100(i):
                continue
            if mine is not None and mine.card == i:          # what our own ear holds there is not lost to it
                free += ENGINES[mine.engine].card_mib or 0
            out.append(Card(i, free, i in held))
        return out

    @staticmethod
    def ram_free_mib() -> int | None:
        try:
            import psutil
            return psutil.virtual_memory().available >> 20
        except Exception:                                    # unknown: the placement does without
            return None

    def ear_place(self, lang: str, cards: list[Card] | None = None) -> Place:
        s = self.settings
        ram = self.ram_free_mib()
        if ram is not None and self.ear_now and self.ear_now[2].alive():
            ram += ENGINES[self.ear_now[1].engine].ram_mib   # the one that runs now would make way
        return place_ear(self.cards() if cards is None else cards, s["ear_place"], s["ear"], lang, self.ears_here(), ram)

    def voice_place(self, lang: str, cards: list[Card] | None = None) -> Place:
        voice = self.settings["voice"][lang]
        p = place(voice.partition(":")[0], self.cards() if cards is None else cards, self.settings["voice_place"],
                  None if (lang, voice) in self.mouths else self.ram_free_mib())
        if not self.installer.installed(C.voice_item(voice, lang)):
            return Place(p.engine, None, "missing")
        return p

    def needs(self) -> list[str]:
        """What the settings ask for and is not here yet: the items one click of the page downloads."""
        s = self.settings
        langs = [s["language"]] if s["language"] != "auto" else list(C.LANGUAGES)
        ear = self.ear_place(s["language"])
        want = ["listen"] + ([f"ear:{ear.engine}"] if ear.reason == "missing" else [])
        # every language the ear may hear has a voice to answer it; in "auto", the first one at least
        want += [C.voice_item(s["voice"][lang], lang) for lang in (langs if s["language"] != "auto" else langs[:1])]
        return [k for k in want if not self.installer.installed(k)]

    # --------------------------------------------------------------------------------------------------- the companions
    def _log(self, name: str) -> Path:
        return self.folder / "logs" / f"{name}.log"

    def _python(self) -> tuple[str, str]:
        base = self.folder / C.runtime_folder()
        return str(base / "python" / ("python.exe" if os.name == "nt" else "bin/python3.11")), str(base / "packages")

    @staticmethod
    def threads() -> int:
        return max(2, min(6, (os.cpu_count() or 4) // 2))

    def _need(self, item: str) -> None:
        if not self.installer.installed(item):
            raise VoiceError(f"the files of « {item} » are not here yet: download them in About > Voice", "missing",
                             {"item": item})

    def _pocket(self, item: str) -> str | list:
        """pocket-tts, where its archive was opened."""
        for f in (self.folder / "programs/pocket-tts-3.3.0").rglob("pocket-tts*"):
            if f.is_file() and f.name in ("pocket-tts", "pocket-tts.exe"):
                return str(f)
        raise VoiceError("pocket-tts is not in its folder: remove the voice's files and download them again", "missing", {"item": item})

    def listening(self) -> Detectors:
        """The detectors, started if they are not."""
        with self._locks["listen"]:
            if self.detectors is None or not self.detectors.alive():
                if self.detectors is not None:
                    self.detectors.stop()                    # it died: its pipes are closed too
                self._need("listen")
                d = Detectors(*self._python(), str(self.folder / "listen/silero-vad-6.3.onnx"),
                              str(self.folder / "listen/smart-turn-v3.2-cpu.onnx"), self._log("listen"), self.threads())
                d.start()
                self.detectors = d
            return self.detectors

    def ear(self, lang: str):
        """The ear for this language setting, started where it belongs; the one that runs stays as long as nothing it was
        chosen from has changed (the settings, the chat model's cards, what is installed)."""
        with self._locks["ear"]:
            s = self.settings
            basis = (s["ear"], s["ear_place"], lang, frozenset(self._held()), frozenset(self.ears_here()))
            if self.ear_now and self.ear_now[0] == basis and self.ear_now[2].alive():
                return self.ear_now[2]
            p = self.ear_place(lang)
            if p.where is None:
                raise VoiceError(_why(p, "the ear"), p.reason, {"place": p.as_dict()})
            if self.ear_now:
                old, proc = self.ear_now[1], self.ear_now[2]
                if proc.alive() and (old.engine, old.where) == (p.engine, p.where):
                    self.ear_now = (basis, p, proc)
                    return proc
                proc.stop()
                self.ear_now = None
            folder = self.folder / "ears" / p.engine
            if p.engine == "whisper":
                proc = WhisperServer(self.cfg.whisper, str(folder / "ggml-large-v3-turbo.bin"), self._log("ear"))
                proc.start(p.card)
            else:
                self._need("listen")
                proc = CpuEar(*self._python(), p.engine, str(folder), self._log("ear"), self.threads())
                proc.start()
            self.ear_now = (basis, p, proc)
            self.touch()
            print(f"[server] voice: {C.EARS[p.engine].label} listens on {_where(p)}", flush=True)
            return proc

    def mouth(self, lang: str, voice: str | None = None) -> PocketServer:
        """The voice of a language, started if it is not."""
        voice = voice or self.settings["voice"][lang]
        with self._locks["mouth"]:
            key = (lang, voice)
            m = self.mouths.get(key)
            if m is not None:
                if m.alive():
                    self.mouths.move_to_end(key)
                    return m
                self.mouths.pop(key).stop()
            item = C.voice_item(voice, lang)
            self._need(item)
            engine, _, name = voice.partition(":")
            p = place(engine, [], "cpu", self.ram_free_mib())
            if p.where is None:
                raise VoiceError(_why(p, "the voice"), p.reason, {"place": p.as_dict()})
            while len(self.mouths) >= MOUTHS_MAX:
                self.mouths.popitem(last=False)[1].stop()
            m = PocketServer(self._pocket(item), self.folder / "pocket" / item.partition(":")[2], self._log("voice"))
            m.start(name)
            self.mouths[key] = m
            self.touch()
            return m

    def hear(self, pcm: bytes, lang: str) -> dict:
        """What was said in this sound (16 kHz, 16-bit, mono): {"text", "lang", "ms"}; no words: an empty text."""
        ear = self.ear(lang)
        self.used = time.monotonic()
        out = ear.hear(pcm, lang)
        text = out["text"].strip()
        if not any(c.isalnum() for c in text) or HUMS.fullmatch(text):         # « ... » on a noise, « Hum. » from a listener
            text = ""
        heard = out.get("lang") or (lang if lang != "auto" else None)
        return {"text": text, "lang": heard if heard in C.LANGUAGES else None, "ms": out["ms"]}

    def say(self, text: str, lang: str, voice: str | None = None, lead: float = 0.0):
        """A sentence spoken: 24 kHz, 16-bit, mono, in pieces as they are made, without the silences the voice puts around it and
        at the level of the others; lead: the seconds of silence before it."""
        from serve.voice_sound import Trim                   # numpy: not loaded by a server whose voice is off
        self.used = time.monotonic()
        voice = voice or self.settings["voice"][lang]
        trim = Trim(lead, C.gain(voice))
        with contextlib.closing(self.mouth(lang, voice).say(text)) as pieces:      # left halfway: the companion stops too
            for pcm in pieces:
                if out := trim.feed(pcm):
                    yield out
        if out := trim.end():
            yield out

    def sample(self, voice: str, lang: str) -> bytes:
        """A voice presenting itself, as a WAV (the page's ▶)."""
        from serve.voice_companions import RATE_OUT, wav
        C.voice_item(voice, lang)                            # a ValueError for a voice that does not exist
        return wav(b"".join(self.say(SAMPLES[lang], lang, voice)), RATE_OUT)

    def warm(self, lang: str) -> None:
        """Start what a conversation in this language needs, the three at once; the first failure is raised."""
        errors: list = []

        def run(f, *a):
            try:
                f(*a)
            except (VoiceError, CompanionError, OSError) as e:
                errors.append(e)
        spoken = lang if lang != "auto" else next(iter(C.LANGUAGES))
        jobs = [threading.Thread(target=run, args=a, daemon=True)
                for a in ((self.listening,), (self.ear, lang), (self.mouth, spoken))]
        for t in jobs:
            t.start()
        for t in jobs:
            t.join()
        if errors:
            raise errors[0]

    # ------------------------------------------------------------------------------------------------------ the end
    def leave(self, cards) -> None:
        """The chat model is about to load on these cards: the ear that sits on one leaves it first. The next sentence finds it
        another place."""
        with self._locks["ear"]:
            if self.ear_now and self.ear_now[1].card is not None and self.ear_now[1].card in set(cards or ()):
                print(f"[server] voice: the ear leaves card {self.ear_now[1].card} to the chat model", flush=True)
                self.ear_now[2].stop()
                self.ear_now = None
                self.touch()

    def stop(self) -> None:
        """Stop every companion; the next conversation starts them again."""
        with self._locks["listen"]:
            d, self.detectors = self.detectors, None
        with self._locks["ear"]:
            e, self.ear_now = self.ear_now, None
        with self._locks["mouth"]:
            ms = list(self.mouths.values())
            self.mouths.clear()
        for p in [d, e[2] if e else None, *ms]:
            if p is not None:
                p.stop()

    def running(self) -> dict:
        ear = self.ear_now
        return {"listen": bool(self.detectors and self.detectors.alive()),
                "ear": ear[1].as_dict() if ear and ear[2].alive() else None,
                "voices": [{"lang": k[0], "voice": k[1]} for k, m in list(self.mouths.items()) if m.alive()]}

    def _watch(self) -> None:
        while not self._closing.wait(5.0):
            if self.sessions:
                self.used = time.monotonic()
            elif time.monotonic() - self.used > IDLE_S and any(self.running().values()):
                print("[server] voice: nobody has spoken for a while, its companions stop", flush=True)
                self.stop()
                self.touch()

    def close(self) -> None:
        self._closing.set()
        self.installer.cancel()
        for s in list(self.sessions):
            s.end("stopping")
        self.stop()

    # ------------------------------------------------------------------------------------------------------ the sessions
    def enter(self, session) -> None:
        with self._sessions_lock:
            if not self.on:
                raise VoiceError("the voice mode is off: turn it on in About > Voice", "off")
            if len(self.sessions) >= SESSIONS_MAX:
                raise VoiceError(f"{SESSIONS_MAX} voice conversations are open on this server already", "busy")
            self.sessions.add(session)

    def left(self, session) -> None:
        with self._sessions_lock:
            self.sessions.discard(session)
        self.used = time.monotonic()

    # ------------------------------------------------------------------------------------------------------ for the page
    def summary(self) -> dict:
        """For /metrics: whether the page shows its microphone, and whether to read the rest again."""
        door = getattr(self.router, "door", None)
        return {"on": self.on, "rev": self.rev, "sessions": len(self.sessions), "https": bool(door and door.context)}

    def state(self) -> dict:
        job = self.installer.view()                          # first: a finished download has put all its files when it says so
        s, cards, door = self.settings, self.cards(), getattr(self.router, "door", None)
        langs = [s["language"]] if s["language"] != "auto" else list(C.LANGUAGES)
        items = {}
        for k, i in self.installer.items.items():
            here = self.installer.installed(k)
            items[k] = {"kind": i.kind, "label": i.label, "installed": here, "bytes": sum(f.size for f in i.files),
                        "plan": None if here else self.installer.plan(k),
                        "usable": k != "ear:whisper" or bool(self.cfg.whisper)}
        return {"configured": True, "rev": self.rev, "settings": s, "fixed": sorted(self.cfg.fixed), "kept": sorted(self.kept),
                "languages": [{"id": k, "name": v[0]} for k, v in C.LANGUAGES.items()], "voices": C.voices(),
                "ears": [{"id": k, "label": e.label, "by": e.by, "told": e.told, "guesses": e.guesses,
                          "languages": None if e.languages is None else len(e.languages)} for k, e in C.EARS.items()],
                "items": items, "needs": self.needs(), "job": job,
                "cards": [{"index": c.index, "free_mib": c.free_mib, "chat": c.chat} for c in cards],
                "places": {"ear": self.ear_place(s["language"], cards).as_dict(),
                           "voice": {lang: self.voice_place(lang, cards).as_dict() for lang in langs}},
                "running": self.running(), "sessions": len(self.sessions), "sessions_max": SESSIONS_MAX,
                "door": door and {"on": bool(door.context), "own": door.own, "hosts": door.hosts, "port": door.port}}

    def install(self, keys, accept) -> dict:
        out = self.installer.start(keys, accept, done=self.touch)
        self.touch()
        return out

    def install_cancel(self) -> dict | None:
        return self.installer.cancel()

    def remove(self, key: str) -> dict:
        """Delete an item's files; what runs from them stops first."""
        self.stop()
        self.installer.remove(key)
        self.touch()
        return self.state()


def _where(p: Place) -> str:
    return "the processor" if p.where == "cpu" else f"card {p.card}"


def _why(p: Place, what: str) -> str:
    """A placement that gives nothing, in a sentence (the page has its own, from the code)."""
    size = f" ({(p.need_mib or 0) / 1024:.1f} GB needed, {(p.free_mib or 0) / 1024:.1f} free)" if p.free_mib is not None else ""
    return {"missing": f"{what}: its files are not here yet, download them in About > Voice",
            "no_room": f"{what}: not enough free memory on card {p.card}{size}",
            "no_card": f"{what}: this machine has no card {p.card}",
            "no_free_card": f"{what}: no card is free of the chat model, and this one needs a card",
            "no_cpu": f"{what}: this one needs a card, it does not run well on the processor",
            "no_ram": f"{what}: not enough free memory in this machine{size}",
            "language": f"{what}: this one does not know the language set, or must be told one"}.get(p.reason, f"{what}: {p.reason}")
