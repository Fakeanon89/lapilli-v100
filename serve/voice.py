"""(Lapilli, v0.14) The voice: talk to the model of this server and hear it answer, all on this machine.

Around the chat model, unchanged: something listens, writes down what was said, and says the answer. This module holds the
settings (the page's, kept beside its others; the command line and --config win), decides which ear and where from what is
installed and what is free (serve/voice_place.py), starts the companions when a conversation needs them and stops them when
nobody has spoken for a while (serve/voice_companions.py). The conversation itself is serve/voice_session.py's; its words reach
the model as typed ones do, by the page, so the engine, its speed and its answers are what they were.

Off, the default, nothing runs and nothing is loaded. Not on the chat model's cards unless the user says so: a model that
loads on a card an ear sits on finds it free (leave(), which the service calls first)."""
from __future__ import annotations

import base64
import collections
import contextlib
import difflib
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
from serve.voice_companions import RATE_IN, RATE_OUT, CompanionError, Detectors, PocketServer, Speech
from serve.voice_install import VoiceInstaller
from serve.voice_people import People
from serve.voice_place import ENGINES, Card, Place, place, place_ear
from serve.voice_text import guess_language, spoken, unfinished, without_fillers

IDLE_S = 600.0                               # the companions stop after this long without a conversation nor a request
BUSY_S = 30.0                                # how long one more voice waits for one of those that speak to end its sentence
WATCH_S = 5.0
SESSIONS_MAX = 4                             # conversations at once: each microphone, the ear and the voice are shared
BACK_S = 90.0                                # a conversation whose link broke is gone on with until then
SLOW = 2                                     # after this many conversations in a row whose filter this processor could not keep up with, the
                                             # filter nobody asked for ("near") is left out, until it is asked for
MOUTHS_MAX = 2                               # voices kept started: the one in use, and the one before (or another language's); Qwen3-TTS's
                                             # speakers share one process
STYLE_MAX = 2000
SAMPLES = {"fr": "Bonjour ! Je suis la voix de ton assistant. De quoi veux-tu parler ?",
           "en": "Hello! I am your assistant's voice. What would you like to talk about?"}
DEFAULTS = {
    "on": False,
    "language": "auto",                      # or one of C.LANGUAGES: an ear that is told it hears a word alone better (« Non. »)
    "voice": {lang: C.default_voice(lang) for lang in C.LANGUAGES},
    "ear": "auto",                           # or one of C.EARS
    "ear_place": "auto",                     # "auto", "cpu", "card:N"
    "voice_place": "auto",
    "voice_style": None,                     # how to speak, in words, for the voices that take it (Qwen3-TTS 1.7B)
    "who": "near",                           # who is listened to: "near", the voice that starts the conversation; "known", those recorded
                                             # here; "all", everyone in the room
    "hands_free": True,                      # the end of a sentence is heard; False: a button held down
    "patience": 2.0,                         # seconds of silence that end a sentence left in the air
    "thinking": False,                       # whether the model thinks before a spoken answer
    "https": False,                          # https on the server's address too, for the microphones of other devices (serve/tls.py)
    "style": None,                           # what the model is told for a spoken answer; None: the page's own sentence
}


# the sounds people make while they listen or look for a word (hum, mmh, mm-hmm, uh-huh, euh, heu, ah, oh, um), and a laugh (ha ha ha):
# no message, and no reason to stop the voice. Read a word at a time: one pattern for a whole row of them can be matched in so many ways
# that a person who hums for long held the server for seconds
_HUM = re.compile(r"h+u*m+|m+(?:h+m*)?|h*e+u+h*|h*u+h+|u+m+|[aeo]+h+|[aeo]?(?:h+[aeéo]+){2,}h*", re.IGNORECASE)
_HA = re.compile(r"h+[aeéo]+", re.IGNORECASE)                # one « ha » alone is a word; two in a row, a laugh
_WORD_AND_GAP = re.compile(r"([^\s.,;:!?…-]+)([\s.,;:!?…-]*)")
# An ear writes words for a noise that the detectors took for a voice: « Voilà. » for a sneeze. Heard again a quarter of a second later in
# its sound, a word is the same word, an invention is another. And a short sentence that an ear hesitates on (« Quel oreille ? », then
# « Quelle heure est-il ? ») is heard a third time: the two hearings that are closest give its words, and only what is never heard twice
# alike is a noise. Measured on 2,000 everyday noises (ESC-50, with the detectors' own part, Timing.sure) and on 944 words and short
# sentences: the noises that end in a message go from 50 to 27, one sentence is lost, and 816 are written right, 805 heard once. A few
# words cost one more hearing, 0.1 s, and one in twelve costs two.
FEW_WORDS, FEW_LETTERS = 4, 40               # what is heard again: more words than this were never a noise alone
SAME, INVENTED = 0.8, 0.5                    # the part of their letters in common: two hearings of the same words; under it, of none
SHIFT = bytes(2 * RATE_IN // 4)              # a quarter of a second of silence


def alike(a: str, b: str) -> float:
    """The part of their letters two texts have in common, their capitals and their marks apart."""
    a, b = (" ".join("".join(c if c.isalnum() else " " for c in t.casefold()).split()) for t in (a, b))
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


def closest(heard: list[str]) -> tuple[float, str]:
    """Of three hearings, the words of the two that are closest, and how close they are; the first hearing's when it is one of them."""
    share, _, text = max(((alike(heard[i], heard[j]), i == 0, heard[i]) for i, j in ((0, 1), (0, 2), (1, 2))), key=lambda x: x[:2])
    return share, text


def hums(text: str) -> bool:
    """Whether these are such sounds and nothing else."""
    words = _WORD_AND_GAP.findall(text)
    ha = [_HA.fullmatch(w) is not None for w, _ in words]
    runs = [ha[i] and ha[i + 1] and not set(words[i][1]) & set(".;:?…") for i in range(len(words) - 1)]     # two « ha » in one breath
    return bool(words) and all(_HUM.fullmatch(w) or (i > 0 and runs[i - 1]) or (i < len(runs) and runs[i]) for i, (w, _) in enumerate(words))


def worded(text: str) -> bool:
    """Whether someone said something: not « ... », nor « Hum. »."""
    return any(c.isalnum() for c in text) and not hums(text)


class VoiceError(ValueError):
    """What the voice refuses or cannot do: a sentence, and a code the page says in its language."""

    def __init__(self, message: str, code: str = "", about: dict | None = None):
        super().__init__(message)
        self.code, self.about = code, about or {}


@dataclass
class VoiceConfig:
    folder: str                                              # where Download puts its files: models/voice
    speech: str | list = ""                                  # speech.cpp built for the cards; "": its release, processor only
    fixed: dict = field(default_factory=dict)                # the settings the command line or --config gives


def check(key: str, value, cards=None):
    """A setting as it is kept; VoiceError says why not. cards: the numbers of this machine's (None: not checked)."""
    if key in ("on", "hands_free", "thinking", "https"):
        if not isinstance(value, bool):
            raise VoiceError(f"{key}: true or false")
        return value
    if key == "language":
        if value != "auto" and (not isinstance(value, str) or value not in C.LANGUAGES):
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
        if value != "auto" and (not isinstance(value, str) or value not in C.EARS):
            raise VoiceError(f"ear: auto, {', '.join(C.EARS)}")
        return value
    if key == "who":
        if value not in ("near", "known", "all"):
            raise VoiceError("who: near, known or all")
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
    if key in ("style", "voice_style"):
        if value is not None and (not isinstance(value, str) or len(value) > STYLE_MAX):
            raise VoiceError(f"{key}: at most {STYLE_MAX} characters")
        return value
    raise VoiceError(f"{key}: not a setting of the voice")


class Voice:
    def __init__(self, cfg: VoiceConfig, router, keep: Path, installer: VoiceInstaller | None = None):
        self.cfg, self.router, self.keep = cfg, router, Path(keep)
        self.folder = Path(os.path.abspath(cfg.folder))      # the companions run from another folder
        self.installer = installer or VoiceInstaller(str(self.folder), speech=not cfg.speech)
        self.installer.folder = self.installer.models = self.folder
        self.people = People(self.folder / "people")         # the voices recorded here
        self.rev = int(time.time() * 1000)                   # moves with every change: the open pages read the state again
        self.kept = self._load()
        # one lock a companion: starting the ear does not hold the voice back
        self._locks = {"listen": threading.RLock(), "ear": threading.Lock(), "mouth": threading.Lock()}
        self.detectors: Detectors | None = None
        self.ear_now: tuple | None = None                    # (what it was chosen from, its Place, its process)
        # (language, voice), or ("*", engine) for the voices one process speaks -> (what its place was chosen from, its Place, its process)
        self.mouths: collections.OrderedDict = collections.OrderedDict()
        self._said_by: dict[str, tuple] = {}                 # language -> (what its voice was chosen from, when, the voice): _speaker()
        self.talks: dict = {}                                # id -> a conversation over plain requests (serve/voice_http.py)
        self._stifled = False                                # the processor is full: the ear works with one thread (_pace)
        self._failed: dict[str, dict] = {}                   # "ear", "voice" -> {card, engine, why}: it stopped there, no card is tried again
        self.sessions: set = set()
        self.slow = 0                                        # conversations in a row whose filter this processor could not keep up with
        self.broken = False                                  # it stopped the detectors, twice: everyone is heard until it is asked for again
        self._sessions_lock = threading.Lock()
        self._cut: dict[str, tuple] = {}                     # the name of a conversation whose link broke -> (when, what it knew of the voice it followed)
        self._work = 0                                       # requests being answered outside a conversation (at_work)
        self._silent = threading.Condition(self._locks["mouth"])               # a voice has ended its sentence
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
            if k == "who" and v == "known" and not self.people.all():
                raise VoiceError("who: no voice is recorded here yet", "nobody")
            if k in self.cfg.fixed and v != self.cfg.fixed[k]:
                raise VoiceError(f"{k}: set when the server was started (the command line or its configuration file)", "fixed")
            new[k] = {**self.kept.get("voice", {}), **v} if k == "voice" else v
        if "https" in want:
            self._https(want["https"])
        if want.keys() & {"on", "ear", "ear_place"}:         # set again: a card is tried again
            self._failed.pop("ear", None)
        if want.keys() & {"on", "voice", "voice_place"}:
            self._failed.pop("voice", None)
        if "who" in want:                                    # and so is the filter
            self.slow, self.broken = 0, False
        self.keep.parent.mkdir(parents=True, exist_ok=True)
        _write(self.keep, (json.dumps(new, indent=1, ensure_ascii=False) + "\n").encode("utf-8"))
        self.kept = new
        self.touch()
        if "who" in want:
            self._anew()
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
        return {k for k in C.EARS if self.installer.installed(f"ear:{k}")}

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
        """The cards a companion may use; none without speech.cpp built for them."""
        held, out = self._held(), []
        mine = [x[1] for x in (self.ear_now, *self.mouths.values()) if x and x[2].alive()]
        for i in range(vram.gpu_count() if self.cfg.speech else 0):
            free = vram.free_mib(i)
            if free is None or not self._v100(i):
                continue
            # what our own companions hold there is not lost to them
            free += sum(ENGINES[p.engine].card_mib or 0 for p in mine if p.card == i)
            out.append(Card(i, free, i in held))
        return out

    @staticmethod
    def ram_free_mib() -> int | None:
        try:
            import psutil
            return psutil.virtual_memory().available >> 20
        except Exception:                                    # unknown: the placement does without
            return None

    def ear_place(self, cards: list[Card] | None = None) -> Place:
        s = self.settings
        ram = self.ram_free_mib()
        if ram is not None and self.ear_now and self.ear_now[2].alive():
            ram += ENGINES[self.ear_now[1].engine].ram_mib   # the one that runs now would make way
        if failed := self._failed.get("ear"):                # the processor, whatever is set
            p = place_ear([], "auto", s["ear"], self.ears_here(), ram)
            p.extra = {"failed": failed}
            return p
        return place_ear(self.cards() if cards is None else cards, s["ear_place"], s["ear"], self.ears_here(), ram)

    @staticmethod
    def _mouth_key(lang: str, voice: str) -> tuple:
        engine = voice.partition(":")[0]
        return (lang, voice) if engine in C.ENGINES else ("*", engine)

    def voice_place(self, lang: str, cards: list[Card] | None = None, voice: str | None = None) -> Place:
        voice = voice or self.settings["voice"][lang]
        if not self.installer.installed(C.voice_item(voice, lang)):
            return Place(voice.partition(":")[0], None, "missing")
        if "voice" in self._failed and voice.partition(":")[0] not in C.ENGINES:
            return Place(voice.partition(":")[0], None, "failed", extra={"failed": self._failed["voice"]})
        return place(voice.partition(":")[0], self.cards() if cards is None else cards, self.settings["voice_place"],
                     None if self._mouth_key(lang, voice) in self.mouths else self.ram_free_mib())

    def _speaker(self, lang: str) -> str:
        """The voice of the next sentence in a language (voice_now's), without asking the cards again while nothing it was chosen
        from has changed; a voice that stands in for another looks again every twenty seconds whether a card has room."""
        voice = self.settings["voice"][lang]
        if voice.partition(":")[0] in C.ENGINES:
            return voice                                     # the processor's: nothing to choose
        basis, now = (voice, self.settings["voice_place"], frozenset(self._held()), self._failed.get("voice")), time.monotonic()
        kept, m = self._said_by.get(lang), self.mouths.get(self._mouth_key(lang, voice))
        if kept is None or kept[0] != basis or (now - kept[1] > 20 if kept[2] != voice else m is None or not m[2].alive()):
            kept = self._said_by[lang] = (basis, now, self.voice_now(lang)[0])
        return kept[2]

    def voice_now(self, lang: str, cards: list[Card] | None = None) -> tuple[str, Place]:
        """The voice that speaks a language now, and where: the one set or, while no card has room for it, the processor's own when it
        is here: a conversation does not go silent because the chat model took the card."""
        voice = self.settings["voice"][lang]
        p = self.voice_place(lang, cards)
        if p.where is None and p.reason != "missing" and voice.partition(":")[0] not in C.ENGINES:
            other = C.default_voice(lang)
            q = self.voice_place(lang, cards, other)
            if q.where is not None:
                why = {k: x for k, x in p.as_dict().items() if k in ("card", "need_mib", "free_mib")}
                q.extra = {"voice": other, "instead_of": voice, "refused": p.reason, **why, **p.extra}
                return other, q
        return voice, p

    def speaks(self, lang: str) -> bool:
        """Whether the voice set for this language is here."""
        return self.installer.installed(C.voice_item(self.settings["voice"][lang], lang))

    def needs(self) -> list[str]:
        """What the settings ask for and is not here yet: the items one click of the page downloads."""
        s = self.settings
        ear = self.ear_place()
        want = ["listen"] + (["filter"] if s["who"] != "all" else []) + ([f"ear:{ear.engine}"] if ear.reason == "missing" else [])
        # a voice for each language the conversation may be in
        want += [C.voice_item(s["voice"][lang], lang) for lang in ([s["language"]] if s["language"] != "auto" else C.LANGUAGES)]
        return [k for k in dict.fromkeys(want) if not self.installer.installed(k)]

    # --------------------------------------------------------------------------------------------------- the companions
    def _log(self, name: str) -> Path:
        return self.folder / "logs" / f"{name}.log"

    def _python(self) -> tuple[str, str]:
        base = self.folder / C.runtime_folder()
        return str(base / "python" / ("python.exe" if os.name == "nt" else "bin/python3.11")), str(base / "packages")

    def threads(self, ear: Place | None = None) -> int:
        """How many threads a companion computes with; the ear, one when the processor is full (_pace)."""
        return 1 if ear is not None and self._stifled else max(2, min(6, (os.cpu_count() or 4) // 2))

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

    def _speech(self) -> str | list:
        """speech.cpp: the build this server was given, else its release, where its archive was opened."""
        if self.cfg.speech:
            return self.cfg.speech
        f = self.folder / C.SPEECH_FOLDER / ("speech.exe" if os.name == "nt" else "speech")
        if os.name != "nt" and f.is_file() and not os.access(f, os.X_OK):      # a zip does not keep it
            f.chmod(0o755)
        return str(f)

    def _model(self, folder: Path) -> str:
        """The one model file of an item's folder."""
        return next((str(f) for f in sorted(folder.glob("*.gguf"))), str(folder / "model.gguf"))

    def listened(self) -> tuple[str, list[bytes]]:
        """Who a new conversation listens to, for the filter: "near" or "known", with the voices recorded here; "": everyone."""
        who = self.settings["who"]
        if who == "all" or self.broken or not self.installer.installed("filter") or who == "near" and self.slow >= SLOW:
            return "", []
        voices = [self.people.pcm(p["id"]) for p in self.people.all()] if who == "known" else []
        return ("known", voices) if voices else ("near", [])

    def too_slow(self) -> None:
        """This processor could not keep up with a conversation's filter."""
        self.slow += 1
        self.touch()

    def no_filter(self) -> None:
        """The filter stopped the detectors again: without it until the page asks for it."""
        print("[server] voice: the filter stopped the detectors twice; everyone is heard (logs/listen.log of the voice folder says why)", flush=True)
        self.broken = True
        self.touch()

    def _anew(self) -> None:
        """Who is listened to has changed: the conversations under way too, from their next sentence on."""
        for s in list(self.sessions):
            s.anew()

    def listening(self) -> Detectors:
        """The detectors, started if they are not; with the filter once it is here, unless another conversation uses them without it."""
        with self._locks["listen"]:
            here = self.installer.installed("filter")
            d = self.detectors
            if d is None or not d.alive() or (here and not d.filters and len(self.sessions) < 2):
                if d is not None:
                    d.stop()                                 # it died: its pipes are closed too
                self._need("listen")
                f = self.folder / C.FILTER_FOLDER
                d = Detectors(*self._python(), str(self.folder / "listen/silero-vad-6.3.onnx"), str(self.folder / "listen/smart-turn-v3.2-cpu.onnx"),
                              self._log("listen"), self.threads(), *((str(f), str(f / C.VOICE_PRINT)) if here else ()))
                d.start()
                self.detectors = d
            return self.detectors

    def ear(self) -> Speech:
        """The ear, started where it belongs; the one that runs stays as long as nothing it was chosen from has changed (the
        settings, the chat model's cards, what is installed)."""
        with self._locks["ear"]:
            s = self.settings
            while True:
                basis = (s["ear"], s["ear_place"], frozenset(self._held()), frozenset(self.ears_here()), self._failed.get("ear"), self._stifled)
                if self.ear_now and self.ear_now[0] == basis and self.ear_now[2].alive():
                    return self.ear_now[2]
                p = self.ear_place()
                if p.where is None:
                    raise VoiceError(_why(p, "the ear"), p.reason, {"place": p.as_dict()})
                if self.ear_now:
                    old, proc = self.ear_now[1], self.ear_now[2]
                    if proc.alive() and (old.engine, old.where) == (p.engine, p.where) and (p.card is not None or proc.threads == self.threads(p)):
                        self.ear_now = (basis, p, proc)
                        return proc
                    proc.stop()
                    self.ear_now = None
                proc = Speech(self._speech(), self._model(self.folder / "ears" / p.engine), self._log("ear"), "the ear")
                try:
                    proc.start(p.card, self.threads(p))
                except CompanionError as e:
                    if p.card is None:
                        raise
                    self._refused("ear", p, e)               # and again, on the processor
                    continue
                self.ear_now = (basis, p, proc)
                self.touch()
                print(f"[server] voice: {C.EARS[p.engine].label} listens on {_where(p)}", flush=True)
                return proc

    def _refused(self, what: str, p: Place, e: Exception) -> None:
        """An ear or a voice whose program stops on a card does not end the conversation: the processor goes on, the log and the page
        say so, and no card is tried again until someone asks for it (its place set again, even to the same)."""
        self._failed[what] = {"card": p.card, "engine": p.engine, "why": str(e)}
        self.touch()
        self.log_failure(e, f"{p.engine} on card {p.card}: {e}; the processor goes on")

    @staticmethod
    def log_failure(e: Exception, text: str | None = None) -> None:
        """What a companion failed on, in the server's log (the page's Monitor > Logs), once."""
        if not getattr(e, "logged", False):
            e.logged = True
            print(f"[server] error: voice: {text or e}", flush=True)

    def _gone(self, lock: str, proc, e: Exception) -> bool:
        """Whether a program that failed on the way is to be replaced: its card was given back to the chat model, or it stopped by
        itself. One that still runs answered with a refusal: it would again."""
        with self._locks[lock]:
            if proc.alive() or self._closing.is_set() or not self.settings["on"]:
                return False
            proc.stop()                                      # its pipes
            at = None                                        # where it was; None: it was stopped, and is no longer counted
            if lock == "ear" and self.ear_now and self.ear_now[2] is proc:
                at, self.ear_now = self.ear_now[1], None
            for key in [k for k, m in self.mouths.items() if lock == "mouth" and m[2] is proc]:
                at = self.mouths.pop(key)[1]
            if at is not None and at.card is not None:
                self._refused("ear" if lock == "ear" else "voice", at, e)
            return True

    def mouth(self, lang: str):
        """The process of the voice that speaks this language now, started if it is not; the processor's when a card refuses it."""
        voice = self._speaker(lang)
        try:
            return self._mouth(lang, voice)
        except CompanionError:
            other = self._speaker(lang)
            if other == voice:
                raise
            return self._mouth(lang, other)

    def _mouth(self, lang: str, voice: str, speak: bool = False):
        """The process that speaks a voice in a language, started if it is not: a PocketServer, or the Speech of Qwen3-TTS. speak: it is
        about to say a sentence (its `speaking`, which say() counts down), and no other voice takes its place until it has."""
        with self._locks["mouth"]:
            proc = self._started(lang, voice)
            proc.speaking += speak
            return proc

    def _make_room(self) -> None:
        """Take the place of the voice used longest ago, a conversation's last: at once when one is silent; else it ends the sentence it says,
        never cut in its middle, and begins no other (its `leaving`). The caller holds the lock, given back while this waits."""
        end, asked = time.monotonic() + BUSY_S, None
        try:
            while len(self.mouths) >= MOUTHS_MAX:
                talking = {self._mouth_key(s.tongue, self._speaker(s.tongue)) for s in list(self.sessions) if s.tongue in C.LANGUAGES}
                order = sorted(self.mouths, key=lambda k: k in talking)
                silent = next((k for k in order if not self.mouths[k][2].speaking), None)
                if silent is not None:
                    self.mouths.pop(silent)[2].stop()
                    return
                if asked is None or all(m[2] is not asked for m in self.mouths.values()):
                    asked = next((self.mouths[k][2] for k in order if not self.mouths[k][2].leaving), None)
                    if asked is not None:
                        asked.leaving = True
                if not self._silent.wait(timeout=max(0.0, end - time.monotonic())):
                    raise VoiceError(f"{MOUTHS_MAX} other voices are speaking: ask again in a moment", "voices")
        finally:
            if asked is not None:
                asked.leaving = False                        # it left, or another made room first
            self._silent.notify_all()

    def _started(self, lang: str, voice: str):
        """_mouth's process; the caller holds the lock."""
        engine, _, name = voice.partition(":")
        key, pocket = self._mouth_key(lang, voice), engine in C.ENGINES
        end = time.monotonic() + BUSY_S
        while True:
            basis = None if pocket else (self.settings["voice_place"], frozenset(self._held()))
            m = self.mouths.get(key)
            if m is not None and m[2].leaving:               # its place is another voice's: its next sentence waits for one, like any other
                if not self._silent.wait(timeout=max(0.0, end - time.monotonic())):
                    raise VoiceError(f"{MOUTHS_MAX} other voices are speaking: ask again in a moment", "voices")
                continue
            if m is not None and m[2].alive() and m[0] == basis:
                self.mouths.move_to_end(key)
                return m[2]
            item = C.voice_item(voice, lang)
            self._need(item)
            p = self.voice_place(lang, voice=voice)
            if p.where is None:
                raise VoiceError(_why(p, "the voice"), p.reason, {"place": p.as_dict()})
            if m is not None:
                if m[2].alive() and m[1].where == p.where:   # the cards changed, not its place
                    self.mouths[key] = (basis, p, m[2])
                    return m[2]
                self.mouths.pop(key)[2].stop()
            if len(self.mouths) >= MOUTHS_MAX:
                self._make_room()
                continue                                     # it may have waited: look at everything again
            if pocket:
                proc = PocketServer(self._pocket(item), self.folder / "pocket" / item.partition(":")[2], self._log("voice"))
                proc.start(name)
            else:
                proc = Speech(self._speech(), self._model(self.folder / engine), self._log("voice"), "the voice")
                try:
                    proc.start(p.card, self.threads())
                except CompanionError as e:
                    self._refused("voice", p, e)
                    raise
                print(f"[server] voice: {C.QWEN3_MODELS[engine]} speaks on {_where(p)}", flush=True)
            self.mouths[key] = (basis, p, proc)
            self.touch()
            return proc

    def hear(self, pcm: bytes, lang: str, live: bool = False) -> dict:
        """What was said in this sound (16 kHz, 16-bit, mono): {"text", "lang", "ms"}; no words: an empty text. lang: None when
        nothing tells it (a name, a number). live: said to an open microphone, not recorded to be written down. Then neither a hum nor
        a noise is a message, the « euh » are left out, and "open" says that the sentence stops in its middle, which they tell too."""
        self.ear()                                           # started: the time of the rest is the ear's own
        t0 = time.perf_counter()
        self.used = time.monotonic()
        text = self._written(pcm, lang)
        if live and worded(text) and len(text.split()) <= FEW_WORDS and len(text) <= FEW_LETTERS:
            again = self._written(SHIFT + pcm, lang)
            if alike(text, again) < SAME:
                share, text = closest([text, again, self._written(2 * SHIFT + pcm, lang)])
                text = text if share >= INVENTED else ""
        if not (worded(text) if live else any(c.isalnum() for c in text)):
            text = ""
        out = {"text": text, "lang": lang if lang != "auto" else guess_language(text)}
        if live:
            out.update(text=without_fillers(text), open=unfinished(text))
        return {**out, "ms": round((time.perf_counter() - t0) * 1000)}

    def _written(self, pcm: bytes, lang: str) -> str:
        """What the ear writes of a sound. An ear that stops on the way is replaced, and the other hears the same sound: no sentence
        is lost."""
        ear, t0 = self.ear(), time.perf_counter()
        try:
            text = ear.hear(pcm, lang)["text"].strip()
        except CompanionError as e:
            if not self._gone("ear", ear, e):
                raise
            return self.ear().hear(pcm, lang)["text"].strip()
        self._pace(ear, time.perf_counter() - t0, len(pcm) / 2 / RATE_IN)
        return text

    def _pace(self, ear, took: float, seconds: float) -> None:
        """An ear's threads wait for one another at each step: on a processor that other programs fill, one that is kept waiting keeps them
        all, and a sentence takes 5 s instead of 0.12 (measured, six threads); one thread alone takes 0.9. So the first sentence that takes
        far too long is the last: the ear starts again, before the next one, with one thread, until the conversation is over."""
        if took < 1 + seconds / 4 or self._stifled or ear.threads < 2 or self.ear_now is None or self.ear_now[1].card is not None:
            return
        self._stifled = True
        print(f"[server] warn: voice: the processor is busy, {seconds:.1f} s of speech took {took:.1f} s to write: one thread instead of "
              f"{ear.threads}", flush=True)

        def again():
            with contextlib.suppress(VoiceError, CompanionError, OSError):      # it is told at the next sentence, if it lasts
                self.ear()
        threading.Thread(target=again, daemon=True, name="voice-ear").start()

    def say(self, text: str, lang: str, voice: str | None = None, lead: float = 0.0):
        """A sentence spoken: 24 kHz, 16-bit, mono, in pieces as they are made, without the silences the voice puts around it and
        at the level of the others; lead: the seconds of silence before it. When its voice stops on the way, the one that replaces
        it says the sentence from its start; a voice asked for by its name, only if nothing of it was heard yet."""
        from serve.voice_sound import Trim                   # numpy: not loaded by a server whose voice is off
        self.used, begun = time.monotonic(), False
        for again in (False, True):
            if voice is None:
                self.mouth(lang)                             # started: from here on, it is known which one speaks
            who = voice or self._speaker(lang)
            engine, _, name = who.partition(":")
            proc = self._mouth(lang, who, speak=True)
            try:
                trim, style = Trim(lead, C.gain(who)), self.settings["voice_style"] if engine == "qwen3-1.7b" else None
                said = proc.say(text) if engine in C.ENGINES else proc.say(text, name, lang, style or "", C.QWEN3_DRAWS.get(engine))
                with contextlib.closing(said) as pieces:     # left halfway: the companion stops too
                    for pcm in pieces:
                        if out := trim.feed(pcm):
                            begun = True
                            yield out
                break
            except CompanionError as e:
                if not self._gone("mouth", proc, e) or again or (voice is not None and begun):
                    raise
            finally:
                with self._silent:
                    proc.speaking -= 1
                    self._silent.notify_all()
        if out := trim.end():
            yield out

    def strays(self, lang: str) -> bool:
        """Whether the voice that speaks this language now may lose its sentence: Qwen3-TTS draws its sounds at random, and one in a hundred
        or so comes out as other words, or as none."""
        return self._speaker(lang).partition(":")[0] not in C.ENGINES

    def said_like(self, pcm: bytes, text: str, lang: str) -> float:
        """How alike what a voice has made of this text (24 kHz) is to it, by the words that the ear writes: 1.0 the same ones, and when no
        ear can tell."""
        import numpy as np

        from serve.voice_api import resampled
        x = resampled(np.frombuffer(pcm, dtype="<i2").astype(np.float32), RATE_OUT)
        try:
            heard = self._written(np.clip(x, -32767, 32767).astype("<i2").tobytes(), lang)
        except (VoiceError, CompanionError, OSError):
            return 1.0
        return alike(spoken(heard, lang), text)              # « 14h30 » written is « quatorze heures trente » said

    def sample(self, voice: str, lang: str) -> bytes:
        """A voice presenting itself, as a WAV (the page's ▶)."""
        from serve.voice_companions import RATE_OUT, wav
        C.voice_item(voice, lang)                            # a ValueError for a voice that does not exist
        with self.at_work():
            return wav(b"".join(self.say(SAMPLES[lang], lang, voice)), RATE_OUT)

    def warm(self, tongue: str) -> None:
        """Start what a conversation answered in this language needs, the three at once; the first failure is raised."""
        errors: list = []

        def run(f, *a):
            try:
                f(*a)
            except (VoiceError, CompanionError, OSError) as e:
                errors.append(e)
        jobs = [threading.Thread(target=run, args=a, daemon=True) for a in ((self.listening,), (self.ear,), (self.mouth, tongue))]
        for t in jobs:
            t.start()
        for t in jobs:
            t.join()
        if errors:
            raise errors[0]

    # ------------------------------------------------------------------------------------------------------ the end
    def leave(self, cards) -> None:
        """The chat model is about to load on these cards: the ear or the voice that sits on one leaves it first. The next sentence
        finds it another place."""
        cards = set(cards or ())
        with self._locks["ear"]:
            if self.ear_now and self.ear_now[1].card in cards:
                print(f"[server] voice: the ear leaves card {self.ear_now[1].card} to the chat model", flush=True)
                self.ear_now[2].stop()
                self.ear_now = None
                self.touch()
        with self._locks["mouth"]:
            for key in [k for k, m in self.mouths.items() if m[1].card in cards]:
                print(f"[server] voice: the voice leaves card {self.mouths[key][1].card} to the chat model", flush=True)
                self.mouths.pop(key)[2].stop()
                self.touch()

    def stop(self) -> None:
        """Stop every companion; the next conversation starts them again."""
        with self._locks["listen"]:
            d, self.detectors = self.detectors, None
        with self._locks["ear"]:
            e, self.ear_now, self._stifled = self.ear_now, None, False
        with self._locks["mouth"]:
            ms = [m[2] for m in self.mouths.values()]
            self.mouths.clear()
        for p in [d, e[2] if e else None, *ms]:
            if p is not None:
                p.stop()

    def running(self) -> dict:
        ear = self.ear_now
        return {"listen": bool(self.detectors and self.detectors.alive()),
                "ear": ear[1].as_dict() if ear and ear[2].alive() else None,
                "voices": [{"lang": k[0], "voice": k[1], "where": m[1].where} for k, m in list(self.mouths.items()) if m[2].alive()]}

    @contextlib.contextmanager
    def at_work(self):
        """Around a request answered outside a conversation, an hour of sound to write down for instance: its companions are not idle."""
        with self._sessions_lock:
            self._work += 1
        try:
            yield
        finally:
            with self._sessions_lock:
                self._work -= 1
                self.used = time.monotonic()

    def _watch(self) -> None:
        while not self._closing.wait(WATCH_S):
            with self._sessions_lock:                        # held while they stop: who comes meanwhile starts them again
                self._forget()
                if self.sessions or self._work:
                    self.used = time.monotonic()
                if time.monotonic() - self.used <= IDLE_S or not any(self.running().values()):
                    continue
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
    def enter(self, session, after=None) -> None:
        """after: the name of the conversation it goes on with, whose link broke: this server may not have noticed yet."""
        with self._sessions_lock:
            if not self.on:
                raise VoiceError("the voice mode is off: turn it on in About > Voice", "off")
            before = next((s for s in self.sessions if s.name == after), None)
            if before is not None:
                self.sessions.discard(before)
                session.goes_on(after, *before.followed())
            self._forget()
            if isinstance(after, str) and after in self._cut:
                session.goes_on(after, *self._cut.pop(after)[1])
            if len(self.sessions) >= SESSIONS_MAX:
                raise VoiceError(f"{SESSIONS_MAX} voice conversations are open on this server already", "busy")
            self.sessions.add(session)
        if before is not None:
            before.broken()

    def _forget(self) -> None:
        """Nobody came back to these conversations. (Under the sessions' lock.)"""
        self._cut = {k: x for k, x in self._cut.items() if time.monotonic() - x[0] < BACK_S}

    def left(self, session) -> None:
        with self._sessions_lock:
            if session in self.sessions and session.sample and not session.ws.goodbye:
                self._cut[session.name] = time.monotonic(), session.followed()
            self.sessions.discard(session)
        if session.who and not session.slowed and session.position() > 60 * RATE_IN:
            self.slow = 0                                    # it was a moment when the processor had too much to do
        self.used = time.monotonic()

    # ------------------------------------------------------------------------------------------------------ for the page
    def summary(self) -> dict:
        """For /metrics: whether the page shows its microphone, and whether to read the rest again."""
        door = getattr(self.router, "door", None)
        return {"on": self.on, "rev": self.rev, "sessions": len(self.sessions), "https": bool(door and door.context)}

    def state(self) -> dict:
        job = self.installer.view()                          # first: a finished download has put all its files when it says so
        s, cards, door, needs = self.settings, self.cards(), getattr(self.router, "door", None), self.needs()
        langs = [s["language"]] if s["language"] != "auto" else list(C.LANGUAGES)
        items = {}
        for k, i in self.installer.items.items():
            here = self.installer.installed(k)
            items[k] = {"kind": i.kind, "label": i.label, "installed": here, "bytes": sum(f.size for f in i.files),
                        "plan": None if here else self.installer.plan(k)}
        return {"configured": True, "rev": self.rev, "settings": s, "fixed": sorted(self.cfg.fixed), "kept": sorted(self.kept),
                "languages": [{"id": k, "name": v[0]} for k, v in C.LANGUAGES.items()], "voices": C.voices(), "people": self.people.all(),
                "who_off": "failed" if self.broken else "slow" if s["who"] == "near" and self.slow >= SLOW else "",
                "first_voices": {e: {lang: v for lang in C.LANGUAGES if (v := C.default_voice(lang, e))} for e in (*C.ENGINES, *C.QWEN3_MODELS)},
                "ears": [{"id": k, "label": e.label, "by": e.by, "languages": list(e.languages)} for k, e in C.EARS.items()],
                "items": items, "needs": needs, "need": self.installer.plan(needs), "job": job,
                "cards": [{"index": c.index, "free_mib": c.free_mib, "chat": c.chat} for c in cards],
                "places": {"ear": self.ear_place(cards).as_dict(),
                           "voice": {lang: self.voice_now(lang, cards)[1].as_dict() for lang in langs}},
                "running": self.running(), "sessions": len(self.sessions), "sessions_max": SESSIONS_MAX,
                "door": door and {"on": bool(door.context), "own": door.own, "hosts": door.hosts, "port": door.port}}

    def install(self, keys, accept) -> dict:
        out = self.installer.start(keys, accept, done=self.touch)
        self.touch()
        return out

    def install_cancel(self) -> dict | None:
        return self.installer.cancel()

    def record(self, name, sound) -> dict:
        """A voice read into the page's microphone (its samples in base64: 16 kHz, 16-bit, mono), listened to from now on with those
        recorded before; the state."""
        try:
            pcm = base64.b64decode(sound if isinstance(sound, str) else "", validate=True)
        except ValueError:
            raise VoiceError("sound: 16-bit samples at 16 kHz, in base64") from None
        self._people(self.people.add, name, pcm)
        if "who" not in self.cfg.fixed:
            return self.change({"who": "known"})
        if self.settings["who"] == "known":
            self._anew()
        self.touch()
        return self.state()

    def recorded(self, ident) -> bytes:
        """A voice recorded here, as a WAV (the page's ▶)."""
        return self._people(self.people.wav, ident)

    @staticmethod
    def _people(f, *args):
        try:
            return f(*args)
        except ValueError as e:
            raise VoiceError(*map(str, e.args[:2])) from None

    def forget(self, ident) -> dict:
        """Delete a voice recorded here; without any, the one that starts a conversation is listened to."""
        self._people(self.people.remove, ident)
        if not self.people.all() and self.kept.get("who") == "known" and "who" not in self.cfg.fixed:
            return self.change({"who": "near"})
        if self.settings["who"] == "known":
            self._anew()
        self.touch()
        return self.state()

    def remove(self, key: str) -> dict:
        """Delete an item's files; what runs from them stops first, and the detectors of a conversation start again after that only."""
        with self._locks["listen"]:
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
            "failed": "{0} stopped on card {card}: {why}".format(what, **p.extra.get("failed", {"card": p.card, "why": ""})),
            "no_room": f"{what}: not enough free memory on card {p.card}{size}",
            "no_card": f"{what}: this machine has no card {p.card}",
            "no_free_card": f"{what}: no card is free of the chat model, and this one needs a card",
            "no_cpu": f"{what}: this one needs a card, it does not run well on the processor",
            "no_ram": f"{what}: not enough free memory in this machine{size}"}.get(p.reason, f"{what}: {p.reason}")
