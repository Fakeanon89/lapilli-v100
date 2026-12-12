"""(Lapilli, v0.14, the voice) One voice conversation: a microphone and a loudspeaker on one WebSocket (GET /api/voice/ws).

The page leads, as it does for a typed question: this side says what it heard, the page asks the model with it like any other
message (its settings, its tools, its stream are unchanged), and gives the answer back as it is written, to be said. So a
spoken conversation is a conversation like the others, read and heard at once; another client can do the same.

From the client, text messages are JSON, binary ones are the microphone's sound (16 kHz, 16-bit, mono, pieces of any size):
    {"type": "start", "key": K, "lang": "fr", "hold": false}   first, once; the key when the server has one; lang: the setting's
                                                               by default; hold: push to talk
    {"type": "playing", "on": true}                            the voice is heard now, or no longer: it takes more to interrupt it
    {"type": "played", "id": 3, "s": 4.2}                      seconds of answer 3 heard so far
    {"type": "commit"}                                         push to talk: the button is released
    {"type": "say", "id": 3, "text": "..."}                    an answer as it is written; its id, larger than the one before
    {"type": "said", "id": 3}                                  it is written whole
    {"type": "hush"}                                           silence: what is being said and what waits is dropped
To the client:
    {"type": "ready", "rate": 24000, "ear": {...}, "voice": ...}   it listens
    {"type": "speech"}                                         someone speaks (again): hold the voice
    {"type": "silence"}                                        it was not speech after all: the voice may go on
    {"type": "turn", "why": "smart"}                           their turn is over, it is being written down
    {"type": "heard", "text": "...", "lang": "fr", ...}        what they said; an empty text: no word was heard
    {"type": "saying", "id": 3, "k": 0, "text": "..."}         the sentence whose sound follows
    binary: id and k (4 bytes each, little-endian), then 16-bit mono samples at `rate`
    {"type": "spoken", "id": 3}                                answer 3 has been said whole (its sound is all sent)
    {"type": "error", "what": "ear", "code": ..., "message": ...}   it goes on without that sentence ("voice": without the sound
                                                               of the rest of that answer)
    {"type": "bye", "why": ...}                                then the connection closes"""
from __future__ import annotations

import collections
import json
import queue
import struct
import threading

from serve.voice import VoiceError
from serve.voice_companions import RATE_IN, RATE_OUT, CompanionError
from serve.voice_sound import pause_after
from serve.voice_text import Sentences, spoken

SILENT_S = 45.0                              # a client that says nothing for this long, pings included, has left
BEAT_S = 15.0                                # between two pings
KEPT_S = 70                                  # seconds of sound kept: the longest turn and what precedes it
AHEAD_S = 12.0                               # how far the voice goes ahead of what was heard: an interruption wastes no more
TEXT_MAX = 1 << 16                           # characters of one "say"
FROM_CLIENT = ("playing", "played", "commit", "say", "said", "hush")


class Session:
    def __init__(self, voice, ws):
        self.voice, self.ws = voice, ws
        self.lang = self.tongue = ""                         # the setting it listens with; the language it answers in
        self.hold = False
        self.mic = None
        self.over = threading.Event()
        self.events: queue.Queue = queue.Queue()             # the detectors', in order
        self._sound, self._base = bytearray(), 0             # the last seconds heard; the position of its first sample
        self._sound_lock = threading.Lock()
        self.cv = threading.Condition()                      # guards what follows: the answers being said
        self.answers: dict[int, list] = {}                   # id -> [its sentences being cut, how many were queued]
        self.waiting: collections.deque = collections.deque()    # (id, k, what the page shows, what is said); k None: its end
        self.last = 0                                        # the last answer begun
        self.hushed = 0                                      # no answer up to this one is said any more
        self.sent: dict[int, float] = {}                     # seconds of sound sent, and heard, by answer
        self.played: dict[int, float] = {}

    # ---------------------------------------------------------------------------------------------------- the client
    def tell(self, kind: str, **kw) -> None:
        try:
            self.ws.send_text(json.dumps({"type": kind, **kw}, ensure_ascii=False))
        except (OSError, ConnectionError):
            self.over.set()

    def fail(self, what: str, e: Exception) -> None:
        self.tell("error", what=what, code=getattr(e, "code", ""), message=str(e), **getattr(e, "about", {}))

    def run(self, start: dict) -> None:
        """The whole conversation, in the connection's own thread; start: the client's first message, its key checked."""
        workers = []
        try:
            self._begin(start)
            for f in (self._listen, self._speak, self._beat):
                workers.append(threading.Thread(target=f, daemon=True, name="voice-" + f.__name__.strip("_")))
                workers[-1].start()
            ear = self.voice.ear_now
            self.tell("ready", rate=RATE_OUT, lang=self.lang, tongue=self.tongue, hold=self.hold,
                      ear=ear[1].as_dict() if ear else None, voice=self.voice.settings["voice"][self.tongue])
            while not self.over.is_set() and (m := self.ws.receive()) is not None:
                if isinstance(m, bytes):
                    self._hears(m)
                else:
                    self._told(m)
        except (VoiceError, CompanionError, OSError) as e:
            self.fail("start", e)
        finally:
            self.over.set()
            self.events.put(None)
            with self.cv:
                self.cv.notify_all()
            if self.mic is not None:
                self.mic.close()
            self.voice.left(self)
            self.ws.close()
            for w in workers:
                w.join(timeout=5)

    def _begin(self, start: dict) -> None:
        from serve import voice_catalog as C
        s = self.voice.settings
        lang = start.get("lang") or s["language"]
        if lang != "auto" and lang not in C.LANGUAGES:
            raise VoiceError(f"lang: auto, {', '.join(C.LANGUAGES)}")
        self.lang, self.tongue = lang, lang if lang != "auto" else next(iter(C.LANGUAGES))
        self.hold = bool(start.get("hold", not s["hands_free"]))
        self.voice.enter(self)
        self.voice.warm(lang)
        self._open_mic()

    def _open_mic(self) -> None:
        with self._sound_lock:
            self._sound.clear()
            self._base = 0
            self.mic = self.voice.listening().microphone(self.events.put, hold=self.hold,
                                                         patience=self.voice.settings["patience"])

    def _told(self, text: str) -> None:
        try:
            m = json.loads(text)
            kind = m["type"]
            if kind not in FROM_CLIENT:
                raise ValueError(f"type: {', '.join(FROM_CLIENT)}")
            if kind in ("say", "said", "played"):
                ident = m["id"]
                if isinstance(ident, bool) or not isinstance(ident, int) or not 0 < ident < 1 << 32:
                    raise ValueError("id: a whole number above 0")
            if kind == "playing":
                self.mic.playing(m.get("on") is True)
            elif kind == "played":
                with self.cv:
                    self.played[ident] = max(self.played.get(ident, 0.0), float(m["s"]))
                    self.cv.notify_all()
            elif kind == "commit":
                self.mic.commit()
            elif kind == "say":
                if not isinstance(m["text"], str) or len(m["text"]) > TEXT_MAX:
                    raise ValueError(f"text: at most {TEXT_MAX} characters")
                self._say(ident, m["text"])
            elif kind == "said":
                self._say(ident, None)
            elif kind == "hush":
                self.hush()
        except (ValueError, KeyError, TypeError) as e:       # a wrong message says so and changes nothing
            self.tell("error", what="message", code="", message=str(e) or type(e).__name__)
        except CompanionError:                               # the detectors have just stopped: _listen opens them again
            pass

    def end(self, why: str) -> None:
        """This side ends the conversation (the mode turned off, the server stopping)."""
        self.tell("bye", why=why)
        self.over.set()
        self.ws.close(1001, why)

    def _beat(self) -> None:
        while not self.over.wait(BEAT_S):
            try:
                self.ws.ping()
            except (OSError, ConnectionError):
                return

    # ------------------------------------------------------------------------------------------------------ listening
    def _hears(self, pcm: bytes) -> None:
        pcm = pcm[: len(pcm) // 2 * 2]
        with self._sound_lock:
            self._sound += pcm
            extra = len(self._sound) - KEPT_S * RATE_IN * 2
            if extra > RATE_IN * 2:                          # a second at a time: dropping the start moves the rest
                del self._sound[:extra]
                self._base += extra // 2
            mic = self.mic
        try:
            mic.sound(pcm)
        except CompanionError:
            pass

    def cut(self, start: int, end: int) -> bytes:
        """The sound between two positions the detectors gave."""
        with self._sound_lock:
            return bytes(self._sound[max(0, start - self._base) * 2: max(0, end - self._base) * 2])

    def _listen(self) -> None:
        """The detectors' events, one after the other: what the client must know, and what was said."""
        ahead = None                                         # (where the turn starts, what was said up to its pause)
        while (e := self.events.get()) is not None and not self.over.is_set():
            kind = e["e"]
            if kind in ("start", "resume"):
                ahead = None
                self.tell("speech")
            elif kind == "drop":
                ahead = None
                self.tell("silence")
            elif kind == "pause":
                # a sentence left in the air: written down while its patience runs, so that it is ready if nothing follows
                # (a pause that ends the turn is followed by its end at once: nothing to do ahead)
                if not e["over"]:
                    ahead = (e["from"], self._written(e))
            elif kind == "end":
                self.tell("turn", why=e["why"])
                heard = ahead[1] if ahead and ahead[0] == e["from"] else self._written(e)
                ahead = None
                if heard is not None:
                    if heard["lang"]:
                        self.tongue = heard["lang"]
                    self.tell("heard", **heard, seconds=round((e["to"] - e["from"]) / RATE_IN, 2))
            elif kind == "lost":
                ahead = None
                self._again()

    def _written(self, e: dict) -> dict | None:
        try:
            return self.voice.hear(self.cut(e["from"], e["to"]), self.lang)
        except (VoiceError, CompanionError, OSError) as err:
            self.fail("ear", err)
            return None

    def _again(self) -> None:
        """The detectors stopped: started again, once; a second failure ends the conversation."""
        if self.over.is_set():
            return
        try:
            self._open_mic()
            self.tell("silence")
        except (VoiceError, CompanionError, OSError) as e:
            self.fail("listen", e)
            self.end("listen")

    # ------------------------------------------------------------------------------------------------------- speaking
    def _say(self, ident: int, text: str | None) -> None:
        """A piece of an answer (None: its end): its sentences, as soon as they are whole, wait for the voice."""
        with self.cv:
            if ident <= self.hushed:
                return
            if ident not in self.answers:
                if ident < self.last:
                    raise ValueError(f"id: {ident} comes after {self.last}")
                self.last = ident
                self.answers[ident] = [Sentences(self.tongue), 0]
                self.sent[ident] = self.played.setdefault(ident, 0.0)
            answer = self.answers[ident]
            for piece in (answer[0].flush() if text is None else answer[0].feed(text)):
                said = spoken(piece, self.tongue)
                if any(c.isalnum() for c in said):           # a code block, an emoji alone: nothing to say
                    self.waiting.append((ident, answer[1], piece, said))
                    answer[1] += 1
            if text is None:
                self.waiting.append((ident, None, "", ""))
                del self.answers[ident]
            self.cv.notify_all()

    def hush(self) -> None:
        with self.cv:
            self.hushed = max(self.hushed, self.last)
            for kept in (self.waiting, self.answers, self.sent, self.played):
                kept.clear()
            self.cv.notify_all()

    def _room(self, ident: int) -> bool:
        """Wait until this answer may go on: not too far ahead of what was heard. False: it is hushed, or all is over."""
        with self.cv:
            self.cv.wait_for(lambda: self.over.is_set() or ident <= self.hushed
                             or self.sent.get(ident, 0.0) - self.played.get(ident, 0.0) < AHEAD_S)
            return not self.over.is_set() and ident > self.hushed

    def _speak(self) -> None:
        before: tuple = (0, "")                              # the answer and the words of the last sentence said
        while True:
            with self.cv:
                self.cv.wait_for(lambda: self.over.is_set() or self.waiting)
                if self.over.is_set():
                    return
                ident, k, shown, said = self.waiting.popleft()
                tongue = self.tongue
            if k is None:
                self.tell("spoken", id=ident, s=round(self.sent.pop(ident, 0.0), 2))
                self.played.pop(ident, None)
                continue
            try:
                if not self._room(ident):
                    continue
                self.tell("saying", id=ident, k=k, text=shown)
                lead = pause_after(before[1]) if before[0] == ident else 0.0
                before = (ident, said)
                sound = self.voice.say(said, tongue, lead=lead)
                try:
                    for pcm in sound:
                        if not self._room(ident):
                            break
                        self.ws.send_binary(struct.pack("<II", ident, k) + pcm)
                        with self.cv:
                            self.sent[ident] = self.sent.get(ident, 0.0) + len(pcm) / 2 / RATE_OUT
                finally:
                    sound.close()                            # interrupted: the companion stops computing it
            except (VoiceError, CompanionError) as e:
                self.fail("voice", e)
                with self.cv:                                # the rest of this answer would fail the same: it is read, not heard
                    self.waiting = collections.deque(w for w in self.waiting if w[0] != ident)
                    self.hushed = max(self.hushed, ident)
            except (OSError, ConnectionError):
                self.over.set()
