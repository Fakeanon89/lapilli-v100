"""(Lapilli, v0.14, the voice) One voice conversation: a microphone and a loudspeaker on one WebSocket (GET /api/voice/ws).

The page leads, as it does for a typed question: this side says what it heard, the page asks the model with it like any other
message (its settings, its tools, its stream are unchanged), and gives the answer back as it is written, to be said. So a
spoken conversation is a conversation like the others, read and heard at once; another client can do the same.

From the client, text messages are JSON, binary ones are the microphone's sound (16 kHz, 16-bit, mono, pieces of any size):
    {"type": "start", "key": K, "lang": "fr", "hold": false}   first, once; the key when the server has one; lang: the setting's
                                                               by default; hold: push to talk; "tongue": with "auto", the
                                                               language it probably starts in (the page's); "after": the "talk" of
                                                               the conversation to go on with, whose link broke: it listens to the
                                                               same voice, and keeps its name
    {"type": "playing", "on": true, "late": 0.04}              the voice is heard now, or no longer: it takes more to interrupt it;
                                                               late: the seconds its loudspeaker takes
    {"type": "played", "id": 3, "s": 4.2}                      seconds of answer 3 heard so far
    {"type": "commit"}                                         push to talk: the button is released
    {"type": "say", "id": 3, "text": "..."}                    an answer as it is written; its id, larger than the one before
    {"type": "said", "id": 3}                                  it is written whole
    {"type": "hush"}                                           silence: what is being said and what waits is dropped
    {"type": "listen"}                                         "other" was wrong: that voice is the one to listen to, and what it said
                                                               is heard
To the client:
    {"type": "alive"}                                          every ALIVE_S, from the first moment: a client that gets nothing for
                                                               longer has lost its link, though nothing may tell it so for minutes
    {"type": "ready", "rate": 24000, "ear": {...}, "voice": ..., "who": ...}   it listens; who: "known", "near", or "": to everyone;
                                                               "talk": its name, for "after"; "same": it goes on with another, and
                                                               follows the same voice
    {"type": "speech"}                                         someone speaks (again): hold the voice
    {"type": "echo"}                                           once: the microphone hears the voice, nothing takes it out
    {"type": "silence"}                                        it was not speech after all: the voice may go on
    {"type": "other"}                                          someone spoke as near as the voice listened to, and is not heard (the filter);
                                                               "silence" comes first
    {"type": "crowd", "recorded": false}                       once: someone else's turns are refused again and again, and the voice followed
                                                               is the one that began; recorded: whether a voice is recorded here
    {"type": "voice", "how": "first", "who": "near"}           the filter listens to one voice from now on; "set": who it listens to was changed
                                                               (who, as in "ready"); to everyone: "slow", this processor cannot keep up with
                                                               it, or "failed", it stopped twice
    {"type": "turn", "why": "over"}                            their turn is over: what they said follows
    {"type": "heard", "text": "...", "lang": "fr", ...}        what they said; "quiet": the seconds since their last word; an
                                                               empty text: no word was heard
    {"type": "saying", "id": 3, "k": 0, "text": "..."}         the sentence whose sound follows
    binary: id and k (4 bytes each, little-endian), then 16-bit mono samples at `rate`
    {"type": "sent", "id": 3, "k": 0}                          that was all its sound
    {"type": "spoken", "id": 3}                                answer 3 has been said whole (its sound is all sent)
    {"type": "error", "what": "ear", "code": ..., "message": ...}   it goes on without that sentence ("voice": without the sound
                                                               of the rest of that answer; "message": without what it speaks of; with
                                                               "fast": a microphone gives a second of sound a second, and what comes
                                                               more than a minute ahead is not heard)
    {"type": "bye", "why": ...}                                then the connection closes"""
from __future__ import annotations

import collections
import contextlib
import json
import queue
import secrets
import struct
import threading
import time
import traceback

from serve.voice import VoiceError
from serve.voice_companions import RATE_IN, RATE_OUT, CompanionError
from serve.voice_echo import WINDOW_S, Echo
from serve.voice_sound import pause_after
from serve.voice_text import Sentences, guess_language, meant, spoken
from serve.voice_turn import Timing

SILENT_S = 45.0                              # a client that says nothing for this long, pings included, has left
ALIVE_S, PING = 4.0, 4                       # between two signs of life; one in so many comes with a ping, which the client's side answers
KEPT_S = 70                                  # seconds of sound kept: the longest turn and what precedes it
AHEAD_S = 12.0                               # how far the voice goes ahead of what was heard: an interruption wastes no more
SAID_RIGHT, SAID_WELL = 0.9, 0.6             # a sentence that the ear writes less alike than this is said again; the second time, this is enough: a
SAID_TIMES = 3                               # name, the ear spells its own way. On 1,152 sentences of Qwen3-TTS the 17 lost ones are all caught,
                                             # and 11 others, most of them with a word too many
TEXT_MAX = 1 << 16                           # characters of one "say"
PAUSE_S = Timing.pause                       # the silence a pause is said after
SOUNDS_OVER = 0.5                            # Smart Turn's probability from which a voice sounds finished
WRITTEN_S = 8.0                              # a turn longer than this is written down a part at a time, at its pauses
FEW_S = 2.0                                  # sound shorter than this holds a few words: too few to tell their language
AFTER_BUTTON_S = 0.3                         # measured: let go 0.1 s early, 653 short sentences of 782 are written right with it, 632 without
ECHOES, ECHOES_S = 12, 10                    # the voice heard itself this many times in this many seconds: the page says so, once
ECHO_AFTER_S = 0.5                           # a turn that begins this soon after the voice may still be its last word
FROM_CLIENT = ("playing", "played", "commit", "say", "said", "hush", "listen")
WHO_S = 1.0                                  # how long a verdict of the filter is waited for, once the ear has written: it comes long before
AS_NEAR_DB = 6.0                             # a turn refused this little under the voice listened to may have been it: the page asks
CROWD, CROWD_S = 3, 120.0                    # so many turns of someone else's within this time: the page says how to be heard alone
LEAD_S = 60.0                                # how far a client's sound may run ahead of time: a network that held it back gives it at once
LOST, LOST_S = 3, 60.0                       # the detectors stopped this many times within this time: the conversation ends


def silence_to_wait(p: float, left: bool, patience: float) -> float:
    """The seconds of silence that end a turn, from how its voice sounds at the pause and from its words. Both finished: none.
    Only the words: half the patience. Words left in the air: all of it. Measured on 846 requests people spoke to a bank, in French and
    in English (MInDS-14): the words never took a true end for a sentence in the air; the voice alone (Smart Turn) doubts one true end in
    ten in French and one in three in English. Waiting less there (0.6 s of 2) answers those 0.4 s sooner and cuts more of the people
    who go on, one in twelve: being cut is worse than waiting."""
    if left:
        return patience
    return 0.0 if p >= SOUNDS_OVER else patience / 2


class Session:
    def __init__(self, voice, ws):
        self.voice, self.ws = voice, ws
        self.name = secrets.token_urlsafe(12)                # only its client knows it
        self.same = False                                    # it goes on with another, and follows the same voice
        self.lang = self.tongue = ""                         # the setting it listens with; the language it answers in
        self.hold = False
        self.mic = None
        self.over = threading.Event()
        self.events: queue.Queue = queue.Queue()             # the detectors', in order
        self._sound, self._base = bytearray(), 0             # the last seconds heard; the position of its first sample
        self._alone: bytearray | None = None                 # the same seconds for the ear, with the filter: the voice listened to, alone
        self._sound_lock = threading.Lock()
        self.verdicts: dict[int, dict] = {}                  # of the filter, by pause: whether that turn is the voice listened to
        self.judged = threading.Condition()                  # (guards them: the thread that brings them serves every conversation)
        self.who = ""                                        # who it listens to: "known", "near", or everyone
        self.slowed = False                                  # this processor could not keep up with the filter
        # the voice that began: its sample, whether nobody else is in it, what was learned of it since: whom to follow if the detectors stop by
        # themselves, or in the conversation that goes on with this one
        self.sample, self.clean, self.learned = b"", False, None
        self.lost: list[float] = []                          # when they stopped
        self.opened, self.given = 0.0, 0                     # when the microphone was opened; the samples it has given since
        self.fast = False                                    # it gave more than time does, which was said
        self.now = None                                      # which one it is: what one before still says is for nobody
        self.other: dict | None = None                       # the last words refused, should they be the person's after all
        self.others: collections.deque | None = collections.deque(maxlen=CROWD)        # when the last ones were; None once it was said
        self.cv = threading.Condition()                      # guards what follows: the answers being said
        self.answers: dict[int, list] = {}                   # id -> [its sentences being cut, how many were queued]
        # (id, k, what the page shows, what is said, in which language); k None: its end
        self.waiting: collections.deque = collections.deque()
        self.last = 0                                        # the last answer begun
        self.hushed = 0                                      # no answer up to this one is said any more
        self.sent: dict[int, float] = {}                     # seconds of sound sent, and heard, by answer
        self.played: dict[int, float] = {}
        self.echo = Echo()                                   # the voice in its own microphone
        self.echoes: collections.deque = collections.deque(maxlen=ECHOES)      # where it was heard there last; None once it was said
        self.quiet_at: int | None = None                     # where the microphone was when the voice went silent last, if it did since
        self.heard_now = False                               # the voice is heard, as the page says
        self.late = 0.0                                      # the loudspeaker's own delay

    # ---------------------------------------------------------------------------------------------------- the client
    def tell(self, kind: str, **kw) -> None:
        try:
            self.ws.send_text(json.dumps({"type": kind, **kw}, ensure_ascii=False))
        except (OSError, ConnectionError):
            self.over.set()

    def fail(self, what: str, e: Exception) -> None:
        if isinstance(e, CompanionError):
            self.voice.log_failure(e)
        self.tell("error", what=what, code=getattr(e, "code", ""), message=str(e), **getattr(e, "about", {}))

    def run(self, start: dict) -> None:
        """The whole conversation, in the connection's own thread; start: the client's first message, its key checked."""
        workers = []

        def work(*fs) -> None:
            for f in fs:
                workers.append(threading.Thread(target=self._work, args=(f,), daemon=True, name="voice-" + f.__name__.strip("_")))
                workers[-1].start()
        try:
            work(self._beat)                                 # its companions may take a while to start
            self._begin(start)
            work(self._listen, self._speak)
            ear = self.voice.ear_now
            self.tell("ready", rate=RATE_OUT, lang=self.lang, tongue=self.tongue, hold=self.hold,
                      ear=ear[1].as_dict() if ear else None, voice=self.voice.settings["voice"][self.tongue], who=self.who,
                      talk=self.name, same=self.same and self.who == "near")
            if self.lost and self.voice.broken:              # the filter, as it opened
                self.tell("voice", how="failed", who="")
            while not self.over.is_set() and (m := self.ws.receive()) is not None:
                if isinstance(m, bytes):
                    self._hears(m)
                else:
                    self._told(m)
        except (VoiceError, CompanionError, OSError) as e:
            self.fail("start", e)
        except Exception as e:                               # what nothing here expects ends it, and is said (as in _work)
            traceback.print_exc()
            self.fail("message", e)
            self.end("broken")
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

    def _work(self, f) -> None:
        """One of the conversation's threads. What none of them expects ends it, and is said: never a page that listens to nobody."""
        try:
            f()
        except Exception as e:
            traceback.print_exc()
            self.fail(f.__name__.strip("_"), e)
            self.end("broken")

    def _begin(self, start: dict) -> None:
        from serve import voice_catalog as C
        s = self.voice.settings
        lang = start.get("lang") or s["language"]
        if lang != "auto" and lang not in C.LANGUAGES:
            raise VoiceError(f"lang: auto, {', '.join(C.LANGUAGES)}")
        self.lang = self.tongue = lang
        if lang == "auto":                                   # the one it probably starts in, if a voice here speaks it
            first = [start["tongue"]] if start.get("tongue") in C.LANGUAGES else []
            langs = [*first, *C.LANGUAGES]
            self.tongue = next((x for x in langs if self.voice.speaks(x)), langs[0])
        self.hold = bool(start.get("hold", not s["hands_free"]))
        self.voice.enter(self, start.get("after"))
        self.voice.warm(self.tongue)
        self._open()

    def _open(self) -> None:
        """A microphone, on detectors that work: they may stop as it opens."""
        while True:
            try:
                return self._open_mic()
            except CompanionError as e:
                self._count(e)

    def _count(self, e: Exception | None = None) -> None:
        """The detectors stopped. A second time within a minute, the filter is left out: its models may be what stops them; a third time is
        too many."""
        now = time.monotonic()
        self.lost = [t for t in self.lost if now - t < LOST_S] + [now]
        if len(self.lost) >= LOST:
            raise e or CompanionError(f"the detectors stopped {LOST} times in a minute; their log: {self.voice.folder / 'logs/listen.log'}")
        if len(self.lost) > 1 and self.who:
            self.voice.no_filter()

    def _open_mic(self) -> None:
        detectors = self.voice.listening()                   # first: files of theirs that are being removed are waited for
        self.who, voices = self.voice.listened() if detectors.filters else ("", [])
        if self.who == "near" and self.sample:
            voices = [self.sample]
        now = self.now = object()
        waiting = []
        with contextlib.suppress(queue.Empty):
            while True:
                waiting.append(self.events.get_nowait())
        for e in waiting:
            if e is None or e["e"] == "anew":
                self.events.put(e)
        with self.judged:
            self.verdicts.clear()
        with self._sound_lock:
            by = self._base + len(self._sound) // 2          # what is known of the voice in the room goes on from there
            self.echo.moved(by)
            self.quiet_at = None if self.quiet_at is None else self.quiet_at - by
            self.echoes = None if self.echoes is None else collections.deque((at - by for at in self.echoes), maxlen=ECHOES)
            self._sound.clear()
            self._base, self._alone = 0, bytearray() if self.who else None
            self.opened, self.given = time.monotonic(), 0
            self.mic = detectors.microphone(lambda e: self._event(e) if self.now is now else None,
                                            lambda at, pcm: self._only(at, pcm) if self.now is now else None,
                                            voices, hold=self.hold, patience=self.voice.settings["patience"],
                                            **({"who": self.who, "clean": self.clean, "learned": self.learned} if self.who else {}))
        if self.heard_now:
            self.mic.playing(True)

    def _event(self, e: dict) -> None:
        """What the listening companion says; a verdict of the filter goes past the events that wait for the ear."""
        if e["e"] != "who":
            self.events.put(e)
            return
        with self.judged:
            self.verdicts[e["to"]] = e
            self.judged.notify_all()

    def _only(self, at: int, pcm: bytes) -> None:
        """The voice listened to, alone, from this position on: it takes the place of the microphone's sound there."""
        with self._sound_lock:
            a = (at - self._base) * 2
            if self._alone is not None and len(pcm) > -a:
                self._alone[max(0, a): a + len(pcm)] = pcm[max(0, -a):]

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
                on, at = m.get("on") is True, self.position()
                self.late = min(1.0, max(0.0, float(m.get("late") or 0.0)))
                self.heard_now, self.quiet_at = on, self.quiet_at if on else at
                self.echo.playing(on, at)
                self.mic.playing(on)
            elif kind == "played":
                seconds = float(m["s"])
                with self.cv:
                    self.played[ident] = max(self.played.get(ident, 0.0), seconds)
                    self.cv.notify_all()
                self.echo.heard(ident, seconds, self.position())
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
            elif kind == "listen":
                self.mic.listen()
                other, self.other = self.other, None
                if other is not None:
                    self.tell("heard", **other)
        except (ValueError, KeyError, TypeError) as e:       # a wrong message says so and changes nothing
            self.tell("error", what="message", code="", message=str(e) or type(e).__name__)
        except CompanionError:                               # the detectors have just stopped: _listen opens them again
            pass

    def broken(self) -> None:
        """Its link broke, and its client is back with another: nothing more is heard nor said here."""
        self.over.set()
        self.events.put(None)
        self.ws.drop()
        if self.mic is not None:                             # at once: its thread may wait for a message for SILENT_S yet
            self.mic.close()
        with self.cv:
            self.cv.notify_all()

    def goes_on(self, name: str, sample: bytes, clean: bool, learned: dict | None) -> None:
        """Before it opens: the conversation it goes on with, and the voice that one followed, if any. The name stays: this link may break
        too, before its client knows of it."""
        self.name, self.sample, self.clean, self.learned, self.same = name, sample, clean, learned, bool(sample)

    def followed(self) -> tuple:
        return self.sample, self.clean, self.learned

    def end(self, why: str) -> None:
        """This side ends the conversation (the mode turned off, the server stopping)."""
        self.tell("bye", why=why)
        self.over.set()
        self.ws.close(1001, why)

    def _beat(self) -> None:
        n = 0
        while not self.over.wait(ALIVE_S):
            self.tell("alive")
            n += 1
            if n % PING == 0:
                try:
                    self.ws.ping()
                except (OSError, ConnectionError):
                    return

    # ------------------------------------------------------------------------------------------------------ listening
    def _hears(self, pcm: bytes) -> None:
        pcm = pcm[: len(pcm) // 2 * 2]
        if (self.given + len(pcm) // 2) / RATE_IN - (time.monotonic() - self.opened) > LEAD_S:     # no microphone does that
            if not self.fast:
                self.fast = True
                self.tell("error", what="message", code="fast", message=f"sound: it runs more than {LEAD_S:.0f} s ahead of time, and is not heard there")
            return
        self.given += len(pcm) // 2
        with self._sound_lock:
            self._sound += pcm
            if self._alone is not None:
                self._alone += pcm
            extra = len(self._sound) - KEPT_S * RATE_IN * 2
            if extra > RATE_IN * 2:                          # a second at a time: dropping the start moves the rest
                del self._sound[:extra]
                self._base += extra // 2
                if self._alone is not None:
                    del self._alone[:extra]
            mic = self.mic
        try:
            mic.sound(pcm)
        except CompanionError:
            pass

    def position(self) -> int:
        """How many samples the microphone has given."""
        with self._sound_lock:
            return self._base + len(self._sound) // 2

    def _is_echo(self) -> bool:
        """Whether the turn that has just begun is the voice itself, come back through the microphone."""
        now = self.position()
        if self.hold or not self.echo.begins(self.cut(now - int(WINDOW_S * RATE_IN), now), now):
            return False
        self._echoed(now)
        try:
            self.mic.forget()
        except CompanionError:                               # "lost" follows
            pass
        return True

    def _is_left_of_it(self, e: dict, text: str, lang: str) -> bool:
        """Whether a turn begun over the voice, paused now, is what the browser left of the voice. Not when its words are for the voice:
        they tell it to stop, or answer it."""
        end = e["to"] - int(PAUSE_S * RATE_IN)               # their last word's
        after = 0.0 if self.heard_now or self.quiet_at is None else (end - self.quiet_at) / RATE_IN - self.late
        if self.hold or meant(text, lang or self.tongue, self.echo.sentences()):
            return False
        if not self.echo.left(self.cut(min(end - 1, e["from"] + int((Timing.pre_roll - 0.1) * RATE_IN)), end), end, after):
            return False
        self._echoed(end)
        return True

    def _echoed(self, at: int) -> None:
        if self.echoes is not None:
            self.echoes.append(at)
            if len(self.echoes) == ECHOES and at - self.echoes[0] < ECHOES_S * RATE_IN:
                self.echoes = None
                self.tell("echo")

    def cut(self, start: int, end: int, alone: bool = False) -> bytes:
        """The sound between two positions the detectors gave; alone: the voice listened to, when the filter is on."""
        with self._sound_lock:
            sound = self._alone if alone and self._alone is not None else self._sound
            return bytes(sound[max(0, start - self._base) * 2: max(0, end - self._base) * 2])

    def _listen(self) -> None:
        """The detectors' events, one after the other: what the client must know, and what was said."""
        parts: list = []                                     # of a long turn, what is written down already: (its end, its text)
        ahead, said = None, None                             # what was said up to the pause under way; where that pause was said
        kept = None                                          # the same at the pause before: someone else may have spoken on from there
        nobody = over = False                                # the turn under way is the voice's echo: forgotten, its last events too;
                                                             # it began while the voice was heard
        while (e := self.events.get()) is not None and not self.over.is_set():
            kind = e["e"]
            if kind == "voice":                              # whatever the turn under way is
                self._follows(e)
                continue
            if kind == "learned":
                self.learned = {k: e[k] for k in ("print", "weight", "here", "level")}
                continue
            if kind == "start":
                over = self.heard_now or self.quiet_at is not None and self.position() - self.quiet_at < ECHO_AFTER_S * RATE_IN
                nobody = self._is_echo()
            if nobody and kind not in ("lost", "anew"):
                continue
            if kind in ("start", "resume"):
                kept = None if kind == "start" else (ahead, said) if ahead is not None else kept
                ahead = said = None
                if kind == "start":
                    parts = []
                self.tell("speech")
            elif kind == "drop":
                self.tell("silence")
            elif kind == "pause":
                # written down at each pause: ready if nothing follows, and it is the words that say how long to wait for more
                ahead, said = self._written(e, parts), e["to"]
                if not self._mine(e, ahead, kept):           # the "end" that follows, if some of it was: where their words stop
                    ahead, said, parts = None, None, []
                    continue
                wait = 0.0                                   # it could not be written (said): the next sentence is listened to
                if ahead is not None:
                    if over and ahead["text"] and self._is_left_of_it(e, ahead["text"], ahead["lang"]):
                        ahead.update(text="", open=False)
                    if not ahead["text"]:                    # « hum »: the voice goes on; they may still say something
                        self.tell("silence")
                    wait = silence_to_wait(e["p"], ahead.pop("open"), self.voice.settings["patience"])
                try:
                    self.mic.settle(e["to"], wait)
                except CompanionError:                       # "lost" follows
                    pass
            elif kind == "end":
                if e["why"] == "other":
                    if kept is None or kept[1] != e["to"]:   # the ear had not written them down
                        kept = self._written(e, []), e["to"]
                        if kept[0] is not None:
                            kept[0].pop("open")
                    ahead, said = kept
                if ahead is None and e["why"] in ("commit", "longest"):      # no pause was asked, or they had gone on
                    self.tell("turn", why=e["why"])
                    if (ahead := self._written(e, parts)) is not None:
                        ahead.pop("open")
                        if not self._mine(e, dict(ahead), kept):
                            ahead, said = kept or ({**ahead, "text": ""}, None)
                elif ahead is not None and ahead["text"]:
                    self.tell("turn", why=e["why"])
                if ahead is not None:
                    if ahead["lang"] and self.voice.speaks(ahead["lang"]):
                        self.tongue = ahead["lang"]
                    to = said if said is not None else e["to"]
                    quiet = (self._base + len(self._sound) // 2 - to) / RATE_IN + (PAUSE_S if said is not None else 0.0)
                    self.tell("heard", **ahead, seconds=round((to - e["from"]) / RATE_IN, 2), quiet=round(max(0.0, quiet), 2))
                    if self._alone is not None and len(set(filter(str.isalpha, ahead["text"].lower()))) > 3:    # not « Ah ah ah ! », a cough
                        with contextlib.suppress(CompanionError):            # "lost" follows
                            self.mic.heard(e["from"], to)
                ahead, said, kept, parts = None, None, None, []
            elif kind in ("lost", "anew"):
                ahead, said, kept, parts, nobody = None, None, None, [], False
                self._again(e["asked"]) if kind == "lost" else self._anew()

    def _follows(self, e: dict) -> None:
        """Who is listened to has changed."""
        if e["how"] == "slow":
            self.slowed = True
            self.voice.too_slow()
        elif self.who == "near":
            self.sample, self.clean, self.learned = self.cut(e["from"], e["to"]), e["clean"], None
        self.tell("voice", how=e["how"], who="" if e["how"] == "slow" else self.who)

    def _mine(self, e: dict, said: dict | None, kept: tuple | None) -> bool:
        """Whether this turn is the voice listened to, as the filter says while the ear writes: what it has said since its last pause, when
        that one was (kept: its words). Someone else's is forgotten; words said as near as that voice are told, and kept for a moment: they
        may be the person's, with a cold."""
        if not e.get("who"):
            return True
        with self.judged:
            self.judged.wait_for(lambda: e["to"] in self.verdicts or self.over.is_set(), timeout=WHO_S)
            v = self.verdicts.get(e["to"])
            self.verdicts = {k: x for k, x in self.verdicts.items() if k > e["to"]}          # nobody asks for the ones before any more
        if v is None or v["mine"]:
            self.other = None
            return True
        self.tell("silence")
        if self.who == "near" and self.others is not None and "who" not in self.voice.cfg.fixed:
            self.others.append(time.monotonic())
            if len(self.others) == CROWD and self.others[-1] - self.others[0] < CROWD_S:
                self.others = None
                self.tell("crowd", recorded=bool(self.voice.people.all()))
        words = said["text"].split()[len(kept[0]["text"].split()) if kept else 0:] if said else []
        if words and v.get("under", 0.0) <= AS_NEAR_DB:
            said.pop("open", None)
            self.other = {**said, "text": " ".join(words), "seconds": round((e["to"] - e["from"]) / RATE_IN, 2), "quiet": 0.0}
            self.tell("other")
        return False

    def _written(self, e: dict, parts: list) -> dict | None:
        """What was said from the start of the turn to here; None when the ear failed, which is told. A long turn is written a
        part at a time: the whole sentences of its past pauses are kept, only what follows them is heard again."""
        start = parts[-1][0] if parts else e["from"]
        pcm, lang = self.cut(start, e["to"], alone=True), self.lang
        if e.get("why") == "commit":                         # a button let go on the last syllable: the ear needs some silence after it
            pcm += bytes(int(AFTER_BUTTON_S * RATE_IN) * 2)
        if lang == "auto" and len(pcm) < FEW_S * RATE_IN * 2:
            # in a conversation in French, « Non. » alone is not « No. »: heard in the language of the conversation, which takes
            # nothing from someone who changes it: an ear told one language still writes the other when it hears it (measured)
            lang = self.tongue
        try:
            heard = self.voice.hear(pcm, lang, live=True)
        except (VoiceError, CompanionError, OSError) as err:
            self.fail("ear", err)
            return None
        if self.lang == "auto":
            heard["lang"] = guess_language(heard["text"])
        text, long = " ".join([t for _, t in parts] + [heard["text"]]).strip(), (e["to"] - start) / RATE_IN
        if (e["e"] == "pause" and long > WRITTEN_S and heard["text"] and not heard["open"]
                and (e["p"] >= SOUNDS_OVER or long > 2 * WRITTEN_S)):            # a whole sentence, for the voice too unless it lasts
            parts.append((e["to"] - int(0.1 * RATE_IN), heard["text"]))
        return {**heard, "text": text}

    def _again(self, asked: bool) -> None:
        """The detectors stopped, by themselves or because this server was asked to (files of theirs are removed): they are started again, or
        the conversation ends."""
        if self.over.is_set():
            return
        filtered = bool(self.who)
        try:
            if not asked:
                self._count()
            self._open()
            self.tell("silence")
            if filtered and not self.who:
                self.tell("voice", how="set" if asked else "failed", who="")
        except (VoiceError, CompanionError, OSError) as e:
            self.fail("listen", e)
            self.end("listen")

    def anew(self) -> None:
        """Who is listened to was changed, from the page: from the next sentence on."""
        self.events.put({"e": "anew"})

    def _anew(self) -> None:
        mic, self.lost = self.mic, []
        self.sample, self.clean, self.learned = b"", False, None                   # nobody is followed yet
        try:
            self._open()
            mic.close()
            self.tell("silence")
            self.tell("voice", how="failed" if self.voice.broken else "set", who=self.who)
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
            cut = answer[0]
            for piece in (cut.flush() if text is None else cut.feed(text)):
                if self.lang == "auto":
                    # read in its own language, whatever the question's was: a word tells it for the first sentence, two to change
                    own = guess_language(piece, 2 if answer[1] else 1)
                    if own and own != cut.lang and self.voice.speaks(own):
                        cut.lang = own
                said = spoken(piece, cut.lang)
                if any(c.isalnum() for c in said):           # a code block, an emoji alone: nothing to say
                    self.waiting.append((ident, answer[1], piece, said, cut.lang))
                    answer[1] += 1
            if text is None:
                self.waiting.append((ident, None, "", "", ""))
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

    def _time_for(self, ident: int, said: str) -> bool:
        """Whether what is sent of this answer and not heard yet lasts longer than making a sentence whole and hearing it: a V100 speaks four
        or five times faster than one listens."""
        with self.cv:
            return self.sent.get(ident, 0.0) - self.played.get(ident, 0.0) > 0.5 + len(said) / 40

    def _at_once(self, ident: int, said: str, tongue: str, lead: float):
        return self.voice.say(said, tongue, lead=lead)

    def _checked(self, ident: int, said: str, tongue: str, lead: float):
        """A sentence of a voice that may lose it, whole, once the ear has written its words: said again when they are not there, and the
        closest is kept. The sentences before it are still being heard: nobody waits, but for a lost one when they end meanwhile, a second
        or two rather than other words."""
        best, kept, room = -1.0, [], 2 * RATE_OUT * (lead + 2 + len(said) / 7)     # no sentence lasts that long: one that does is cut there, once
        for k in range(SAID_TIMES):
            pieces, size = [], 0
            with contextlib.closing(self.voice.say(said, tongue, lead=lead)) as sound:
                for pcm in sound:
                    if not self._room(ident):
                        return
                    pieces.append(pcm)
                    size += len(pcm)
                    if k == 0 and size > room:
                        break
            like = 0.0 if k == 0 and size > room else self.voice.said_like(b"".join(pieces), said, tongue)
            if like >= best:
                best, kept = like, pieces
            if best >= (SAID_WELL if k else SAID_RIGHT) or k == SAID_TIMES - 1:
                break
            if (k or best >= SAID_WELL) and not self._time_for(ident, said):
                break
            print(f"[server] voice: a sentence came out wrong ({like:.2f} like its words): said again", flush=True)
        yield from kept

    def _speak(self) -> None:
        before: tuple = (0, "")                              # the answer and the words of the last sentence said
        while True:
            with self.cv:
                self.cv.wait_for(lambda: self.over.is_set() or self.waiting)
                if self.over.is_set():
                    return
                ident, k, shown, said, tongue = self.waiting.popleft()
            if k is None:
                self.tell("spoken", id=ident, s=round(self.sent.pop(ident, 0.0), 2))
                self.played.pop(ident, None)
                continue
            try:
                if not self._room(ident):
                    continue
                self.echo.says(ident, said)
                self.tell("saying", id=ident, k=k, text=shown)
                lead = pause_after(before[1]) if before[0] == ident else 0.0
                before = (ident, said)
                sound = (self._checked if self._time_for(ident, said) and self.voice.strays(tongue) else self._at_once)(ident, said, tongue, lead)
                try:
                    for pcm in sound:
                        if not self._room(ident):
                            break
                        self.echo.sent(ident, pcm)
                        self.ws.send_binary(struct.pack("<II", ident, k) + pcm)
                        with self.cv:
                            self.sent[ident] = self.sent.get(ident, 0.0) + len(pcm) / 2 / RATE_OUT
                    else:
                        self.tell("sent", id=ident, k=k)
                finally:
                    sound.close()                            # interrupted: the companion stops computing it
            except (VoiceError, CompanionError) as e:
                self.fail("voice", e)
                with self.cv:                                # the rest of this answer would fail the same: it is read, not heard
                    self.waiting = collections.deque(w for w in self.waiting if w[0] != ident)
                    self.hushed = max(self.hushed, ident)
            except (OSError, ConnectionError):
                self.over.set()
