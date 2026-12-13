"""(Lapilli, v0.14, the voice) One microphone, from its sound to what happens in it, and who in the room is heard.

Without the filter, the sound goes to the speech detector and its turns (serve/voice_turn.py) as it comes: everyone is heard, a television
too. With it, one voice is:
  "near"   the voice that starts the conversation. Nobody has recorded anything: the first words heard are its sample, forgotten with the
           conversation. A voice much louder than it, someone nearer than the television that spoke first, takes its place;
  "known"  the voices recorded on this machine, and no other.
Then the network (serve/voice_isolate.py) takes that voice out of the sound, and the turns are made of what it gives. What it lets through,
most of it after a television has been talking alone for half a minute, is caught by three things:
  - what comes out far below the microphone's sound, or far below that voice, is not speech (_spoken);
  - a turn whose print is not that voice's is someone else's (judged());
  - a turn too quiet for that voice must have its print for sure.

Hearing is one microphone, all its sound at the same positions: samples since it opened. It loads no model, they are given to it (Tools), so
that all of this is tested without them."""
from __future__ import annotations

import threading
from array import array
from collections import namedtuple
from dataclasses import dataclass

import numpy as np

from serve.voice_isolate import SAMPLE, loudest
from serve.voice_turn import FRAME, RATE, Timing, Turns

KEPT_S = 30                                  # seconds of sound kept: what a new voice is looked for in
LEVEL, MOST_DB = -28.0, 30.0                 # dB: what a voice is brought up to before a model hears it, and the most it is raised by. The
                                             # browser's own gain is off: it would raise a television each time the person is silent
# vad(): a new detector, frame -> probability; complete(sound): whether a sentence is over; isolator, prints: voice_isolate.py's, or None
# both; apart(f): runs f beside the microphone's own work
Tools = namedtuple("Tools", "vad complete isolator prints apart", defaults=(None, None, lambda f: threading.Thread(target=f, daemon=True, name="voice-new").start()))


@dataclass
class Who:
    """Whose voice is listened to."""
    far: float = 12.0                        # dB under its level from which a frame is not its speech
    far_playing: float = 8.0                 # the same while the voice speaks: who interrupts it does not whisper
    part: float = 9.0                        # dB taken away by the network from which a frame is not its speech
    same: float = 3.0                        # and up to which it is what the microphone heard
    span: int = 8                            # both are looked at over this many frames: a syllable is louder than the next
    sample: float = 3.0                      # seconds of speech in one breath that make the sample of the voice that starts: a television
                                             # would let no pause end its first turn
    enough: float = 2.0                      # at its first pauses, this much is enough
    early: float = 0.6                       # a voice that talks on and on since these first seconds was there before: someone nearer is waited for
    louder: float = 6.0                      # dB over the voice listened to from which another takes its place ("near"): the person, over the
    louder_sure: float = 10.0                # television that spoke first; and over a voice heard for a few seconds, which is someone's
    sure_s: float = 4.0
    louder_s: float = 1.0                    # when it speaks for this long, within twice that
    nearer: float = 7.0                      # dB over it from which words that are not its own are someone nearer's,
    nearer_s: float = 1.2                    # when there are this many seconds of them
    quiet_s: float = 1.0                     # seconds without a word in the room from which the network rests
    before_s: float = 0.3                    # what it hears first when someone speaks again: the beginning of a word is not loud
    calm: float = 0.35                       # a room is calm where the microphone's detector stayed under this, during these seconds before a
    calm_s: float = 1.5                      # turn: what is said then is one voice, and the microphone's sound is taken for it
    far_calm: float = 10.0                   # unless it is this many dB under the voice listened to: a television that begins to speak
    away: float = 1.2                        # seconds of it that the network takes away: whose voice it is is looked at without waiting for a pause


def judged(like: float, seconds: float, under: float, taken: float, above: float, known: float, here: float, quiet: bool) -> bool:
    """Whether words are the voice listened to. like: how alike their prints are; seconds: of speech in them; under: how many dB they are under
    that voice's level here; taken: how many the network took away of them; above: how many they are over the room just before; known, here:
    the seconds known of that voice, and those heard in this conversation; quiet: nobody spoke just before. Measured on 36 people who read in
    French, rooms, televisions and neighbours mixed in:
      - a voice recorded another day, in another room, may be no more than 0.2 like itself; heard here for five seconds, 0.4. Someone else,
        as near, goes up to 0.45 as well. So the more is known of a voice, the more is refused: of two seconds of it, the print says nothing;
      - not when the network took something away over a television: what is left of someone has another print;
      - « Oui. » alone says little of who says it: it refuses less;
      - much quieter than that voice, or most of it taken away: a television, unless the print is its own for sure;
      - something taken away where the room was quiet: there was nothing to take but a voice, someone else's."""
    alone, sure = min(1.0, max(0.0, (3.0 - taken) / 2.5)), min(1.0, max(0.0, known - 3) / 5)
    need = (0.2 + 0.22 * min(1.0, here / 5) * alone) * sure * min(1.0, seconds / 1.5)
    if quiet:
        need += 0.025 * max(0.0, under - 6.0) + 0.1 * max(0.0, taken - 4.0)
    else:
        calm = min(1.0, max(0.0, (above - 12.0) / 8))
        need += 0.05 * max(0.0, under - 4.0) + 0.1 * max(0.0, taken - 9.0) + 0.1 * calm * max(0.0, taken - 2.0)
    return need <= 0 or like >= min(0.3 + 0.15 * sure, need)


def level(x: np.ndarray) -> float:
    """The loudness of the speech in a sound, in dB under the full scale: of the louder half of its 20 ms."""
    n = len(x) // 320
    if not n:
        return -120.0
    p = np.sort(np.mean(np.square(x[: n * 320].reshape(n, 320), dtype=np.float64), axis=1))
    return float(10 * np.log10(np.mean(p[n // 2:]) + 1e-12))


def db(x: np.ndarray) -> float:
    return float(10 * np.log10(np.mean(np.square(x, dtype=np.float64)) + 1e-12))


def gain(loud: float) -> float:
    """What a voice of this loudness is multiplied by, for the models."""
    return 10 ** (min(MOST_DB, max(0.0, LEVEL - loud)) / 20)


def pcm(x: np.ndarray) -> np.ndarray:
    return np.clip(np.round(x * 32768.0), -32768, 32767).astype(np.int16)


def nearest(x: np.ndarray, d: np.ndarray, apart: float = 6.0) -> np.ndarray:
    """What is said nearest to the microphone in a sound: its frames (their dB: d) within this many dB of the loudest, over a third of a
    second each. A television under someone's words, and before them, is left out; of someone alone, only the silences are."""
    n = min(len(d), len(x) // FRAME)
    if n < 10:
        return x
    power = 10 ** (np.asarray(d[:n], dtype=np.float64) / 10)
    smooth = np.convolve(power, np.ones(10) / 10, "same")
    loud = smooth >= np.quantile(smooth, 0.95) * 10 ** (-apart / 10)
    return x[: n * FRAME].reshape(n, FRAME)[loud].reshape(-1)


class Kept:
    """The last seconds of a sound, by position."""

    def __init__(self):
        self.x, self.end = np.zeros(0, dtype=np.float32), 0

    def add(self, x: np.ndarray) -> None:
        self.x = np.concatenate([self.x, x])
        self.end += len(x)
        if len(self.x) > (KEPT_S + 2) * RATE:
            self.x = self.x[-KEPT_S * RATE:].copy()

    def cut(self, a: int, b: int) -> np.ndarray:
        first = self.end - len(self.x)
        return self.x[max(0, a - first): max(0, b - first)]

    def start(self, at: int, x: np.ndarray) -> None:
        """It is this from now on, whose first sample is at this position."""
        self.x, self.end = x, at + len(x)


class Voice:
    """A voice that can be listened to: what the network keeps of it, its print, how loud it is in this microphone."""

    def __init__(self, tools: Tools, sound: np.ndarray, heard_here: bool):
        sample = loudest(sound)
        loud = level(sample)
        self.gain = gain(loud)
        self.kept = tools.isolator.voice(sample * self.gain)
        sound = sound * self.gain
        parts = [sound[i: i + SAMPLE] for i in range(0, max(1, len(sound) - SAMPLE // 2), SAMPLE)]
        mean = np.sum([tools.prints(p) for p in parts], axis=0)
        self.print = mean / (np.linalg.norm(mean) + 1e-9)
        self.weight = min(10.0, len(sound) / RATE)           # seconds of it that its print is made of; those heard in this conversation
        self.here = self.weight if heard_here else 0.0
        self.level = loud if heard_here else None

    def like(self, mark: np.ndarray) -> float:
        return float(self.print @ mark)

    def learn(self, mark: np.ndarray, seconds: float, loud: float) -> None:
        """A turn that is surely its own: its print is the better for it, and its level here follows."""
        s = self.print * self.weight + mark * seconds
        self.print, self.weight, self.here = s / (np.linalg.norm(s) + 1e-9), min(20.0, self.weight + seconds), self.here + seconds
        self.hear(loud if self.level is None or loud > self.level else 0.7 * self.level + 0.3 * loud)

    def hear(self, loud: float) -> None:
        """How loud it is in this microphone."""
        self.level, self.gain = loud, gain(loud)


class _Making:
    """A voice being made ready beside the microphone's work: its network hears again the sound it begins in."""

    def __init__(self, hearing: "Hearing", sound: np.ndarray, begin: int, since: int, how: str, voice: Voice | None = None):
        """sound: the sample; begin: where that voice began to speak; since: the position the turns are made again from."""
        self.since, self.how, self.voice, self.done, self.failed = since, how, voice, threading.Event(), None
        raw, tools = hearing.raw, hearing.tools
        # from a second before its first word: a network that begins in the middle of one may take the voice for the background
        self.at = max(raw.end - len(raw.x), min(begin - RATE, since))
        before, self.end = raw.cut(self.at, raw.end).copy(), raw.end

        def work():
            try:
                if self.voice is None:
                    self.voice = Voice(tools, sound, True)
                self.stream, self.gain = tools.isolator.stream(self.voice.kept), self.voice.gain
                self.out = self.stream.push(before * self.gain) / self.gain
            except Exception as e:                           # said by the microphone's own thread
                self.failed = e
            self.done.set()
        tools.apart(work)


class Hearing:
    """One microphone. Its sound goes in; say(event) tells what happens: serve/voice_turn.py's events and, with the filter,
      {"e": "who", "from", "to", "mine", …}           after a "pause" (or the "end" of a button): whether what this turn has said since its
                                                      last pause is the voice listened to; when it is not, it is forgotten here. The rest
                                                      is what that was judged from
      {"e": "end", …, "why": "other"}                 its words up to an earlier pause were that voice's: the turn ends there
      {"e": "voice", "how"}                           who is listened to has changed: "first", "louder", "known", "asked"; "slow": everyone, this
                                                      processor cannot keep up with the filter
    and give(position, sound) gives that voice alone (int16), for the ear: what it says of a position replaces what it said before."""

    def __init__(self, tools: Tools, want: dict, say, give=None, voices=()):
        self.tools, self.say, self.give = tools, say, give
        self.turns = Turns(tools.complete, Timing(**{k: v for k, v in want.items() if k in Timing.__dataclass_fields__}))
        self.turns.hold = want.get("hold") is True
        self.who = want.get("who") if tools.isolator and tools.prints and (voices or want.get("who") == "near") else None
        self.t = Who(**{k: v for k, v in want.items() if k in Who.__dataclass_fields__})
        self.rest = b""                                      # what does not fill a sample, or a frame, yet
        self.vad = tools.vad()                               # of the sound the turns are made of
        if not self.who:
            return
        self.raw, self.alone = Kept(), Kept()                # the microphone's sound; the voice alone
        self.ears, self.p, self.d = tools.vad(), array("f"), array("f")        # of the microphone's sound: each frame's probability, its dB
        self.voice: Voice | None = None
        self.stream = None                                   # its network; None: everyone is heard, for now
        self.out = array("f")                                # the dB of the voice alone, of the last frames
        self.making: _Making | None = None
        self.first = np.zeros(0, dtype=np.float32)           # the first words, when they are too few for a sample
        self.sure: int | None = None                         # up to where the turn under way is the voice listened to
        self.room, self.quiet = -120.0, False                # the dB of the room just before it began; whether nobody spoke in it
        self.away = 0                                        # its frames that the network took away, since it was that voice for sure
        self.refused: tuple | None = None                    # the last words that were someone else's: (from, to)
        self.held = np.zeros(0, dtype=np.float32)            # the last sound of a quiet room, that the network has not heard
        self.looked = 0                                      # where a voice to listen to was looked for last
        self.known = [Voice(tools, v, False) for v in voices]
        if self.known:
            self.voice = self.known[0]
            self.stream = tools.isolator.stream(self.voice.kept)

    # ------------------------------------------------------------------------------------------------------ what it is told
    def sound(self, data: bytes) -> None:
        data = self.rest + data
        if not self.who:
            whole = len(data) // (FRAME * 2) * (FRAME * 2)
            self.rest = data[whole:]
            for i in range(0, whole, FRAME * 2):
                frame = np.frombuffer(data, dtype="<i2", count=FRAME, offset=i)
                self._tell(self.turns.feed(frame, self.vad(frame)))
            return
        n = len(data) // 2
        self.rest = data[n * 2:]
        x = np.frombuffer(data, dtype="<i2", count=n).astype(np.float32) / 32768.0
        for i in range(0, n, RATE // 2):                     # what waited comes at once: what is looked at is never longer than a word
            self._more(x[i: i + RATE // 2])

    def _more(self, x: np.ndarray) -> None:
        self.raw.add(x)
        if self.voice is not None and self.voice.level is None and (peak := float(np.abs(x).max(initial=0.0))) * self.gain > 0.9:
            self.voice.gain = max(1.0, 0.9 / peak)           # it was recorded with a quieter microphone than this one
        while (len(self.p) + 1) * FRAME <= self.raw.end:
            frame = self.raw.cut(len(self.p) * FRAME, (len(self.p) + 1) * FRAME)
            self.p.append(self.ears(pcm(frame * self.gain)))
            self.d.append(db(frame))
        if self.making is not None and self.making.done.is_set():
            self._change()
        elif self.stream is not None:
            self._take_out(x)
        self._hear()
        if self.making is None:
            self._look() if self.who == "near" else self._look_known() if len(self.known) > 1 else None

    def playing(self, on: bool) -> None:
        self.turns.playing = on

    def settle(self, at: int, silence: float) -> None:
        self._tell(self.turns.settle(at, silence))

    def forget(self) -> None:
        self.turns.forget()

    def commit(self) -> None:
        """The button is let go: the turn ends with the last sample heard, whatever the network still holds of it."""
        if self.who and self.stream is not None:
            if len(self.held):                               # a room that was quiet: it has not heard the last moment
                self._isolated(self.stream.push(self.held * self.gain))
                self.held = self.held[:0]
            at = self.alone.end
            self.give(at, pcm(self.stream.rest()[: self.raw.end - at]))
        events = self.turns.commit()
        for e in events:
            if e["e"] == "end" and self.who:
                e["to"] = self.raw.end
        self._tell(events)

    def heard(self, begin: int, end: int) -> None:
        """These were words, a message: the first ones are the sample of the voice that starts."""
        if self.who != "near" or self.voice is not None or self.making is not None:
            return
        self.first = np.concatenate([self.first, nearest(self.raw.cut(begin // FRAME * FRAME, end), self.d[begin // FRAME: end // FRAME])])
        if len(self.first) >= self.t.enough * RATE:
            self.making = _Making(self, self.first, begin, self.turns.pos, "first")

    def listen(self) -> None:
        """The last turn that was refused is the one to listen to: someone says so on the page."""
        if self.who and self.refused is not None:
            self.making = _Making(self, self.raw.cut(*self.refused), self.refused[0], self.turns.pos, "asked")

    def everyone(self) -> None:
        """This processor is too slow for the filter: from here on, the sound as it comes."""
        self.rest, self.who = pcm(self.raw.cut(self.turns.pos, self.raw.end)).tobytes() + self.rest, None
        self.vad, self.voice, self.stream, self.making = self.tools.vad(), None, None, None
        self.say({"e": "voice", "how": "slow"})

    # ------------------------------------------------------------------------------------------------------------- its work
    def _speech(self, begin: int, end: int) -> float:
        """The seconds of speech in the microphone's sound between two positions."""
        return sum(p >= self.turns.t.on for p in self.p[begin // FRAME: end // FRAME]) * FRAME / RATE

    @property
    def gain(self) -> float:
        """What the microphone's sound is multiplied by for the models: they were taught voices near LEVEL."""
        return 1.0 if self.voice is None else self.voice.gain

    def _isolated(self, x: np.ndarray) -> None:
        """What the network gives: for the ear as it comes, kept at the microphone's own level."""
        if len(x):
            self.give(self.alone.end, pcm(x))
            self.alone.add(x / self.gain)

    def _take_out(self, x: np.ndarray) -> None:
        """More of the microphone's sound through the network, which rests while nobody has spoken for a moment: a quiet room costs nothing.
        Not while the voice speaks: someone who interrupts it is heard at once."""
        n = int(self.t.quiet_s * RATE) // FRAME
        if self.turns.state == "idle" and not self.turns.playing and len(self.p) > n and max(self.p[-n:]) < 0.1:
            self.held = np.concatenate([self.held, x])
            old = len(self.held) - int(self.t.before_s * RATE)
            if old > 0:
                self._isolated(self.stream.push(self.held[:old] * self.gain, False))
                self.held = self.held[old:]
            return
        if len(self.held):
            x, self.held = np.concatenate([self.held, x]), self.held[:0]
        self._isolated(self.stream.push(x * self.gain))

    def _calm(self, k: int) -> bool:
        """Whether what is said at frame k began after a moment when nobody spoke in the room: it is one voice. Not while the model's own voice
        speaks, which the microphone hears."""
        if self.turns.playing:
            return False
        n, run = int(self.t.calm_s * RATE) // FRAME, 0
        for p in self.p[max(0, k - n - RATE // FRAME): k]:   # up to a second before: the first word may be a soft one
            run = run + 1 if p < self.t.calm else 0
            if run == n:
                return True
        return False

    def _spoken(self, k: int, p: float) -> float:
        """The probability that frame k of what the network gives is the voice listened to; p: the detector's, of that sound. It is not where it
        is far below what the microphone heard, or below that voice. And where the network took nothing away, what the detector said of the
        microphone's sound holds: around a word alone the network leaves a silence so deep that the detector doubts the word."""
        most, heard = max(self.out[-self.t.span:]), max(self.d[max(0, k + 1 - self.t.span): k + 1])
        if (self.voice.level is None or heard >= self.voice.level - self.t.far_calm) and (self.quiet if self.turns.state != "idle" else self._calm(k)):
            self.away += most < heard - self.t.part and self.p[k] >= self.turns.t.on
            return max(p, self.p[k])
        far = self.t.far_playing if self.turns.playing else self.t.far
        if most < heard - self.t.part or self.voice.level is not None and most < self.voice.level - far:
            return 0.0
        return max(p, self.p[k]) if self.out[-1] >= self.d[k] - self.t.same else p

    def _hear(self) -> None:
        """The turns, up to the last frame known."""
        turns = self.turns
        while turns.pos + FRAME <= (self.raw if self.stream is None else self.alone).end:
            k = turns.pos // FRAME
            if self.stream is None:
                frame, p = pcm(self.raw.cut(turns.pos, turns.pos + FRAME)), self.p[k]
            else:
                x = self.alone.cut(turns.pos, turns.pos + FRAME)
                frame = pcm(x * self.gain)
                self.out.append(db(x))
                p = self._spoken(k, self.vad(frame))
            self._tell(turns.feed(frame, p))
            if self.who and self.away >= self.t.away * RATE / FRAME:
                self._look_at_it()

    def _tell(self, events: list) -> None:
        for e in events:
            if self.who and e["e"] == "start":
                self._around(e["from"])
            asked = self.who and self.voice is not None and self.stream is not None and (e["e"] == "pause" or e["e"] == "end" and e["why"] in ("commit", "longest"))
            if asked:
                e["who"] = True                              # the ear need not wait for the answer, which follows
                self._as_heard(e)
            self.say(e)
            if asked:
                self._judge(e)

    def _around(self, begin: int) -> None:
        """A turn begins: what the room was just before it. Right after another turn of that voice, what it was before that one."""
        before, self.sure, self.away = self.sure, None, 0
        if before is not None and begin - before < self.t.calm_s * RATE:
            return
        k = min(begin // FRAME + int(self.turns.t.pre_roll * RATE) // FRAME, self.turns.pos // FRAME - self.turns.t.start)         # its first word
        before = sorted(self.d[max(0, k - RATE // FRAME): k]) or [-120.0]
        self.room = before[len(before) * 4 // 5]
        self.quiet = self._calm(k)

    def _as_heard(self, e: dict) -> None:
        """In a calm room the ear is given the microphone's sound: the network gives a voice, not quite the same one."""
        if self.quiet:
            begin = e["from"] if self.sure is None else self.sure
            self.give(begin, pcm(self.raw.cut(begin, e["to"]) * self.gain))

    def _whose(self, begin: int, end: int, doubt: float = 0.0) -> tuple[dict, np.ndarray]:
        """Whether what was said between two positions is the voice listened to (the "who" event), and its print; doubt: how much less alike it
        may be, when it is looked at before its end."""
        x, raw = self.alone.cut(begin, end), self.raw.cut(begin, end)
        taken = level(raw) - level(x)                        # what the network took away of it
        if self.quiet:
            x = raw
        loud = level(x)
        frames = x[: len(x) // FRAME * FRAME].reshape(-1, FRAME)
        seconds = int((np.mean(frames ** 2, axis=1) > 10 ** ((loud - 15) / 10)).sum()) * FRAME / RATE
        mark = self.tools.prints((loudest(x, 4.0) if len(x) > 4 * RATE else x) * self.gain)
        like, under = self.voice.like(mark), 0.0 if self.voice.level is None else self.voice.level - loud
        above = level(raw) - self.room
        mine = judged(like + doubt, seconds, under, taken, above, self.voice.weight, self.voice.here, self.quiet)
        return {"e": "who", "from": begin, "to": end, "mine": mine, "like": round(like, 3), "db": round(loud, 1), "under": round(under, 1), "s": round(seconds, 2),
                "known": round(self.voice.weight, 1), "here": round(self.voice.here, 1), "taken": round(taken, 1), "above": round(above, 1), "quiet": self.quiet}, mark

    def _judge(self, e: dict) -> None:
        """Whether the turn that has just paused is the voice listened to: what it has said since its last pause, when that one was. Someone
        else may speak on where a sentence stops."""
        who, mark = self._whose(e["from"] if self.sure is None else self.sure, e["to"])
        self.say(who)
        if not who["mine"]:
            self._refuse(e, who, mark)
            return
        self.sure, self.away = e["to"], 0
        # surely: what it learns from someone else would open the door to them. Of a voice hardly known, the network says it: it took nothing away
        if who["s"] >= 1.0 and (who["like"] >= 0.55 or self.voice.weight < 4 and who["taken"] < 1.0 and abs(who["under"]) < 4.0):
            self.voice.learn(mark, who["s"], who["db"])
        elif self.voice.level is None:
            self.voice.hear(who["db"])

    def _look_at_it(self) -> None:
        """In a calm room, what is being said is taken away by the network: someone else, or that voice playing another. Its print says it now:
        the words of someone who goes on and on must not hold back those that came before."""
        self.away = -1 << 30                                 # once
        begin = self.turns.begin if self.sure is None else self.sure
        who, mark = self._whose(begin, self.turns.pos, 0.1)
        if not who["mine"]:
            e = {"e": "pause", "from": self.turns.begin, "to": self.turns.pos, "p": 0.0, "who": True}
            self._as_heard(e)
            self.say(e)
            self.say(who)
            self._refuse(e, who, mark)

    def _refuse(self, e: dict, who: dict, mark: np.ndarray) -> None:
        """These words are someone else's: forgotten. The turn ends where it was that voice last, if it was."""
        begin = who["from"]
        self.refused = begin, e["to"]
        if e["e"] == "pause":
            if self.sure is not None:
                self.say({"e": "end", "from": e["from"], "to": self.sure, "why": "other", "p": e["p"]})
            self.turns.nobody()
        since = begin // FRAME * FRAME
        if self.who == "known":
            self._other_known(mark, begin, since)
        elif self.making is None and -who["under"] >= self.t.nearer and who["s"] >= self.t.nearer_s and who["like"] < 0.3:
            self.making = _Making(self, self.raw.cut(*self.refused), begin, since, "louder")

    # ----------------------------------------------------------------------------------------------------- whose voice it is
    def _look(self) -> None:
        """"near": whether a voice is to be listened to, now that there is more sound."""
        t = self.turns
        if self.voice is None:
            if t.state != "idle" and t.voiced * FRAME >= self.t.sample * RATE and len(self.p) - self.looked >= 8:      # it has not stopped once
                self.looked = len(self.p)
                a = t.begin // FRAME
                x = nearest(self.raw.cut(a * FRAME, len(self.p) * FRAME), self.d[a:])
                whole = len(x) >= 0.8 * t.voiced * FRAME     # one voice all along: a person who talks on, or a television that was talking
                if len(x) >= self.t.enough * RATE and not (whole and a * FRAME < self.t.early * RATE):         # already when the microphone opened
                    self.making = _Making(self, x, t.begin, t.begin, "first")
            return
        n = int(2 * self.t.louder_s * RATE) // FRAME
        if self.voice.level is None or len(self.p) < n:
            return
        over = self.voice.level + (self.t.louder if self.voice.here < self.t.sure_s else self.t.louder_sure)
        loud = [i for i in range(len(self.p) - n, len(self.p)) if self.p[i] >= t.t.on and self.d[i] >= over]
        if len(loud) * FRAME < self.t.louder_s * RATE:
            return
        begin = loud[0] * FRAME
        sound = self.raw.cut(begin, self.raw.end)
        high = level(sound)
        if self.voice.like(self.tools.prints(sound * gain(high))) >= 0.4:      # the same voice, closer, or raised
            self.voice.hear(high)
        else:
            self.making = _Making(self, sound, begin, max(0, begin - 8 * FRAME), "louder")

    def _look_known(self) -> None:
        """"known", several voices: whether another of them speaks now, which the network takes out."""
        n, end = 2 * RATE // FRAME, self.turns.pos // FRAME
        if len(self.out) < n or end - self.looked < RATE // 2 // FRAME:
            return
        first = end - n
        most = [max(self.out[max(0, len(self.out) - n + i - self.t.span + 1): len(self.out) - n + i + 1]) for i in range(n)]
        near = -120.0 if self.voice.level is None else self.voice.level - self.t.far_playing
        out = [i for i in range(n) if self.p[first + i] >= self.turns.t.on and self.d[first + i] >= max(near, most[i] + self.t.part)]
        if len(out) * FRAME < RATE:
            return
        self.looked = end
        begin = (first + out[0]) * FRAME
        sound = nearest(self.raw.cut(begin, end * FRAME), self.d[first + out[0]: end])
        self._other_known(self.tools.prints(sound * gain(level(sound))), begin, max(0, begin - 8 * FRAME))

    def _other_known(self, mark: np.ndarray, begin: int, since: int) -> None:
        """This print was someone's whom the network takes out: another voice recorded here takes its place, when it is surely that one."""
        others = [v for v in self.known if v is not self.voice]
        if not others or self.making is not None:
            return
        best = max(others, key=lambda v: v.like(mark))
        if best.like(mark) >= max(0.35, self.voice.like(mark) + 0.1):
            self.making = _Making(self, mark, begin, since, "known", best)

    def _change(self) -> None:
        """The voice made ready takes its place: the turns are made again from where it began to speak."""
        new, self.making = self.making, None
        if new.failed is not None:
            raise new.failed
        out = np.concatenate([new.out, new.stream.push(self.raw.cut(new.end, self.raw.end) * new.gain) / new.gain])
        self.voice, self.stream, self.first, self.held = new.voice, new.stream, np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)
        since = min(new.since, self.turns.pos) // FRAME * FRAME
        self.alone.start(new.at, out)
        self.give(since, pcm(self.alone.cut(since, self.alone.end) * self.gain))
        under_way, self.vad, self.out = self.turns.state != "idle", self.tools.vad(), array("f")
        for i in range(max(new.at, since - RATE // 2) // FRAME + 1, since // FRAME):     # the detector hears what comes just before, too
            x = self.alone.cut(i * FRAME, (i + 1) * FRAME)
            self.vad(pcm(x * self.gain))
            self.out.append(db(x))
        self.turns.again(since, pcm(self.alone.cut(since - 9 * RATE, since) * self.gain))
        self.say({"e": "voice", "how": new.how})
        said, say = [], self.say
        self.say = lambda e: (said.append(e["e"]), say(e))
        try:
            self._hear()
        finally:
            self.say = say
        if under_way and "start" not in said:                # what had begun was not this voice
            self.say({"e": "drop"})
