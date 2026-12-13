"""(Lapilli, v0.14, the voice) The voice in its own microphone.

With a loudspeaker, the microphone hears the answer too. Browsers take it out (echo cancellation), well as a rule; but not at once, not
all, not on every machine, and then the voice hears itself, stops, and answers itself. This side knows what it said and where the page is in
it ("played"), so it can tell the voice from a person: a sound whose bands of frequencies rise and fall as the voice's did a moment before.

Any first word looks like some word the voice has just said. But an echo always comes back after the same delay, the machine's and the
room's: measured, the same to 16 ms over a conversation, where people fall anywhere. So the delay is learned, from sounds that are very like
the voice and agree on it; from then on, a sound is compared there only. This serves at two moments (serve/voice_session.py):
  - someone seems to speak over the voice (begins): its echo does not begin a turn;
  - they have paused (left): what was said under the voice only, with no word once the voice was silent, is what a browser left of it, when
    it is like it. An ear makes words of such scraps (« D'accord ? »).

Measured with a real loudspeaker's return in a small room, in Chromium and Firefox. Without any cancellation, 676 of the 681 turns that the
echo would have begun are told from a person. Of people who spoke over the voice, it stops none of 112 with no echo in the room (as with
headphones), and 10 of 302 with one, their voices and the echo mixed by the browser's cancellation."""
from __future__ import annotations

import threading

import numpy as np

from serve.voice_companions import RATE_IN, RATE_OUT

WINDOW_S = 0.4                               # how much of the microphone is compared when a turn begins
LIKE = 0.93                                  # from this likeness it is the voice, whatever its delay
LIKE_AT_FIRST, AT_FIRST_S = 0.7, 3.0         # the same during the first seconds of voice, from which a browser learns the room, its delay unknown
LIKE_THERE = 0.62                            # the same at the delay learned: a plain return is never under 0.65 there (280 measures)
LEFT = (0.25, 0.5)                           # a turn said under the voice, the last word this long after it at most, from this likeness
LEFT_THERE = (0.4, 0.3)                      # the same at the delay learned
BRIEF_S, LEFT_BRIEF = 0.4, 0.3               # and of a turn that lasts no longer than this
LEARN, APART_S, AGREE_S = 0.8, 0.5, 0.024    # two sounds this like the voice, this far apart, give the delay when they agree on it
SHORTEST_S, LONGEST_S = 0.03, 0.46           # what a delay can be: the loudspeaker's, the air's and the microphone's
STEP_S = 0.016                               # between two moments compared
KEPT_S = 3.0                                 # seconds kept of what was heard already
# the edges of the bands, in Hz: what small loudspeakers and telephones pass
EDGES = np.array([200, 300, 420, 560, 720, 900, 1120, 1380, 1700, 2080, 2540, 3100, 3780, 4600])


def bands(x: np.ndarray, rate: int) -> np.ndarray:
    """The energy of each band, in decibels, every 16 ms (windows of 32 ms): (moments, bands)."""
    n, hop = rate * 32 // 1000, rate * 16 // 1000
    if len(x) < n:
        return np.zeros((0, len(EDGES) - 1))
    frames = np.lib.stride_tricks.sliding_window_view(x.astype(np.float64), n)[::hop] * np.hanning(n)
    power = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    sums = np.add.reduceat(power, np.ceil(EDGES * n / rate).astype(int), axis=1)[:, :-1]
    return 10 * np.log10(sums / n + 1.0)


def likeness(heard: np.ndarray, said: np.ndarray) -> tuple[float, int]:
    """How alike a sound of the microphone (bands) is to the voice's, wherever it falls in it, and where: 1, the same drawing, whatever
    the loudness and the colour a loudspeaker and a room give it; around 0.5, two people."""
    n = len(heard)
    best = (0.0, 0)
    if n < 6:
        return best
    h = heard - heard.mean(axis=0)
    power = (h ** 2).sum()
    for k in range(len(said) - n + 1):
        s = said[k: k + n] - said[k: k + n].mean(axis=0)
        both = np.sqrt((s ** 2).sum() * power)
        if both > 0:
            best = max(best, (float((s * h).sum() / both), k))
    return best


class Echo:
    """What one conversation's voice said, and when the microphone could hear it: a span for each time it was heard without a break."""

    def __init__(self):
        self.lock = threading.Lock()
        self.answers: dict[int, list] = {}   # the last two: id -> [its samples, the place of the first one kept, its sentences]
        self.spans: list[list] = []          # [answer, the microphone's position where it began, where its second 0 falls, where it ended]
        self.seconds = 0.0                   # of voice heard in all, the span under way apart
        self.delay: float | None = None      # what the voice's echo comes back after, once it is known
        self.clues: list[tuple] = []         # the last sounds very like the voice: (where, the delay of each)

    def moved(self, by: int) -> None:
        """Another microphone goes on from here: its position 0 is this one of the old one's."""
        with self.lock:
            for span in self.spans:
                span[1:] = [None if at is None else at - by for at in span[1:]]
            self.clues = [(at - by, delay) for at, delay in self.clues]

    def says(self, ident: int, text: str) -> None:
        """The voice begins this sentence of this answer."""
        with self.lock:
            if ident not in self.answers:
                self.answers[ident] = [bytearray(), 0, []]
                for old in list(self.answers)[:-2]:
                    del self.answers[old]
            sound, first, sentences = self.answers[ident]
            sentences.append((first + len(sound) // 2, text))        # where it begins

    def sent(self, ident: int, pcm: bytes) -> None:
        with self.lock:
            if ident in self.answers:
                self.answers[ident][0] += pcm

    def playing(self, on: bool, position: int) -> None:
        """The page: the voice is heard from now on, or no longer."""
        with self.lock:
            now = self.spans[-1] if self.spans and self.spans[-1][3] is None else None
            if not on and now is not None:
                now[3] = position
                self.seconds += (position - now[1]) / RATE_IN
            elif on and now is None:
                self.spans = [s for s in self.spans if position - s[3] < KEPT_S * RATE_IN] + [[None, position, position, None]]

    def heard(self, ident: int, seconds: float, position: int) -> None:
        """The page: this much of that answer has been played, now that the microphone is at this position."""
        with self.lock:
            if ident not in self.answers or not self.spans or self.spans[-1][3] is not None:
                return
            span = self.spans[-1]
            if span[0] not in (None, ident):                 # the next answer follows without a break
                span[3] = position
                self.spans.append(span := [ident, position, position, None])
            span[0], span[2] = ident, position - int(seconds * RATE_IN)
            sound, first, _ = self.answers[ident]
            old = int((seconds - KEPT_S) * RATE_OUT) - first
            if old > RATE_OUT:                               # a second at a time
                del sound[:old * 2]
                self.answers[ident][1] += old

    def sentences(self) -> list[str]:
        """Those of the answer that were heard, at least their first words, up to now or to where the voice was held."""
        with self.lock:
            if not self.spans or self.spans[-1][0] not in self.answers:
                return []
            ident, _, zero, ended = self.spans[-1]
            at = (ended - zero) * RATE_OUT // RATE_IN if ended is not None else float("inf")
            return [text for start, text in self.answers[ident][2] if start < at]

    def lately(self, position: int) -> float:
        """The seconds of voice heard in this conversation so far."""
        with self.lock:
            now = self.spans[-1] if self.spans and self.spans[-1][3] is None else None
            return self.seconds + ((position - now[1]) / RATE_IN if now else 0.0)

    def said(self, start: int, end: int) -> np.ndarray:
        """What the loudspeaker was given between two positions of the microphone (RATE_OUT): silence where the voice was held."""
        out = np.zeros(max(0, end - start) * RATE_OUT // RATE_IN, dtype=np.int16)
        with self.lock:
            for ident, began, zero, ended in self.spans:
                sound, first = (self.answers.get(ident) or (b"", 0))[:2]
                a, b = max(start, began), min(end, ended if ended is not None else end)
                at = (a - zero) * RATE_OUT // RATE_IN - first                          # its samples for that moment
                to, n = (a - start) * RATE_OUT // RATE_IN, (b - a) * RATE_OUT // RATE_IN
                at, to, n = max(0, at), to - min(0, at), n + min(0, at)                # before its first: the page's word came a moment early
                n = min(n, len(sound) // 2 - at, len(out) - to)
                if n > 0:
                    out[to: to + n] = np.frombuffer(bytes(sound[at * 2: (at + n) * 2]), dtype="<i2")
        return out

    def likeness(self, pcm: bytes, position: int, there: bool = True) -> tuple[float, float]:
        """How alike the microphone's last sound, which ends at this position, is to what the voice was saying, and the delay it
        comes back after; looked for at the delay learned (there), or at any."""
        low, high = SHORTEST_S, LONGEST_S
        if there and self.delay is not None:
            low, high = self.delay - 2 * STEP_S, self.delay + 2 * STEP_S
        n = len(pcm) // 2
        said = self.said(position - n - int(high * RATE_IN), position - int(low * RATE_IN))
        if not said.any():
            return 0.0, 0.0
        like, k = likeness(bands(np.frombuffer(pcm, dtype="<i2"), RATE_IN), bands(said, RATE_OUT))
        return like, high - k * STEP_S

    def begins(self, pcm: bytes, position: int) -> bool:
        """Whether the sound that begins a turn is the voice itself."""
        if self.delay is not None and self.likeness(pcm, position)[0] >= LIKE_THERE:
            return True
        like, delay = self.likeness(pcm, position, there=False)
        self._clue(like, delay, position)
        return like >= (LIKE_AT_FIRST if self.delay is None and self.lately(position) < AT_FIRST_S else LIKE)

    def left(self, pcm: bytes, position: int, after: float) -> bool:
        """Whether a turn said under the voice, its last word this many seconds after the voice went silent, is what a browser left of it."""
        like, delay = self.likeness(pcm, position, there=False)
        self._clue(like, delay, position)
        longest, least = LEFT
        if after <= longest and like >= (LEFT_BRIEF if len(pcm) < 2 * BRIEF_S * RATE_IN else least):
            return True
        longest, least = LEFT_THERE
        return self.delay is not None and after <= longest and self.likeness(pcm, position)[0] >= least

    def _clue(self, like: float, delay: float, position: int) -> None:
        """A sound this like the voice says what its echo's delay may be; two that agree, half a second apart, are believed, until two others
        do: it moves when a sound card loses a moment."""
        if like < LEARN:
            return
        before = next((d for p, d in reversed(self.clues) if position - p >= APART_S * RATE_IN), None)
        self.clues = [*self.clues[-7:], (position, delay)]
        if before is not None and abs(delay - before) <= AGREE_S:
            self.delay = (delay + before) / 2
