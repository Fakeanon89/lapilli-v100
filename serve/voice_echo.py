"""(Lapilli, v0.14, the voice) The voice in its own microphone.

With a loudspeaker, the microphone hears the answer too. Browsers take it out (echo cancellation), well as a rule; but not at once, not
all, not on every machine, and then the voice hears itself, stops, and answers itself. This side knows what it said and where the page is in
it ("played"), so it can tell the voice from a person, at two moments (serve/voice_session.py):
  - someone seems to speak over the voice: a sound whose bands of frequencies rise and fall as the voice's did a moment before is the voice;
  - they have paused: what was said under the voice only, with no word once the voice was silent, and is like it, is what the browser left of
    it. An ear makes words of such scraps (« D'accord ? »). « Stop ! » is heard all the same.

Measured with a real loudspeaker's return in a small room, in Chromium and Firefox, on 216 turns begun over the voice: its echo ends at most
0.26 s after it, with it, nine people in ten go on speaking; and the likeness of the two is 0.67 for an echo, 0.37 for a person."""
from __future__ import annotations

import re
import threading

import numpy as np

from serve.voice_companions import RATE_IN, RATE_OUT

ECHO = 0.9                                   # from this likeness, the last WINDOW_S of the microphone are the voice's
ECHO_AGAIN = 0.75                            # the same where the voice was just heard twice: nothing takes it out there. Someone who speaks
                                             # over it as loud as it is under that a third of a second after their first word
LEFT = 0.5                                   # the same for a whole turn said under the voice
WINDOW_S = 0.4
TAIL_S = 0.25                                # the longest an echo lasts once the voice is silent, its loudspeaker's own delay apart
AHEAD_S, BEHIND_S = 0.7, 0.1                 # the page plays a sound this long, at most, before the microphone gives it back
KEPT_S = 3.0                                 # seconds kept of what was heard already
STILL_S = 1.0                                # this long after the last word, there is no echo left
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


def likeness(heard: np.ndarray, said: np.ndarray) -> float:
    """How alike a sound of the microphone (bands) is to the voice's, wherever it falls in it: 1, the same drawing, whatever the loudness
    and the colour a loudspeaker and a room give it; around 0.5, two people."""
    n = len(heard)
    if n < 6 or len(said) < n:
        return 0.0
    h = heard - heard.mean(axis=0)
    power = (h ** 2).sum()
    best = 0.0
    for k in range(len(said) - n + 1):
        s = said[k: k + n] - said[k: k + n].mean(axis=0)
        both = np.sqrt((s ** 2).sum() * power)
        if both > 0:
            best = max(best, float((s * h).sum() / both))
    return best


class Echo:
    """What one conversation's voice said, and where the page is in it."""

    def __init__(self):
        self.lock = threading.Lock()
        self.ident = 0                       # the answer being said
        self.sound, self.first = bytearray(), 0      # its samples, the ones heard long ago left out; the place of the first one kept
        self.at: tuple | None = None         # the microphone's position when the page said how much was heard, and how much
        self.silent = True                   # the voice is held, or has nothing to say: it was heard up to `at`, no further
        self.words: set[str] = set()         # those of the answer, as it says them

    def says(self, ident: int, text: str) -> None:
        """The voice begins this sentence of this answer."""
        with self.lock:
            if ident != self.ident:
                self.ident, self.sound, self.first, self.at, self.words = ident, bytearray(), 0, None, set()
            self.words |= set(re.findall(r"\w+", text.lower()))

    def sent(self, pcm: bytes) -> None:
        with self.lock:
            self.sound += pcm

    def playing(self, on: bool) -> None:
        with self.lock:
            self.silent = not on

    def heard(self, ident: int, seconds: float, position: int) -> None:
        """The page: this much of that answer has been played, now that the microphone is at this position."""
        with self.lock:
            if ident != self.ident:
                return
            self.at = (position, seconds)
            old = int((seconds - KEPT_S) * RATE_OUT) - self.first
            if old > RATE_OUT:               # a second at a time
                del self.sound[:old * 2]
                self.first += old

    def likeness(self, pcm: bytes, position: int) -> float:
        """How alike the microphone's last sound, which ends at this position, is to what the voice was saying."""
        seconds = len(pcm) / 2 / RATE_IN
        with self.lock:
            if self.at is None or position - self.at[0] > STILL_S * RATE_IN:
                return 0.0
            end = self.at[1] + (position - self.at[0]) / RATE_IN
            a, b = (int(s * RATE_OUT) - self.first for s in (end - seconds - AHEAD_S, end + BEHIND_S))
            last = int(self.at[1] * RATE_OUT) - self.first if self.silent else b
            said = np.frombuffer(bytes(self.sound[max(0, a) * 2: max(0, min(b, last)) * 2]), dtype="<i2")
        # before its first word, and once it is held: silence
        said = np.concatenate([np.zeros(max(0, -a), dtype=np.int16), said, np.zeros(max(0, b - max(last, a, 0)), dtype=np.int16)])
        return likeness(bands(np.frombuffer(pcm, dtype="<i2"), RATE_IN), bands(said, RATE_OUT))
