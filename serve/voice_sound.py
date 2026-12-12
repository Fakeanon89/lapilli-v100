"""(Lapilli, v0.14, the voice) The sound of a spoken sentence, made ready as it comes.

Pocket TTS puts silence around each sentence it says: 0.2 to 0.5 s before, 0.5 to 0.8 s after, according to the voice (measured
on 8 of them, sound under -76 dB). Sentence after sentence that is a second of nothing between two, and an answer that starts a
quarter of a second late. Trim takes both off in the stream, keeps the silences inside the sentence, and puts between two
sentences the pause a reader would make (pause_after). And the voices do not speak as loud as each other (12 dB between
Estelle and Marius): each gets the gain that brings it to the same level."""
from __future__ import annotations

import numpy as np

RATE = 24000
STEP = RATE // 200                           # 5 ms: what is called loud or silent, at once
LOUD = 10 ** (-50 / 20) * 32768              # the level of a step that is voice: the silences are 25 dB under, a whisper above
BEFORE = 6                                   # steps kept before the first loud one: a soft consonant starts under the level
AFTER = 12                                   # and after the last one: 60 ms for the voice to die away


def pause_after(text: str) -> float:
    """The seconds of silence a reader leaves after this piece of text."""
    end = text.rstrip(" \t\"'»”)]*_`")
    if not end or end[-1:] == "\n":
        return 0.45
    return 0.12 if end[-1] in ",;:" else 0.3


class Trim:
    """One sentence. feed() takes its samples as they come and gives those to play; end() gives the last ones. lead: seconds of
    silence to put before it (the pause after the sentence before); gain: what its samples are multiplied by."""

    def __init__(self, lead: float = 0.0, gain: float = 1.0):
        self.lead, self.gain = lead, gain
        self.rest = np.zeros(0, dtype=np.int16)              # less than a step
        self.begun = False
        self.held: list = []                                 # silent steps: before the voice, or after it unless it goes on

    def feed(self, pcm: bytes) -> bytes:
        x = np.concatenate([self.rest, np.frombuffer(pcm, dtype="<i2")])
        whole = len(x) // STEP * STEP
        self.rest = x[whole:]
        if not whole:
            return b""
        steps = x[:whole].reshape(-1, STEP).astype(np.float32) * self.gain
        loud = np.sqrt((steps ** 2).mean(axis=1)) >= LOUD
        out = []
        for step, is_loud in zip(steps, loud):
            if is_loud:
                if not self.begun:
                    self.begun = True
                    first = np.concatenate([*self.held[-BEFORE:], step])
                    first[:STEP] *= np.linspace(0.0, 1.0, STEP, dtype=np.float32)        # no click
                    out += [np.zeros(int(self.lead * RATE), dtype=np.float32), first]
                else:
                    out += [*self.held, step]
                self.held = []
            else:
                self.held.append(step)
                if not self.begun:
                    del self.held[:-BEFORE]
        return _pcm(out)

    def end(self) -> bytes:
        if not self.begun:
            return b""
        tail = np.concatenate(self.held[:AFTER]) if self.held else np.zeros(0, dtype=np.float32)
        if len(tail):
            n = min(len(tail), 4 * STEP)
            tail[-n:] *= np.linspace(1.0, 0.0, n, dtype=np.float32)
        elif len(self.rest):
            tail = self.rest.astype(np.float32) * self.gain
        self.held, self.rest = [], self.rest[:0]
        return _pcm([tail])


def _pcm(parts: list) -> bytes:
    return np.clip(np.concatenate(parts), -32767, 32767).astype("<i2").tobytes() if parts else b""
