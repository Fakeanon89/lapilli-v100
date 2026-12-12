"""(Lapilli, v0.14, the voice) When someone starts to speak, pauses, and has finished their turn.

Two small models hear it, both on the processor, both fed by serve/voice_listen.py:
  - Silero VAD (MIT): is this 32 ms frame speech? a probability;
  - Smart Turn v3.2 (BSD 2-clause, 23 languages): from the last 8 seconds, is the sentence OVER, or is the person thinking?
Turns puts them together. A silence of 200 ms after speech is a pause: Smart Turn says whether the voice sounds finished, and
whoever writes down the words says how long a silence ends the turn (settle(): at once for a whole sentence, longer for « je
voudrais… »); without a word from them, `patience` does. A click is not a turn. While the voice is speaking, it takes
a longer speech to count as an interruption: what is left of the echo must not cut the answer.

Nothing here loads a model: Turns gets the probabilities and a function; smart_turn_features() is the input Smart Turn expects
(Whisper's log-mel, in numpy). So it is all tested without them."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

RATE = 16000                                 # samples a second, 16-bit mono: what the page sends and the models read
FRAME = 512                                  # samples of one VAD frame: 32 ms
WINDOW = 8 * RATE                            # what Smart Turn reads: the last 8 seconds


@dataclass
class Timing:
    on: float = 0.5                          # a frame's probability that starts speech
    on_playing: float = 0.6                  # the same, while the voice speaks
    off: float = 0.35                        # under it, a frame is silence
    start: int = 3                           # frames of speech, of the last five, that start a turn (96 ms)
    sure: float = 0.8                        # and the least the surest of them is: a voice reaches it 9 ms later on average, and one in
                                             # four of the noises that would start a turn never does (measured)
    start_playing: int = 4                   # the same while the voice speaks, of the last `among_playing` (128 ms): a consonant between
    among_playing: int = 8                   # two vowels is often silent. With seven of ten, one « Stop ! » in five did nothing; of 180
                                             # people who spoke over it, a loudspeaker's echo in the room, more are heard this way, 90 ms
                                             # sooner. The echo itself is voice_echo.py's matter
    half: float = 0.4                        # or, while the voice speaks, this many frames of the last twelve at least half sure: a browser
    start_half: int = 8                      # that takes the voice out of the microphone smothers the person with it
    pre_roll: float = 0.4                    # seconds kept before the start: the first consonant is often under the threshold
    pause: float = 0.2                       # silence that asks whether the sentence is over
    patience: float = 2.0                    # silence that ends the turn anyway
    least: float = 0.16                      # less speech than this in all: a click, not a turn
    longest: float = 60.0                    # a turn's bound


class Turns:
    """One microphone's turns. feed() takes each frame and its speech probability, and gives what happened, in order:
      {"e": "start", "from"}                       someone speaks (the page stops the voice here)
      {"e": "pause", "from", "to", "p"}            200 ms of silence; p: Smart Turn's probability that the sentence is over.
                                                   settle() says what silence ends the turn here
      {"e": "resume"}                              they went on
      {"e": "end", "from", "to", "why", "p"}       the turn is over: "over" (as settled), "patience", "longest" or "commit"
      {"e": "drop"}                                it was not speech after all ("why": "commit" when a commit found no turn)
    Positions are in samples since the microphone opened, so that whoever keeps the sound can cut it."""

    def __init__(self, complete, timing: Timing | None = None):
        self.complete = complete             # complete(float32 samples, at most 8 s) -> the probability that the turn is over
        self.t = timing or Timing()
        self.pos = 0                         # samples heard so far
        self.kept = np.zeros(0, dtype=np.int16)      # the last 8 s (and a pre-roll), ending at pos
        self.playing = False                 # the voice speaks now: it takes more to interrupt it
        self.hold = False                    # push to talk: only commit() ends a turn
        self._idle(0)

    def _idle(self, floor: int) -> None:
        self.state = "idle"
        self.floor = floor                   # a turn never starts inside the one before
        self.run = 0                         # frames of speech in a row
        self.recent = 0                      # the last frames, one bit each, the newest lowest: was it speech?
        self.certain = 0                     # the same: was it surely speech?
        self.half = 0                        # the same for the last twelve: was it half sure?
        self.voiced = 0                      # frames of speech in the turn
        self.begin = self.last = self.pos    # the turn's first sample; the end of its last frame of speech
        self.p = None
        self.paused, self.limit = 0, self.t.patience         # where the pause under way was said; the silence that ends it

    def feed(self, frame: np.ndarray, prob: float) -> list[dict]:
        t = self.t
        self.pos += len(frame)
        self.kept = np.concatenate([self.kept, frame])[-(WINDOW + RATE):]
        on, need, among = (t.on_playing, t.start_playing, t.among_playing) if self.playing else (t.on, t.start, 5)
        speech = prob >= (on if self.state == "idle" else t.on)
        self.run = self.run + 1 if speech else 0
        out: list[dict] = []
        if self.state == "idle":
            self.recent = (self.recent << 1 | speech) & ((1 << among) - 1)
            self.certain = (self.certain << 1 | (prob >= t.sure)) & ((1 << among) - 1)
            self.half = (self.half << 1 | (self.playing and prob >= t.half)) & 0xFFF
            seen = self.recent if speech and self.certain and self.recent.bit_count() >= need else self.half if self.half.bit_count() >= t.start_half else 0
            if seen:
                self.state, self.voiced = "speech", seen.bit_count()
                first = seen.bit_length()            # how many frames ago the first of them was
                self.begin = max(self.floor, self.pos - first * FRAME - int(t.pre_roll * RATE))
                self.last = self.pos
                out.append({"e": "start", "from": self.begin})
            return out
        self.voiced += speech
        if self.hold:                        # a button held down: its release says the end
            return self._end("longest") if self.pos - self.begin >= t.longest * RATE else out
        if prob >= t.off and self.state == "speech":
            self.last = self.pos
        silence = (self.pos - self.last) / RATE
        if self.state == "pause" and self.run >= 2:           # one frame alone is not a word
            self.state = "speech"
            self.last = self.pos
            out.append({"e": "resume"})
        elif self.state == "speech" and silence >= t.pause:
            if self.voiced * FRAME < t.least * RATE:
                out.append({"e": "drop"})
                self._idle(self.pos)
                return out
            self.state, self.paused, self.limit = "pause", self.pos, t.patience
            self.p = float(self.complete(self.sound()))
            out.append({"e": "pause", "from": self.begin, "to": self.pos, "p": round(self.p, 3)})
        if self.state == "pause" and silence >= self.limit:
            return out + self._end("over" if self.limit < t.patience else "patience")
        if self.pos - self.begin >= t.longest * RATE:
            return out + self._end("longest")
        return out

    def sound(self) -> np.ndarray:
        """The turn so far as Smart Turn reads it: float, its last 8 seconds."""
        n = min(self.pos - self.begin, WINDOW, len(self.kept))
        return self.kept[len(self.kept) - n:].astype(np.float32) / 32768.0

    def settle(self, at: int, silence: float) -> list[dict]:
        """This many seconds of silence end the turn at the pause said at this position (its "to"); nothing if they have gone
        on since."""
        if self.state != "pause" or self.paused != at:
            return []
        self.limit = min(silence, self.t.patience)
        due = (self.pos - self.last) / RATE >= self.limit
        return self._end("over" if self.limit < self.t.patience else "patience") if due else []

    def forget(self) -> None:
        """The turn that has just begun is nobody's (the voice's own echo): as if it had not. What comes next may be someone's, and the
        last moment before it is theirs."""
        if self.state != "idle":
            self._idle(max(self.floor, self.pos - int(0.15 * RATE)))

    def nobody(self) -> None:
        """The turn under way is not the person's: it is over, and what comes next may be theirs."""
        self._idle(self.pos)

    def again(self, pos: int, kept: np.ndarray) -> None:
        """The sound is heard again from this position, where no turn has begun; kept: the one before it."""
        self.pos, self.kept = pos, kept[-(WINDOW + RATE):]
        self._idle(pos)

    def commit(self) -> list[dict]:
        """The person says they are done (push to talk): end the turn now, or say that there was none."""
        if self.state == "idle":
            return [{"e": "drop", "why": "commit"}]
        return self._end("commit")

    def _end(self, why: str) -> list[dict]:
        out = {"e": "end", "from": self.begin, "to": self.pos, "why": why, "p": None if self.p is None else round(self.p, 3)}
        self._idle(self.pos)
        return [out]


# ------------------------------------------------------------------------------- Smart Turn's input: Whisper's log-mel
_N_FFT, _HOP, _MELS = 400, 160, 80


def _mel_filters() -> np.ndarray:
    """Slaney's triangular mel filters, 80 of them from 0 to 8 kHz, each of unit area: (201 frequencies, 80 mels)."""
    linear, log_hz, log_mel, step = 200.0 / 3.0, 1000.0, 15.0, np.log(6.4) / 27.0

    def hz(m):
        return np.where(m < log_mel, m * linear, log_hz * np.exp(step * (np.maximum(m, log_mel) - log_mel)))

    top = log_mel + np.log(RATE / 2 / log_hz) / step
    edges = hz(np.linspace(0.0, top, _MELS + 2))
    freqs = np.linspace(0, RATE // 2, _N_FFT // 2 + 1)
    slopes = edges[None, :] - freqs[:, None]
    widths = np.diff(edges)
    tri = np.maximum(0.0, np.minimum(-slopes[:, :-2] / widths[:-1], slopes[:, 2:] / widths[1:]))
    return tri * (2.0 / (edges[2:] - edges[:-2]))[None, :]


_FILTERS = _mel_filters()
_HANN = np.hanning(_N_FFT + 1)[:-1]


def smart_turn_features(sound: np.ndarray) -> np.ndarray:
    """Whisper's log-mel of exactly 8 seconds as Smart Turn was trained on it: (1, 80, 800), float32. Shorter sound is put at
    the END of the 8 seconds (silence before), longer keeps its last 8; the whole is normalized first, then framed."""
    x = np.zeros(WINDOW, dtype=np.float32)
    tail = np.asarray(sound, dtype=np.float32)[-WINDOW:]
    if len(tail):
        x[-len(tail):] = tail
    x = (x - x.mean()) / np.sqrt(x.var() + 1e-7)
    x = np.pad(x.astype(np.float64), _N_FFT // 2, mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(x, _N_FFT)[::_HOP]
    power = np.abs(np.fft.rfft(frames * _HANN, axis=-1)) ** 2                        # (801, 201)
    log = np.log10(np.maximum(1e-10, power @ _FILTERS))[:-1]                         # the reference drops the last frame
    log = np.maximum(log, log.max() - 8.0)
    return ((log + 4.0) / 4.0).T[None].astype(np.float32)
