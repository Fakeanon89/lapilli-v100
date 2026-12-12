"""(Lapilli, v0.14, the voice) One voice out of a room: a television, other people are taken out of the microphone's sound, and the ear
only gets who talks to the model. Two small networks, both on the processor, both read by ONNX Runtime in the listening companion:

  VoxLock v2 (Arbaz Siddiqui, Apache 2.0; made from the REAL-TSE baseline of Ke Zhang and others): given three seconds of a voice, it
  gives that voice alone out of a sound, as it comes. What a noise filter leaves, people who talk, is what it takes out;
  CAM++ (3D-Speaker, Apache 2.0): the print of a voice, 192 numbers; two prints of one person point the same way.

Isolator and Stream are the first one, Prints the second. Nothing here decides who is heard: serve/voice_hearing.py does."""
from __future__ import annotations

import numpy as np

RATE = 16000
WIN, HOP = 512, 128                          # the network's frames, in samples: 32 ms, every 8 ms
LATE = WIN - HOP                             # what comes out is this far behind what goes in: 24 ms
SAMPLE = 3 * RATE                            # the voice it is given: three seconds, neither more nor less
# what its frames, added where they overlap, are multiplied by: the squared windows add up to 1.5, and the network, taught without a
# scale, gives the voice upside down at twice its level
SCALE = -0.5 / 1.5
AT_ONCE = 128                                # frames of one run at most, about a second: what a sound heard again is cut in


def loudest(sound: np.ndarray, seconds: float = SAMPLE / RATE) -> np.ndarray:
    """The loudest stretch of a sound, this long; one that is shorter is said again until it fills it."""
    n = int(seconds * RATE)
    if len(sound) < n:
        return np.tile(sound, -(-n // max(1, len(sound))))[:n] if len(sound) else np.zeros(n, dtype=np.float32)
    step = RATE // 100
    power = np.add.reduceat(np.asarray(sound, dtype=np.float64) ** 2, np.arange(0, len(sound) // step * step, step))[: len(sound) // step]
    total = np.concatenate([[0.0], np.cumsum(power)])
    width = n // step
    at = int(np.argmax(total[width:] - total[:-width])) * step
    return sound[at: at + n]


class Isolator:
    """The network, shared by the microphones: its two graphs, one read once for a voice, the other with each piece of sound."""

    def __init__(self, enroll, chunk):
        self.enroll, self.chunk = enroll, chunk
        self.memory = next(i.shape for i in chunk.get_inputs() if i.name == "h")

    def voice(self, sample: np.ndarray) -> dict:
        """What it keeps of a voice, from the loudest three seconds of this sound (float, 16 kHz)."""
        out = self.enroll.run(None, {"enroll": loudest(sample)[None].astype(np.float32)})
        return dict(zip(("enroll_n", "k", "v"), out))

    def stream(self, voice: dict) -> "Stream":
        return Stream(self, voice)


class Stream:
    """One microphone's sound through the network, for one voice. What push() gives is sample for sample what it was given, LATE samples
    behind: the first one out is the first one in."""

    def __init__(self, net: Isolator, voice: dict):
        self.net, self.voice = net, voice
        self.h = self.c = np.zeros(net.memory, dtype=np.float32)         # what it remembers of the sound so far
        self.sound = np.zeros(LATE, dtype=np.float32)        # the samples the next frames begin with: silence before the first
        self.tail = np.zeros(LATE, dtype=np.float32)         # what the last frames already say of the samples to come
        self.skip = LATE                                     # that silence does not come out
        self.owed = 0                                        # samples in that are not out yet

    def push(self, sound: np.ndarray, spoken: bool = True) -> np.ndarray:
        """More sound (float, any length): the samples of the voice alone that are ready. spoken: False where nobody says a word: silence
        comes out, and the network neither computes nor remembers it."""
        self.owed += len(sound)
        self.sound = np.concatenate([self.sound, np.asarray(sound, dtype=np.float32)])
        out = []
        while (k := min((len(self.sound) - LATE) // HOP, AT_ONCE)) > 0:
            whole = np.concatenate([self.tail, np.zeros(k * HOP, dtype=np.float32)])
            if spoken:
                frames, self.h, self.c = self.net.chunk.run(None, {"wav": self.sound[None, : (k - 1) * HOP + WIN], **self.voice, "h": self.h, "c": self.c})
                for j in range(k):
                    whole[j * HOP: j * HOP + WIN] += frames[0, j]
            self.sound, self.tail = self.sound[k * HOP:], whole[k * HOP:]
            out.append(whole[: k * HOP] * SCALE)
        y = np.concatenate(out) if out else np.zeros(0, dtype=np.float32)
        cut = min(self.skip, len(y))
        self.skip -= cut
        self.owed -= len(y) - cut
        return y[cut:]

    def rest(self) -> np.ndarray:
        """The samples still inside, as if silence followed; the stream itself is left as it was, and may go on."""
        was = self.h, self.c, self.sound, self.tail, self.skip, self.owed
        y = self.push(np.zeros(LATE + HOP, dtype=np.float32))[: was[5]]
        self.h, self.c, self.sound, self.tail, self.skip, self.owed = was
        return y


# ------------------------------------------------------------------------------------------------------- the print of a voice
_FFT, _WIN, _HOP, _MELS = 512, 400, 160, 80


def _filters() -> np.ndarray:
    """Kaldi's triangular mel filters, 80 of them from 20 Hz to 8 kHz: (257 frequencies, 80 mels)."""
    def mel(f):
        return 1127.0 * np.log(1.0 + f / 700.0)
    m, edges = mel(np.arange(_FFT // 2) * RATE / _FFT), np.linspace(mel(20.0), mel(RATE / 2), _MELS + 2)
    up = (m[:, None] - edges[:-2]) / (edges[1:-1] - edges[:-2])
    down = (edges[2:] - m[:, None]) / (edges[2:] - edges[1:-1])
    return np.concatenate([np.maximum(0.0, np.minimum(up, down)), np.zeros((1, _MELS))])


_FILTERS = _filters()
_WINDOW = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(_WIN) / (_WIN - 1))) ** 0.85       # Kaldi's « povey »


def fbank(sound: np.ndarray) -> np.ndarray:
    """Kaldi's log-mel energies of a sound (float, 16 kHz), 25 ms every 10, the mean of each band taken out: (moments, 80)."""
    x = np.lib.stride_tricks.sliding_window_view(np.asarray(sound, dtype=np.float64), _WIN)[::_HOP]
    x = x - x.mean(axis=1, keepdims=True)
    x = np.concatenate([x[:, :1] * 0.03, x[:, 1:] - 0.97 * x[:, :-1]], axis=1) * _WINDOW
    e = np.log(np.maximum(np.abs(np.fft.rfft(x, _FFT)) ** 2 @ _FILTERS, np.finfo(np.float32).eps)).astype(np.float32)
    return e - e.mean(axis=0, keepdims=True)


class Prints:
    """The print of a voice in a sound, a vector of length 1: the product of two says how alike the voices are (around 0: two people)."""
    LEAST = RATE // 2                        # a shorter sound is said again until it is this long

    def __init__(self, session):
        self.session, self.name = session, session.get_inputs()[0].name

    def __call__(self, sound: np.ndarray) -> np.ndarray:
        if len(sound) < self.LEAST:
            sound = np.tile(sound, -(-self.LEAST // max(1, len(sound)))) if len(sound) else np.zeros(self.LEAST)
        v = self.session.run(None, {self.name: fbank(sound)[None]})[0].reshape(-1)
        return v / (np.linalg.norm(v) + 1e-9)
