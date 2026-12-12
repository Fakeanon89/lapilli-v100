"""(Lapilli, v0.14) The voice in its own microphone: told from a person who speaks over it (serve/voice_echo.py)."""
import unittest

import numpy as np

from serve import voice_echo as E
from serve.voice_companions import RATE_IN, RATE_OUT


def talk(seed, seconds, rate):
    """Something built like a voice: eight bands of noise, each with its own syllables; the same seed, the same words at any rate."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * rate)) / rate
    beats = np.arange(0, seconds + 0.2, 0.09)
    x = np.zeros(len(t))
    for low in (220, 380, 600, 950, 1400, 2000, 2800, 4000):
        loud = 10 ** (1.6 * (np.interp(t, beats, rng.uniform(0, 1, len(beats))) - 1))      # 32 dB between a vowel and a silence
        tones = sum(np.sin(2 * np.pi * low * f * t + a) for f, a in zip(rng.uniform(1, 1.18, 5), rng.uniform(0, 6, 5)))
        x += loud * tones
    return (x * 1500).clip(-32767, 32767)


def room(x, rate, delay=0.06, gain=0.3):
    """A loudspeaker and a small room: later, weaker, duller, with its reflections."""
    out = np.zeros(len(x))
    for d, g in ((0, 1.0), (0.013, 0.25), (0.031, 0.12), (0.06, 0.06)):
        n = int((delay + d) * rate)
        out[n:] += g * x[: len(x) - n]
    return gain * np.convolve(out, [0.25, 0.5, 0.25], "same")


def pcm(x):
    return np.clip(x, -32767, 32767).astype("<i2").tobytes()


class Likeness(unittest.TestCase):
    def conversation(self, seconds=6.0, seed=1):
        """An answer sent and being played: the microphone is 2 s further than the answer."""
        e = E.Echo()
        e.says(3, "Bonjour, il est 14 h 30.")
        e.sent(pcm(talk(seed, seconds, RATE_OUT)))
        e.playing(True)
        for s in np.arange(0, seconds, 0.05):
            e.heard(3, float(s), int((2 + s) * RATE_IN))
            yield e, float(s), int((2 + s) * RATE_IN)

    def test_the_voice_itself(self):
        back = np.concatenate([np.zeros(2 * RATE_IN), room(talk(1, 6.0, RATE_IN), RATE_IN)])
        noise = np.random.default_rng(9).normal(0, 4, len(back))
        seen = [e.likeness(pcm((back + noise)[p - 6400: p]), p) for e, s, p in self.conversation() if s > 0.8]
        self.assertGreater(np.percentile(seen, 10), E.ECHO)

    def test_someone_else(self):
        other = np.concatenate([np.zeros(2 * RATE_IN), talk(2, 6.0, RATE_IN)])
        seen = [e.likeness(pcm(other[p - 6400: p]), p) for e, s, p in self.conversation() if s > 0.8]
        self.assertLess(max(seen), E.ECHO)
        # and over the voice's echo: as loud as it, they are heard
        both = other + np.concatenate([np.zeros(2 * RATE_IN), room(talk(1, 6.0, RATE_IN), RATE_IN, gain=0.7)])
        seen = [e.likeness(pcm(both[p - 6400: p]), p) for e, s, p in self.conversation() if s > 0.8]
        self.assertLess(np.median(seen), E.ECHO)

    def test_what_is_left_under_it(self):
        """A whole turn, the voice held in its middle: what comes after is compared to silence."""
        back = np.concatenate([np.zeros(2 * RATE_IN), room(talk(1, 6.0, RATE_IN), RATE_IN)])
        for e, s, p in self.conversation():
            if s > 2.0:
                break
        e.playing(False)                                                     # held 2 s in; its echo lasts a moment more
        back[p + 1500:] = 0
        end = p + 2400
        self.assertGreater(e.likeness(pcm(back[end - 8000: end]), end), E.LEFT)
        other = np.concatenate([np.zeros(2 * RATE_IN), talk(2, 6.0, RATE_IN)])
        self.assertLess(e.likeness(pcm(other[end - 8000: end]), end), E.LEFT)

    def test_nothing_to_compare(self):
        e = E.Echo()
        self.assertEqual(e.likeness(pcm(talk(1, 0.4, RATE_IN)), 6400), 0.0)                  # it has said nothing
        e.says(1, "Bonjour.")
        e.sent(pcm(talk(1, 2.0, RATE_OUT)))
        e.playing(True)
        self.assertEqual(e.likeness(pcm(talk(1, 0.4, RATE_IN)), 6400), 0.0)                  # sent, not played yet
        e.heard(1, 0.5, 8000)
        self.assertEqual(e.likeness(b"", 8000), 0.0)
        self.assertEqual(e.likeness(bytes(12800), 8000), 0.0)                                # silence is like nothing
        self.assertEqual(e.likeness(pcm(talk(1, 0.4, RATE_IN)), 8000 + 2 * RATE_IN), 0.0)    # silent for two seconds
        e.heard(7, 0.5, 8000)                                                                # an answer it never said
        e.says(2, "Non !")                                                                   # the next one
        e.sent(pcm(talk(2, 1.0, RATE_OUT)))
        self.assertEqual((e.ident, e.at, len(e.sound), e.words), (2, None, 2 * RATE_OUT, {"non"}))

    def test_a_long_answer_is_not_kept(self):
        e = E.Echo()
        x = pcm(talk(1, 20.0, RATE_OUT))
        e.says(1, "Bonjour.")
        e.sent(x)
        for s in range(0, 20):
            e.heard(1, float(s), s * RATE_IN)
        self.assertLess(len(e.sound), 6 * RATE_OUT * 2)
        self.assertEqual(bytes(e.sound), x[e.first * 2:])


if __name__ == "__main__":
    unittest.main()
