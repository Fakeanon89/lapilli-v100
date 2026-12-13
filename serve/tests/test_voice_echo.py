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
        e.sent(3, pcm(talk(seed, seconds, RATE_OUT)))
        e.playing(True, 2 * RATE_IN)
        for s in np.arange(0, seconds, 0.05):
            e.heard(3, float(s), int((2 + s) * RATE_IN))
            yield e, float(s), int((2 + s) * RATE_IN)

    def seen(self, sound, after=0.8, there=False):
        return [e.likeness(pcm(sound[p - 6400: p]), p, there) for e, s, p in self.conversation() if s > after]

    def test_the_voice_itself(self):
        back = np.concatenate([np.zeros(2 * RATE_IN), room(talk(1, 6.0, RATE_IN), RATE_IN)])
        noise = np.random.default_rng(9).normal(0, 4, len(back))
        seen = self.seen(back + noise)
        self.assertGreater(np.percentile([x for x, _ in seen], 10), E.LEARN)
        self.assertTrue(all(abs(d - 0.06) < 0.033 for _, d in seen), seen)                   # the room's delay, each time

    def test_someone_else(self):
        other = np.concatenate([np.zeros(2 * RATE_IN), talk(2, 6.0, RATE_IN)])
        self.assertLess(max(x for x, _ in self.seen(other)), E.LIKE_THERE)
        # and over the voice's echo: as loud as it, they are heard
        both = other + np.concatenate([np.zeros(2 * RATE_IN), room(talk(1, 6.0, RATE_IN), RATE_IN, gain=0.7)])
        self.assertLess(np.median([x for x, _ in self.seen(both)]), E.LIKE_THERE)

    def test_it_learns_the_delay(self):
        """No cancellation at all: from its second word on, the voice does not begin a turn; someone who speaks over it does."""
        back = np.concatenate([np.zeros(2 * RATE_IN), room(talk(1, 6.0, RATE_IN), RATE_IN)])
        them = np.concatenate([np.zeros(5 * RATE_IN), talk(2, 3.0, RATE_IN)])
        said = []
        for e, s, p in self.conversation():
            if s > 0.3 and round(s * 20) % 3 == 0:
                said.append((s, e.begins(pcm((back + them)[p - 6400: p]), p)))
        self.assertAlmostEqual(e.delay, 0.06, delta=0.033)
        self.assertTrue(all(echo for s, echo in said if s < 3.0), said)
        self.assertFalse(any(echo for s, echo in said if s > 3.3), said)                     # they began at 3 s

    def test_another_microphone_goes_on(self):
        """The detectors start again while the voice speaks: its echo is known at once, at the new microphone's own positions."""
        e, by, said = E.Echo(), 0, []
        back = np.concatenate([np.zeros(2 * RATE_IN), room(talk(1, 6.0, RATE_IN), RATE_IN)])
        e.says(3, "Bonjour, il est 14 h 30.")
        e.sent(3, pcm(talk(1, 6.0, RATE_OUT)))
        e.playing(True, 2 * RATE_IN)
        for k in range(120):
            p = int((2 + k * 0.05) * RATE_IN)
            if k == 60:
                before, by = e.delay, p
                e.moved(p)
            e.heard(3, k * 0.05, p - by)
            if k > 16 and k % 3 == 0:
                said.append(e.begins(pcm(back[p - 6400: p]), p - by))
        self.assertTrue(all(said), said)
        self.assertEqual((e.sentences(), abs(e.delay - before) < 0.03), (["Bonjour, il est 14 h 30."], True))

    def test_the_delay_moves(self):
        """A sound card lost a moment: the echo comes back later from then on, and two words are enough to know it."""
        x = talk(1, 6.0, RATE_IN)
        back = np.concatenate([np.zeros(2 * RATE_IN), np.where(np.arange(6 * RATE_IN) < 3 * RATE_IN, room(x, RATE_IN), room(x, RATE_IN, delay=0.2))])
        for e, s, p in self.conversation():
            if s > 0.3 and round(s * 20) % 3 == 0:
                e.begins(pcm(back[p - 6400: p]), p)
            if abs(s - 2.9) < 0.01:
                self.assertAlmostEqual(e.delay, 0.06, delta=0.033)
        self.assertAlmostEqual(e.delay, 0.2, delta=0.033)

    def test_held_then_taken_up(self):
        """The answer held in its middle for 0.7 s, then going on: what the microphone hears has that silence in it."""
        x = talk(1, 6.0, RATE_OUT)
        e = E.Echo()
        e.says(1, "Bonjour.")
        e.sent(1, pcm(x))
        e.playing(True, 0)
        for s in np.arange(0, 2.0, 0.05):
            e.heard(1, float(s), int(s * RATE_IN))
        e.heard(1, 2.0, 2 * RATE_IN)
        e.playing(False, 2 * RATE_IN)
        again = int(2.7 * RATE_IN)
        played = np.concatenate([talk(1, 6.0, RATE_IN)[:2 * RATE_IN], np.zeros(again - 2 * RATE_IN), talk(1, 6.0, RATE_IN)[2 * RATE_IN:]])
        back = room(played, RATE_IN)
        end = 2 * RATE_IN + 2400                                             # a turn that the voice's last moment began
        self.assertTrue(e.left(pcm(back[end - 8000: end]), end, 0.15))
        other = talk(2, 8.0, RATE_IN)
        self.assertFalse(e.left(pcm(other[end - 8000: end]), end, 0.15))     # someone's last word
        self.assertFalse(e.left(pcm(back[end - 8000: end]), end, 0.9))       # they went on after it: whatever it is like
        e.playing(True, again)
        for s in (0.05, 0.1, 0.15, 0.2, 0.25):
            now = again + int(s * RATE_IN)
            e.heard(1, 2.0 + s, now)
        like, delay = e.likeness(pcm(back[now - 6400: now]), now)            # a quarter of a second after it goes on
        self.assertGreater(like, E.LIKE_THERE)
        self.assertAlmostEqual(delay, 0.06, delta=0.033)
        self.assertAlmostEqual(e.lately(now), 2.25, places=2)

    def test_where_it_falls(self):
        """The voice's samples where the microphone could hear them, whatever the page's messages are late or early by."""
        e = E.Echo()
        e.says(1, "Bonjour.")
        e.sent(1, (np.arange(RATE_OUT, dtype="<i2") + 1).tobytes())
        e.playing(True, 16000)
        e.heard(1, 0.0, 16480)                                               # its first sample 30 ms after « playing »
        out = e.said(16000, 17600)
        self.assertEqual((len(out), out[719], out[720], out[-1]), (2400, 0, 1, 1680))
        e.playing(False, 24000)
        self.assertFalse(e.said(24000, 30000).any())
        self.assertEqual(e.said(23984, 24016).tolist()[23:26], [(24000 - 16480) * 3 // 2, 0, 0])

    def test_the_next_answer(self):
        e = E.Echo()
        for k in (1, 2):
            e.says(k, "Bonjour." if k == 1 else "Non !")
            e.sent(k, pcm(talk(k, 1.0, RATE_OUT)))
        self.assertEqual(e.sentences(), [])                                  # nothing was heard yet
        e.playing(True, 0)
        e.heard(1, 0.9, int(0.9 * RATE_IN))
        e.heard(2, 0.05, int(1.05 * RATE_IN))                                # it follows without a break
        back = room(np.concatenate([talk(1, 1.0, RATE_IN), talk(2, 1.0, RATE_IN)]), RATE_IN)
        now = int(1.5 * RATE_IN)
        e.heard(2, 0.5, now)
        self.assertGreater(e.likeness(pcm(back[now - 6400: now]), now)[0], E.LIKE_THERE)
        e.says(3, "Bonsoir.")
        self.assertEqual(list(e.answers), [2, 3])                            # the last two are enough

    def test_the_sentences_that_were_heard(self):
        """It is made well ahead of what is heard: what it has just asked is what they have just heard."""
        e = E.Echo()
        for k, text in enumerate(("Oui, un seul.", "Veux-tu que je te prévienne ?", "Je peux aussi préparer le résumé.")):
            e.says(1, text)
            e.sent(1, bytes(2 * RATE_OUT))                                   # a second each
        e.playing(True, 0)
        e.heard(1, 1.2, int(1.2 * RATE_IN))
        e.playing(False, int(1.2 * RATE_IN))
        self.assertEqual(e.sentences(), ["Oui, un seul.", "Veux-tu que je te prévienne ?"])

    def test_nothing_to_compare(self):
        e = E.Echo()
        x = pcm(talk(1, 0.4, RATE_IN))
        self.assertEqual(e.likeness(x, 6400)[0], 0.0)                           # it has said nothing
        e.says(1, "Bonjour.")
        e.sent(1, pcm(talk(1, 2.0, RATE_OUT)))
        e.heard(1, 0.1, 6400)                                                # (before « playing »: a message out of turn)
        self.assertEqual(e.likeness(x, 6400)[0], 0.0)                           # sent, not played yet
        e.playing(True, 8000)
        e.heard(1, 0.5, 16000)
        self.assertEqual(e.likeness(b"", 16000)[0], 0.0)
        self.assertEqual(e.likeness(bytes(12800), 16000)[0], 0.0)               # silence is like nothing
        e.heard(7, 0.5, 16000)                                               # an answer it never said
        e.sent(7, x)
        e.playing(False, 16000)
        e.playing(False, 17000)
        self.assertEqual(e.likeness(x, 16000 + 3 * RATE_IN)[0], 0.0)            # silent for three seconds
        self.assertAlmostEqual(e.lately(99999), 0.5)

    def test_a_long_answer_is_not_kept(self):
        e = E.Echo()
        x = pcm(talk(1, 20.0, RATE_OUT))
        e.says(1, "Bonjour.")
        e.sent(1, x)
        e.playing(True, 0)
        for s in range(0, 20):
            e.heard(1, float(s), s * RATE_IN)
        sound, first, _ = e.answers[1]
        self.assertLess(len(sound), 6 * RATE_OUT * 2)
        self.assertEqual(bytes(sound), x[first * 2:])


if __name__ == "__main__":
    unittest.main()
