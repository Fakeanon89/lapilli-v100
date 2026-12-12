"""(Lapilli, v0.14, the voice) The silences around a spoken sentence taken off in the stream, those inside it kept."""
import unittest

import numpy as np

from serve.voice_sound import AFTER, BEFORE, RATE, STEP, Trim, pause_after


def tone(seconds, level=6000):
    t = np.arange(round(seconds * RATE))
    return (level * np.sin(2 * np.pi * 300 * t / RATE)).astype("<i2")


def hush(seconds):
    return np.zeros(round(seconds * RATE), dtype="<i2")


def through(x, size=1920, **kw):
    t = Trim(**kw)
    b = x.astype("<i2").tobytes()
    out = b"".join(t.feed(b[i:i + size * 2]) for i in range(0, len(b), size * 2)) + t.end()
    return np.frombuffer(out, "<i2")


class Silences(unittest.TestCase):
    KEPT = (BEFORE + AFTER) * STEP / RATE

    def test_those_around_go(self):
        y = through(np.concatenate([hush(0.4), tone(1.0), hush(0.7)]))
        self.assertAlmostEqual(len(y) / RATE, 1.0 + self.KEPT, delta=0.011)
        self.assertGreater(abs(y[: RATE // 20]).max(), 5000)                  # the voice is there within 50 ms

    def test_one_inside_stays(self):
        x = np.concatenate([hush(0.4), tone(0.5), hush(0.6), tone(0.5), hush(0.7)])
        y = through(x)
        self.assertAlmostEqual(len(y) / RATE, 1.6 + self.KEPT, delta=0.011)

    def test_whatever_the_pieces(self):
        x = np.concatenate([hush(0.31), tone(0.52), hush(0.2), tone(0.33), hush(0.5)])
        want = through(x)
        for size in (1, 37, 120, 1000, 100000):
            self.assertTrue(np.array_equal(through(x, size), want), size)

    def test_the_voice_is_not_changed(self):
        x = np.concatenate([hush(0.4), tone(1.0), hush(0.7)])
        y = through(x)
        start = BEFORE * STEP
        self.assertTrue(np.array_equal(y[start + STEP: start + RATE // 2], x[round(0.4 * RATE) + STEP: round(0.4 * RATE) + RATE // 2]))

    def test_a_pause_before(self):
        y = through(np.concatenate([hush(0.4), tone(0.5), hush(0.7)]), lead=0.3)
        self.assertEqual(abs(y[: round(0.3 * RATE)]).max(), 0)
        self.assertAlmostEqual(len(y) / RATE, 0.3 + 0.5 + self.KEPT, delta=0.011)

    def test_nothing_but_silence(self):
        self.assertEqual(len(through(hush(2.0), lead=0.3)), 0)
        self.assertEqual(len(through(hush(0.001))), 0)

    def test_the_gain(self):
        y = through(np.concatenate([hush(0.2), tone(0.5, 2000), hush(0.2)]), gain=4.0)
        self.assertAlmostEqual(abs(y).max(), 8000, delta=20)
        self.assertEqual(abs(through(tone(0.5, 20000), gain=4.0)).max(), 32767)     # held at the top, never turned over

    def test_no_click_at_either_end(self):
        y = through(np.concatenate([hush(0.2), tone(0.5) + 3000, hush(0.5)])).astype(int)
        self.assertLess(abs(y[0]), 60)
        self.assertLess(abs(y[-1]), 60)


class Pauses(unittest.TestCase):
    def test_after(self):
        for text, want in (("Bonjour.", 0.3), ("Ah oui ?", 0.3), ("« Oui. »", 0.3), ("D'abord,", 0.12), ("Voici :", 0.12),
                           ("**Fin.**", 0.3), ("sans point", 0.3), ("", 0.45)):
            self.assertEqual(pause_after(text), want, text)


if __name__ == "__main__":
    unittest.main()
