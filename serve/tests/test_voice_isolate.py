"""(Lapilli, v0.14, the voice) One voice out of a sound: the network's stream, sample for sample whatever the pieces, and the print of a
voice. The network is a stand-in that lets one tone through (voice_room.py); the true one was held against its author's program."""
import unittest

import numpy as np

from serve import voice_isolate as I
from serve.tests.voice_room import ME, OTHER, RATE, TV, session, voice


class Loudest(unittest.TestCase):
    def test_the_loudest_stretch(self):
        x = np.concatenate([np.full(RATE, 0.1), np.full(RATE, 0.5), np.full(2 * RATE, 0.2)])
        y = I.loudest(x, 1.0)
        self.assertEqual((len(y), y.min()), (RATE, 0.5))

    def test_a_short_sound_is_said_again(self):
        y = I.loudest(np.arange(RATE, dtype=np.float32), 2.5)
        self.assertEqual(len(y), 2.5 * RATE)
        np.testing.assert_array_equal(y[RATE: 2 * RATE], np.arange(RATE))
        self.assertEqual(len(I.loudest(np.zeros(0))), I.SAMPLE)


class Network(unittest.TestCase):
    def setUp(self):
        self.net = I.Isolator(session("enroll.onnx"), session("chunk_int8.onnx"))
        self.mine = self.net.voice(voice(ME, 4, 0.3))

    def through(self, x, cut):
        s, out, i = self.net.stream(self.mine), [], 0
        for n in cut:
            out.append(s.push(x[i: i + n]))
            i += n
        self.assertEqual(i, len(x))
        return s, np.concatenate(out)

    def test_sample_for_sample_whatever_the_pieces(self):
        x = voice(ME, 1.5, 0.3).astype(np.float32)
        for cut in ([512] * 46 + [448], [len(x)], [1, 2, 3, 100, 127, 129, 5000, 300, len(x) - 5662]):
            s, y = self.through(x, cut)
            self.assertEqual(len(y), (len(x) - I.LATE) // I.HOP * I.HOP)
            np.testing.assert_allclose(y, x[: len(y)], atol=1e-6)            # at its own level, in its own place
            self.assertEqual(s.owed, len(x) - len(y))

    def test_the_others_are_taken_out(self):
        x = np.concatenate([voice(TV, 0.96, 0.2), voice(ME, 0.96, 0.3)]).astype(np.float32)
        _, y = self.through(x, [len(x)])
        n = int(0.96 * RATE)
        self.assertLess(np.abs(y[: n - 512]).max(), 1e-6)
        self.assertGreater(np.abs(y[n + 512:]).max(), 0.29)

    def test_what_is_still_inside(self):
        x = voice(ME, 1.0, 0.3).astype(np.float32)
        s, y = self.through(x[:9000], [9000])
        rest = s.rest()
        self.assertEqual(len(y) + len(rest), 9000)
        np.testing.assert_allclose(rest[:64], x[len(y): len(y) + 64], atol=1e-6)
        more = s.push(x[9000:])                                              # and it goes on as if nothing had been asked
        np.testing.assert_allclose(np.concatenate([y, more]), x[: len(y) + len(more)], atol=1e-6)

    def test_silence_costs_nothing(self):
        x = voice(ME, 3.072, 0.3).astype(np.float32)                         # twelve syllables
        x[4096 * 4 - 1024: 4096 * 8] = 0
        s, runs, run = self.net.stream(self.mine), [], self.net.chunk.run
        self.net.chunk.run = lambda names, feeds: runs.append(feeds["wav"].shape) or run(names, feeds)
        self.addCleanup(setattr, self.net.chunk, "run", run)
        a, b = 4096 * 4, 4096 * 8 - 512
        out = [s.push(x[:a])]
        n = len(runs)
        for i in range(a, b, 500):
            out.append(s.push(x[i: min(b, i + 500)], False))
        self.assertEqual(len(runs), n)
        out.append(s.push(x[b:]))
        y = np.concatenate(out)
        np.testing.assert_allclose(y, x[: len(y)], atol=1e-6)                # every sample in its place, what was said before and after whole

    def test_a_long_sound_at_once(self):
        x = voice(ME, 20, 0.3).astype(np.float32)
        _, y = self.through(x, [len(x)])
        np.testing.assert_allclose(y, x[: len(y)], atol=1e-6)


class Print(unittest.TestCase):
    def test_one_voice_is_like_itself(self):
        prints = I.Prints(session("print.onnx"))
        a, b, c = prints(voice(ME, 3, 0.3)), prints(voice(ME, 1.2, 0.1)), prints(voice(OTHER, 3, 0.3))
        self.assertAlmostEqual(float(np.linalg.norm(a)), 1.0, places=5)
        self.assertGreater(float(a @ b), 0.9)
        self.assertLess(float(a @ c), float(a @ b) - 0.2)
        self.assertEqual(prints(np.zeros(0)).shape, a.shape)                 # nothing heard: still a print, of nobody

    def test_kaldis_energies(self):
        e = I.fbank(voice(ME, 1.0, 0.3))
        self.assertEqual((e.shape, e.dtype), ((98, 80), np.float32))
        np.testing.assert_allclose(e.mean(axis=0), 0, atol=1e-4)


if __name__ == "__main__":
    unittest.main()
