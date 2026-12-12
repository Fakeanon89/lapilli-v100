"""(Lapilli, v0.14, the voice) Turn taking: from made-up speech probabilities and a made-up Smart Turn, what Turns says and
when. And Smart Turn's input against values computed once by its reference (transformers' WhisperFeatureExtractor)."""
import unittest

import numpy as np

from serve.voice_turn import FRAME, RATE, Timing, Turns, smart_turn_features


def secs(samples):
    return samples / RATE


class Mic:
    """A microphone made of (seconds, probability) stretches; each frame's samples say their position, so cuts can be read."""

    def __init__(self, over=lambda sound: 1.0, wait=lambda p: 0.0 if p >= 0.5 else 9.0, **timing):
        self.calls, self.wait = [], wait                     # wait: what is settled at each pause, from its p

        def complete(sound):
            self.calls.append(len(sound))
            return over(sound)
        self.turns = Turns(complete, Timing(**timing))
        self.n = 0

    def play(self, *stretches):
        out = []
        for seconds, prob in stretches:
            for _ in range(round(seconds * RATE / FRAME)):
                frame = np.full(FRAME, self.n % 30000, dtype=np.int16)
                self.n += 1
                events = self.turns.feed(frame, prob)
                if events and events[-1]["e"] == "pause":
                    events += self.turns.settle(events[-1]["to"], self.wait(events[-1]["p"]))
                out += [(round(secs(self.turns.pos), 3), e) for e in events]
        return out


def names(events):
    return [e["e"] for _, e in events]


class Turn(unittest.TestCase):
    def test_a_finished_sentence_ends_at_once(self):
        m = Mic()
        ev = m.play((1.0, 0.02), (2.0, 0.95), (1.0, 0.02))
        self.assertEqual(names(ev), ["start", "pause", "end"])
        at = {e["e"]: t for t, e in ev}
        self.assertAlmostEqual(at["start"], 1.0 + 3 * FRAME / RATE, delta=0.04)
        self.assertAlmostEqual(at["end"], 3.0 + 0.2, delta=0.05)              # 200 ms after the last word
        end = ev[-1][1]
        self.assertEqual(end["why"], "over")
        self.assertAlmostEqual(secs(end["from"]), 1.0 - 0.4, delta=0.04)      # the pre-roll
        self.assertEqual(m.calls, [end["to"] - end["from"]])                  # Smart Turn heard the turn, once

    def test_a_turn_starts_on_a_sure_sound(self):
        self.assertEqual(Mic().play((0.5, 0.02), (1.0, 0.7), (1.0, 0.02)), [])          # a sneeze, a chair: never sure
        ev = Mic().play((0.5, 0.02), (0.2, 0.7), (0.5, 0.9), (1.0, 0.02))
        self.assertEqual(names(ev), ["start", "pause", "end"])
        self.assertAlmostEqual(ev[0][0], 0.7 + FRAME / RATE, delta=0.04)                # at its first sure frame
        self.assertLessEqual(secs(ev[-1][1]["from"]), 0.5)                              # nothing of the word is lost

    def test_an_unfinished_sentence_waits(self):
        m = Mic(over=lambda s: 0.1 if len(s) < 3.2 * RATE else 0.9)
        ev = m.play((0.5, 0.0), (1.0, 0.9), (0.8, 0.0), (1.5, 0.9), (0.5, 0.0))
        self.assertEqual(names(ev), ["start", "pause", "resume", "pause", "end"])
        end = ev[-1][1]
        self.assertEqual((end["why"], end["p"]), ("over", 0.9))
        self.assertAlmostEqual(secs(end["from"]), 0.1, delta=0.04)            # one turn, its pause inside

    def test_patience_has_an_end(self):
        m = Mic(over=lambda s: 0.1)
        ev = m.play((0.5, 0.0), (1.0, 0.9), (4.0, 0.0))
        self.assertEqual(names(ev), ["start", "pause", "end"])
        self.assertEqual(ev[-1][1]["why"], "patience")
        self.assertAlmostEqual(ev[-1][0], 1.5 + 2.0, delta=0.08)
        self.assertEqual(len(m.calls), 1)

    def test_a_wait_of_its_own(self):
        m = Mic(wait=lambda p: 0.8)
        ev = m.play((0.5, 0.0), (1.0, 0.9), (0.6, 0.0), (1.0, 0.9), (2.0, 0.0))
        self.assertEqual(names(ev), ["start", "pause", "resume", "pause", "end"])
        self.assertAlmostEqual(ev[-1][0], 3.1 + 0.8, delta=0.08)
        self.assertEqual(ev[-1][1]["why"], "over")

    def test_settled_too_late(self):
        m = Mic(wait=lambda p: 9.0)
        at = m.play((0.5, 0.0), (1.0, 0.9), (0.5, 0.0))[-1][1]["to"]
        m.play((0.3, 0.9))
        self.assertEqual(m.turns.settle(at, 0.0), [])                         # they went on: the turn does
        m.play((0.4, 0.0))
        self.assertEqual(m.turns.settle(at, 0.0), [])                         # and its next pause is another
        (end,) = m.turns.settle(m.turns.paused, 0.0)
        self.assertEqual((end["e"], end["why"], end["to"]), ("end", "over", m.turns.pos))
        self.assertEqual(m.turns.settle(at, 0.0), [])

    def test_a_click_is_not_a_turn(self):
        m = Mic()
        self.assertEqual(names(m.play((0.5, 0.0), (0.03, 0.9), (1.0, 0.0))), [])              # one frame: nothing at all
        self.assertEqual(names(m.play((0.1, 0.9), (1.0, 0.0))), ["start", "drop"])            # three frames: taken back
        self.assertEqual(m.calls, [])

    def test_one_stray_frame_does_not_reopen_a_pause(self):
        m = Mic(over=lambda s: 0.1)
        ev = m.play((1.0, 0.9), (0.5, 0.0), (0.033, 0.9), (2.0, 0.0))
        self.assertEqual(names(ev), ["start", "pause", "end"])

    def test_a_hesitant_voice_stays_one_speech(self):
        m = Mic()
        ev = m.play((0.6, 0.9), (0.6, 0.4), (0.6, 0.9), (0.5, 0.0))           # between the two thresholds: still speech
        self.assertEqual(names(ev), ["start", "pause", "end"])

    def test_the_longest_turn(self):
        m = Mic(longest=5.0)
        ev = m.play((12.0, 0.9))
        self.assertEqual(names(ev), ["start", "end", "start", "end", "start"])
        a, b = ev[1][1], ev[3][1]
        self.assertEqual(a["why"], "longest")
        self.assertEqual(a["to"], b["from"])                                  # nothing is lost between the two

    def test_turns_never_overlap(self):
        m = Mic()
        ev = m.play((1.0, 0.9), (0.224, 0.0), (1.0, 0.9), (0.5, 0.0))
        ends = [e for _, e in ev if e["e"] == "end"]
        self.assertEqual(len(ends), 2)
        self.assertLessEqual(ends[0]["to"], ends[1]["from"])


class Interruption(unittest.TestCase):
    def test_it_takes_more_to_interrupt_the_voice(self):
        m = Mic()
        m.turns.playing = True
        self.assertEqual(names(m.play((0.1, 0.9), (0.5, 0.0))), [])           # 100 ms: it would start a turn while the voice is silent
        self.assertEqual(names(m.play((1.0, 0.35), (0.5, 0.0))), [])          # unsure speech
        ev = m.play((0.6, 0.9))
        self.assertEqual(names(ev), ["start"])
        m.turns.playing = False
        self.assertEqual(names(m.play((0.5, 0.0))), ["pause", "end"])

    def test_a_silent_consonant_does_not_start_the_count_again(self):
        m = Mic()
        m.turns.playing = True
        began = secs(m.turns.pos)
        ev = m.play(*[(0.096, 0.9), (0.032, 0.1)] * 6)                        # three frames of voice, one of silence
        self.assertEqual(names(ev)[0], "start")
        self.assertAlmostEqual(ev[0][0] - began, 5 * FRAME / RATE, delta=0.01)    # the fourth frame of voice: 0.16 s
        self.assertEqual(ev[0][1]["from"], 0)
        m = Mic()
        m.turns.playing = True
        self.assertEqual(names(m.play(*[(0.032, 0.9), (0.064, 0.1)] * 20)), [])   # clicks, however many


    def test_a_voice_the_browser_smothers(self):
        m = Mic()
        self.assertEqual(names(m.play((0.6, 0.45))), [])                      # while the voice is silent, half sure is not speech
        m = Mic()
        m.turns.playing = True
        self.assertEqual(names(m.play((0.2, 0.45), (0.5, 0.0))), [])          # nor a moment of it
        ev = m.play((0.6, 0.45))
        self.assertEqual(names(ev), ["start"])
        self.assertAlmostEqual(ev[0][0], 0.2 + 0.5 + 8 * FRAME / RATE, delta=0.04)

    def test_an_echo_is_forgotten(self):
        m = Mic()
        m.turns.playing = True
        self.assertEqual(names(m.play((0.3, 0.9))), ["start"])
        at = m.turns.pos
        m.turns.forget()
        self.assertEqual(m.turns.state, "idle")
        ev = m.play((1.0, 0.9))                                               # someone, over it: their turn does not hold the echo
        self.assertEqual(names(ev), ["start"])
        self.assertEqual(ev[0][1]["from"], at - int(0.15 * RATE))
        m.turns.forget()
        m.turns.forget()                                                      # nothing is under way: nothing to forget
        self.assertEqual(names(m.play((0.5, 0.0))), [])


class PushToTalk(unittest.TestCase):
    def test_commit(self):
        m = Mic(over=lambda s: 0.0)
        m.play((1.0, 0.9))
        (end,) = m.turns.commit()
        self.assertEqual((end["e"], end["why"], end["p"]), ("end", "commit", None))
        self.assertEqual(m.turns.commit(), [{"e": "drop", "why": "commit"}])  # nothing was being said

    def test_a_held_button_never_ends_by_itself(self):
        m = Mic(longest=20.0)
        m.turns.hold = True
        self.assertEqual(names(m.play((0.5, 0.0), (1.0, 0.9), (5.0, 0.0), (1.0, 0.9), (3.0, 0.0))), ["start"])
        (end,) = m.turns.commit()
        self.assertAlmostEqual(secs(end["from"]), 0.1, delta=0.04)            # the long silence is inside the turn
        self.assertEqual(m.calls, [])                                         # and Smart Turn is not asked


def signal(seconds):
    """Sound made by formulas alone (no random draw), so that anyone can compute the reference again."""
    t = np.arange(int(seconds * RATE)) / RATE
    x = 0.3 * np.sin(2 * np.pi * (200 + 150 * t) * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 3 * t))
    return (x + 0.02 * np.sin(1e4 * np.sin(12.9898 * np.arange(len(t))))).astype(np.float32)


# signal(seconds) through transformers 4.57.3's WhisperFeatureExtractor(chunk_length=8), as Smart Turn's inference.py calls it:
# (seconds, mean, standard deviation, [(mel, frame, value)])
REFERENCE = [
    (3.1, 0.227576, 0.452470, [
        (0, 0, -0.118811), (0, 490, 1.305445), (0, 600, 0.654205), (0, 799, 0.508469),
        (11, 0, -0.118811), (11, 490, 1.005294), (11, 600, 1.401175), (11, 799, 0.848023),
        (40, 0, -0.118811), (40, 490, 0.687566), (40, 600, 0.770040), (40, 799, 0.774536),
        (79, 0, -0.118811), (79, 490, 0.796335), (79, 600, 0.770025), (79, 799, 0.808981),
    ]),
    (8.0, 0.664754, 0.183560, [
        (0, 0, 1.356552), (0, 490, 0.597077), (0, 600, 0.629583), (0, 799, 0.654043),
        (11, 0, 1.053993), (11, 490, 0.578738), (11, 600, 0.736480), (11, 799, 0.309890),
        (40, 0, 0.602858), (40, 490, 0.934178), (40, 600, 0.754244), (40, 799, 0.585125),
        (79, 0, 0.771178), (79, 490, 0.691141), (79, 600, 0.664713), (79, 799, 0.651905),
    ]),
    (11.0, 0.656192, 0.167916, [
        (0, 0, 0.915193), (0, 490, 0.583467), (0, 600, 0.472206), (0, 799, 0.545841),
        (11, 0, 1.026468), (11, 490, 0.676974), (11, 600, 0.528067), (11, 799, 0.555183),
        (40, 0, 0.957222), (40, 490, 0.651493), (40, 600, 0.517658), (40, 799, 0.655942),
        (79, 0, 0.613459), (79, 490, 0.696005), (79, 600, 0.652109), (79, 799, 0.630734),
    ]),
]


class Features(unittest.TestCase):
    def test_the_reference(self):
        for seconds, mean, std, values in REFERENCE:
            f = smart_turn_features(signal(seconds))[0]
            self.assertAlmostEqual(float(f.mean()), mean, places=5)
            self.assertAlmostEqual(float(f.std()), std, places=5)
            for m, i, v in values:
                self.assertAlmostEqual(float(f[m, i]), v, places=4, msg=f"{seconds} s, mel {m}, frame {i}")

    def test_shape_and_place(self):
        f = smart_turn_features(np.zeros(0, dtype=np.float32))
        self.assertEqual((f.shape, f.dtype), ((1, 80, 800), np.float32))
        t = np.arange(RATE) / RATE
        f = smart_turn_features(0.3 * np.sin(2 * np.pi * 440 * t))[0]
        self.assertLess(f[:, :690].max(), f[:, 710:].max())                   # one second of sound: at the end of the 8
        loud = int(np.argmax(f[:, 750]))
        self.assertIn(loud, range(9, 14))                                     # 440 Hz: the 12th mel band or so
        long = np.concatenate([np.ones(RATE) * 0.5, 0.3 * np.sin(2 * np.pi * 440 * np.arange(8 * RATE) / RATE)])
        self.assertTrue(np.array_equal(smart_turn_features(long), smart_turn_features(long[-8 * RATE:])))


if __name__ == "__main__":
    unittest.main()
