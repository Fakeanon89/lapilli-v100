"""(Lapilli, v0.14, the voice) Who in the room is heard: a television that never stops, someone nearer, two people, a button held down; with
the stand-ins of voice_room.py."""
import unittest

import numpy as np

from serve import voice_hearing as H
from serve.tests.voice_room import FRAME, ME, OTHER, RATE, TV, detector, ort, room, session, tools, voice


class Room(unittest.TestCase):
    def hear(self, x, want, voices=(), tools=None, words=True, pieces=FRAME, silence=0.0):
        """The whole sound through a microphone, as the page sends it; a sentence's end is settled at its pause (after this silence), its words
        are a message."""
        said, alone = [], np.zeros(len(x) + 8 * RATE, dtype=np.int16)

        def give(at, pcm):
            alone[at: at + len(pcm)] = pcm
        h = H.Hearing(tools or self.tools, want, said.append, give, voices)
        self.h, self.said, self.alone, n = h, said, alone, 0
        for i in range(0, len(x), pieces):
            h.sound(x[i: i + pieces].tobytes())
            while n < len(said):
                e = said[n]
                n += 1
                if e["e"] == "pause" and not (len(said) > n and said[n].get("mine") is False):
                    h.settle(e["to"], silence)
                elif e["e"] == "end" and words:
                    h.heard(e["from"], e["to"])
        return said

    def setUp(self):
        self.tools = tools()

    def turns(self):
        return [(round(e["from"] / RATE, 1), round(e["to"] / RATE, 1)) for e in self.said if e["e"] == "end"]

    def how(self):
        return [e["how"] for e in self.said if e["e"] == "voice"]


class Everyone(Room):
    def test_as_before(self):
        self.hear(room(4, (ME, 1, 1.5, 0.3)), {})
        self.assertEqual([e["e"] for e in self.said], ["start", "pause", "end"])
        self.assertNotIn("who", self.said[1])

    def test_without_its_models_there_is_no_filter(self):
        self.hear(room(3, (ME, 1, 1, 0.3)), {"who": "near"}, tools=self.tools._replace(isolator=None, prints=None))
        self.assertEqual([e["e"] for e in self.said], ["start", "pause", "end"])

    def test_known_without_a_voice_is_everyone(self):
        self.hear(room(3, (ME, 1, 1, 0.3)), {"who": "known"})
        self.assertIsNone(self.h.who)


class Known(Room):
    me = voice(ME, 8, 0.2).astype(np.float32)

    def test_a_television_alone_is_not_heard(self):
        self.hear(room(8, (TV, 0, 8, 0.08)), {"who": "known"}, [self.me])
        self.assertEqual(self.said, [])
        self.assertEqual(np.abs(self.alone[: 7 * RATE]).max(), 0)

    def test_words_over_a_television(self):
        x = room(9, (TV, 0, 9, 0.04), (ME, 3, 2, 0.4))
        self.hear(x, {"who": "known"}, [self.me])
        self.assertEqual([e["e"] for e in self.said], ["start", "pause", "who", "end"])
        (a, b), = self.turns()
        self.assertTrue(2.5 <= a <= 3.0 and 5.0 <= b <= 5.4, (a, b))         # the television goes on, the turn is over
        self.assertEqual((self.said[1]["who"], self.said[2]["mine"], self.said[2]["to"]), (True, True, self.said[1]["to"]))
        self.assertEqual(np.abs(self.alone[: int(2.9 * RATE)]).max(), 0)     # the ear gets that voice and no other
        self.assertGreater(np.abs(self.alone[3 * RATE: 5 * RATE]).max(), 0.35 * 32768)

    def test_a_turn_that_is_someone_elses(self):
        them = np.array([0.0, 1.0])
        t = tools(prints=lambda s: them)                                     # the network lets this one through: its print does not
        h = {"who": "known"}
        x = room(8, (ME, 1, 1.5, 0.3), (ME, 5, 1.5, 0.3))
        mine = iter([np.array([1.0, 0.0])] * 3)                              # the recording's parts
        self.hear(x, h, [self.me], tools=t._replace(prints=lambda s: next(mine, them)))
        self.assertEqual([e["e"] for e in self.said], ["start", "pause", "who"] * 2)
        self.assertFalse(self.said[2]["mine"])
        self.h.listen()                                                      # « that was me »
        them = np.array([0.0, 1.0])
        self.h.sound(room(4, (ME, 1, 1.5, 0.3)).tobytes())
        self.assertEqual(self.how(), ["asked"])
        self.assertTrue(self.said[-1]["mine"])

    def test_far_below_its_level(self):
        x = room(12, (ME, 1, 2, 0.4), (ME, 6, 2, 0.05))
        self.hear(x, {"who": "known"}, [self.me])
        self.assertEqual(len(self.turns()), 1)                               # 18 dB under it: not a frame of speech

    def test_someone_else_speaks_on_where_a_sentence_stops(self):
        t = tools(prints=lambda s: np.eye(2)[int(ort.tone(np.asarray(s, dtype=np.float32)) == OTHER)])
        t.isolator.chunk = session("chunk_open.onnx")                        # a network that lets both through
        x = room(16, (ME, 1, 2, 0.4), (OTHER, 3.6, 3, 0.4), (ME, 9, 1, 0.4), (ME, 10.6, 2, 0.4))
        self.hear(x, {"who": "known"}, [self.me], tools=t, silence=1.5)
        self.assertEqual([e["e"] for e in self.said], ["start", "pause", "who", "resume", "pause", "who", "end"] + ["start", "pause", "who", "resume", "pause", "who", "end"])
        self.assertEqual([e["mine"] for e in self.said if e["e"] == "who"], [True, False, True, True])
        first, second = (e for e in self.said if e["e"] == "end")
        self.assertEqual((first["why"], first["from"], first["to"]), ("other", self.said[0]["from"], self.said[1]["to"]))      # its own words are kept
        self.assertEqual((second["why"], round(second["from"] / RATE)), ("over", 9))
        self.assertEqual(self.h.refused, (self.said[1]["to"], self.said[4]["to"]))           # « that was me »: those that were not

    def test_a_quiet_microphone(self):
        """The models, and the ear, hear a voice as loud as those they were taught; what is said of it stays the microphone's."""
        me, loud = voice(ME, 8, 0.006).astype(np.float32), []
        run = self.tools.isolator.enroll.run
        self.tools.isolator.enroll.run = lambda names, feeds: loud.append(H.level(feeds["enroll"][0])) or run(names, feeds)
        self.hear(room(9, (TV, 0, 9, 0.0006), (ME, 3, 2, 0.006)), {"who": "known"}, [me])
        self.assertAlmostEqual(loud[0], H.LEVEL, delta=0.1)
        self.assertEqual(len(self.turns()), 1)
        ear = self.alone[3 * RATE: 5 * RATE].astype(np.float32) / 32768
        self.assertAlmostEqual(H.level(ear), H.LEVEL, delta=1)
        self.assertAlmostEqual(self.said[2]["db"], H.level(me), delta=1)
        self.assertEqual((H.gain(-10), H.gain(-28), round(H.gain(-48), 6), H.gain(-200)), (1, 1, 10, 10 ** 1.5))        # never lowered, nor without end

    def test_recorded_with_a_quieter_microphone(self):
        self.hear(room(6, (ME, 2, 2, 0.4)), {"who": "known"}, [voice(ME, 8, 0.006).astype(np.float32)])
        self.assertEqual(len(self.turns()), 1)
        self.assertLess(np.abs(self.alone.astype(int)).max(), 0.91 * 32768)  # raised by 21 dB, it would break

    def test_in_a_calm_room_the_ear_hears_the_microphone(self):
        hiss = (TV, 0, 13, 0.001)                            # what nobody takes for speech, and the network takes away
        x = room(13, hiss, (ME, 2, 2, 0.4), (ME, 4.7, 1, 0.4), (TV, 8, 2, 0.06), (ME, 10.3, 2, 0.4))
        self.hear(x, {"who": "known"}, [self.me])
        turns = [(e["from"], e["to"]) for e in self.said if e["e"] == "pause"]
        self.assertEqual([round(a / RATE) for a, _ in turns], [2, 4, 10])
        (a, b), (c, d), (e, f) = turns
        np.testing.assert_array_equal(self.alone[a: b], x[a: b])
        np.testing.assert_array_equal(self.alone[c: d], x[c: d])             # right after it: the room is still calm
        self.assertGreater(np.abs(self.alone[e: f] - x[e: f].astype(int)).max(), 20)         # someone spoke just before: the network's own
        self.assertEqual(np.abs(self.alone[5 * FRAME: a]).max(), 0)          # and between the turns, nothing

    def test_in_a_calm_room_a_voice_may_play_another(self):
        """The network takes away someone who laughs, whispers or reads a dialogue: where nobody else speaks, the print alone says who it is."""
        t = tools(prints=lambda s: np.array([1.0, 0.0]))                     # the same person, whatever the tone
        self.hear(room(5, (OTHER, 2, 1.5, 0.4)), {"who": "known"}, [self.me], tools=t)
        self.assertEqual([round(a) for a, _ in self.turns()], [2])           # its first words here, too
        x = room(9, (ME, 2, 1.5, 0.4), (OTHER, 6, 1.5, 0.4))
        self.hear(x, {"who": "known"}, [self.me], tools=t)
        self.assertEqual([round(a) for a, _ in self.turns()], [2, 6])
        a, b = [(e["from"], e["to"]) for e in self.said if e["e"] == "pause"][1]
        np.testing.assert_array_equal(self.alone[a: b], x[a: b])
        self.hear(room(9, (TV, 0, 9, 0.04), (ME, 2, 1.5, 0.4), (OTHER, 6, 1.5, 0.4)), {"who": "known"}, [self.me], tools=t)
        self.assertEqual([round(a) for a, _ in self.turns()], [2])           # over a television, what the network takes away is not heard

    def test_someone_who_goes_on_and_on_holds_nothing_back(self):
        x = room(16, (ME, 2, 1.5, 0.4), (OTHER, 4, 9, 0.4), (ME, 14, 1, 0.4))
        self.hear(x, {"who": "known"}, [self.me], silence=1.5)
        self.assertEqual([e["e"] for e in self.said], ["start", "pause", "who", "resume", "pause", "who", "end", "start", "pause", "who"])
        refused, end = self.said[5], self.said[6]
        self.assertEqual((refused["mine"], end["why"], end["to"]), (False, "other", self.said[1]["to"]))
        self.assertLess((refused["to"] - 4 * RATE) / RATE, 2.0)              # said long before they stop
        self.assertEqual(round(self.said[7]["from"] / RATE), 14)

    def test_a_detector_that_doubts_what_the_network_gives(self):
        def detectors():                                     # the first is the turns', the second the microphone's
            made.append(1)
            return (lambda frame: 0.3 if np.abs(frame).max() > 0.02 * 32768 else 0.0) if len(made) == 1 else detector()
        made = []
        self.hear(room(9, (TV, 0, 2, 0.08), (ME, 4, 2, 0.4)), {"who": "known"}, [self.me], tools=self.tools._replace(vad=detectors))
        self.assertEqual([round(a) for a, _ in self.turns()], [4])           # a word the network took nothing from is a word

    def test_a_button_held_down(self):
        x = room(2.14, (TV, 0, 2.14, 0.04), (ME, 0.5, 1.64, 0.4))            # let go in the middle of a syllable
        self.hear(x, {"who": "known", "hold": True}, [self.me], words=False)
        self.h.commit()
        self.assertEqual([e["e"] for e in self.said], ["start", "end", "who"])
        self.assertEqual(self.said[1]["to"], len(x))                         # to the last sample, which the network still held
        self.assertGreater(np.abs(self.alone[len(x) - 600: len(x) - 100]).max(), 0.1 * 32768)

    def test_pieces_of_any_size(self):
        x = room(9, (TV, 0, 9, 0.04), (ME, 3, 2, 0.4))
        self.hear(x, {"who": "known"}, [self.me])
        first = [e for e in self.said if e["e"] != "end"]
        for n in (334, 4096, len(x)):                                        # a processor that is late hears seconds at once
            self.hear(x, {"who": "known"}, [self.me], pieces=n)
            self.assertEqual([e for e in self.said if e["e"] != "end"], first)

    def test_too_slow_for_the_filter(self):
        x = room(8, (TV, 0, 1.5, 0.04), (ME, 4, 1.5, 0.4))
        h = H.Hearing(self.tools, {"who": "known"}, (said := []).append, lambda at, pcm: None, [self.me])
        self.said = said
        for i in range(0, len(x), FRAME):
            if i == 60 * FRAME:
                h.everyone()
            h.sound(x[i: i + FRAME].tobytes())
        self.assertEqual([e["e"] for e in said[:3]], ["voice", "start", "pause"])
        self.assertEqual(h.turns.pos, len(x))                                # no sound was lost on the way


class Family(Room):
    """Two voices recorded here: each is heard, whoever speaks first; nobody else is."""
    both = [voice(ME, 8, 0.2).astype(np.float32), voice(OTHER, 8, 0.2).astype(np.float32)]

    def test_each_in_turn(self):
        x = room(24, (TV, 0, 24, 0.04), (OTHER, 3, 2, 0.4), (ME, 9, 2, 0.4), (OTHER, 15, 1.5, 0.4), (OTHER, 19, 2, 0.4))
        self.hear(x, {"who": "known"}, self.both)
        self.assertEqual(self.how(), ["known"] * 3)
        self.assertEqual([round(a) for a, _ in self.turns()], [3, 9, 15, 19])
        self.assertTrue(all(e["mine"] for e in self.said if e["e"] == "who"))

    def test_a_stranger(self):
        self.hear(room(12, (ME, 1, 2, 0.4), (30, 5, 5, 0.4)), {"who": "known"}, self.both)
        self.assertEqual((self.how(), len(self.turns())), ([], 1))

    def test_a_turn_refused_is_the_others(self):
        marks = {ME: np.array([1.0, 0.0, 0.0]), OTHER: np.array([0.0, 1.0, 0.0])}
        t = tools(prints=lambda s: marks[min(marks, key=lambda k: abs(k - ort.tone(np.asarray(s, dtype=np.float32))))])
        t.isolator.chunk = session("chunk_open.onnx")                        # a network that lets both through
        self.hear(room(8, (OTHER, 1, 2, 0.4), (ME, 5, 2, 0.4)), {"who": "known"}, self.both, tools=t)
        self.assertEqual(self.how(), ["known", "known"])
        self.assertEqual([round(a) for a, _ in self.turns()], [1, 5])


class Quiet(Room):
    me = voice(ME, 8, 0.2).astype(np.float32)

    def test_the_network_rests_in_a_quiet_room(self):
        x, runs = room(20, (ME, 8, 2, 0.4), (ME, 16, 2, 0.4)), []
        run = self.tools.isolator.chunk.run
        self.tools.isolator.chunk.run = lambda names, feeds: runs.append((feeds["wav"].shape[1] - 384) / RATE) or run(names, feeds)
        self.hear(x, {"who": "known"}, [self.me])
        self.assertEqual([round(a, 1) for a, _ in self.turns()], [7.6, 15.6])
        said = [e for e in self.said if e["e"] != "end"]
        self.assertLess(sum(runs), 9)                                        # of twenty seconds: the words, what is around them, the first second
        self.assertGreater(np.abs(self.alone[8 * RATE: 8 * RATE + 1500]).max(), 0.35 * 32768)        # the first word whole
        heard = self.said[:]
        self.hear(x, {"who": "known"}, [self.me], pieces=len(x))             # twenty seconds at once: not a word is lost
        self.assertEqual([e for e in self.said if e["e"] != "end"], said)
        runs.clear()
        self.h = None
        want = {"who": "known", "quiet_s": 60.0}                             # never at rest: the same turns
        self.hear(x, want, [self.me])
        self.assertEqual(self.said, heard)
        self.assertGreater(sum(runs), 19)

    def test_not_while_the_voice_speaks(self):
        runs, run = [], self.tools.isolator.chunk.run
        self.tools.isolator.chunk.run = lambda names, feeds: runs.append(1) or run(names, feeds)
        h = H.Hearing(self.tools, {"who": "known"}, lambda e: None, lambda at, pcm: None, [self.me])
        h.playing(True)
        for _ in range(100):
            h.sound(bytes(FRAME * 2))
        self.assertGreater(len(runs), 95)


class Near(Room):
    def test_the_voice_that_starts(self):
        x = room(16, (ME, 1, 2, 0.4), (OTHER, 6, 2, 0.4), (ME, 11, 2, 0.4))
        self.hear(x, {"who": "near"})
        self.assertEqual(self.how(), ["first"])
        self.assertEqual([round(a) for a, _ in self.turns()], [1, 11])       # someone else, as near, is not heard

    def test_a_first_word_too_short_for_a_sample(self):
        self.hear(room(12, (ME, 1, 0.9, 0.4), (ME, 4, 1.5, 0.4), (OTHER, 8, 2, 0.4)), {"who": "near"})
        self.assertEqual(len(self.turns()), 2)
        self.assertEqual(self.how(), ["first"])

    def test_noises_are_not_a_voice(self):
        self.hear(room(8, (OTHER, 1, 2, 0.4), (ME, 5, 2, 0.4)), {"who": "near"}, words=False)      # no words in them
        self.assertEqual(self.how(), [])
        self.assertEqual(len(self.turns()), 2)

    def test_over_a_television_that_never_stops(self):
        x = room(14, (TV, 0, 14, 0.06), (ME, 4, 3, 0.4), (ME, 10, 2, 0.4))
        self.hear(x, {"who": "near"})
        turns = self.turns()
        self.assertEqual([round(a) for a, _ in turns], [4, 10])              # its first words, though the television began the turn
        self.assertTrue(all(b <= e + 0.5 for (_, b), e in zip(turns, (7, 12))), turns)
        self.assertEqual(np.abs(self.alone[turns and int(turns[0][0] * RATE): int(3.9 * RATE)]).max(initial=0), 0)

    def test_someone_nearer_takes_the_place_of_the_television(self):
        x = room(16, (TV, 1.5, 3, 0.06), (ME, 7, 3, 0.4), (TV, 12, 3, 0.06))
        self.hear(x, {"who": "near"})
        self.assertEqual(self.how(), ["first", "louder"])
        self.assertEqual([round(a) for a, _ in self.turns()], [1, 7])

    def test_the_same_voice_raised_stays(self):
        self.hear(room(16, (ME, 1, 2, 0.1), (ME, 6, 3, 0.5), (OTHER, 12, 2, 0.5)), {"who": "near"})
        self.assertEqual(self.how(), ["first"])
        self.assertEqual(len(self.turns()), 2)

    def test_made_ready_beside_the_microphone(self):
        jobs = []
        x = room(14, (TV, 0, 14, 0.06), (ME, 2, 4, 0.4), (ME, 10, 2, 0.4))
        h = H.Hearing(tools(jobs.append), {"who": "near"}, (said := []).append, lambda at, pcm: None)
        for i in range(0, len(x), FRAME):
            if jobs and i > 7 * RATE:                                        # it takes its time: the sound goes on meanwhile
                jobs.pop()()
            h.sound(x[i: i + FRAME].tobytes())
        self.said = said
        self.assertEqual(self.how(), ["first"])
        pauses = [round(e["from"] / RATE) for e in said if e["e"] == "pause"]
        self.assertEqual(pauses, [2, 10])

    def test_a_network_that_fails_is_said(self):
        t = tools()
        t.isolator.voice = lambda s: 1 / 0
        with self.assertRaises(ZeroDivisionError):
            self.hear(room(6, (ME, 1, 2, 0.4)), {"who": "near"}, tools=t)


class Rules(unittest.TestCase):
    def test_one_name_one_thing(self):
        """A microphone's settings come in one object: the turns', the filter's, and the button held down."""
        names = [*H.Timing.__dataclass_fields__, *H.Who.__dataclass_fields__, "hold", "who"]
        self.assertEqual(len(names), len(set(names)))

    def test_judged(self):
        def mine(like, seconds=2.0, under=0.0, taken=0.0, above=40.0, known=10.0, here=0.0, quiet=False):
            return H.judged(like, seconds, under, taken, above, known, here, quiet)
        self.assertTrue(mine(0.25))                                          # recorded another day: its first words here
        self.assertFalse(mine(0.15))
        self.assertFalse(mine(0.40, known=20, here=12))                      # heard for long here: someone else is told from it
        self.assertTrue(mine(0.43, known=20, here=12))
        self.assertTrue(mine(0.25, known=20, here=12, taken=5, above=3))     # but not when a television covered it
        self.assertFalse(mine(0.25, known=20, here=12, taken=5))             # in a quiet room, the network took away a voice
        self.assertFalse(mine(0.25, taken=13))                               # and one that was almost all taken away is the television
        self.assertTrue(mine(0.10, known=2, here=2))                         # a voice little known refuses less
        self.assertTrue(mine(0.10, seconds=0.3, known=20, here=12))          # and so does a word alone
        self.assertFalse(mine(0.35, under=10))                               # one much quieter than it must be it for sure
        self.assertFalse(mine(0.15, seconds=0.3, under=10))
        self.assertTrue(mine(0.46, under=30, taken=20))
        self.assertTrue(mine(0.30, seconds=0.3, under=14, here=12, quiet=True))      # the end of a sentence, in a calm room, may be that quiet
        self.assertFalse(mine(0.40, taken=30, quiet=True))                   # what the network takes away there is someone else
        self.assertTrue(mine(0.36, taken=30, known=2, here=2, quiet=True))   # or a voice it hardly knows

    def test_nearest(self):
        x = np.concatenate([voice(TV, 3.2, 0.06), voice(ME, 1.6, 0.4) + voice(TV, 1.6, 0.06)])
        n = len(x) // FRAME
        d = np.array([H.db(x[i * FRAME: (i + 1) * FRAME]) for i in range(n)])
        y = H.nearest(x, d)
        self.assertTrue(1.3 <= len(y) / RATE <= 2.0, len(y) / RATE)
        self.assertGreater(len(H.nearest(voice(ME, 3.2, 0.4), d * 0 - 20)) / RATE, 3.1)

    def test_kept(self):
        k = H.Kept()
        for i in range(40):
            k.add(np.full(RATE, i, dtype=np.float32))
        self.assertEqual(k.end, 40 * RATE)
        self.assertEqual(set(k.cut(39 * RATE, 41 * RATE)), {39.0})
        self.assertEqual(len(k.cut(0, RATE)), 0)                             # gone
        self.assertLessEqual(len(k.x), (H.KEPT_S + 2) * RATE)


if __name__ == "__main__":
    unittest.main()
