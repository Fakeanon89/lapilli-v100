"""(Lapilli, v0.14, the voice) Who in the room is heard: a television that never stops, someone nearer, two people, a button held down; with
the stand-ins of voice_room.py."""
import json
import random
import threading
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from serve import voice_hearing as H
from serve import voice_listen
from serve.tests.voice_room import FRAME, ME, OTHER, RATE, TV, detector, ort, room, session, strict, tools, voice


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

    def test_from_the_other_end_of_the_room(self):
        x = room(14, (ME, 1, 2, 0.4), (ME, 6, 2, 0.05), (ME, 10, 1.5, 0.04))
        self.hear(x, {"who": "known"}, [self.me])
        self.assertEqual([round(a) for a, _ in self.turns()], [1, 6, 10])    # 18 dB under its level, 20 dB: nobody else has been heard
        x = room(14, (ME, 1, 2, 0.4), (TV, 3.2, 0.8, 0.08), (ME, 6, 2, 0.05), (ME, 10, 1.5, 0.4))
        self.hear(x, {"who": "known"}, [self.me])
        self.assertEqual([round(a) for a, _ in self.turns()], [1, 10])       # a television has: not a frame of speech so far under it
        self.hear(x, {"who": "known", "alone_s": 1.0}, [self.me])
        self.assertEqual([round(a) for a, _ in self.turns()], [1, 6, 10])    # (a minute later, it is that voice again)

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
        x = room(13, (ME, 2, 2, 0.4), (ME, 4.7, 1, 0.4), (TV, 8, 2, 0.06), (ME, 10.3, 2, 0.4), fan=0.001)
        self.hear(x, {"who": "known"}, [self.me])
        turns = [(e["from"], e["to"]) for e in self.said if e["e"] == "who" and e["mine"]]
        self.assertEqual([round(a / RATE) for a, _ in turns], [2, 4, 10])
        self.assertEqual([round(e["from"] / RATE) for e in self.said if e["e"] == "who" and not e["mine"]], [8])       # its first words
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

    def test_over_a_fan_the_print_is_the_better_of_the_two(self):
        def print_of(s):                                     # spoiled by a noise that never stops: not one silent moment
            return np.array([1.0, 0.0]) if np.abs(s[: len(s) // 512 * 512].reshape(-1, 512)).max(axis=1).min() < 1e-4 else np.array([0.0, 1.0])
        self.hear(room(6, (ME, 2, 2, 0.06), fan=0.015), {"who": "known"}, [self.me], tools=tools(prints=print_of))
        who, = (e for e in self.said if e["e"] == "who")
        self.assertEqual((who["quiet"], who["mine"], who["like"]), (True, True, 1.0))
        self.assertLess(who["above"], 15)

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

    def test_a_button_held_for_a_long_time(self):
        """Forty-five seconds said in a calm room: the ear hears them all, each in its place."""
        x = room(50, *((ME, 2.5 + 3 * i, 2.4, 0.1 + 0.02 * i) for i in range(15)))
        self.hear(x, {"who": "known", "hold": True}, [self.me], words=False)
        self.h.commit()
        end, who = self.said[-2:]
        self.assertEqual((end["e"], end["to"], who["mine"]), ("end", len(x), True))
        self.assertLess(end["from"], 2.5 * RATE)
        np.testing.assert_array_equal(self.alone[end["from"]: end["to"]], x[end["from"]: end["to"]])

    def test_pressed_again_is_another_moment(self):
        """What is known of the room goes with the button: a television may have come on since."""
        self.hear(room(6, (ME, 2.5, 2, 0.4)), {"who": "known", "hold": True}, [self.me], words=False)
        self.h.commit()
        self.assertTrue(self.said[-1]["quiet"])
        self.h.sound(room(3, (TV, 0, 3, 0.04), (ME, 0.4, 2.4, 0.4)).tobytes())
        self.h.commit()
        self.assertEqual([e["e"] for e in self.said[-3:]], ["start", "end", "who"])
        self.assertFalse(self.said[-1]["quiet"])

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


    def test_a_busy_moment_is_not_a_slow_processor(self):
        """The machine does something else for four seconds, then the filter catches up: it is judged once it has. One that never keeps up is
        found out in a few seconds, the slower the sooner."""
        for pause, cost, slow in ((4.0, 0.4, 0), (0.0, 1.3, 14), (0.0, 3.0, 10)):
            clock, heard, given_up = [0.0], [0.0], []
            mic = voice_listen.Microphone.__new__(voice_listen.Microphone)
            mic.waits, mic.slow, mic.took, mic.gone, mic.lock = 0, 0, 0.0, False, threading.Lock()

            def spend(seconds):
                clock[0] += seconds                                          # and the microphone goes on meanwhile
                mic.waits += round(seconds * 32000)

            def sound(piece):
                heard[0] += len(piece) / 32000
                spend(cost * len(piece) / 32000 + (pause if 5 <= heard[0] < 5 + len(piece) / 32000 else 0.0))
            h = SimpleNamespace(who="near", sound=sound, everyone=lambda: given_up.append(clock[0]))
            with mock.patch.object(voice_listen, "time", SimpleNamespace(perf_counter=lambda: clock[0])):
                while clock[0] < 30 and not given_up:
                    if mic.waits < 1024:
                        spend(0.032)
                    mic._hear(h, bytes(mic.waits))
            self.assertEqual(bool(given_up), slow > 0, (pause, cost))
            self.assertTrue(not slow or given_up[0] < slow, (pause, cost, given_up))


class Family(Room):
    """Two voices recorded here: each is heard, whoever speaks first; nobody else is."""
    both = [voice(ME, 8, 0.2).astype(np.float32), voice(OTHER, 8, 0.2).astype(np.float32)]

    def test_each_in_turn(self):
        x = room(24, (TV, 0, 24, 0.04), (OTHER, 3, 2, 0.4), (ME, 9, 2, 0.4), (OTHER, 15, 1.5, 0.4), (OTHER, 19, 2, 0.4))
        self.hear(x, {"who": "known"}, self.both)
        self.assertEqual(self.how(), ["known"] * 3)
        self.assertEqual([round(a) for a, _ in self.turns()], [3, 9, 15, 19])
        self.assertTrue(all(e["mine"] for e in self.said if e["e"] == "who"))

    def test_a_button_held_by_each(self):
        """Let go, it sends no more sound: the voice of who held it is looked for then, and its words are in that message."""
        slow = tools(lambda f: threading.Timer(0.05, f).start(), strict)     # ready a moment later
        x = [room(2.6, (ME, 0.3, 2.2, 0.4)), room(2.6, (OTHER, 0.3, 2.2, 0.4)), room(1.2, (OTHER, 0.2, 0.9, 0.4)), room(2.6, (ME, 0.3, 2.2, 0.4)),
             room(1.8, (OTHER, 0.2, 0.2, 0.4), (OTHER, 0.5, 1.0, 0.1))]      # one loud syllable, and the rest lower
        alone = np.zeros(20 * RATE, dtype=np.int16)

        def give(at, pcm):
            alone[at: at + len(pcm)] = pcm
        h, at = H.Hearing(slow, {"who": "known", "hold": True}, (said := []).append, give, self.both), 0
        for tone, y in zip((ME, OTHER, OTHER, ME, OTHER), x):
            said.clear()
            for i in range(0, len(y), FRAME):
                h.sound(y[i: i + FRAME].tobytes())
            h.commit()
            end = next(e for e in said if e["e"] == "end")
            self.assertTrue(said[-1]["mine"], said)
            self.assertTrue(at <= end["from"] < at + 0.4 * RATE, (at, end))  # this time's words, and not the ones before
            at += len(y)
            self.assertEqual(end["to"], at)
            self.assertEqual(ort.tone(alone[end["from"]: end["to"]].astype(np.float32) / 32768), tone)

    def test_a_long_sentence_at_the_button(self):
        """Its voice is like nobody's at first, and recognised at its end: its first words are in the message all the same."""
        real, sure = tools().prints, [True]
        t = tools(prints=lambda s: real(s) if sure[0] else np.eye(1, 80, 79, dtype=np.float32)[0])
        self.hear(room(2.6, (ME, 0.3, 2.2, 0.4)), {"who": "known", "hold": True}, self.both, tools=t)
        self.h.commit()
        y, sure[0], n = room(5.2, (OTHER, 0.3, 4.8, 0.4)), False, len(self.said)
        for i in range(0, len(y), FRAME):
            sure[0] = i > 4 * RATE
            self.h.sound(y[i: i + FRAME].tobytes())
        self.h.commit()
        end = next(e for e in self.said[n:] if e["e"] == "end")
        self.assertLess(end["from"] / RATE - 2.6, 0.4)
        self.assertTrue(self.said[-1]["mine"])

    def test_the_orb_touched_while_speaking(self):
        """Hands free, a touch ends the turn: it is the voice of this turn, however long another one spoke before."""
        self.hear(room(13, (OTHER, 1, 6, 0.4), (ME, 10, 3, 0.4)), {"who": "known"}, self.both)
        self.h.commit()
        end, who = self.said[-2:]
        self.assertEqual((end["e"], end["why"], round(end["from"] / RATE), who["mine"]), ("end", "commit", 10, True))
        self.assertEqual(self.how(), ["known", "known"])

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

    def test_the_voice_that_starts_when_another_answers_it(self):
        """A short question, and someone else in the room answers it: the sample is of the one who started, not of both."""
        for tone, turns in ((ME + 1, [2, 5, 11]), (OTHER, [2, 11])):         # somewhat alike: heard before the voice was known; or not at all
            self.hear(room(16, (ME, 2, 0.9, 0.4), (tone, 5, 3, 0.4), (ME, 11, 2, 0.4)), {"who": "near"})
            self.assertEqual(self.how(), ["first"])
            self.assertEqual([round(a) for a, _ in self.turns()], turns)
            self.assertGreater(self.h.voice.like(tools().prints(voice(ME, 3, 0.4).astype(np.float32))), 0.99)
            self.assertEqual((self.h.voice.calm, round(self.h.voice.sure, 1)), (True, 0.4))

    def test_a_sneeze_after_a_short_question(self):
        """It is like nobody, and the voice is hardly known: it is refused, and someone may say that it was them."""
        self.hear(room(8, (ME, 2, 0.9, 0.4), (TV, 5, 0.5, 0.4)), {"who": "near"})
        self.assertEqual([round(a) for a, _ in self.turns()], [2])
        self.assertEqual([(round(e["from"] / RATE), e["mine"]) for e in self.said if e["e"] == "who"], [(5, False)])
        first = next(e for e in self.said if e["e"] == "voice")
        self.assertEqual((round(first["from"] / RATE), round(first["to"] / RATE)), (2, 3))     # where that voice was heard
        self.h.listen()
        self.h.sound(bytes(FRAME * 2))
        self.assertEqual(self.how(), ["first", "asked"])
        # said as soon as the microphone opens, those words may not be one person's: they refuse nothing
        self.hear(room(8, (ME, 1, 0.9, 0.4), (TV, 5, 0.5, 0.4)), {"who": "near"})
        self.assertEqual([round(a) for a, _ in self.turns()], [1, 5])

    def test_over_a_television_the_sample_is_longer(self):
        x = room(16, (TV, 0, 16, 0.06), (ME, 3, 1.5, 0.4), (ME, 8, 1.5, 0.4))
        self.hear(x, {"who": "near"})
        self.assertEqual(self.how(), ["first"])
        self.assertFalse(self.h.voice.calm)
        self.assertLess(self.h.voice.sure, 0.3)                              # a television may be in it: its print says little yet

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

    def test_another_microphone_knows_the_voice_as_well(self):
        """Its sample, and what its turns have taught since: the link of a conversation broke, or the detectors stopped."""
        self.hear(room(16, (ME, 1, 2, 0.4), (ME, 6, 3, 0.2), (ME, 11, 3, 0.2)), {"who": "near"})
        kept, one = [e for e in self.said if e["e"] == "learned"], self.h.voice
        self.assertGreaterEqual(len(kept), 2)
        self.assertGreater(one.weight, 7)
        want = {"who": "near", "clean": True, "learned": {k: x for k, x in json.loads(json.dumps(kept[-1])).items() if k != "e"}}
        for learned, as_well in ((want, True), ({**want, "learned": None}, False)):
            self.hear(room(8, (OTHER, 1, 2, 0.2), (ME, 5, 1.4, 0.2)), learned, [voice(ME, 2, 0.4).astype(np.float32)])
            self.assertEqual([round(a) for a, _ in self.turns()], [5])
            first = next(e for e in self.said if e["e"] == "who")            # as the first turn was judged: all that was known
            self.assertEqual(first["known"] > 7, as_well)
            self.assertEqual(round(first["under"] + first["db"]) == round(one.level), as_well)

    def test_someone_nearer_takes_the_place_of_the_television(self):
        x = room(16, (TV, 1.5, 3, 0.06), (ME, 7, 3, 0.4), (TV, 12, 3, 0.06))
        self.hear(x, {"who": "near"})
        self.assertEqual(self.how(), ["first", "louder"])
        self.assertEqual([round(a) for a, _ in self.turns()], [1, 7])

    def test_from_afar_after_an_answer(self):
        """What the microphone hears while the model's voice speaks is the model's voice: nobody else was heard in the room."""
        x = room(15, (ME, 1, 2, 0.4), (TV, 5, 2, 0.12), (ME, 11, 2, 0.05))
        for playing in (True, False):
            h = H.Hearing(self.tools, {"who": "known"}, (said := []).append, lambda at, pcm: None, [voice(ME, 8, 0.2).astype(np.float32)])
            for i in range(0, len(x), FRAME):
                if playing and i in (4 * RATE, 8 * RATE):
                    h.playing(i == 4 * RATE)
                h.sound(x[i: i + FRAME].tobytes())
                if said and said[-1]["e"] == "who":
                    h.settle(said[-1]["to"], 0.0)
            self.assertEqual([round(e["from"] / RATE) for e in said if e["e"] == "start"], [1, 11] if playing else [1, 5])

    def test_a_television_after_an_answer(self):
        """While the model's voice speaks, the browser that takes it out of the microphone silences the whole room. That silence is not a calm
        room's: the television is back with the last word, and it is nobody new."""
        x = room(16, (TV, 0, 16, 0.18), (ME, 1, 2, 0.4), (ME, 12, 2, 0.4))
        x[5 * RATE: 9 * RATE] = 0
        them, h = [], H.Hearing(self.tools, {"who": "known"}, (said := []).append, lambda at, pcm: None, [voice(ME, 8, 0.2).astype(np.float32)])
        for i in range(0, len(x), FRAME):
            if i in (5 * RATE // FRAME * FRAME, 9 * RATE // FRAME * FRAME):
                h.playing(i < 6 * RATE)
            h.sound(x[i: i + FRAME].tobytes())
            while said and (e := said.pop(0)):
                them.append(e)
                if e["e"] == "pause":
                    h.settle(e["to"], 0.0)
        self.assertEqual([round(e["from"] / RATE) for e in them if e["e"] == "start"], [1, 12])

    def test_a_calm_room_is_seen_and_not_supposed(self):
        """A television is on when the conversation opens, and the person speaks at once: nothing has shown it yet. The browser silences the room
        during the answer; after it, a low voice is the television, and not that person from the other end of a calm room."""
        x = room(16, (TV, 0, 16, 0.04), (ME, 0.3, 2, 0.4), (ME, 12, 2, 0.4))
        x[round(2.5 * RATE): 9 * RATE] = 0
        for who, voices in (("known", [voice(ME, 8, 0.2).astype(np.float32)]), ("near", [])):
            h, n = H.Hearing(self.tools, {"who": who}, (said := []).append, lambda at, pcm: None, voices), 0
            for i in range(0, len(x), FRAME):
                if i in (3 * RATE // FRAME * FRAME, 9 * RATE // FRAME * FRAME):
                    h.playing(i < 6 * RATE)
                h.sound(x[i: i + FRAME].tobytes())
                while n < len(said):
                    e, n = said[n], n + 1
                    if e["e"] == "pause":
                        h.settle(e["to"], 0.0)
                    elif e["e"] == "end":
                        h.heard(e["from"], e["to"])
            self.assertEqual([round(e["from"] / RATE) for e in said if e["e"] == "start"], [0, 12], who)

    def test_a_silence_that_is_not_even(self):
        """What a browser leaves of a television just after an answer is not speech any more, and not silence either."""
        for loud, starts in ((0.0004, [0, 6]), (0.018, [0])):                # a room's own noise; scraps of a television, up to 30 dB over it
            x = room(9, (ME, 0.3, 1.2, 0.4), (TV, 2.5, 3.4, loud), (ME, 6, 2, 0.05), fan=0.0005)
            self.hear(x, {"who": "known"}, [voice(ME, 8, 0.2).astype(np.float32)])
            self.assertEqual([round(a) for a, _ in self.turns()], starts)

    def test_who_may_take_whose_place(self):
        """Someone 8 dB louder takes the place of a voice that was talking when the microphone opened, with the very words that were refused; not
        of one that began in a calm room."""
        self.hear(room(12, (TV, 0, 4, 0.15), (ME, 7, 2, 0.4)), {"who": "near"})
        self.assertEqual((self.how(), [round(a) for a, _ in self.turns()]), (["first", "louder"], [0, 7]))
        self.hear(room(12, (ME, 2, 3, 0.15), (OTHER, 8, 2, 0.4)), {"who": "near"})
        self.assertEqual((self.how(), [round(a) for a, _ in self.turns()]), (["first"], [2]))

    def test_nothing_is_said_twice(self):
        """The voice that starts is made ready beside the microphone's work, and takes a second or two: its sentence may be over, and
        answered, by then."""
        for wait in (0.5, 2.0, 4.0):
            jobs, n = [], 0
            x = room(16, (ME, 2, 4.4, 0.4), (ME, 12, 1.5, 0.4))              # in one breath: its sample is taken before it ends
            h = H.Hearing(tools(jobs.append), {"who": "near"}, (said := []).append, lambda at, pcm: None)
            since = None
            for i in range(0, len(x), FRAME):
                if jobs and since is None:
                    since = i
                    self.assertNotIn("end", [e["e"] for e in said])
                if jobs and i >= since + wait * RATE:
                    jobs.pop()()
                h.sound(x[i: i + FRAME].tobytes())
                while n < len(said):
                    e, n = said[n], n + 1
                    if e["e"] == "pause":
                        h.settle(e["to"], 0.0)
                    elif e["e"] == "end":
                        h.heard(e["from"], e["to"])
            self.said = said
            self.assertEqual((self.how(), [round(a) for a, _ in self.turns()]), (["first"], [2, 12]), wait)

    def test_a_voice_that_never_stops(self):
        """A film without a silence, from the moment the microphone opens: longer than what is kept of the sound."""
        self.hear(room(80, (ME, 0, 80, 0.4)), {"who": "near"}, pieces=8 * FRAME)
        self.assertEqual([e["why"] for e in self.said if e["e"] == "end"][:1], ["longest"])
        self.hear(room(80, (TV, 0, 80, 0.06), (ME, 40, 2, 0.4)), {"who": "near"}, pieces=8 * FRAME)
        self.assertIn(40, [round(a) for a, _ in self.turns()])

    def test_that_was_me(self):
        """Pressed while they speak again: not a word of it is lost. Once is once."""
        self.hear(room(9, (ME, 2, 2, 0.4), (OTHER, 6, 2, 0.4)), {"who": "near"})
        a, b = self.h.refused
        x, n = room(4, (OTHER, 0.5, 3, 0.4)), len(self.said)
        for i in range(0, len(x), FRAME):
            if i == 60 * FRAME:                              # two seconds later
                self.h.listen()
                making = self.h.making
                self.h.listen()
                self.assertIs(self.h.making, making)         # pressed again: it is being made ready already
            self.h.sound(x[i: i + FRAME].tobytes())
        self.assertIsNone(self.h.refused)
        last = [e for e in self.said[n:] if e["e"] == "pause"][-1]           # what they say now, with what was left of the words refused
        self.assertLessEqual(last["from"], 9.1 * RATE)
        self.assertGreaterEqual(last["from"], b - FRAME)
        self.assertGreaterEqual(last["to"], 12.5 * RATE)
        self.h.listen()                                      # nothing was refused since
        self.assertIsNone(self.h.making)

    def test_whoever_holds_the_button(self):
        x = room(14, (ME, 2, 10, 0.4))
        self.hear(x, {"who": "near", "hold": True}, words=False, tools=tools(prints=strict))
        self.h.commit()
        end = next(e for e in reversed(self.said) if e["e"] == "end")
        self.h.heard(end["from"], end["to"])
        # the second time, the network lets the end of their words through: they are heard from the moment the button was held all the same
        for y in (room(2.5, (OTHER, 0.3, 2, 0.4)), room(4, (OTHER, 0.3, 1.5, 0.4), (ME + 1, 1.8, 2, 0.4))):
            for i in range(0, len(y), FRAME):
                self.h.sound(y[i: i + FRAME].tobytes())
            self.h.commit()
            self.assertEqual(self.how(), ["first"])
            end, x = self.said[-1], np.concatenate([x, y])
            self.assertEqual((end["e"], end["why"], end["to"], "who" in end), ("end", "commit", len(x), False))            # heard, and not judged
            self.assertEqual(end["from"], len(x) - len(y))
            np.testing.assert_array_equal(self.alone[end["from"]: end["to"]], x[end["from"]:])
        self.h.sound(bytes(RATE))                            # held for a moment, without a word
        self.h.commit()
        self.assertEqual(self.said[-1], {"e": "drop", "why": "commit"})

    def test_it_goes_on_with_the_voice_it_followed(self):
        """The companion stopped: this microphone takes the place of the one before, which followed somebody."""
        self.hear(room(8, (OTHER, 1, 2, 0.4), (ME, 5, 2, 0.4)), {"who": "near", "clean": True}, [voice(ME, 4, 0.4).astype(np.float32)])
        self.assertEqual([round(a) for a, _ in self.turns()], [5])
        self.assertEqual((self.how(), self.h.voice.calm), ([], True))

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


class Anything(Room):
    def test_whatever_happens(self):
        """Voices, pieces and orders drawn at random: no turn ends that did not begin, and no sound is told twice."""
        for seed in range(60):
            r = random.Random(seed)
            long, said, hold, jobs = r.uniform(8, 20), [], r.random() < 0.25, []
            for tone, loud in ((ME, 0.4), (OTHER, 0.35), (TV, 0.06)):
                at = r.uniform(0, 4)
                while at < long - 1 and r.random() < 0.9:
                    d = r.uniform(0.3, 5)
                    said.append((tone, at, min(d, long - at), loud * r.uniform(0.5, 1.2)))
                    at += d + r.uniform(0.1, 4)
            t = tools() if hold else tools(jobs.append)      # (let go, the button waits for the voice that is made ready)
            if r.random() < 0.4:
                t.isolator.chunk = session("chunk_open.onnx")
            who = r.choice([("near", []), ("known", [ME]), ("known", [ME, OTHER])])
            events, n, x, i = [], 0, room(long, *said), 0
            h = H.Hearing(t, {"who": who[0], "hold": hold}, events.append, lambda at, pcm: None, [voice(v, 8, 0.2).astype(np.float32) for v in who[1]])
            silence = r.choice([0.0, 0.4, 2.0])
            while i < len(x):
                k = r.choice([512, 512, 512, r.randint(1, 4000), r.randint(4000, 60000)])
                h.sound(x[i: i + k].tobytes())
                i += k
                z = r.random()
                if z < 0.03:
                    h.playing(r.random() < 0.5)
                elif z < 0.04 or hold and z < 0.08:
                    h.commit()
                elif z < 0.05:
                    h.forget()
                elif z < 0.06:
                    h.listen()
                while n < len(events):
                    e, n = events[n], n + 1
                    if e["e"] == "pause" and not (len(events) > n and events[n].get("mine") is False):
                        h.settle(e["to"], silence)
                    elif e["e"] == "end":
                        h.heard(e["from"], e["to"])
                if jobs and r.random() < 0.04:
                    jobs.pop(0)()
            open_, told = False, 0
            for j, e in enumerate(events):
                if e["e"] == "start":
                    open_ = True
                elif e["e"] in ("pause", "resume", "end"):
                    self.assertTrue(open_, (seed, e))
                if e["e"] == "end":
                    open_ = e["why"] == "other"
                    if not (e.get("who") and not events[j + 1]["mine"]):     # (someone else's: it is not told)
                        self.assertGreaterEqual(e["from"], told - 0.3 * RATE, (seed, e))
                        told = e["to"]


class Rules(unittest.TestCase):
    def test_one_name_one_thing(self):
        """A microphone's settings come in one object: the turns', the filter's, and the button held down."""
        names = [*H.Timing.__dataclass_fields__, *H.Who.__dataclass_fields__, "hold", "who", "clean"]
        self.assertEqual(len(names), len(set(names)))

    def test_judged(self):
        def mine(like, seconds=2.0, under=0.0, taken=0.0, above=40.0, sure=1.0, here=0.0, quiet=False, others=True):
            return H.judged(like, seconds, under, taken, above, sure, here, quiet, others)
        self.assertTrue(mine(0.25))                                          # recorded another day: its first words here
        self.assertFalse(mine(0.15))
        self.assertFalse(mine(0.40, here=12))                                # heard for long here: someone else is told from it
        self.assertTrue(mine(0.43, here=12))
        self.assertTrue(mine(0.25, here=12, taken=5, above=3))               # but not when a television covered it
        self.assertFalse(mine(0.25, here=12, taken=5))                       # in a quiet room, the network took away a voice
        self.assertFalse(mine(0.25, taken=13))                               # and one that was almost all taken away is the television
        self.assertTrue(mine(0.10, sure=0.25, here=2))                       # a voice little known refuses less
        self.assertTrue(mine(0.10, seconds=0.3, here=12))                    # and so does a word alone
        self.assertFalse(mine(0.02, seconds=0.3, sure=0.1))                  # but a sneeze is like nobody
        self.assertTrue(mine(-0.10, sure=0))                                 # of a sample with a television in it, nothing is sure
        self.assertFalse(mine(0.35, under=10))                               # one much quieter than it must be it for sure
        self.assertFalse(mine(0.15, seconds=0.3, under=10))
        self.assertTrue(mine(0.46, under=30, taken=20))
        self.assertTrue(mine(0.30, seconds=0.3, under=14, here=12, quiet=True))      # the end of a sentence, in a calm room, may be that quiet
        self.assertFalse(mine(0.40, taken=30, quiet=True))                   # what the network takes away there is someone else
        self.assertTrue(mine(0.36, taken=30, sure=0.25, here=2, quiet=True))   # or a voice it hardly knows
        self.assertTrue(mine(0.25, taken=30, above=8, quiet=True, others=False))        # or the noise of a fan
        self.assertFalse(mine(0.05, taken=30, above=8, quiet=True, others=False))
        self.assertFalse(mine(0.30, taken=28, above=-5, quiet=True))         # not where a television has just been heard
        self.assertFalse(mine(0.40, under=20, quiet=True))                   # a television that comes on
        self.assertTrue(mine(0.40, under=20, quiet=True, others=False))      # or that voice, from the other end of the room
        self.assertTrue(mine(0.40, under=18, taken=30, quiet=True, others=False))       # which the network takes away from there
        self.assertFalse(mine(0.25, under=18, taken=30, quiet=True, others=False))

    def test_nearest(self):
        x = np.concatenate([voice(TV, 3.2, 0.06), voice(ME, 1.6, 0.4) + voice(TV, 1.6, 0.06)])
        n = len(x) // FRAME
        d = np.array([H.db(x[i * FRAME: (i + 1) * FRAME]) for i in range(n)])
        y = H.nearest(x, d)
        self.assertTrue(1.3 <= len(y) / RATE <= 2.0, len(y) / RATE)
        self.assertGreater(len(H.nearest(voice(ME, 3.2, 0.4), d * 0 - 20)) / RATE, 3.1)

    def test_kept(self):
        k = H.Kept()
        for i in range(80):
            k.add(np.full(RATE, i, dtype=np.float32))
        self.assertEqual(k.end, 80 * RATE)
        self.assertEqual(set(k.cut(79 * RATE, 81 * RATE)), {79.0})
        self.assertEqual(len(k.cut(0, RATE)), 0)                             # gone
        self.assertLessEqual(len(k.x), (H.KEPT_S + 2) * RATE)
        for _ in range(40):
            k.add(np.zeros(RATE, dtype=np.float32), all_of_it=True)          # what a new voice is looked for in
        self.assertGreater(len(k.x), 100 * RATE)
        k.add(np.zeros(1, dtype=np.float32))
        self.assertEqual(len(k.x), H.KEPT_S * RATE)


if __name__ == "__main__":
    unittest.main()
