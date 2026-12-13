"""(Lapilli, v0.14, the voice) The voices recorded on this machine: kept, heard again, removed; what is refused; and a conversation that
listens to them, or to the voice that starts it, through this server's own HTTP. Voices are tones here (voice_room.py)."""
import base64
import json
import socket
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np

from serve.tests import test_voice_session as S
from serve.tests.voice_fakes import SMALL_EAR, sound
from serve.tests.voice_room import ME, OTHER, RATE, TV, room, voice
from serve.util.websocket import BACK
from serve.voice_companions import Detectors, Microphone
from serve.voice_people import MOST, People
from serve.voice_session import LEAD_S


def samples(x):
    return np.clip(np.round(np.asarray(x) * 32768), -32768, 32767).astype("<i2").tobytes()


class Kept(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.people = People(Path(d.name) / "people")

    def refused(self, code, *a):
        with self.assertRaises(ValueError) as e:
            self.people.add(*a)
        self.assertEqual(e.exception.args[1], code)

    def test_a_voice(self):
        self.assertEqual(self.people.all(), [])
        quiet = np.zeros(2 * RATE)
        got = self.people.add(" Zoé ", samples(np.concatenate([quiet, voice(ME, 8, 0.2), quiet])))
        self.assertEqual(self.people.all(), [got])
        self.assertEqual(got["name"], "Zoé")
        self.assertAlmostEqual(got["s"], 8.4, delta=0.2)                     # the silences around it are left out
        self.assertAlmostEqual(len(self.people.pcm(got["id"])) / 2 / RATE, got["s"], delta=0.1)
        self.assertEqual(self.people.wav(got["id"])[:4], b"RIFF")
        second = self.people.add("Max", samples(voice(TV, 8, 0.2)))
        self.assertEqual([p["name"] for p in self.people.all()], ["Zoé", "Max"])
        self.people.remove(got["id"])
        self.assertEqual(self.people.all(), [second])
        self.assertEqual(sorted(f.suffix for f in self.people.folder.iterdir()), [".json", ".wav"])
        with self.assertRaises(ValueError):
            self.people.remove(got["id"])

    def test_what_is_refused(self):
        good = samples(voice(ME, 8, 0.2))
        for name in ("", "  ", "x" * 41, None, "a\nb"):
            self.refused("name", name, good)
        self.refused("quiet", "Zoé", samples(voice(ME, 8, 0.001)))
        self.refused("quiet", "Zoé", b"")
        self.refused("short", "Zoé", samples(np.concatenate([voice(ME, 3, 0.2), np.zeros(9 * RATE)])))
        for _ in range(MOST):
            self.people.add("Zoé", good)
        self.refused("many", "Zoé", good)

    def test_only_its_own_files(self):
        (self.people.folder).mkdir()
        (self.people.folder / "notes.wav").write_bytes(b"RIFF")
        (self.people.folder.parent / "secret.wav").write_bytes(b"RIFF")
        for ident in ("notes", "../secret", "", None, 12, "0123456789abcdef"):
            for f in (self.people.wav, self.people.pcm, self.people.remove):
                with self.assertRaises(ValueError):
                    f(ident)
        self.assertEqual(self.people.all(), [])

    def test_nothing_is_left_of_what_fails(self):
        good = samples(voice(ME, 8, 0.2))
        self.refused("name", "\ud800", good)                                 # half a character: no file can hold it
        with mock.patch("serve.voice_people.os.replace", side_effect=OSError("the disk is full")), self.assertRaises(OSError):
            self.people.add("Zoé", good)
        self.assertEqual(list(self.people.folder.iterdir()), [])

    def test_a_knock_on_the_desk(self):
        x = voice(ME, 8, 0.02)
        x[: RATE // 20] = 0.99
        self.assertAlmostEqual(self.people.add("Zoé", samples(x))["s"], 8.0, delta=0.4)

    def test_a_name_that_is_lost(self):
        got = self.people.add("Zoé", samples(voice(ME, 8, 0.2)))
        (self.people.folder / f"{got['id']}.json").write_text("{", encoding="utf-8")
        self.assertEqual([(p["id"], p["name"]) for p in self.people.all()], [(got["id"], "")])


class Filtered(S.Case):
    """A server with the filter's files, and conversations in rooms where others talk."""

    def here(self):
        return SMALL_EAR | {"filter"}

    def setUp(self):
        super().setUp()
        folder = self.voice.folder / "filter/voxlock-v2"
        folder.mkdir(parents=True)
        for f in ("enroll.onnx", "chunk_int8.onnx", "campplus-zh-en.onnx"):
            (folder / f).write_bytes(b"x")
        hear = self.voice.hear                               # a sentence: the sample of a voice is words
        self.voice.hear = lambda *a, **kw: (h := hear(*a, **kw)) | ({"text": f"Voilà. {h['text']}"} if h["text"] else {})

    def post(self, path, **body):
        r = Request(f"http://127.0.0.1:{self.port}/api/voice{path}", json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urlopen(r, timeout=20) as x:
            return x.read()

    def record(self, tone=ME, name="Zoé"):
        return json.loads(self.post("/people", name=name, sound=base64.b64encode(samples(voice(tone, 8, 0.2))).decode()))

    def learned(self, c):
        """The first words of a conversation, and the filter has learned their voice, beside the microphone's work."""
        c.hear(room(5, (ME, 1, 2.4, 0.16)).tobytes())
        c.until("heard")
        end = time.monotonic() + 10
        while "voice" not in c.kinds() and time.monotonic() < end:
            c.hear(sound(0.064))
            time.sleep(0.02)
            c.tell("played", id=0, s=0)                                      # (refused: an answer to read)
            c.next()

    def until(self, happened, seconds=10):
        end = time.monotonic() + seconds
        while not happened():
            self.assertLess(time.monotonic(), end)
            time.sleep(0.01)

    def heard(self, c):
        return [m["seconds"] for m in c.got if isinstance(m, dict) and m["type"] == "heard" and m["text"]]

    def test_recorded_from_the_page(self):
        with self.assertRaises(HTTPError) as e:
            self.post("", who="known")                                       # no voice is recorded yet
        self.assertEqual(e.exception.code, 400)
        s = self.record()
        self.assertEqual((s["settings"]["who"], [p["name"] for p in s["people"]]), ("known", ["Zoé"]))
        ident = s["people"][0]["id"]
        self.assertEqual(self.post("/people/sound", id=ident)[:4], b"RIFF")
        for path, body in (("/people", {"name": "Zoé", "sound": "?"}), ("/people", {"name": "Zoé", "sound": ""}), ("/people", {"name": 3, "sound": "AAAA"}),
                           ("/people/sound", {"id": "../x"}), ("/people/remove", {"id": "00000000"})):
            with self.assertRaises(HTTPError) as e:
                self.post(path, **body)
            self.assertEqual(e.exception.code, 400, path)
        s = json.loads(self.post("/people/remove", id=ident))
        self.assertEqual((s["settings"]["who"], s["people"]), ("near", []))  # with nobody left, the voice that starts

    def test_only_the_voice_recorded(self):
        self.record()
        c = self.client()
        self.assertEqual(c.ready["who"], "known")
        # a television from the start to the end, and eight seconds of it before a word is said to the model
        c.hear(room(14, (TV, 0, 14, 0.04), (ME, 8, 2, 0.16)).tobytes())
        h = c.until("heard")
        self.assertAlmostEqual(h["seconds"], 2.5, delta=0.2)                 # and the words alone
        self.assertEqual(c.kinds(), ["ready", "speech", "turn", "heard"])

    def test_the_voice_that_starts(self):
        c = self.client()
        self.assertEqual(c.ready["who"], "near")
        self.learned(c)
        c.hear(room(6, (OTHER, 0.5, 2, 0.16), (ME, 4, 1.4, 0.16)).tobytes())
        c.until("heard")
        self.assertEqual(len(self.heard(c)), 2)
        self.assertEqual([m["how"] for m in c.got if isinstance(m, dict) and m["type"] == "voice"], ["first"])
        self.assertAlmostEqual(self.heard(c)[1], 2.0, delta=0.2)             # not a word of the other

    def test_everyone(self):
        self.voice.change({"who": "all"})
        c = self.client()
        self.assertEqual(c.ready["who"], "")
        c.hear(room(5, (OTHER, 1, 2, 0.16)).tobytes())
        c.until("heard")
        self.assertEqual(len(self.heard(c)), 1)

    def test_another_voice_as_near_is_said_and_may_be_listened_to(self):
        self.record(tone=ME)
        c = self.client()
        s = next(iter(self.voice.sessions))
        c.hear(room(4, (ME, 0.5, 2, 0.16)).tobytes())
        c.until("heard")
        # the network lets through a tone beside its own, whose print is not the same
        wait, answer = s._event, {"mine": False, "under": 1.0}
        s.mic.on_event = lambda e: wait({**e, **answer} if e["e"] == "who" else e)
        c.hear(room(4, (ME, 0.5, 2, 0.16)).tobytes())
        c.until("other")
        self.assertEqual(c.kinds()[-2:], ["silence", "other"])
        self.assertEqual(len(self.heard(c)), 1)
        s.mic.on_event = wait
        c.tell("listen")                                                     # « that was me »: its words are heard after all
        c.until("heard")
        self.assertEqual(len(self.heard(c)), 2)
        answer["under"] = 15.0                                               # a television is not worth a word
        s.mic.on_event = lambda e: wait({**e, **answer} if e["e"] == "who" else e)
        c.hear(room(4, (ME, 0.5, 2, 0.16)).tobytes())
        c.until("silence")
        s.mic.on_event = wait
        c.hear(room(4, (ME, 0.5, 2, 0.16)).tobytes())
        c.until("heard")
        self.assertEqual(c.kinds().count("other"), 1)

    def test_a_filter_that_does_not_load(self):
        """A file that is damaged, a memory that is full: its detectors stop as soon as it is wanted. It is left out, which is said."""
        (self.voice.folder / "filter/voxlock-v2/enroll.onnx").unlink()
        starts, start = [], Detectors.start
        p = mock.patch.object(Detectors, "start", lambda d, *x: starts.append(1) or start(d, *x))
        p.start()
        self.addCleanup(p.stop)
        c = self.client()
        self.assertEqual(c.ready["who"], "near")
        c.hear(room(1, (ME, 0.2, 0.5, 0.16)).tobytes())
        m = c.until("voice")
        self.assertEqual((m["how"], m["who"], len(starts)), ("failed", "", 3))
        c.hear(room(5, (TV, 1, 2, 0.16)).tobytes())
        self.assertTrue(c.until("heard")["text"])                            # and everyone is heard
        self.assertEqual((self.voice.state()["who_off"], self.voice.listened()), ("failed", ("", [])))
        self.assertEqual(self.client().ready["who"], "")                     # the next conversation does not stop them again
        (self.voice.folder / "filter/voxlock-v2/enroll.onnx").write_bytes(b"x")
        self.assertEqual(self.voice.change({"who": "near"})["who_off"], "")  # asked for: it is tried again
        self.assertEqual(c.until("voice")["who"], "near")

    def test_a_filter_that_stops_them_as_the_microphone_opens(self):
        """A quick machine: they are gone before the microphone is asked of them. The conversation begins all the same."""
        opened, microphone = [], Detectors.microphone

        def stops(d, *x, **want):
            opened.append(want.get("who", ""))
            if want.get("who"):
                d.proc.kill()
                raise d._died()
            return microphone(d, *x, **want)
        with mock.patch.object(Detectors, "microphone", stops):
            c = self.client()
            self.assertEqual((c.ready["who"], c.until("voice")["how"], opened), ("", "failed", ["near", "near", ""]))
            c.hear(room(5, (TV, 1, 2, 0.16)).tobytes())
            self.assertTrue(c.until("heard")["text"])
            opened.clear()
            self.voice.change({"who": "near"})                               # asked for during the conversation
            self.assertEqual((c.until("voice")["how"], opened), ("failed", ["near", "near", ""]))

    def test_a_cough_is_no_sample(self):
        """« Ah ah ah ! » says the ear: not a voice to listen to from then on."""
        hear, texts = self.voice.hear, iter(("Ah ah ah !", "Quelle heure est-il ?"))
        self.voice.hear = lambda pcm, *a, **kw: {**hear(pcm, *a, **kw), "text": next(texts)}
        c = self.client()
        s, given = next(iter(self.voice.sessions)), []
        s.mic.heard = lambda a, b: given.append(round((b - a) / RATE, 1))
        for length in (2, 1.4):
            c.hear(room(5, (ME, 1, length, 0.16)).tobytes())
            c.until("heard")
        c.tell("played", id=0, s=0)                                          # (refused: an answer to read)
        c.until("error")
        self.assertEqual([round(s) for s in given], [2])                     # the second one, « Quelle heure est-il ? »

    def test_detectors_that_stop_for_good(self):
        start = Detectors.start

        def stillborn(d, *x):
            start(d, *x)
            threading.Timer(0.2, d.proc.kill).start()
        with mock.patch.object(Detectors, "start", stillborn):
            c = self.client()
            e = c.until("error")
            self.assertEqual((e["what"], c.until("bye")["why"]), ("listen", "listen"))

    def test_it_still_follows_the_same_voice_when_the_detectors_stop(self):
        c = self.client()
        self.learned(c)
        self.voice.detectors.proc.kill()
        c.until("silence")
        c.hear(room(5, (OTHER, 1, 2, 0.16)).tobytes())                       # someone else speaks first
        c.hear(room(5, (ME, 1, 1.4, 0.16)).tobytes())
        c.until("heard")
        self.assertEqual([round(s, 1) for s in self.heard(c)][1:], [2.0])
        self.assertEqual(c.kinds().count("voice"), 1)

    def cut(self, c):
        """The client's link breaks: nothing says goodbye."""
        c.ws.sock.shutdown(socket.SHUT_RDWR)
        self.until(lambda: c.ready["talk"] not in [s.name for s in self.voice.sessions])

    def goes_on(self, after, same):
        """Another link: someone else speaks first, then the person."""
        c = self.client(after=after)
        self.assertEqual((c.ready["who"], c.ready["same"]), ("near", same))
        c.hear(room(5, (OTHER, 1, 2, 0.16)).tobytes(), room(5, (ME, 1, 1.4, 0.16)).tobytes())
        c.until("heard")
        self.assertEqual(round(self.heard(c)[0], 1), 2.0 if same else 2.6)   # the person's words, or the other's
        return c

    def test_a_link_that_broke(self):
        c = self.client()
        self.assertFalse(c.ready["same"])
        self.learned(c)
        c.hear(room(5, (ME, 1, 2.4, 0.16)).tobytes())                        # a turn teaches more of it
        c.until("heard")
        self.cut(c)
        self.assertEqual(sorted(self.voice._cut[c.ready["talk"]][1][2]), ["here", "level", "print", "weight"])
        name = c.ready["talk"]
        again = self.goes_on(name, True)
        self.assertEqual(again.ready["talk"], name)                          # the same conversation
        other = self.goes_on(name, True)                                     # the link broke again, before the client had heard of it
        self.assertEqual([s.name for s in self.voice.sessions], [name])
        self.cut(other)
        self.goes_on(name, True)

    def test_a_dead_link_that_this_server_has_not_noticed(self):
        c = self.client()
        self.learned(c)
        others = [self.client() for _ in range(3)]                           # as many as there may be
        d = self.client(after=c.ready["talk"])
        self.assertTrue(d.ready["same"])
        self.assertEqual(len(self.voice.sessions), 4)
        self.assertEqual(c.until("closed")["type"], "closed")
        self.until(lambda: len(self.voice.detectors.mics) == 4)              # and it left the detectors
        self.assertEqual(self.voice._cut, {})
        for x in (d, *others):
            x.hear(room(3, (ME, 0.5, 1.4, 0.16)).tobytes())
            x.until("heard")

    def test_the_voice_of_one_who_left_is_not_kept(self):
        for leave, kept in ((lambda c: c.ws.close(1000), False), (lambda c: c.ws.close(BACK), True), (lambda c: c.ws.sock.close(), True)):
            c = self.client()
            self.learned(c)
            leave(c)
            c.ws.rfile.close()
            self.until(lambda: not self.voice.sessions)
            self.assertEqual(c.ready["talk"] in self.voice._cut, kept)
        with mock.patch("serve.voice.BACK_S", 0.0):
            self.goes_on(c.ready["talk"], False)                             # too late
        self.assertEqual(self.voice._cut, {})

    def test_after_what_never_was(self):
        for after in ("", "x", 3, [], {}, None, True):
            c = self.client(after=after)
            self.assertFalse(c.ready["same"], after)
            self.cut(c)
        self.assertEqual(self.voice._cut, {})                                # nobody was followed: nothing to keep

    def test_changed_during_a_conversation(self):
        """Who it listens to is changed on the page, where the conversation goes on: from the next sentence."""
        c = self.client()
        self.learned(c)
        self.record(tone=OTHER)
        m = c.until("voice")
        self.assertEqual((m["how"], m["who"]), ("set", "known"))
        c.hear(room(5, (ME, 1, 2, 0.16)).tobytes())                          # no more the one that started
        c.hear(room(5, (OTHER, 1, 1.4, 0.16)).tobytes())
        c.until("heard")
        self.assertEqual([round(s, 1) for s in self.heard(c)][1:], [2.0])
        self.voice.change({"who": "all"})
        self.assertEqual(c.until("voice")["who"], "")
        c.hear(room(5, (TV, 1, 1.4, 0.16)).tobytes())
        c.until("heard")
        self.assertEqual(len(self.heard(c)), 3)
        self.voice.change({"who": "near"})                                   # the voice that starts now, not the one it followed before
        self.assertEqual(c.until("voice")["who"], "near")
        c.hear(room(5, (OTHER, 1, 2, 0.16)).tobytes())
        self.assertEqual(round(c.until("heard")["seconds"], 1), 2.6)

    def test_changed_while_the_voice_speaks(self):
        """The new microphone is told that the voice is heard: it takes more to interrupt it."""
        told, playing = [], Microphone.playing
        with mock.patch.object(Microphone, "playing", lambda m, on: told.append((m.ident, on)) or playing(m, on)):
            c = self.client()
            c.tell("playing", on=True)
            self.until(lambda: told)
            self.voice.change({"who": "all"})
            c.until("voice")
            c.tell("playing", on=False)
            self.until(lambda: len(told) > 2)
        (a, first), (b, second), (d, last) = told
        self.assertEqual((first, second, last, a != b, b == d), (True, True, False, True, True))

    def test_files_removed_during_a_conversation(self):
        """Stopped because the page asked for it: the filter is not to blame, and the conversation goes on."""
        c = self.client()
        for _ in range(3):
            self.voice.stop()                                # what the removal of any item begins with
            c.until("silence")
        self.assertEqual(self.voice.state()["who_off"], "")

        def remove(key):
            time.sleep(0.5)                                  # files take a moment: the conversation starts its detectors again after that
            self.voice.here.discard(key)
        self.voice.installer.remove = remove
        self.voice.remove("filter")
        m = c.until("voice")
        self.assertEqual((m["how"], m["who"], self.voice.state()["who_off"]), ("set", "", ""))
        c.hear(room(5, (TV, 1, 1.4, 0.16)).tobytes())
        self.assertTrue(c.until("heard")["text"])

    def test_set_when_the_server_was_started(self):
        self.voice.cfg.fixed["who"] = "known"
        self.assertEqual(self.voice.listened(), ("near", []))                # nobody is recorded yet: the voice that starts
        s = self.record()
        self.assertEqual((s["settings"]["who"], self.voice.listened()[0]), ("known", "known"))
        s = json.loads(self.post("/people/remove", id=s["people"][0]["id"]))
        self.assertEqual((s["settings"]["who"], s["people"]), ("known", []))
        self.voice.cfg.fixed["who"] = "all"
        s = self.record()
        self.assertEqual((s["settings"]["who"], len(s["people"]), self.voice.listened()), ("all", 1, ("", [])))

    def test_a_client_faster_than_time(self):
        """No microphone gives more than a second of sound a second: past a minute ahead, it is not heard, which is said once; and it can
        leave."""
        c = self.client()
        s = next(iter(self.voice.sessions))

        def flood():
            try:
                c.hear(bytes(300 * 32000))
            except OSError:                                  # the test is over
                pass
        threading.Thread(target=flood, daemon=True).start()
        other = self.client()
        other.hear(room(5, (ME, 1, 2, 0.16)).tobytes())
        self.assertTrue(other.until("heard")["text"])
        self.assertEqual(c.until("error")["code"], "fast")
        c.tell("played", id=0, s=0)                                          # (refused: an answer to read)
        self.assertEqual(c.until("error")["code"], "")
        self.assertLess(s.given / RATE, LEAD_S + 10)
        c.ws.sock.shutdown(socket.SHUT_RDWR)                                 # without a word
        self.until(lambda: s not in self.voice.sessions, 5)

    def test_a_processor_too_slow(self):
        """Said at each conversation, it would tire anyone: after two in a row, the filter nobody asked for is left out."""
        for n in (1, 2):
            c = self.client()
            self.assertEqual(c.ready["who"], "near")
            next(iter(self.voice.sessions))._event({"e": "voice", "how": "slow"})
            self.assertEqual(c.until("voice")["how"], "slow")
            c.close()
            while self.voice.sessions:
                time.sleep(0.01)
            self.assertEqual((self.voice.slow, self.voice.state()["who_off"]), (n, "slow" if n == 2 else ""))
        c = self.client()
        self.assertEqual(c.ready["who"], "")
        c.close()
        self.record()                                                        # asked for: it is tried again
        self.assertEqual((self.voice.slow, self.voice.listened()[0]), (0, "known"))
        self.voice.too_slow(), self.voice.too_slow()
        self.assertEqual(self.voice.listened()[0], "known")
        self.assertEqual(self.voice.change({"who": "near"})["who_off"], "")
        self.assertEqual(self.voice.listened()[0], "near")

    def test_a_room_where_others_talk(self):
        """Nobody has recorded a voice, and someone else's turns are refused again and again: the page says what to do, once."""
        c = self.client()
        s = next(iter(self.voice.sessions))
        self.learned(c)
        wait = s._event
        s.mic.on_event = lambda e: wait({**e, "mine": False, "under": 15.0} if e["e"] == "who" else e)
        for _ in range(5):
            c.hear(room(3, (ME, 0.5, 1.4, 0.16)).tobytes())
            c.until("silence")
        c.tell("played", id=0, s=0)                                          # (refused: an answer to read)
        c.until("error")
        kinds = c.kinds()
        self.assertEqual((kinds.count("crowd"), kinds.count("silence"), len(self.heard(c))), (1, 5, 1))
        self.assertEqual([k for k in kinds if k in ("silence", "crowd")][:4], ["silence", "silence", "silence", "crowd"])
        self.assertIs(next(m for m in c.got if isinstance(m, dict) and m["type"] == "crowd")["recorded"], False)

    def test_a_room_where_others_talk_and_a_voice_is_recorded(self):
        """Then there is nothing to record: the page offers to listen to that voice alone."""
        self.record()
        self.voice.change({"who": "near"})
        c = self.client()
        s = next(iter(self.voice.sessions))
        for n in range(3):
            s.verdicts[n + 1] = {"mine": False, "under": 15.0}
            self.assertFalse(s._mine({"e": "pause", "from": 0, "to": n + 1, "who": True}, None, None))
        self.assertIs(c.until("crowd")["recorded"], True)
        c.close()
        self.voice.cfg.fixed["who"] = "near"                                 # set when the server was started: the page can change nothing
        c = self.client()
        s = next(x for x in self.voice.sessions if not x.over.is_set())
        for n in range(3):
            s.verdicts[n + 1] = {"mine": False, "under": 15.0}
            self.assertFalse(s._mine({"e": "pause", "from": 0, "to": n + 1, "who": True}, None, None))
        c.tell("played", id=0, s=0)
        c.until("error")
        self.assertNotIn("crowd", c.kinds())

    def test_a_voice_followed_while_the_models_own_comes_back(self):
        """Over loudspeakers, the turn under way is the model's voice and is forgotten: not what is said meanwhile of who is listened to."""
        c = self.client()
        s = next(iter(self.voice.sessions))
        s._is_echo = lambda: True
        c.hear(room(2, (ME, 0, 2, 0.16)).tobytes())
        while s.given < 1.9 * RATE:                                          # it has arrived
            time.sleep(0.01)
        for e in ({"e": "start", "from": 0}, {"e": "voice", "how": "first", "from": 0, "to": 16000, "clean": True}, {"e": "pause", "from": 0, "to": 16000, "p": 1.0}):
            s.events.put(e)
        self.assertEqual(c.until("voice")["how"], "first")
        self.assertTrue(s.sample and s.clean)
        self.assertNotIn("heard", c.kinds())

    def test_what_someone_else_adds_to_a_sentence_is_left_out(self):
        self.record()
        hear = self.voice.hear
        self.voice.hear = lambda pcm, *a, **kw: {**hear(pcm, *a, **kw), "text": " ".join(f"mot{i}" for i in range(round(len(pcm) / 32000)))}
        c = self.client()
        # left in the air (it ends high), then a tone beside its own, which the network lets through and whose print is not the same
        c.hear(room(9, (ME, 0.5, 2, 0.3), (ME + 1, 3.2, 3, 0.3)).tobytes())
        h = c.until("heard")
        self.assertEqual(h["text"], "mot0 mot1 mot2")
        self.assertAlmostEqual(h["seconds"], 2.5, delta=0.2)
        self.assertEqual(c.kinds(), ["ready", "speech", "speech", "silence", "other", "turn", "heard"])
        c.tell("listen")                                                     # « that was me »: the rest
        self.assertEqual(c.until("heard")["text"], "mot3 mot4 mot5")

    def test_push_to_talk(self):
        self.record()
        c = self.client(hold=True)
        c.hear(room(3, (TV, 0, 3, 0.04), (ME, 1, 2, 0.16)).tobytes())
        c.tell("commit")
        self.assertTrue(c.until("heard")["text"])

    def test_the_filter_comes_while_the_server_runs(self):
        self.voice.here.discard("filter")
        self.assertEqual(self.voice.listened(), ("", []))
        c = self.client()
        self.assertEqual(c.ready["who"], "")
        self.assertFalse(self.voice.detectors.filters)
        c.close()
        while self.voice.sessions:
            pass
        self.voice.here.add("filter")
        c = self.client()
        self.assertEqual(c.ready["who"], "near")
        self.assertTrue(self.voice.detectors.filters)


if __name__ == "__main__":
    unittest.main()
