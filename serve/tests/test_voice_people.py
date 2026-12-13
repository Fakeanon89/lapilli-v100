"""(Lapilli, v0.14, the voice) The voices recorded on this machine: kept, heard again, removed; what is refused; and a conversation that
listens to them, or to the voice that starts it, through this server's own HTTP. Voices are tones here (voice_room.py)."""
import base64
import json
import tempfile
import time
import unittest
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np

from serve.tests import test_voice_session as S
from serve.tests.voice_fakes import SMALL_EAR, sound
from serve.tests.voice_room import ME, OTHER, RATE, TV, room, voice
from serve.voice_people import MOST, People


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

    def post(self, path, **body):
        r = Request(f"http://127.0.0.1:{self.port}/api/voice{path}", json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urlopen(r, timeout=20) as x:
            return x.read()

    def record(self, tone=ME, name="Zoé"):
        return json.loads(self.post("/people", name=name, sound=base64.b64encode(samples(voice(tone, 8, 0.2))).decode()))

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
        c.hear(room(5, (ME, 1, 2, 0.16)).tobytes())
        c.until("heard")
        end = time.monotonic() + 10                                          # the filter learns the voice beside the microphone's work
        while "voice" not in c.kinds() and time.monotonic() < end:
            c.hear(sound(0.064))
            time.sleep(0.02)
            c.tell("played", id=0, s=0)                                      # (refused: an answer to read)
            c.next()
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

    def test_a_room_where_others_talk(self):
        """Nobody has recorded a voice, and someone else's turns are refused again and again: the page says what to do, once."""
        c = self.client()
        s = next(iter(self.voice.sessions))
        c.hear(room(4, (ME, 0.5, 2.4, 0.16)).tobytes())
        c.until("heard")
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
