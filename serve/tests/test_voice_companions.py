"""(Lapilli, v0.14, the voice) The companions as processes: started, ready, used, stopped, and what is said when one dies. The
programs are stand-ins that answer what the real ones answered (fixtures/voice); the listening companion is the real one, with a
stand-in for its ONNX packages."""
import contextlib
import io
import os
import socket
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from serve import voice_companions as K

HERE = Path(__file__).parent / "fixtures" / "voice"
PACKAGES = str(HERE / "packages")


def sound(seconds, level=0):
    return np.full(round(seconds * 16000), level, dtype="<i2").tobytes()


class Case(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)      # Windows: a companion just stopped holds its log a moment more
        self.addCleanup(d.cleanup)
        self.dir = Path(d.name)

    def started(self, p, *args, **kw):
        self.addCleanup(p.stop)
        p.start(*args, **kw)
        return p


class Listening(Case):
    def own(self):
        for f in ("vad.onnx", "turn.onnx"):
            (self.dir / f).write_bytes(b"x")
        # numpy comes from this interpreter's own packages here; a user's machine has it in the runtime's
        env = mock.patch.object(K, "clean_env", lambda **more: {**os.environ, **more})
        env.start()
        self.addCleanup(env.stop)

    def detectors(self):
        self.own()
        return K.Detectors(sys.executable, PACKAGES, str(self.dir / "vad.onnx"), str(self.dir / "turn.onnx"), self.dir / "l.log")

    def wait(self, ok, seconds=5.0):
        end = time.monotonic() + seconds
        while not ok():
            self.assertLess(time.monotonic(), end, (self.dir / "l.log").read_text())
            time.sleep(0.01)

    def test_two_microphones(self):
        li = self.started(self.detectors())
        self.assertEqual(li.about["onnxruntime"], "0.0-fake")
        a, b = [], []
        ma, mb = li.microphone(a.append), li.microphone(b.append, patience=0.5)
        ma.sound(sound(0.5) + sound(1.0, 5000) + sound(0.5))
        mb.sound(sound(1.0, 5000) + sound(0.3, 9000) + sound(1.0))          # left in the air: its patience ends it
        self.wait(lambda: len(a) == 2 and b and b[-1]["e"] == "end")
        ma.settle(a[-1]["to"] + 1, 0.0)                                     # another pause: nothing
        ma.settle(a[-1]["to"], 0.0)                                         # this one is the end of a sentence
        self.wait(lambda: a[-1]["e"] == "end")
        self.assertEqual([e["e"] for e in a], ["start", "pause", "end"])
        self.assertEqual((a[-1]["why"], a[-1]["p"]), ("over", 0.97))
        self.assertEqual((b[-1]["why"], b[-1]["p"]), ("patience", 0.05))
        self.assertEqual(b[-1]["from"], 0)
        ma.close()
        n = len(a)
        ma.sound(sound(1.0, 5000) + sound(1.0))                             # closed: nothing more comes
        mb.sound(sound(1.0, 5000) + sound(1.0))
        self.wait(lambda: b.count(b[-1]) and [e["e"] for e in b].count("end") == 2)
        self.assertEqual(len(a), n)

    def test_push_to_talk(self):
        li = self.started(self.detectors())
        ev = []
        m = li.microphone(ev.append, hold=True)
        m.sound(sound(0.5, 5000) + sound(3.0) + sound(0.5, 5000))
        m.commit()
        self.wait(lambda: ev and ev[-1]["e"] == "end")
        self.assertEqual([e["e"] for e in ev], ["start", "end"])
        self.assertEqual(ev[-1]["why"], "commit")

    def test_it_dies(self):
        li = self.started(self.detectors())
        ev = []
        m = li.microphone(ev.append)
        li.proc.kill()
        self.wait(lambda: ev)
        self.assertEqual(ev, [{"e": "lost", "asked": False}])
        with self.assertRaisesRegex(K.CompanionError, "stopped"):
            for _ in range(50):                                             # the pipe may take one more write
                m.sound(sound(0.1))
                time.sleep(0.01)

    def test_it_cannot_start(self):
        li = self.detectors()
        os.unlink(self.dir / "vad.onnx")
        with self.assertRaisesRegex(K.CompanionError, r"stopped \(exit code 1\)"):
            li.start()
        self.assertIn("vad.onnx", (self.dir / "l.log").read_text())
        li.stop()
        li.args[0] = str(self.dir / "no-such-python")
        with self.assertRaisesRegex(K.CompanionError, "could not start"):
            li.start()


class Speech(Case):
    """speech.cpp's worker: an ear, or Qwen3-TTS's voices."""

    def speech(self, folder="ears", program=None, **env):
        e = mock.patch.dict(os.environ, env)
        e.start()
        self.addCleanup(e.stop)
        (self.dir / folder).mkdir(exist_ok=True)
        (self.dir / folder / "model-Q8_0.gguf").write_bytes(b"x")
        return K.Speech(program or [sys.executable, str(HERE / "fake_speech.py")], str(self.dir / folder / "model-Q8_0.gguf"), self.dir / "s.log", "the ear")

    def log(self):
        return (self.dir / "s.log").read_text(encoding="utf-8")

    def test_hear(self):
        s = self.started(self.speech(), None, 3)
        self.assertEqual((s.about["task"], s.about["device"], s.about["threads"]), ("recognition", "CPU", 3))
        out = s.hear(sound(2.0, 1000), "fr")
        self.assertEqual(out["text"], "2.0 s fr.")
        self.assertIsInstance(out["ms"], int)
        self.assertEqual(s.hear(sound(1.0), "fr")["text"], "")                              # a silence: no words
        self.assertEqual(s.hear(sound(1.0, 1000), "auto")["text"], "1.0 s auto.")
        for bad, lang, why in ((sound(0.01), "fr", "needs at least 320"), (sound(1.0), "xx", "recognizes ar, de")):
            with self.assertRaisesRegex(K.CompanionError, "the ear: .*" + why):
                s.hear(bad, lang)
        self.assertEqual(s.hear(sound(1.0, 1000), "en")["text"], "1.0 s en.")               # it is still there
        self.assertEqual(s.waiting, {})

    def test_two_at_once(self):
        import threading
        s, got = self.started(self.speech()), {}
        ts = [threading.Thread(target=lambda n=n: got.update({n: s.hear(sound(n, 1000), "fr")["text"]})) for n in (1, 2, 3, 4)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        self.assertEqual(got, {n: f"{n}.0 s fr." for n in (1, 2, 3, 4)})                    # each its own answer

    def test_say(self):
        s = self.started(self.speech("qwen3"), None)
        pieces = list(s.say("un deux trois « quatre »", "ryan", "fr"))
        pcm = np.frombuffer(b"".join(pieces), "<i2")
        self.assertEqual([int(x) for x in pcm[::1920]], [0] * 3 + [3000, 3010, 3020, 3030, 3040, 3050] + [0] * 8)
        self.assertGreater(len(pieces), 1)                                                  # as they come
        list(s.say("un", "ryan", "en", "softly"))
        self.assertIn("said ryan fr None", self.log())
        self.assertIn("said ryan en softly", self.log())
        with self.assertRaisesRegex(K.CompanionError, "give one of aiden"):
            list(s.say("un", "estelle", "fr"))
        self.assertAlmostEqual(len(b"".join(s.say("for ever", "ryan", "fr"))) / 48000, 3 + 8 / 4, delta=0.09)      # it would not stop by itself

    def test_each_time_anew(self):
        s = self.started(self.speech("qwen3"), None)
        with mock.patch.object(s, "_ask", return_value=iter(())) as ask:
            for draws in (None, {"temperature": 0.7}):
                list(s.say("un", "ryan", "fr", draws=draws))
        (_, one), (_, other) = (c.args for c in ask.call_args_list)
        self.assertNotEqual(one["seed"], other["seed"])                                     # the same again would be lost again
        self.assertNotIn("temperature", one)
        self.assertEqual(other["temperature"], 0.7)

    def test_a_listener_who_leaves_stops_it(self):
        s = self.started(self.speech("qwen3"), None)
        g = s.say("slowly " * 40, "ryan", "fr")
        next(g)
        g.close()
        t = time.monotonic()
        self.assertEqual(len(b"".join(s.say("un deux", "ryan", "fr"))), (3 + 2 + 8) * 3840)
        self.assertLess(time.monotonic() - t, 2.0)                                          # it did not finish the forty words first
        self.assertIn("cancelled", self.log())

    def test_where_it_runs(self):
        s = self.started(self.speech(), 1)
        self.assertEqual(s.about["device"], "CUDA0")                                        # the only card it sees
        with mock.patch.dict(os.environ, {"GGML_CUDA_P2P": "1", "PYTHONHOME": "/nowhere", "HF_HOME": "/x", "CUDA_VISIBLE_DEVICES": "0,1"}):
            for card, device, seen in ((1, "gpu", "1"), (None, "cpu", "-1")):
                s = self.speech()
                with mock.patch.object(K.Process, "_spawn", side_effect=K.CompanionError("seen")) as spawn, self.assertRaises(K.CompanionError):
                    s.start(card, 5)
                args, env = spawn.call_args[0][:2]
                self.assertEqual(args[-6:], ["worker", s.model, "--device", device, "--threads", "5"])
                self.assertEqual((env["CUDA_VISIBLE_DEVICES"], env["CUDA_DEVICE_ORDER"], env["GGML_CUDA_MMQ_PREC"]), (seen, "PCI_BUS_ID", "q8"))
                for name in ("GGML_CUDA_P2P", "PYTHONHOME", "HF_HOME"):
                    self.assertNotIn(name, env)

    def test_it_dies_while_someone_waits(self):
        s = self.started(self.speech())
        s.proc.kill()
        with self.assertRaisesRegex(K.CompanionError, "the ear stopped"):
            for _ in range(50):
                s.hear(sound(1.0), "fr", timeout=5)

    def test_it_cannot_start(self):
        with self.assertRaisesRegex(K.CompanionError, r"the ear stopped \(exit code 1\)"):
            self.speech(FAKE_SPEECH_DIES="1").start(0)
        self.assertIn("GGML_ASSERT", self.log())
        s = self.speech()
        os.unlink(s.model)
        with self.assertRaisesRegex(K.CompanionError, "the ear: cannot open .*model-Q8_0.gguf"):      # its own words
            s.start()
        with self.assertRaisesRegex(K.CompanionError, "could not start"):
            self.speech(program=str(self.dir / "no-such-program")).start()

    def test_another_protocol_is_refused(self):
        s = self.speech(FAKE_SPEECH_PROTOCOL="5")
        with self.assertRaisesRegex(K.CompanionError, "protocol 5, not 4"):
            s.start()
        self.assertFalse(s.alive())


CONFIG = """weights_path: hf://kyutai/pocket-tts/languages/french/model.safetensors@3e82
weights_path_without_voice_cloning: hf://kyutai/pocket-tts-without-voice-cloning/languages/french/model.safetensors@1e08

replace_characters:
  '«': ''
flow_lm:
  lookup_table:
    tokenizer_path: hf://kyutai/pocket-tts-without-voice-cloning/languages/french/tokenizer.json@8843
  #weights_path: partial.safetensors
"""


class Pocket(Case):
    def server(self):
        folder = self.dir / "fr"
        (folder / "voices").mkdir(parents=True)
        (folder / "config.yaml").write_text(CONFIG, encoding="utf-8")
        (folder / "voices" / "estelle.safetensors").write_bytes(b"x")
        return K.PocketServer([sys.executable, str(HERE / "fake_pocket_tts.py")], folder, self.dir / "p.log")

    def test_its_configuration(self):
        p = self.server()
        out = p.config().read_text(encoding="utf-8").splitlines()
        self.assertEqual(out[0], f'weights_path: "{(self.dir / "fr/model.safetensors").as_posix()}"')
        self.assertEqual(out[7], f'    tokenizer_path: "{(self.dir / "fr/tokenizer.json").as_posix()}"')
        self.assertEqual([x for i, x in enumerate(out) if i not in (0, 1, 7)], [x for i, x in enumerate(CONFIG.splitlines()) if i not in (0, 1, 7)])
        (self.dir / "fr" / "config.yaml").write_text("weights_path: x\n", encoding="utf-8")
        with self.assertRaisesRegex(K.CompanionError, "not the configuration expected"):
            p.config()

    def test_say(self):
        p = self.started(self.server(), "estelle")
        pieces = list(p.say("un deux trois « quatre »"))
        pcm = np.frombuffer(b"".join(pieces), "<i2")
        # no header, nothing lost, in order: the silence, six words, the silence
        self.assertEqual([int(x) for x in pcm[::1920]], [0] * 3 + [3000, 3010, 3020, 3030, 3040, 3050] + [0] * 8)
        self.assertGreater(len(pieces), 1)                                   # as they come

    def test_a_listener_who_leaves_stops_it(self):
        p = self.started(self.server(), "estelle")
        g = p.say("slowly " * 40)
        next(g)
        g.close()
        t = time.monotonic()
        self.assertEqual(len(b"".join(p.say("un deux"))), (3 + 2 + 8) * 3840)
        self.assertLess(time.monotonic() - t, 2.0)                           # it did not finish the forty words first
        self.assertIn("the client left", (self.dir / "p.log").read_text(encoding="utf-8", errors="replace"))      # Windows words its errors in its own code

    def test_it_dies(self):
        p = self.started(self.server(), "estelle")
        with self.assertRaisesRegex(K.CompanionError, "answered 400"):
            list(p.say("  "))
        p.proc.kill()
        p.proc.wait()
        with self.assertRaisesRegex(K.CompanionError, "pocket-tts stopped"):
            list(p.say("un"))

    def test_an_unknown_voice(self):
        p = self.server()
        self.addCleanup(p.stop)
        with self.assertRaisesRegex(K.CompanionError, "stopped"):
            p.start("nobody")
        self.assertEqual(self.starts(), 1)                                   # another end than a port taken: said at once, not tried again

    def starts(self) -> int:
        """How many times pocket-tts was started: the line Process._spawn writes before each start."""
        lines = (self.dir / "p.log").read_text(encoding="utf-8", errors="replace").splitlines()
        return sum(1 for x in lines if x.startswith("--- ") and x.endswith(" pocket-tts"))

    def taken(self):
        """Another program's port, as the first ones free_port() gives: free when free_port() looked, taken before pocket-tts binds it."""
        other = socket.socket()
        self.addCleanup(other.close)
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):                           # Windows: no program may bind it beside this one
            other.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        other.bind(("127.0.0.1", 0))
        other.listen(1)
        return other.getsockname()[1]

    def test_a_port_taken_meanwhile(self):
        """free_port() closes the port it found before pocket-tts binds it. Taken meanwhile, pocket-tts stops at once (its last line
        "ERROR: Address already in use (os error 98)"): it starts again on another port, and the server's log says both."""
        taken, real = self.taken(), K.free_port
        given = iter([taken])
        with mock.patch.object(K, "free_port", side_effect=lambda: next(given, None) or real()), \
                contextlib.redirect_stdout(io.StringIO()) as said:
            p = self.started(self.server(), "estelle")
        self.assertNotEqual(p.port, taken)
        self.assertEqual(len(b"".join(p.say("un deux"))), (3 + 2 + 8) * 3840)       # the voice answers, on the second port
        self.assertIn(f"[server] voice: pocket-tts: port {taken} was taken by another program, it starts again on port {p.port}", said.getvalue())
        self.assertEqual(self.starts(), 2)

    def test_three_ports_taken(self):
        """Three times at most: then the end is said as it is."""
        taken = self.taken()
        p = self.server()
        self.addCleanup(p.stop)
        with mock.patch.object(K, "free_port", return_value=taken), contextlib.redirect_stdout(io.StringIO()) as said:
            with self.assertRaisesRegex(K.CompanionError, r"pocket-tts stopped \(exit code 1\): ERROR: Address already in use"):
                p.start("estelle")
        self.assertEqual(self.starts(), 3)
        self.assertEqual(said.getvalue().count("was taken by another program"), 2)


class Wav(unittest.TestCase):
    def test_a_header_in_pieces(self):
        w = K.wav(b"\1\0\2\0\3\0", 24000)
        for step in (1, 2, 7, 43, 45, 100):
            got = b"".join(K.samples(w[i:i + step] for i in range(0, len(w), step)))
            self.assertEqual(got, b"\1\0\2\0\3\0", step)

    def test_another_sound_is_refused(self):
        with self.assertRaisesRegex(K.CompanionError, "another sound"):
            list(K.samples([K.wav(b"\0\0", 16000)]))
        with self.assertRaisesRegex(K.CompanionError, "did not answer with a WAV"):
            list(K.samples([b"<html>" + b"x" * 5000]))


class Ports(unittest.TestCase):
    def test_they_are_free_and_local(self):
        ports = {K.free_port() for _ in range(5)}
        self.assertTrue(all(1024 < p < 65536 for p in ports))


if __name__ == "__main__":
    unittest.main()
