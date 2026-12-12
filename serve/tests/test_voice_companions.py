"""(Lapilli, v0.14, the voice) The companions as processes: started, ready, used, stopped, and what is said when one dies. The
programs are stand-ins that answer what the real ones answered (fixtures/voice); the listening companion is the real one, with a
stand-in for its ONNX packages."""
import os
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
        d = tempfile.TemporaryDirectory()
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

    def ear(self, kind="canary-1b-v2"):
        self.own()
        return K.CpuEar(sys.executable, PACKAGES, kind, str(self.dir), self.dir / "l.log")

    def wait(self, ok, seconds=5.0):
        end = time.monotonic() + seconds
        while not ok():
            self.assertLess(time.monotonic(), end, (self.dir / "l.log").read_text())
            time.sleep(0.01)

    def test_two_microphones(self):
        li = self.started(self.detectors())
        self.assertEqual((li.about["onnxruntime"], li.about["ear"]), ("0.0-fake", None))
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

    def test_the_ear(self):
        li = self.started(self.ear())
        self.assertEqual(li.about["ear"], "canary-1b-v2")
        out = li.hear(sound(2.0, 1000), "fr")
        self.assertEqual(out["text"], "2.0 s fr.")
        self.assertIsInstance(out["ms"], int)
        for bad, lang, why in ((sound(0.5), "fr", "cannot read"), (sound(1.0), "auto", "told the language")):
            with self.assertRaisesRegex(K.CompanionError, why):
                li.hear(bad, lang)
        self.assertEqual(li.hear(sound(1.0), "en")["text"], "1.0 s en.")    # it is still there

    def test_an_ear_that_guesses(self):
        li = self.started(self.ear("parakeet-v3"))
        self.assertEqual({k: v for k, v in li.hear(sound(1.0), "auto").items() if k != "ms"}, {"text": "1.0 s None."})

    def test_the_ear_dies_while_someone_waits(self):
        li = self.started(self.ear())
        li.proc.kill()
        with self.assertRaisesRegex(K.CompanionError, "the ear stopped"):
            for _ in range(50):
                li.hear(sound(1.0), "fr", timeout=5)

    def test_it_dies(self):
        li = self.started(self.detectors())
        ev = []
        m = li.microphone(ev.append)
        li.proc.kill()
        self.wait(lambda: ev)
        self.assertEqual(ev, [{"e": "lost"}])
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


class Whisper(Case):
    def server(self, **env):
        e = mock.patch.dict(os.environ, env)
        e.start()
        self.addCleanup(e.stop)
        return K.WhisperServer([sys.executable, str(HERE / "fake_whisper_server.py")], "model.bin", self.dir / "w.log")

    def test_hear(self):
        w = self.started(self.server(), 1)
        out = w.hear(sound(1.0, 500), "fr")
        self.assertEqual((out["text"], out["lang"]), ("Il ajoutait un bailleur de monnaie, et voilà.", "fr"))   # cut words joined,
        self.assertEqual(w.hear(sound(1.0), "auto")["lang"], "en")                                              # no « Sous-titres »
        self.assertIsNone(w.hear(sound(1.0), "japanese")["lang"])
        self.assertGreater(len(w.path), 30)

    def test_the_environment(self):
        w = self.server()                                    # first: it changes the environment too, and gives it back last
        with mock.patch.dict(os.environ, {"GGML_CUDA_P2P": "1", "PYTHONHOME": "/nowhere", "HF_HOME": "/x"}), \
                mock.patch.object(K.Process, "_spawn") as spawn, mock.patch.object(K.HttpProcess, "_wait_ready"):
            w.start(1)
        env = spawn.call_args[0][1]
        self.assertEqual((env["CUDA_VISIBLE_DEVICES"], env["CUDA_DEVICE_ORDER"]), ("1", "PCI_BUS_ID"))
        for name in ("GGML_CUDA_P2P", "PYTHONHOME", "HF_HOME"):
            self.assertNotIn(name, env)

    def test_it_dies_at_start(self):
        with self.assertRaisesRegex(K.CompanionError, "whisper-server stopped"):
            self.server(FAKE_WHISPER_DIES="1").start(0)
        self.assertIn("failed to initialize", (self.dir / "w.log").read_text())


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
        self.assertIn("the client left", (self.dir / "p.log").read_text())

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
