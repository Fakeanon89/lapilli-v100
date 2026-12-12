"""(Lapilli, v0.14) The voice's manager: its settings (the page's, kept; the command line's, which win), what it starts, where and
when it stops it. The companions are processes: the stand-ins of fixtures/voice."""
import json
import subprocess
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from serve import ROOT
from serve import voice as V
from serve.tests.voice_fakes import AROUND, EVERYTHING, OneRouter, Svc, a_voice, sound
from serve.voice import Voice, VoiceConfig, VoiceError
from serve.voice_place import Card


class Case(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.dir = Path(d.name)

    def voice(self, *cards, **kw):
        """A voice beside a chat model on these cards."""
        self.svc = Svc(list(cards) or [0])
        return a_voice(self, self.dir, OneRouter(self.svc), **kw)


class Settings(Case):
    def test_off_at_first(self):
        v = self.voice()
        self.assertEqual(v.settings, V.DEFAULTS)
        self.assertEqual(v.summary()["on"], False)
        self.assertEqual(v.running(), {"listen": False, "ear": None, "voices": []})

    def test_the_page_s_choices_are_kept(self):
        v = self.voice()
        rev = v.rev
        v.change({"on": True, "language": "fr", "voice": {"fr": "pocket:lola"}, "patience": 1.25})
        self.assertGreater(v.rev, rev)
        s = Voice(v.cfg, v.router, v.keep).settings                          # the next start of the server
        self.assertEqual((s["on"], s["language"], s["patience"]), (True, "fr", 1.2))
        self.assertEqual(s["voice"], {"fr": "pocket:lola", "en": "pocket:alba"})      # the other language's stays
        v.change({"voice": {"en": "pocket:estelle"}})
        self.assertEqual(v.settings["voice"], {"fr": "pocket:lola", "en": "pocket:estelle"})

    def test_what_is_refused_changes_nothing(self):
        v = self.voice()
        for bad in ({}, {"on": 1}, {"language": "xx"}, {"voice": "pocket:lola"}, {"voice": {"fr": "pocket:nobody"}}, {"voice": {}},
                    {"voice": {"en": "pocket-24l:alba"}}, {"ear": "other"}, {"ear_place": "card:7"}, {"ear_place": "card:x"},
                    {"ear_place": 1}, {"patience": 0.1}, {"patience": True}, {"patience": float("nan")}, {"style": 3},
                    {"style": "x" * 3000}, {"unknown": 1}, {"on": True, "language": "xx"}):
            with self.assertRaises(VoiceError, msg=bad):
                v.change(bad)
        self.assertEqual(v.settings, V.DEFAULTS)
        self.assertFalse(v.keep.exists())

    def test_a_broken_kept_file(self):
        v = self.voice()
        v.keep.parent.mkdir(parents=True, exist_ok=True)
        for text, want in (("{", {}), ("[]", {}), (json.dumps({"on": True, "patience": 99, "later": 1}), {"on": True})):
            v.keep.write_text(text, encoding="utf-8")
            self.assertEqual(Voice(v.cfg, v.router, v.keep).kept, want)

    def test_the_command_line_wins(self):
        v = self.voice(fixed={"on": True, "language": "fr", "voice": {"fr": "pocket:alba"}})
        self.assertEqual((v.settings["on"], v.settings["voice"]["fr"]), (True, "pocket:alba"))
        with self.assertRaisesRegex(VoiceError, "when the server was started") as e:
            v.change({"on": False})
        self.assertEqual(e.exception.code, "fixed")
        v.change({"on": True, "ear": "parakeet-v3"})                         # the same value is no change
        self.assertEqual(v.state()["fixed"], ["language", "on", "voice"])


class Running(Case):
    def test_an_ear_beside_a_model_of_one_card(self):
        v = self.voice(0)
        out = v.hear(sound(1.0, 500), "fr")
        self.assertEqual((out["text"], out["lang"]), ("Il ajoutait un bailleur de monnaie, et voilà.", "fr"))
        self.assertEqual((v.ear_now[1].engine, v.ear_now[1].where), ("whisper", "card:1"))
        proc = v.ear_now[2]
        v.hear(sound(1.0), "fr")
        self.assertIs(v.ear_now[2], proc)                                    # it stays

    def test_a_model_that_takes_both_cards(self):
        v = self.voice(0)
        v.hear(sound(1.0), "fr")
        proc = v.ear_now[2]
        v.leave([0])                                                         # its own card: nothing of ours is there
        self.assertTrue(proc.alive())
        self.svc.gpu_indices = [0, 1]
        v.leave([0, 1])                                                      # before it loads (Service.ensure_loaded)
        self.assertFalse(proc.alive())
        self.assertEqual(v.hear(sound(2.0, 1000), "fr")["text"], "2.0 s fr.")    # the next sentence: the processor's ear
        self.assertEqual((v.ear_now[1].engine, v.ear_now[1].where), ("canary-1b-v2", "cpu"))
        self.svc.gpu_indices = [0]                                           # and back, when the model shown changes again
        v.hear(sound(1.0), "fr")
        self.assertEqual(v.ear_now[1].where, "card:1")

    def test_a_setting_changes_the_ear(self):
        v = self.voice(0, here=EVERYTHING - {"ear:whisper"})
        v.change({"on": True, "language": "fr"})
        self.assertEqual(v.hear(sound(1.0), "fr")["text"], "1.0 s fr.")
        proc = v.ear_now[2]
        v.change({"ear": "parakeet-v3"})
        self.assertEqual(v.hear(sound(1.0), "fr")["text"], "1.0 s None.")
        self.assertFalse(proc.alive())
        v.change({"ear": "auto", "patience": 1.0})
        v.ear("auto")
        self.assertEqual(v.ear_now[1].engine, "parakeet-v3")                 # the same ear still: the same process
        with mock.patch.object(Voice, "ram_free_mib", staticmethod(lambda: 500)):
            v.ear("auto")                                                    # running: its memory is its own

    def test_nothing_to_listen_with(self):
        v = self.voice(0, here={"listen"})
        with self.assertRaises(VoiceError) as e:
            v.hear(sound(1.0), "fr")
        self.assertEqual((e.exception.code, e.exception.about["place"]["engine"]), ("missing", "canary-1b-v2"))

    def test_noise_is_no_words(self):
        v = self.voice(0, here=EVERYTHING - {"ear:whisper"})
        with mock.patch.object(v, "ear", lambda lang: types.SimpleNamespace(hear=lambda p, g: {"text": " ... ", "ms": 1})):
            self.assertEqual(v.hear(b"", "fr")["text"], "")

    def test_a_listener_s_hum_is_not_a_message(self):
        v = self.voice()
        said = {"text": ""}
        with mock.patch.object(v, "ear", lambda lang: types.SimpleNamespace(hear=lambda p, g: {**said, "ms": 1})):
            for hum in ("Hum.", "Hmm…", "Mmh, mmh.", "Mm-hmm.", "Uh-huh.", "Euh...", "Heu, euh.", "Ah !", "Oh.", "Um, uh."):
                said["text"] = hum
                self.assertEqual(v.hear(b"", "fr")["text"], "", hum)
            for words in ("Oui.", "Non.", "Ok.", "Hein ?", "Euh, non.", "Ah bon ?", "Eh bien, oui.", "Un.", "Hume.", "Huh, why?", "Aha, on y va.",
                          "Ohm.", "Hé !", "Me."):
                said["text"] = words
                self.assertEqual(v.hear(b"", "fr")["text"], words)

    def test_voices(self):
        v = self.voice(0)
        said = np.frombuffer(b"".join(v.say("un deux trois", "fr")), "<i2")
        self.assertAlmostEqual(len(said) / 24000, 3 * 0.08 + AROUND, places=2)                # the silences around are off
        self.assertEqual(round(said[4000] / 3010, 2), round(10 ** (-2.5 / 20), 2))            # at the level of the others
        self.assertAlmostEqual(len(b"".join(v.say("un", "fr", lead=0.5))) / 48000, 0.5 + 0.08 + AROUND, places=2)
        first = v.mouth("fr")
        self.assertEqual(v.sample("pocket:alba", "fr")[:4], b"RIFF")
        self.assertTrue(first.alive())                                       # two kept: the one in use is not lost to a sample
        v.sample("pocket:lola", "fr")
        self.assertFalse(first.alive())
        self.assertEqual([x["voice"] for x in v.running()["voices"]], ["pocket:alba", "pocket:lola"])
        with self.assertRaises(ValueError):
            v.sample("pocket:nobody", "fr")

    def test_off_stops_everything(self):
        v = self.voice(0)
        v.change({"on": True, "language": "fr"})
        v.warm("fr")
        procs = [v.detectors, v.ear_now[2], *v.mouths.values()]
        self.assertTrue(all(p.alive() for p in procs))
        v.change({"on": False})
        self.assertFalse(any(p.alive() for p in procs))

    def test_idle(self):
        with mock.patch.object(V, "IDLE_S", 0.2):
            v = self.voice(0)
            v.listening()
            v.used = time.monotonic()
            d, end = v.detectors, time.monotonic() + 15
            while d.alive() and time.monotonic() < end:
                time.sleep(0.1)
            self.assertFalse(d.alive())


class Light(unittest.TestCase):
    def test_a_server_whose_voice_is_off_loads_nothing_for_it(self):
        code = ("import sys, tempfile; from serve.voice import Voice, VoiceConfig; import serve.handler\n"
                "class R: engines, images = [], None\n"
                "v = Voice(VoiceConfig(tempfile.mkdtemp()), R(), tempfile.mkdtemp() + '/v.json'); v.summary(); v.close()\n"
                "print([m for m in ('numpy', 'onnxruntime', 'onnx_asr', 'serve.voice_session') if m in sys.modules])")
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT, timeout=60)
        self.assertEqual(out.stdout.strip(), "[]", out.stderr)


class State(Case):
    def test_what_is_needed(self):
        v = self.voice(0, here=set())
        self.assertEqual(v.needs(), ["listen", "ear:parakeet-v3", "voice:fr"])           # "auto": an ear that guesses
        v.change({"language": "fr"})
        self.assertEqual(v.needs(), ["listen", "ear:canary-1b-v2", "voice:fr"])
        v.change({"language": "en", "voice": {"fr": "pocket-24l:estelle"}})
        self.assertEqual(v.needs(), ["listen", "ear:canary-1b-v2", "voice:en"])
        v.change({"language": "fr"})
        self.assertEqual(v.needs()[-1], "voice:fr-24l")
        v.here.update({"listen", "ear:whisper"})
        self.assertEqual(v.needs(), ["voice:fr-24l"])                                    # Whisper is here and has a card

    def test_the_state(self):
        v = self.voice(0)
        s = v.state()
        json.dumps(s)
        self.assertEqual(s["cards"], [{"index": 0, "free_mib": 10000, "chat": True}, {"index": 1, "free_mib": 32000, "chat": False}])
        self.assertEqual((s["places"]["ear"]["engine"], s["places"]["ear"]["where"]), ("whisper", "card:1"))
        self.assertEqual(set(s["places"]["voice"]), {"fr", "en"})
        self.assertEqual(s["needs"], [])
        self.assertTrue(s["items"]["ear:whisper"]["usable"])
        v.cfg.whisper = ""                                                               # no whisper-server here
        s = v.state()
        self.assertFalse(s["items"]["ear:whisper"]["usable"])
        self.assertEqual(s["places"]["ear"]["where"], "cpu")

    def test_remove_stops_what_runs(self):
        v = self.voice(0)
        m = v.mouth("fr")
        with mock.patch.object(v.installer, "remove") as remove:
            v.remove("voice:fr")
        remove.assert_called_once_with("voice:fr")
        self.assertFalse(m.alive())


class Cards(Case):
    def test_the_cards_as_measured(self):
        svc = Svc([0])
        r = OneRouter(svc)
        v = Voice(VoiceConfig(str(self.dir)), r, self.dir / "kept.json")
        self.addCleanup(v.close)
        with mock.patch("serve.util.vram.gpu_count", lambda: 3), \
                mock.patch("serve.util.vram.free_mib", {0: 9000, 1: 28000, 2: 20000}.get), \
                mock.patch("serve.images.card_compute_cap", {0: "7.0", 1: "7.0", 2: "8.6"}.get):
            self.assertEqual(v.cards(), [Card(0, 9000, True), Card(1, 28000)])           # V100 cards only
            svc._loaded = False
            self.assertTrue(v.cards()[0].chat)                                           # unloaded, it will want it back
            other = Svc([1], loaded=False)
            r.engines.append(other)
            self.assertFalse(v.cards()[1].chat)                                          # a model that nobody shows nor loads
            other._loaded = True
            self.assertTrue(v.cards()[1].chat)
            other._loaded = False
            r.images = types.SimpleNamespace(files=lambda: {"turbo": {}}, cfg=types.SimpleNamespace(card=1))
            self.assertTrue(v.cards()[1].chat)                                           # the images' card
            r.images = None
            v.ear_now = ((), types.SimpleNamespace(card=1, engine="whisper"), types.SimpleNamespace(alive=lambda: True, stop=lambda: None))
            self.assertEqual(v.cards()[1].free_mib, 28000 + 2600)                        # what our ear holds is not lost to it

    def test_before_the_models_are_checked(self):
        v = Voice(VoiceConfig(str(self.dir)), OneRouter(), self.dir / "kept.json")
        self.addCleanup(v.close)
        with mock.patch("serve.util.vram.gpu_count", lambda: 0):
            self.assertEqual(v.state()["cards"], [])


if __name__ == "__main__":
    unittest.main()
