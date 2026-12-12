"""(Lapilli, v0.14, the voice) The processor's ear: what keeps Canary from going round in circles. The models themselves are
measured outside the tests (their files are 0.7 and 1 GB)."""
import sys
import types
import unittest
from unittest import mock

from serve import voice_ear
from serve.voice_ear import unwound


class Unwound(unittest.TestCase):
    def test_a_loop_is_said_once(self):
        loop = "Malgré le net avantage pendant " + "la période de " * 40
        self.assertEqual(unwound(loop), "Malgré le net avantage pendant la période de")
        self.assertEqual(unwound(loop + "la période"), "Malgré le net avantage pendant la période de")     # cut in a round
        self.assertEqual(unwound("non non non non"), "non")
        self.assertEqual(unwound("un deux trois quatre " * 5), "un deux trois quatre")

    def test_what_people_say_twice_stays(self):
        for text in ("non non", "très très bien", "oui, oui", "Il est là, il est là.", "", "Bonjour", "nous nous sommes vus vus"):
            self.assertEqual(unwound(text), text)
        self.assertEqual(unwound("  deux   mots "), "deux mots")


class Bound(unittest.TestCase):
    def test_the_tokens_follow_the_sound(self):
        asked = []

        class Model:
            asr = types.SimpleNamespace(config={})

            def recognize(self, sound, **kw):
                asked.append((self.asr.config.get("max_sequence_length"), kw.get("language"), kw.get("target_language")))
                return "oui " * 30

        fakes = {"numpy": types.SimpleNamespace(zeros=lambda n, dtype=None: [0.0] * n, float32=None),
                 "onnx_asr": types.SimpleNamespace(load_model=lambda *a, **k: Model()), "onnxruntime": mock.MagicMock()}
        with mock.patch.dict(sys.modules, fakes):
            ear = voice_ear.OnnxEar("canary-1b-v2", "x", 4)
            self.assertEqual(ear.hear([0.0] * 48000, "fr"), {"text": "oui", "lang": "fr"})
            self.assertEqual(asked[-1], (18 + 36, "fr", "fr"))
            ear.hear([0.0] * 160000, "de")
            self.assertEqual(asked[-1], (18 + 120, "de", "de"))
            with self.assertRaises(ValueError):
                ear.hear([0.0] * 16000, "auto")
            ear = voice_ear.OnnxEar("parakeet-v3", "x", 4)
            self.assertNotIn("lang", ear.hear([0.0] * 16000, "auto"))


if __name__ == "__main__":
    unittest.main()
