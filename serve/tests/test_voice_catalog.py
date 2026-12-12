"""(Lapilli, v0.14, the voice) The catalog: every file pinned by its size and its SHA-256 at an address this fork chose, nothing
written outside the voice folder, each voice with its license."""
import re
import unittest

from serve import voice_catalog as C
from serve import voice_files as F
from serve.voice_text import normalize

HOSTS = ("https://huggingface.co/", "https://github.com/", "https://files.pythonhosted.org/", "https://raw.githubusercontent.com/")


class Files(unittest.TestCase):
    def all(self):
        for plat in ("windows", "linux"):
            for item in C.items(plat).values():
                for f in item.files:
                    yield plat, item, f

    def test_each_file_is_pinned(self):
        n = 0
        for plat, item, f in self.all():
            n += 1
            self.assertRegex(f.sha256, r"^[0-9a-f]{64}$", f.name)
            self.assertGreater(f.size, 0, f.name)
            self.assertTrue(f.url.startswith(HOSTS), f.url)
            if "huggingface.co" in f.url:                    # a revision, never a branch
                self.assertRegex(f.url, r"/resolve/[0-9a-f]{40}/", f.url)
            elif "raw.githubusercontent.com" in f.url:
                self.assertRegex(f.url, r"/v\d+(\.\d+)+/", f.url)
        self.assertGreater(n, 200)

    def test_nothing_leaves_the_voice_folder(self):
        for _, _, f in self.all():
            self.assertNotRegex(f.dest, r"(^/|\.\.|\\|:)", f.dest)

    def test_one_place_one_content(self):
        for plat in ("windows", "linux"):
            seen = {}
            for item in C.items(plat).values():
                for f in item.files:
                    if not f.unpack:
                        self.assertEqual(seen.setdefault(f.dest, f.sha256), f.sha256, f.dest)

    def test_the_programs_are_the_platform_s(self):
        for plat, item, f in self.all():
            other = r"linux|manylinux" if plat == "windows" else r"windows|win_amd64"
            self.assertNotRegex(f.url, other)


class Voices(unittest.TestCase):
    def test_every_voice_has_a_license_and_files(self):
        for key, (_, _, _, voices) in F.POCKET.items():
            self.assertEqual(set(voices), set(C.VOICES), key)
        by = {v["id"]: v for v in C.voices()}
        self.assertEqual(len(by), 2 * len(C.VOICES))
        self.assertIs(by["pocket:cosette"]["commercial"], False)
        self.assertIs(by["pocket:jean"]["commercial"], False)
        self.assertIsNone(by["pocket:rafael"]["commercial"])
        self.assertEqual(by["pocket:bill_boerst"]["name"], "Bill Boerst")
        self.assertEqual(by["pocket:estelle"]["languages"], ["fr", "en"])
        self.assertEqual(by["pocket-24l:estelle"]["languages"], ["fr"])      # English has no larger model

    def test_every_voice_has_its_level(self):
        self.assertEqual(set(C.GAINS_DB), set(C.VOICES))
        self.assertAlmostEqual(C.gain("pocket:stuart_bell"), 3.98, places=2)
        self.assertLess(C.gain("pocket-24l:alba"), 1.0)

    def test_defaults(self):
        for lang in C.LANGUAGES:
            item = C.voice_item(C.default_voice(lang), lang)
            self.assertIn(item, C.items())
        self.assertEqual(C.default_voice("fr"), "pocket:estelle")

    def test_unknown_names_are_refused(self):
        for voice, lang in (("pocket:nobody", "fr"), ("other:estelle", "fr"), ("pocket:estelle", "xx"), ("estelle", "fr"),
                            ("pocket-24l:estelle", "en"), ("pocket:../x", "fr")):
            with self.assertRaises(ValueError, msg=(voice, lang)):
                C.voice_item(voice, lang)

    def test_a_language_offered_is_one_whose_numbers_are_said(self):
        for lang in C.LANGUAGES:
            self.assertFalse(re.search(r"\d", normalize("12:30, 45 % - 1 000", lang)), lang)


class Ears(unittest.TestCase):
    def test_every_ear_hears_the_voices_languages(self):
        for key, ear in C.EARS.items():
            self.assertIn(key, F.REPOS)
            for lang in C.LANGUAGES:
                self.assertTrue(ear.languages is None or lang in ear.languages, (key, lang))
            self.assertTrue(ear.told or ear.guesses, key)


if __name__ == "__main__":
    unittest.main()
