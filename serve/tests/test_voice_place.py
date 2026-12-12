"""(Lapilli, v0.14, the voice) The placement rule: never on the chat model's card by default; a free card first; the
processor otherwise; the ear that is told the language before the one that guesses it; what the user sets is done, or refused
with its reason and its figures."""
import unittest

from serve import voice_place as vp
from serve.voice_place import Card

TWO_FREE = [Card(0, 32000), Card(1, 32000)]
ONE_CARD_MODEL = [Card(0, 10200, chat=True), Card(1, 32000)]      # the A3B on card 0 (22 GB), card 1 empty
TWO_CARD_MODEL = [Card(0, 3000, chat=True), Card(1, 3000, chat=True)]
SINGLE = [Card(0, 9000, chat=True)]                               # a machine with one V100
CPU_EARS = {"canary-1b-v2", "parakeet-v3"}


class Auto(unittest.TestCase):
    def test_a_one_card_model_leaves_the_other_card(self):
        p = vp.place_ear(ONE_CARD_MODEL, lang="fr")
        self.assertEqual((p.engine, p.where, p.reason), ("whisper", "card:1", "free_card"))
        self.assertIsNone(p.chat_cost)

    def test_never_on_the_chat_models_card_by_default(self):
        # card 0 has room (10 GB free), but the chat model is on it: auto never takes it
        for cards in (SINGLE, TWO_CARD_MODEL):
            p = vp.place_ear(cards, lang="fr")
            self.assertEqual((p.engine, p.where), ("canary-1b-v2", "cpu"))
            self.assertEqual(vp.place("whisper", cards).reason, "no_free_card")
            self.assertEqual(vp.place("pocket", cards).where, "cpu")

    def test_the_freest_card(self):
        self.assertEqual(vp.place("whisper", [Card(0, 12000), Card(1, 20000)]).where, "card:1")
        self.assertEqual(vp.place("whisper", [Card(0, 12000), Card(1, 3000)]).where, "card:0")     # 2.6 GB and the margin
        self.assertEqual(vp.place("whisper", [Card(0, 12000), Card(1, 12000)]).where, "card:0")

    def test_no_card_at_all(self):
        self.assertEqual(vp.place_ear([], lang="fr").where, "cpu")
        self.assertEqual(vp.place("pocket", []).where, "cpu")


class Language(unittest.TestCase):
    def test_the_processor_s_ear_is_told_the_language(self):
        self.assertEqual(vp.place_ear([], lang="fr").engine, "canary-1b-v2")
        p = vp.place_ear([], lang="auto")
        self.assertEqual((p.engine, p.guesses), ("parakeet-v3", None))            # asked to guess: nothing to say
        self.assertEqual(vp.place_ear([], lang="ja", has=CPU_EARS).reason, "missing")      # neither knows Japanese
        self.assertEqual(vp.place_ear(TWO_FREE, lang="ja").engine, "whisper")

    def test_one_that_guesses_although_a_language_is_set(self):
        p = vp.place_ear([], lang="fr", has={"parakeet-v3"})
        self.assertEqual((p.engine, p.where, p.guesses), ("parakeet-v3", "cpu", True))
        self.assertTrue(vp.place_ear([], engine="parakeet-v3", lang="fr").guesses)

    def test_an_ear_that_cannot(self):
        self.assertEqual(vp.place_ear([], engine="canary-1b-v2", lang="auto").reason, "language")
        self.assertEqual(vp.place_ear([], engine="parakeet-v3", lang="ja").reason, "language")


class Installed(unittest.TestCase):
    def test_only_what_is_here_runs(self):
        p = vp.place_ear(TWO_FREE, lang="fr", has=CPU_EARS)
        self.assertEqual((p.engine, p.where), ("canary-1b-v2", "cpu"))             # Whisper is not here: its card stays free
        p = vp.place_ear(TWO_FREE, lang="fr", has=set())
        self.assertEqual((p.engine, p.where, p.reason), ("canary-1b-v2", None, "missing"))
        self.assertEqual(vp.place_ear(TWO_FREE, lang="auto", has={"canary-1b-v2"}).engine, "parakeet-v3")  # the one to download
        self.assertEqual(vp.place_ear(TWO_FREE, engine="whisper", lang="fr", has=CPU_EARS).reason, "missing")


class Forced(unittest.TestCase):
    def test_the_chat_models_card_says_its_cost(self):
        p = vp.place_ear(ONE_CARD_MODEL, "card:0", lang="fr")
        self.assertEqual((p.engine, p.where, p.reason, p.chat_cost), ("whisper", "card:0", "forced_chat_card", 0.14))

    def test_a_free_card_has_no_cost(self):
        p = vp.place("whisper", ONE_CARD_MODEL, "card:1")
        self.assertEqual((p.where, p.reason, p.chat_cost), ("card:1", "forced_card", None))

    def test_refused_with_its_figures(self):
        p = vp.place("whisper", TWO_CARD_MODEL, "card:0")
        self.assertEqual((p.where, p.reason, p.free_mib), (None, "no_room", 3000))
        self.assertEqual(p.need_mib, 2600 + vp.MARGIN_MIB)
        self.assertEqual(vp.place("whisper", SINGLE, "card:1").reason, "no_card")

    def test_the_processor(self):
        self.assertEqual(vp.place("pocket", TWO_FREE, "cpu").reason, "forced_cpu")
        self.assertEqual(vp.place("whisper", TWO_FREE, "cpu").reason, "no_cpu")
        p = vp.place_ear(TWO_FREE, "cpu", lang="fr")
        self.assertEqual((p.engine, p.where, p.reason), ("canary-1b-v2", "cpu", "forced_cpu"))

    def test_processor_only_engines_ignore_a_card_and_say_so(self):
        p = vp.place("pocket", TWO_FREE, "card:0")
        self.assertEqual((p.where, p.reason), ("cpu", "cpu_only"))

    def test_an_ear_card_without_room_falls_back(self):
        p = vp.place_ear(TWO_CARD_MODEL, "card:0", lang="fr")
        self.assertEqual((p.engine, p.where), ("canary-1b-v2", "cpu"))
        self.assertEqual(p.extra, {"card_refused": "no_room", "card": 0})


class Memory(unittest.TestCase):
    def test_the_machine_s_memory_counts(self):
        ear = lambda free, **kw: vp.place_ear([], lang="fr", has=CPU_EARS, ram_free=free, **kw)
        self.assertEqual(ear(20000).engine, "canary-1b-v2")
        p = ear(4000)                                              # Canary and the margin: 4.3 GB; Parakeet: 3.4
        self.assertEqual((p.engine, p.where, p.guesses), ("parakeet-v3", "cpu", True))
        p = ear(3000)
        self.assertEqual((p.engine, p.where, p.reason, p.free_mib), ("canary-1b-v2", None, "no_ram", 3000))
        self.assertEqual(ear(4000, engine="canary-1b-v2").reason, "no_ram")        # the one set: said, not replaced
        self.assertEqual(vp.place("pocket", [], ram_free=2000).reason, "no_ram")
        self.assertEqual(vp.place("pocket", [], ram_free=None).where, "cpu")        # unknown: no refusal


class Codes(unittest.TestCase):
    def test_every_reason_is_known(self):
        seen = set()
        for cards in (TWO_FREE, ONE_CARD_MODEL, TWO_CARD_MODEL, SINGLE, []):
            for setting in ("auto", "cpu", "card:0", "card:1", "card:7"):
                for e in vp.ENGINES:
                    seen.add(vp.place(e, cards, setting).reason)
                    seen.add(vp.place(e, cards, setting, 100).reason)
                for e in ("auto", *vp.EARS):
                    for lang in ("auto", "fr", "ja"):
                        for has in (set(vp.EARS), CPU_EARS, {"whisper"}, set()):
                            p = vp.place_ear(cards, setting, e, lang, has)
                            seen.add(p.reason)
                            self.assertTrue(p.where is None or p.where == "cpu" or p.where.startswith("card:"))
                            if p.where is not None:
                                self.assertIn(p.engine, has)
                                self.assertTrue(vp.knows(p.engine, lang))
                                if setting == "auto" and p.card is not None:
                                    self.assertFalse(next(c for c in cards if c.index == p.card).chat)
        self.assertEqual(seen, set(vp.REASONS), seen ^ set(vp.REASONS))


if __name__ == "__main__":
    unittest.main()
