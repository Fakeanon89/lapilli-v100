"""(Lapilli, v0.14, the voice) The placement rule: never on the chat model's card by default; a free card first; the
processor otherwise; what the user sets is done, or refused with its reason and its figures."""
import unittest

from serve import voice_place as vp
from serve.voice_place import Card

TWO_FREE = [Card(0, 32000), Card(1, 32000)]
ONE_CARD_MODEL = [Card(0, 10200, chat=True), Card(1, 32000)]      # the A3B on card 0 (22 GB), card 1 empty
TWO_CARD_MODEL = [Card(0, 3000, chat=True), Card(1, 3000, chat=True)]
SINGLE = [Card(0, 9000, chat=True)]                               # a machine with one V100


class Auto(unittest.TestCase):
    def test_a_one_card_model_leaves_the_other_card(self):
        p = vp.place_ear(ONE_CARD_MODEL)
        self.assertEqual((p.engine, p.where, p.reason), ("whisper", "card:1", "free_card"))
        self.assertIsNone(p.chat_cost)
        p = vp.place("qwen3-tts-0.6b", ONE_CARD_MODEL)
        self.assertEqual((p.where, p.reason), ("card:1", "free_card"))

    def test_never_on_the_chat_models_card_by_default(self):
        # card 0 has room (10 GB free), but the chat model is on it: auto never takes it
        for cards in (SINGLE, TWO_CARD_MODEL):
            p = vp.place_ear(cards)
            self.assertEqual((p.engine, p.where), ("parakeet", "cpu"))
            p = vp.place("qwen3-tts-0.6b", cards)
            self.assertEqual((p.where, p.reason), (None, "no_free_card"))
            self.assertEqual(vp.place("pocket", cards).where, "cpu")

    def test_the_freest_card(self):
        p = vp.place("qwen3-tts-1.7b", [Card(0, 12000), Card(1, 20000)])
        self.assertEqual(p.where, "card:1")
        p = vp.place("qwen3-tts-1.7b", [Card(0, 12000), Card(1, 9000)])            # 1.7B needs ~10.8 GB with the margin
        self.assertEqual(p.where, "card:0")

    def test_no_card_at_all(self):
        self.assertEqual(vp.place_ear([]).where, "cpu")
        self.assertEqual(vp.place("pocket", []).where, "cpu")
        self.assertEqual(vp.place("qwen3-tts-0.6b", []).reason, "no_free_card")


class Forced(unittest.TestCase):
    def test_the_chat_models_card_says_its_cost(self):
        p = vp.place("qwen3-tts-0.6b", ONE_CARD_MODEL, "card:0")
        self.assertEqual((p.where, p.reason, p.chat_cost), ("card:0", "forced_chat_card", 0.37))
        p = vp.place_ear(ONE_CARD_MODEL, "card:0")
        self.assertEqual((p.engine, p.where, p.chat_cost), ("whisper", "card:0", 0.14))

    def test_a_free_card_has_no_cost(self):
        p = vp.place("qwen3-tts-0.6b", ONE_CARD_MODEL, "card:1")
        self.assertEqual((p.where, p.reason, p.chat_cost), ("card:1", "forced_card", None))

    def test_refused_with_its_figures(self):
        p = vp.place("qwen3-tts-1.7b", TWO_CARD_MODEL, "card:0")
        self.assertEqual((p.where, p.reason, p.free_mib), (None, "no_room", 3000))
        self.assertEqual(p.need_mib, 9800 + vp.MARGIN_MIB)
        self.assertEqual(vp.place("qwen3-tts-0.6b", SINGLE, "card:1").reason, "no_card")

    def test_the_processor(self):
        self.assertEqual(vp.place("pocket", TWO_FREE, "cpu").reason, "forced_cpu")
        self.assertEqual(vp.place("qwen3-tts-0.6b", TWO_FREE, "cpu").reason, "no_cpu")
        p = vp.place_ear(TWO_FREE, "cpu")
        self.assertEqual((p.engine, p.where, p.reason), ("parakeet", "cpu", "forced_cpu"))

    def test_processor_only_engines_ignore_a_card_and_say_so(self):
        p = vp.place("pocket", TWO_FREE, "card:0")
        self.assertEqual((p.where, p.reason), ("cpu", "cpu_only"))

    def test_an_ear_card_without_room_falls_back(self):
        p = vp.place_ear(TWO_CARD_MODEL, "card:0")
        self.assertEqual((p.engine, p.where), ("parakeet", "cpu"))
        self.assertEqual(p.extra, {"card_refused": "no_room", "card": 0})

    def test_a_chosen_ear(self):
        self.assertEqual(vp.place_ear(TWO_CARD_MODEL, engine="whisper").reason, "no_free_card")
        self.assertEqual(vp.place_ear(TWO_FREE, engine="parakeet").where, "cpu")


class Codes(unittest.TestCase):
    def test_every_reason_is_known(self):
        seen = set()
        for cards in (TWO_FREE, ONE_CARD_MODEL, TWO_CARD_MODEL, SINGLE, []):
            for setting in ("auto", "cpu", "card:0", "card:1", "card:7"):
                for e in vp.ENGINES:
                    seen.add(vp.place(e, cards, setting).reason)
                for e in ("auto", "whisper", "parakeet"):
                    p = vp.place_ear(cards, setting, e)
                    seen.add(p.reason)
                    self.assertTrue(p.where is None or p.where == "cpu" or p.where.startswith("card:"))
        self.assertEqual(seen, set(vp.REASONS), seen ^ set(vp.REASONS))


if __name__ == "__main__":
    unittest.main()
