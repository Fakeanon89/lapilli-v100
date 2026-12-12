"""(Lapilli, v0.14, the voice) The placement rule: never on the chat model's card by default; the large ear where a card is free for
it, the small one on the processor otherwise; what the user sets is done, or refused with its reason and its figures."""
import unittest

from serve import voice_place as vp
from serve.voice_place import Card

TWO_FREE = [Card(0, 32000), Card(1, 32000)]
ONE_CARD_MODEL = [Card(0, 10200, chat=True), Card(1, 32000)]      # the A3B on card 0 (22 GB), card 1 empty
TWO_CARD_MODEL = [Card(0, 3000, chat=True), Card(1, 3000, chat=True)]
SINGLE = [Card(0, 9000, chat=True)]                               # a machine with one V100
SMALL, LARGE = "cohere-nano", "cohere"


class Auto(unittest.TestCase):
    def test_a_one_card_model_leaves_the_other_card(self):
        p = vp.place_ear(ONE_CARD_MODEL)
        self.assertEqual((p.engine, p.where, p.reason), (LARGE, "card:1", "free_card"))
        self.assertIsNone(p.chat_cost)
        self.assertEqual(vp.place("qwen3", ONE_CARD_MODEL).where, "card:1")

    def test_never_on_the_chat_models_card_by_default(self):
        # card 0 has room (10 GB free), but the chat model is on it: auto never takes it
        for cards in (SINGLE, TWO_CARD_MODEL):
            p = vp.place_ear(cards)
            self.assertEqual((p.engine, p.where, p.reason), (SMALL, "cpu", "cpu"))
            self.assertEqual(vp.place("qwen3-1.7b", cards).reason, "no_free_card")
            self.assertEqual(vp.place("pocket", cards).where, "cpu")
            self.assertEqual(vp.place("qwen3", cards).reason, "no_free_card")

    def test_the_freest_card(self):
        self.assertEqual(vp.place(LARGE, [Card(0, 12000), Card(1, 20000)]).where, "card:1")
        self.assertEqual(vp.place(LARGE, [Card(0, 12000), Card(1, 3000)]).where, "card:0")     # 2.9 GB and the margin
        self.assertEqual(vp.place(LARGE, [Card(0, 12000), Card(1, 12000)]).where, "card:0")

    def test_no_card_at_all(self):
        self.assertEqual((vp.place_ear([]).engine, vp.place_ear([]).where), (SMALL, "cpu"))
        self.assertEqual(vp.place("pocket", []).where, "cpu")


class Installed(unittest.TestCase):
    def test_only_what_is_here_runs(self):
        p = vp.place_ear(TWO_FREE, has={SMALL})                                    # the processor hears as well: the card stays free
        self.assertEqual((p.engine, p.where, p.reason), (SMALL, "cpu", "cpu"))
        p = vp.place_ear(TWO_CARD_MODEL, has={LARGE})                              # slower there, but it is the one that is here
        self.assertEqual((p.engine, p.where, p.reason), (LARGE, "cpu", "cpu"))
        p = vp.place_ear(TWO_FREE, has=set())
        self.assertEqual((p.engine, p.where, p.reason), (SMALL, None, "missing"))  # the one to download
        self.assertEqual(vp.place_ear(TWO_FREE, engine=LARGE, has={SMALL}).reason, "missing")


class Forced(unittest.TestCase):
    def test_the_chat_models_card_says_its_cost(self):
        p = vp.place_ear(ONE_CARD_MODEL, "card:0")
        self.assertEqual((p.engine, p.where, p.reason, p.chat_cost), (LARGE, "card:0", "forced_chat_card", 0.37))

    def test_a_free_card_has_no_cost(self):
        p = vp.place(LARGE, ONE_CARD_MODEL, "card:1")
        self.assertEqual((p.where, p.reason, p.chat_cost), ("card:1", "forced_card", None))

    def test_the_small_ear_on_the_card_set(self):
        self.assertEqual(vp.place_ear(ONE_CARD_MODEL, "card:1", has={SMALL}).where, "card:1")
        p = vp.place_ear([Card(0, 2500, chat=True)], "card:0")                     # no room for the large one, enough for the small
        self.assertEqual((p.engine, p.where, p.reason), (SMALL, "card:0", "forced_chat_card"))

    def test_refused_with_its_figures(self):
        p = vp.place(LARGE, TWO_CARD_MODEL, "card:0")
        self.assertEqual((p.where, p.reason, p.free_mib), (None, "no_room", 3000))
        self.assertEqual(p.need_mib, 2900 + vp.MARGIN_MIB)
        self.assertEqual(vp.place(LARGE, SINGLE, "card:1").reason, "no_card")

    def test_the_processor(self):
        self.assertEqual(vp.place("pocket", TWO_FREE, "cpu").reason, "forced_cpu")
        self.assertEqual(vp.place("qwen3-1.7b", TWO_FREE, "cpu").reason, "no_cpu")
        p = vp.place_ear(TWO_FREE, "cpu")
        self.assertEqual((p.engine, p.where, p.reason), (SMALL, "cpu", "forced_cpu"))

    def test_processor_only_engines_ignore_a_card_and_say_so(self):
        p = vp.place("pocket", TWO_FREE, "card:0")
        self.assertEqual((p.where, p.reason), ("cpu", "cpu_only"))

    def test_an_ear_card_without_room_falls_back(self):
        p = vp.place_ear([Card(0, 1500, chat=True)], "card:0")
        self.assertEqual((p.engine, p.where, p.reason), (SMALL, "cpu", "cpu"))
        self.assertEqual(p.extra, {"card_refused": "no_room", "card": 0})


class Memory(unittest.TestCase):
    def test_the_machine_s_memory_counts(self):
        ear = lambda free, **kw: vp.place_ear([], ram_free=free, **kw)
        self.assertEqual((ear(20000).engine, ear(20000).where), (SMALL, "cpu"))
        self.assertEqual(ear(3000).where, "cpu")                                   # the small one and the margin: 2.6 GB
        p = ear(2000)
        self.assertEqual((p.engine, p.where, p.reason, p.free_mib), (SMALL, None, "no_ram", 2000))
        self.assertEqual(ear(4000, engine=LARGE).reason, "no_ram")                 # the one set: said, not replaced
        self.assertEqual(vp.place("pocket", [], ram_free=2000).reason, "no_ram")
        self.assertEqual(vp.place("pocket", [], ram_free=None).where, "cpu")       # unknown: no refusal


class Codes(unittest.TestCase):
    def test_every_reason_is_known(self):
        seen = set()
        for cards in (TWO_FREE, ONE_CARD_MODEL, TWO_CARD_MODEL, SINGLE, []):
            for setting in ("auto", "cpu", "card:0", "card:1", "card:7"):
                for e in vp.ENGINES:
                    for ram in (None, 100):
                        p = vp.place(e, cards, setting, ram)
                        seen.add(p.reason)
                        if setting == "auto" and p.card is not None:
                            self.assertFalse(next(c for c in cards if c.index == p.card).chat)
                for e in ("auto", *vp.EARS):
                    for has in (set(vp.EARS), {SMALL}, {LARGE}, set()):
                        p = vp.place_ear(cards, setting, e, has)
                        seen.add(p.reason)
                        self.assertTrue(p.where is None or p.where == "cpu" or p.where.startswith("card:"))
                        if p.where is not None:
                            self.assertIn(p.engine, has)
                            if setting == "auto" and p.card is not None:
                                self.assertFalse(next(c for c in cards if c.index == p.card).chat)
                        elif has and e == "auto":
                            self.fail(("an ear is here and none runs", cards, setting, has, p))
        self.assertEqual(seen | {"failed"}, set(vp.REASONS), seen ^ set(vp.REASONS))


if __name__ == "__main__":
    unittest.main()
