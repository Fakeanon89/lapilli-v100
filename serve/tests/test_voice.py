"""(Lapilli, v0.14) The voice's manager: its settings (the page's, kept; the command line's, which win), what it starts, where and
when it stops it. The companions are processes: the stand-ins of fixtures/voice."""
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from serve import ROOT
from serve import voice as V
from serve import voice_catalog as C
from serve import voice_companions as K
from serve.tests.voice_fakes import AROUND, HERE, NOISE, SMALL_EAR, OneRouter, Svc, a_voice, sound
from serve.voice import Voice, VoiceConfig, VoiceError
from serve.voice_companions import CompanionError
from serve.voice_place import Card


class Case(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)      # Windows: a companion just stopped holds its log a moment more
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
                    {"style": "x" * 3000}, {"voice_style": 3}, {"voice": {"fr": "qwen3:estelle"}}, {"unknown": 1}, {"on": True, "language": "xx"}):
            with self.assertRaises(VoiceError, msg=bad):
                v.change(bad)
        self.assertEqual(v.settings, V.DEFAULTS)
        self.assertFalse(v.keep.exists())

    def test_a_broken_kept_file(self):
        v = self.voice()
        v.keep.parent.mkdir(parents=True, exist_ok=True)
        for text, want in (("{", {}), ("[]", {}), (json.dumps({"on": True, "patience": 99, "ear": "canary-1b-v2", "later": 1}), {"on": True})):
            v.keep.write_text(text, encoding="utf-8")
            self.assertEqual(Voice(v.cfg, v.router, v.keep).kept, want)

    def test_the_command_line_wins(self):
        v = self.voice(fixed={"on": True, "language": "fr", "voice": {"fr": "pocket:alba"}})
        self.assertEqual((v.settings["on"], v.settings["voice"]["fr"]), (True, "pocket:alba"))
        with self.assertRaisesRegex(VoiceError, "when the server was started") as e:
            v.change({"on": False})
        self.assertEqual(e.exception.code, "fixed")
        v.change({"on": True, "ear": "cohere"})                              # the same value is no change
        self.assertEqual(v.state()["fixed"], ["language", "on", "voice"])


class HeardAgain(unittest.TestCase):
    """What two or three hearings of the same short sound say (the texts are an ear's own, 2026-12-12)."""

    def test_the_two_that_are_closest(self):
        for heard, said in ((("Quel a retil ?", "Quelle heure est-il ?", "Quelle heure est-il ?"), "Quelle heure est-il ?"),
                            (("Quelle heure est-il ?", "Can I Re-Teal ?", "Quelle heure est-il ?"), "Quelle heure est-il ?"),
                            (("Et d'Amé.", "Et demain.", "Et d'Amé."), "Et d'Amé."),
                            (("Non.", "Non !", "Non, non."), "Non.")):
            share, text = V.closest(list(heard))
            self.assertEqual(text, said)
            self.assertGreaterEqual(share, V.INVENTED)
        self.assertLess(V.closest(["Voilà.", "Et si !", "Un dieu !"])[0], V.INVENTED)      # a sneeze
        self.assertGreaterEqual(V.alike("Quel heure est-il ?", "Quelle heure est-il ?"), V.SAME)


class Running(Case):
    def test_an_ear_beside_a_model_of_one_card(self):
        v = self.voice(0)
        out = v.hear(sound(1.0, 500), "fr")
        self.assertEqual((out["text"], out["lang"]), ("1.0 s fr.", "fr"))
        self.assertEqual((v.ear_now[1].engine, v.ear_now[1].where), ("cohere", "card:1"))
        self.assertEqual(v.ear_now[2].about["device"], "CUDA0")                              # the only one it sees
        self.assertIn("ears/cohere/", v.ear_now[2].model.replace("\\", "/"))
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
        self.assertEqual((v.ear_now[1].engine, v.ear_now[1].where), ("cohere-nano", "cpu"))
        self.svc.gpu_indices = [0]                                           # and back, when the model shown changes again
        v.hear(sound(1.0), "fr")
        self.assertEqual(v.ear_now[1].where, "card:1")

    def test_a_setting_changes_the_ear(self):
        v = self.voice(0)
        v.change({"on": True, "language": "fr", "ear_place": "cpu"})
        v.hear(sound(1.0), "fr")
        proc = v.ear_now[2]
        self.assertEqual((v.ear_now[1].engine, proc.about["device"]), ("cohere-nano", "CPU"))
        v.change({"ear": "cohere"})
        v.hear(sound(1.0), "fr")
        self.assertEqual((v.ear_now[1].engine, v.ear_now[1].where), ("cohere", "cpu"))
        self.assertFalse(proc.alive())
        proc = v.ear_now[2]
        v.change({"patience": 1.0, "language": "auto"})
        self.assertIs(v.ear(), proc)                                         # the same ear still: the same process
        with mock.patch.object(Voice, "ram_free_mib", staticmethod(lambda: 500)):
            self.assertIs(v.ear(), proc)                                     # running: its memory is its own

    def test_nothing_to_listen_with(self):
        v = self.voice(0, here={"listen"})
        with self.assertRaises(VoiceError) as e:
            v.hear(sound(1.0), "fr")
        self.assertEqual((e.exception.code, e.exception.about["place"]["engine"]), ("missing", "cohere-nano"))

    def ear_that_says(self, v, *texts):
        """An ear whose answers are these, in turn (the last one again and again); what it was given is kept."""
        given, texts = [], list(texts)

        def hear(pcm, lang):
            given.append((pcm, lang))
            return {"text": texts.pop(0) if len(texts) > 1 else texts[0], "ms": 1}
        p = mock.patch.object(v, "ear", lambda: types.SimpleNamespace(hear=hear))
        p.start()
        self.addCleanup(p.stop)
        return given

    def test_no_words(self):
        v = self.voice(0, here=SMALL_EAR)
        for live in (False, True):
            self.ear_that_says(v, " ... ")
            self.assertEqual(v.hear(b"", "fr", live)["text"], "")
        self.ear_that_says(v, "Euh, j'aimerais savoir comment euh.")
        self.assertEqual({k: x for k, x in v.hear(b"", "fr", live=True).items() if k != "ms"}, {"text": "J'aimerais savoir comment…", "lang": "fr", "open": True})
        self.assertEqual({k: x for k, x in v.hear(b"", "fr").items() if k != "ms"}, {"text": "Euh, j'aimerais savoir comment euh.", "lang": "fr"})

    def test_a_listener_s_hum_is_not_a_message(self):
        v = self.voice()
        for hum in ("Hum.", "Hmm…", "Mmh, mmh.", "Mm-hmm.", "Uh-huh.", "Euh...", "Heu, euh.", "Ah !", "Oh.", "Um, uh.", "Ha ha ha !", "Hahaha.",
                    "Ah ha ha ha!", "Oh ha ha ha ha ha !", "Hé hé hé.", "Ho, ho, ho."):
            self.ear_that_says(v, hum)
            self.assertEqual(v.hear(b"", "fr", live=True)["text"], "", hum)
            self.assertEqual(v.hear(b"", "fr")["text"], hum)                 # a recording: written as it was said
        for words in ("Oui.", "Non.", "Ok.", "Hein ?", "Euh, non.", "Ah bon ?", "Eh bien, oui.", "Un.", "Hume.", "Huh, why?", "Aha, on y va.",
                      "Ohm.", "Hé !", "Me.", "Hi!", "Hello.", "He has.", "Ha, non !", "Aha.", "Ohé !"):
            self.ear_that_says(v, words)
            self.assertEqual(v.hear(b"", "fr", live=True)["text"], "Non." if words == "Euh, non." else words)

    def test_a_long_hum_does_not_hold_the_server(self):
        t0 = time.perf_counter()
        for hum in ("Mmm, ", "Ha ha, ", "Mm-hmm. ", "Ah ! "):
            self.assertFalse(V.worded(hum * 400), hum)
            self.assertTrue(V.worded(hum * 400 + "d'accord."), hum)
        self.assertLess(time.perf_counter() - t0, 0.5)                       # fourteen « mmm » and a word froze every thread for 5 s

    def test_a_few_words_are_heard_again(self):
        v = self.voice(0, here=SMALL_EAR)
        pcm = sound(1.0, 900)
        # a sneeze: an ear writes words for it, others each time
        given = self.ear_that_says(v, "Voilà.", "Et si !", "Un dieu !")
        self.assertEqual(v.hear(pcm, "fr", live=True)["text"], "")
        self.assertEqual(given, [(pcm, "fr"), (bytes(8000) + pcm, "fr"), (bytes(16000) + pcm, "fr")])
        for heard, text, times in ((("Stop.", "Stop !"), "Stop.", 2), (("Quelle heure est-il ?", "Quel heure est il"), "Quelle heure est-il ?", 2),
                                   (("No.", "Non.", "Non."), "No.", 2),                    # the ear's own hesitation between two languages
                                   (("Arrête.", "Parrot.", "Arrête !"), "Arrête.", 3), (("Super pitié.", "Tu peux répéter.", "Tu peux répéter."), "Tu peux répéter.", 3),
                                   (("Voilà.", "", ""), "", 3), (("Oui.", "うん。", "Hum."), "", 3), (("Voilà.", "Hum.", "Hum."), "", 3)):
            given = self.ear_that_says(v, *heard)
            self.assertEqual((v.hear(pcm, "fr", live=True)["text"], len(given)), (text, times), heard)
        for a in ("Je voudrais savoir quelle heure il est.", "明日の東京は晴れですか、それとも雨が降りますか。教えてください、お願いします、今日中に。本当に。"):
            given = self.ear_that_says(v, a, "Voilà.")                       # a sentence: once
            self.assertEqual((v.hear(pcm, "fr", live=True)["text"], len(given)), (a, 1))
        given = self.ear_that_says(v, "Voilà.", "Et si !")                   # a recording: once, word for word
        self.assertEqual((v.hear(pcm, "fr")["text"], len(given)), ("Voilà.", 1))

    def test_a_noise_through_the_ear(self):
        v = self.voice(0, here=SMALL_EAR)
        self.assertEqual(v.hear(sound(0.5, NOISE), "fr", live=True)["text"], "")
        self.assertIn(v.hear(sound(0.5, NOISE), "fr")["text"], ("Voilà.", "Et si !", "Un dieu !"))
        # a short sentence that the ear gets wrong once is not a noise: the two hearings that agree give its words
        self.assertEqual(v.hear(sound(0.75, 12000), "fr")["text"], "Quel oreille ?")
        self.assertEqual(v.hear(sound(0.75, 12000), "fr", live=True)["text"], "Quelle heure est-il ?")
        self.assertEqual(v.hear(sound(1.0, 900), "fr", live=True)["text"], "1.0 s fr.")

    def test_the_language_of_what_was_said(self):
        v = self.voice()
        for text, lang, want in (("Yes, please.", "auto", "en"), ("Non merci.", "auto", "fr"), ("42.", "auto", None), ("Yes, please.", "fr", "fr")):
            self.ear_that_says(v, text)
            self.assertEqual(v.hear(b"", lang, live=True)["lang"], want, text)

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

    def test_three_voices_at_once(self):
        """A dialogue asked for in three requests: a third voice waits for the end of a sentence, it does not take its place."""
        v, said, most = self.voice(0), {}, []

        def say(name):
            said[name] = len(b"".join(v.say("slowly un deux trois", "fr", name)))
            most.append(len(v.mouths))
        ts = [threading.Thread(target=say, args=(f"pocket:{n}",)) for n in ("estelle", "alba", "lola")]
        for t in ts:
            t.start()
        for t in ts:
            t.join(30)
        self.assertEqual(len(said), 3)
        self.assertEqual(len(set(said.values())), 1, said)                   # each one whole
        self.assertLessEqual(max(most), V.MOUTHS_MAX)
        self.assertEqual({m[2].speaking for m in v.mouths.values()}, {0})

    def test_a_voice_too_many(self):
        v = self.voice(0)
        two = [v.say("slowly un deux trois quatre cinq six", "fr", f"pocket:{n}") for n in ("estelle", "alba")]
        for x in two:
            next(x)
        with mock.patch.object(V, "BUSY_S", 0.2), self.assertRaises(VoiceError) as e:
            b"".join(v.say("un", "fr", "pocket:lola"))
        self.assertEqual(e.exception.code, "voices")
        two[1].close()                                                       # left halfway: its place is free at once
        self.assertGreater(len(b"".join(v.say("un", "fr", "pocket:lola"))), 4000)
        self.assertGreater(len(b"".join(two[0])), 4000)                      # the one that went on speaking lost nothing

    def test_a_third_voice_has_its_turn(self):
        """Two long texts are being read: a third voice waits for the end of one sentence, not of the texts."""
        v, ended, go = self.voice(0), [], [True]

        def read(name):
            while go:
                b"".join(v.say("slowly un deux", "fr", name))                # 1.3 s
                ended.append(time.monotonic())
        ts = [threading.Thread(target=read, args=(f"pocket:{n}",)) for n in ("estelle", "alba")]
        for t in ts:
            t.start()
        while len(ended) < 2:
            time.sleep(0.01)
        waits = []
        for _ in range(3):
            t0 = time.monotonic()
            b"".join(v.say("un", "fr", "pocket:lola"))
            waits.append(time.monotonic() - t0)
        go.clear()
        for t in ts:
            t.join(30)
        self.assertLess(max(waits), 6.0, waits)                              # the sentence under way, and the programs' own start
        self.assertGreater(len(ended), 3)                                    # the others went on, each in its turn
        self.assertEqual({(m[2].speaking, m[2].leaving) for m in v.mouths.values()}, {(0, False)})

    def test_a_conversation_keeps_its_voice(self):
        v = self.voice(0)
        v.sessions.add(type("Talk", (), {"tongue": "fr", "end": lambda self, why: None})())
        b"".join(v.say("un", "fr"))                                          # the conversation's, used longest ago
        b"".join(v.say("un", "fr", "pocket:alba"))
        b"".join(v.say("un", "fr", "pocket:lola"))
        self.assertEqual([x["voice"] for x in v.running()["voices"]], ["pocket:estelle", "pocket:lola"])
        v.sessions.clear()

    def test_the_voices_of_a_card(self):
        v = self.voice(0)
        v.change({"on": True, "language": "fr", "voice": {"fr": "qwen3:ryan", "en": "qwen3:aiden"}})
        said = np.frombuffer(b"".join(v.say("un deux trois", "fr")), "<i2")
        self.assertAlmostEqual(len(said) / 24000, 3 * 0.08 + AROUND, places=2)
        m = v.mouth("fr")
        self.assertEqual((v.mouths["*", "qwen3"][1].where, m.about["device"]), ("card:1", "CUDA0"))
        self.assertIs(v.mouth("en"), m)                                      # its nine voices and ten languages: one process
        self.assertEqual(v.running()["voices"], [{"lang": "*", "voice": "qwen3", "where": "card:1"}])
        self.svc.gpu_indices = [0, 1]
        v.leave([0, 1])                                                      # the chat model takes the card
        self.assertFalse(m.alive())
        b"".join(v.say("un", "fr"))                                          # the next sentence: the processor's own voice
        self.assertEqual([(k, x[1].where) for k, x in v.mouths.items()], [(("fr", "pocket:estelle"), "cpu")])
        p = v.state()["places"]["voice"]["fr"]
        self.assertEqual((p["engine"], p["where"], p["extra"]), ("pocket", "cpu", {"voice": "pocket:estelle", "instead_of": "qwen3:ryan", "refused": "no_free_card",
                                                                                "need_mib": 1800 + 1024}))
        self.svc.gpu_indices = [0]
        b"".join(v.say("un", "fr"))                                          # and back, when the card is free again
        self.assertEqual(v.mouths["*", "qwen3"][1].where, "card:1")
        self.assertEqual(v.settings["voice"]["fr"], "qwen3:ryan")            # the setting never moved
        with mock.patch.object(v, "cards", side_effect=AssertionError("asked again")):
            for _ in range(3):
                b"".join(v.say("un", "fr"))                                  # a sentence after another: the cards are left alone
        # another program takes the card, and the voice there dies: the processor's stands in; twenty seconds later it looks again
        room = v.cards
        v.mouth("fr").stop()
        v.cards = lambda: [Card(0, 100, True), Card(1, 100)]
        b"".join(v.say("un", "fr"))
        self.assertEqual(list(v.running()["voices"]), [{"lang": "fr", "voice": "pocket:estelle", "where": "cpu"}])
        v.cards = room
        b"".join(v.say("un", "fr"))
        self.assertNotIn("card:1", [x["where"] for x in v.running()["voices"]])
        basis, when, voice = v._said_by["fr"]
        v._said_by["fr"] = (basis, when - 21, voice)
        b"".join(v.say("un", "fr"))
        self.assertIn("card:1", [x["where"] for x in v.running()["voices"]])

    def test_a_card_that_refuses_them(self):
        for falls in ("at once", "at work"):                                 # as it loads, or at its first sentence
            with self.subTest(falls=falls), mock.patch.dict(os.environ, {"FAKE_SPEECH_DIES_ON_A_CARD": falls}):
                v = self.voice(0)
                v.change({"on": True, "language": "fr", "voice": {"fr": "qwen3:ryan"}})
                log = io.StringIO()
                with contextlib.redirect_stdout(log):
                    v.warm("fr")                                             # the conversation starts all the same
                    self.assertEqual(v.hear(sound(1.0, 900), "fr")["text"], "1.0 s fr.")      # and the sentence is not lost
                self.assertRegex(log.getvalue(), r"\[server\] error: voice: cohere on card 1: the ear stopped .*GGML_ASSERT.*; the processor goes on")
                self.assertEqual((v.ear_now[1].engine, v.ear_now[1].where), ("cohere-nano", "cpu"))
                self.assertGreater(len(b"".join(v.say("un", "fr"))), 4000)
                self.assertEqual([(k, m[1].where) for k, m in v.mouths.items()], [(("fr", "pocket:estelle"), "cpu")])
                p = v.state()["places"]
                for what, x in (("the ear", p["ear"]["extra"]["failed"]), ("the voice", p["voice"]["fr"]["extra"]["failed"])):
                    self.assertEqual(x["card"], 1)
                    self.assertRegex(x["why"], f"^{what} stopped .exit code 1.: mmq.cu:126: GGML_ASSERT.* failed; its log: ")      # its last words
                with mock.patch.object(K.Speech, "start", side_effect=AssertionError("tried again")):
                    v.hear(sound(1.0, 900), "fr")                            # not at every sentence
                    b"".join(v.say("un", "fr"))
                with self.assertRaisesRegex(VoiceError, "^the voice stopped on card 1: the voice stopped"):
                    b"".join(v.say("un", "fr", "qwen3:ryan"))                # the one a request names: it is told why not
                os.environ.pop("FAKE_SPEECH_DIES_ON_A_CARD")
                v.change({"ear_place": "auto", "voice_place": "auto"})       # set again, to the same: tried again
                v.hear(sound(1.0, 900), "fr")
                b"".join(v.say("un", "fr"))
                self.assertEqual((v.ear_now[1].where, v.mouths["*", "qwen3"][1].where), ("card:1", "card:1"))
                self.assertNotIn("extra", v.state()["places"]["ear"])

    def test_a_card_set_by_hand_that_refuses_it(self):
        v = self.voice(0)
        v.change({"on": True, "language": "fr", "ear_place": "card:1"})
        with mock.patch.dict(os.environ, {"FAKE_SPEECH_DIES_ON_A_CARD": "at once"}):
            self.assertEqual(v.hear(sound(1.0, 900), "fr")["text"], "1.0 s fr.")
        self.assertEqual((v.ear_now[1].where, v.settings["ear_place"]), ("cpu", "card:1"))

    def test_a_full_processor(self):
        v = self.voice(0, here=SMALL_EAR)
        v.change({"on": True, "language": "fr"})
        log = io.StringIO()
        with mock.patch.dict(os.environ, {"FAKE_SPEECH_STIFLED": "1"}), contextlib.redirect_stdout(log):
            # the ear that hears it, started first as hear() does: its restart with one thread may end before hear() returns
            first = v.ear()
            self.assertEqual(v.hear(sound(1.0, 900), "fr")["text"], "1.0 s fr.")      # written all the same
            for _ in range(200):
                if v.ear_now and v.ear_now[2] is not first:
                    break
                time.sleep(0.02)
            self.assertEqual((first.threads > 1, v.ear_now[2].threads), (True, 1))    # started again at once, before the next sentence
            self.assertLess(v.hear(sound(1.0, 900), "fr")["ms"], 1000)
        self.assertRegex(log.getvalue(), r"\[server\] warn: voice: the processor is busy, 1.0 s of speech took 1.[5-9] s to write: one thread")
        v.stop()
        v.hear(sound(1.0, 900), "fr")                                        # the next conversation starts as usual
        self.assertGreater(v.ear_now[2].threads, 1)

    def test_a_program_that_stops_on_the_way(self):
        v = self.voice(0)
        v.change({"on": True, "language": "fr"})
        v.warm("fr")
        ear, mouth = v.ear_now[2], v.mouths["fr", "pocket:estelle"][2]
        ear.proc.kill()                                                      # on the processor too: started again, once
        mouth.proc.kill()
        self.assertEqual(v.hear(sound(1.0, 900), "fr")["text"], "1.0 s fr.")
        self.assertGreater(len(b"".join(v.say("un", "fr"))), 4000)
        self.assertIsNot(v.ear_now[2], ear)
        # switched off while a sentence is said or heard: nothing starts again behind it
        said = v.say("slowly un deux trois", "fr")
        next(said)
        v.change({"on": False})
        with self.assertRaises(CompanionError):
            b"".join(said)
        self.assertEqual(v.running(), {"listen": False, "ear": None, "voices": []})

    def test_what_a_voice_has_said(self):
        v = self.voice(0)
        pcm = np.zeros(24000, "<i2").tobytes()
        for heard, like in (("Il est 14h30.", 1.0), ("il est quatorze heures trente", 1.0), ("Il est cataracte.", 0.6), ("", 0.0)):
            with mock.patch.object(v, "_written", return_value=heard) as written:
                self.assertAlmostEqual(v.said_like(pcm, "Il est quatorze heures trente.", "fr"), like, delta=0.1)
            self.assertEqual((len(written.call_args.args[0]), written.call_args.args[1]), (32000, "fr"))      # at the ear's own rate
        with mock.patch.object(v, "_written", side_effect=CompanionError("gone")):
            self.assertEqual(v.said_like(pcm, "Il est quatorze heures trente.", "fr"), 1.0)                   # nobody to tell: it is kept

    def test_which_voices_may_lose_a_sentence(self):
        v = self.voice(0)                                                    # card 1 is free
        self.assertFalse(v.strays("fr"))
        v.change({"voice": {"fr": "qwen3-1.7b:serena"}})
        self.assertTrue(v.strays("fr"))
        with mock.patch.object(K.Speech, "say", side_effect=lambda *a: (b"\1\0" * 4800 for _ in range(2))) as say:
            b"".join(v.say("un", "fr"))
            b"".join(v.say("un", "fr", "qwen3:serena"))
        self.assertEqual([c.args[4] for c in say.call_args_list], [C.QWEN3_DRAWS["qwen3-1.7b"], None])

    def test_a_voice_told_how_to_speak(self):
        v = self.voice(0)
        v.change({"voice_style": "doucement", "voice": {"fr": "qwen3-1.7b:serena"}})
        b"".join(v.say("un", "fr"))
        b"".join(v.say("un", "fr", "qwen3:serena"))                          # the small model takes no instruction
        log = (self.dir / "logs" / "voice.log").read_text(encoding="utf-8")
        self.assertEqual([x for x in log.splitlines() if x.startswith("said")], ["said serena fr doucement", "said serena fr None"])

    def test_a_voice_that_has_no_place(self):
        v = self.voice(0, 1)                                                 # the chat model holds both cards
        for ask in (lambda: v.say("un", "fr", "qwen3-1.7b:ryan"), lambda: v.say("un", "fr")):     # one asked for; the one set, with no other here
            v.change({"voice": {"fr": "qwen3:ryan"}})
            with self.assertRaises(VoiceError) as e:
                b"".join(ask())
            self.assertEqual(e.exception.code, "no_free_card")
            self.assertIn("the voice: no card is free", str(e.exception))
            v.here.discard("voice:fr")

    @unittest.skipIf(os.name == "nt", "a stand-in of its program, with a shebang")
    def test_its_published_program(self):
        v = self.voice(0, here=set())
        v.cfg.speech = ""                                                    # no build of ours: speech.cpp's release, on the processor
        self.assertEqual(Voice.cards(v), [])
        f = self.dir / C.SPEECH_FOLDER / "speech"
        f.parent.mkdir(parents=True)
        f.write_text(f"#!/bin/sh\nexec {sys.executable} {HERE / 'fake_speech.py'} \"$@\"\n")
        f.chmod(0o644)                                                       # as a zip leaves it
        v.cards = lambda: []
        v.here.update(("listen", "ear:cohere-nano"))
        self.assertEqual(v.hear(sound(1.0, 900), "fr")["text"], "1.0 s fr.")

    def test_off_stops_everything(self):
        v = self.voice(0)
        v.change({"on": True, "language": "fr"})
        v.warm("fr")
        procs = [v.detectors, v.ear_now[2], *(m[2] for m in v.mouths.values())]
        self.assertTrue(all(p.alive() for p in procs))
        v.change({"on": False})
        self.assertFalse(any(p.alive() for p in procs))

    def test_not_idle_while_it_writes_a_recording_down(self):
        with mock.patch.object(V, "IDLE_S", 0.2), mock.patch.object(V, "WATCH_S", 0.05):
            v = self.voice(0)
            with v.at_work():
                d = v.listening()
                v.used = 0.0
                time.sleep(0.6)
                self.assertTrue(d.alive())
            end = time.monotonic() + 15
            while d.alive() and time.monotonic() < end:
                time.sleep(0.05)
            self.assertFalse(d.alive())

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
                "print([m for m in ('numpy', 'onnxruntime', 'serve.voice_session') if m in sys.modules])")
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT, timeout=60)
        self.assertEqual(out.stdout.strip(), "[]", out.stderr)


class State(Case):
    def test_what_is_needed(self):
        v = self.voice(0, here=set())
        self.assertEqual(v.needs(), ["listen", "filter", "ear:cohere-nano", "voice:fr", "voice:en"])     # "auto": a voice for each language
        v.change({"voice": {"fr": "qwen3:ryan", "en": "qwen3:aiden"}})
        self.assertEqual(v.needs(), ["listen", "filter", "ear:cohere-nano", "voice:qwen3"])              # one model speaks both
        v.change({"voice": {"fr": "pocket:estelle", "en": "pocket:alba"}})
        v.change({"language": "en", "voice": {"fr": "pocket-24l:estelle"}})
        self.assertEqual(v.needs(), ["listen", "filter", "ear:cohere-nano", "voice:en"])
        v.change({"language": "fr"})
        self.assertEqual(v.needs()[-1], "voice:fr-24l")
        v.change({"voice": {"fr": "qwen3:ryan"}})
        self.assertEqual(v.needs()[-1], "voice:qwen3")
        v.here.update({"listen", "ear:cohere"})
        self.assertEqual(v.needs(), ["filter", "voice:qwen3"])                           # an ear is here
        v.change({"who": "all"})
        self.assertEqual(v.needs(), ["voice:qwen3"])                                     # everyone is heard: no filter

    def test_the_state(self):
        v = self.voice(0)
        s = v.state()
        json.dumps(s)
        self.assertEqual(s["cards"], [{"index": 0, "free_mib": 10000, "chat": True}, {"index": 1, "free_mib": 32000, "chat": False}])
        self.assertEqual((s["places"]["ear"]["engine"], s["places"]["ear"]["where"]), ("cohere", "card:1"))
        self.assertEqual(set(s["places"]["voice"]), {"fr", "en"})
        self.assertEqual(s["needs"], [])
        self.assertEqual([e["id"] for e in s["ears"]], ["cohere-nano", "cohere"])
        self.assertEqual(s["items"]["voice:qwen3"]["installed"], True)

    def test_remove_stops_what_runs(self):
        v = self.voice(0)
        m = v.mouth("fr")
        with mock.patch.object(v.installer, "remove") as remove:
            v.remove("voice:fr")
        remove.assert_called_once_with("voice:fr")
        self.assertFalse(m.alive())


class CommandLine(Case):
    def asked(self, *words):
        """The voice a server started with these options has."""
        from serve.config import build_parser
        from serve.server import voice_of
        a = build_parser().parse_args(["--voice-dir", str(self.dir), *words])
        v = voice_of(a, OneRouter(Svc([0])))
        if v is not None:
            self.addCleanup(v.close)
        return v

    def test_its_options(self):
        self.assertEqual(self.asked().cfg.fixed, {})
        self.assertIsNone(self.asked("--voice-dir", "none"))
        v = self.asked("--voice", "on", "--voice-language", "fr", "--voice-name", "Lola", "--voice-ear", "cohere", "--voice-ear-place", "1",
                       "--voice-who", "all", "--no-voice-hands-free", "--voice-patience", "1.5", "--voice-thinking", "--voice-style", "", "--voice-speech", "/x/speech")
        self.assertEqual(v.cfg.fixed, {"on": True, "language": "fr", "voice": {"fr": "pocket:lola"}, "ear": "cohere", "ear_place": "card:1",
                                       "who": "all", "hands_free": False, "patience": 1.5, "thinking": True, "style": ""})
        self.assertEqual((v.cfg.speech, v.installer.items["ear:cohere"].files[0].name), ("/x/speech", "cohere-transcribe-2.1B-v2.0-Q8_0.gguf"))
        v = self.asked("--voice-name", "ryan", "--voice-place", "0", "--voice-tone", "calmly", "--voice-speech", "off")
        self.assertEqual(v.cfg.fixed, {"voice": {"fr": "qwen3:ryan", "en": "qwen3:ryan"}, "voice_place": "card:0", "voice_style": "calmly"})
        self.assertEqual(v.cfg.speech, "")
        self.assertIn("speech.cpp", v.installer.items["ear:cohere"].files[0].url)            # its own program then comes with it
        self.assertEqual(self.asked("--voice-name", "pocket-24l:estelle").cfg.fixed["voice"], {"fr": "pocket-24l:estelle"})      # where it speaks

    def test_a_wrong_one_is_said_with_its_name(self):
        for words, said in ((("--voice-language", "xx"), "--voice-language: auto, fr"), (("--voice-name", "nobody"), "--voice-name: 'pocket:nobody'"),
                            (("--voice-ear", "canary"), "--voice-ear: auto, cohere-nano"), (("--voice-ear-place", "x"), "--voice-ear-place: auto, cpu"),
                            (("--voice-place", "-1"), "--voice-place: auto, cpu"), (("--voice-patience", "9"), "--voice-patience: from 0.5"),
                            (("--voice-tone", "x" * 3000), "--voice-tone: at most")):
            with self.assertRaises(SystemExit) as e:
                self.asked(*words)
            self.assertIn(said, str(e.exception))


class Cards(Case):
    def test_the_cards_as_measured(self):
        svc = Svc([0])
        r = OneRouter(svc)
        v = Voice(VoiceConfig(str(self.dir), "speech"), r, self.dir / "kept.json")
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
            runs = types.SimpleNamespace(alive=lambda: True, stop=lambda: None)
            v.ear_now = ((), types.SimpleNamespace(card=1, engine="cohere"), runs)
            self.assertEqual(v.cards()[1].free_mib, 28000 + 2900)                        # what our ear holds is not lost to it
            v.mouths["*", "qwen3"] = ((), types.SimpleNamespace(card=1, engine="qwen3"), runs)
            self.assertEqual(v.cards()[1].free_mib, 28000 + 2900 + 1800)

    def test_before_the_models_are_checked(self):
        v = Voice(VoiceConfig(str(self.dir)), OneRouter(), self.dir / "kept.json")
        self.addCleanup(v.close)
        with mock.patch("serve.util.vram.gpu_count", lambda: 0):
            self.assertEqual(v.state()["cards"], [])


if __name__ == "__main__":
    unittest.main()
