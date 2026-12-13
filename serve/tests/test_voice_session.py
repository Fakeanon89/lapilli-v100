"""(Lapilli, v0.14) A voice conversation through this server's own HTTP: a client opens the WebSocket, speaks, reads what was
heard, gives an answer and gets its sound; interruptions, push to talk, what goes wrong, and who may open it. The detectors are
the real companion; the models and the published programs are the stand-ins of fixtures/voice."""
import http.client
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from serve import voice_session
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.router import Router
from serve.service import Service
from serve.tests.test_lifecycle import ResidentEngine
from serve.tests.voice_fakes import AROUND, CUT, HUM, LEFT_IN_THE_AIR, NOISE, SMALL_EAR, SPEECH, Client, OverRequests, PlainClient, a_voice, sound
from serve.util import websocket
from serve.util.text import ByteTokenizer

QWEN = Path(__file__).resolve().parents[2] / "serve/chat_template.jinja"


class Case(unittest.TestCase):
    CLIENT = Client
    key = ""

    def setUp(self):
        d = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)      # Windows: a companion just stopped holds its log a moment more
        self.addCleanup(d.cleanup)
        tok = ByteTokenizer()
        self.svc = Service(ResidentEngine(tok), tok, ChatTemplate.from_file(QWEN), model_name="chat")
        self.svc.gpu_indices = [0]
        self.svc.api_key = self.key
        self.router = Router([self.svc])
        self.voice = self.router.voice = a_voice(self, d.name, self.router, here=self.here())
        self.voice.change({"on": True, "language": "fr"})
        self.httpd = serve(self.router, port=0)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)
        self.port = self.httpd.server_port

    def here(self):
        return SMALL_EAR                                 # the processor's: no card is looked for

    def client(self, **kw):
        c = self.CLIENT(self, self.port, **kw)
        c.ready = c.until("ready")
        return c


class Talk(Case):
    def test_a_turn(self):
        c = self.client()
        self.assertEqual((c.ready["rate"], c.ready["lang"], c.ready["hold"], c.ready["voice"]), (24000, "fr", False, "pocket:estelle"))
        self.assertEqual((c.ready["ear"]["engine"], c.ready["ear"]["where"]), ("cohere-nano", "cpu"))
        c.hear(sound(1.0), sound(1.6, SPEECH), sound(0.6))
        heard = c.until("heard")
        self.assertEqual(c.kinds(), ["ready", "speech", "turn", "heard"])
        # 1.6 s of speech, the 0.4 s before it and the 0.2 s of silence that ended it
        self.assertAlmostEqual(heard["seconds"], 2.2, delta=0.06)
        self.assertEqual((heard["text"], heard["lang"]), (f"{heard['seconds']:.1f} s fr.", "fr"))
        self.assertEqual(c.got[-2]["why"], "over")
        self.assertAlmostEqual(heard["quiet"], 0.6, delta=0.06)                                      # all that came after the words
        for piece in ("Bonjour ! Il est", " 14 h 30.", "\n```\nco", "de\n```\n", "**Voilà** 🙂"):
            c.tell("say", id=1, text=piece)
        c.tell("said", id=1)
        done = c.until("spoken")
        said = [m["text"] for m in c.got if isinstance(m, dict) and m["type"] == "saying"]
        self.assertEqual(said, ["Bonjour !", "Il est 14 h 30.", "**Voilà** 🙂"])     # what the page shows
        # what the voice says, 80 ms a word by the stand-in: « Bonjour ! », « Il est quatorze heures trente. », « Voilà. », and
        # a reader's pause between two
        ks = [k for i, k, b in (m for m in c.got if isinstance(m, tuple))]
        self.assertEqual((sorted(ks), set(ks)), (ks, {0, 1, 2}))
        self.assertAlmostEqual(c.sounds(1), 8 * 0.08 + 3 * AROUND + 2 * 0.3, places=2)
        self.assertAlmostEqual(done["s"], c.sounds(1), places=2)

    def test_no_text_ends_a_conversation(self):
        c = self.client()
        c.tell("say", id=1, text="Il y a 18 446 744 073 709 551 616 cas. And 37,000,000,000,000 cells, 3017620422003 of them. ")
        c.tell("say", id=1, text="```\n2 ** 64. Oui. \n```\nVoilà. ")
        c.tell("said", id=1)
        c.until("spoken")
        self.assertIn("Voilà.", [m["text"] for m in c.got if isinstance(m, dict) and m["type"] == "saying"])
        with mock.patch("serve.voice_text.normalize", side_effect=IndexError("a rule with a fault")):
            c.tell("say", id=2, text="Trois mots ici. ")
            c.tell("said", id=2)
            self.assertGreater(c.until("spoken")["s"], 0.2)                                          # said as it is written
        with mock.patch.object(voice_session.Session, "_say", side_effect=RuntimeError("nobody expected it")):
            c.tell("say", id=3, text="x")
            self.assertEqual(c.until("error")["message"], "nobody expected it")                      # it says why before it closes
            self.assertEqual(c.until("bye")["why"], "broken")

    def test_two_turns_in_the_same_conversation(self):
        c = self.client()
        c.hear(sound(0.5), sound(1.0, SPEECH), sound(0.5))
        first = c.until("heard")
        c.hear(sound(0.5), sound(3.0, SPEECH), sound(0.5))
        second = c.until("heard")
        self.assertAlmostEqual(second["seconds"] - first["seconds"], 2.0, delta=0.1)                  # its own sound, no more

    def test_words_left_in_the_air(self):
        self.voice.change({"patience": 1.0})
        c = self.client()
        c.hear(sound(0.5), sound(1.0, SPEECH), sound(0.3, CUT), sound(0.7))
        c.until("speech")
        c.ws.sock.settimeout(1.0)
        self.assertIsNone(c.ws.receive())                                                             # the voice fell, the words did not
        c = self.client()
        c.hear(sound(0.5), sound(1.0, SPEECH), sound(0.3, CUT), sound(1.5))
        heard = c.until("heard")
        self.assertEqual((c.got[-2]["why"], heard["text"][-3:]), ("patience", "..."))
        c.got.clear()
        c.hear(sound(0.5), sound(1.0, SPEECH), sound(0.3, CUT), sound(0.6), sound(1.2, SPEECH), sound(0.5))
        heard = c.until("heard")                                                                      # it went on: one turn
        self.assertEqual(c.kinds(), ["speech", "speech", "turn", "heard"])
        self.assertAlmostEqual(heard["seconds"], 0.4 + 1.0 + 0.3 + 0.6 + 1.2 + 0.2, delta=0.1)

    def test_a_voice_left_in_the_air(self):
        self.voice.change({"patience": 2.0})
        c = self.client()
        c.hear(sound(0.5), sound(1.0, SPEECH), sound(0.3, LEFT_IN_THE_AIR), sound(0.8))
        c.until("speech")
        c.ws.sock.settimeout(1.0)
        self.assertIsNone(c.ws.receive())                                                             # not yet
        c = self.client()
        c.hear(sound(0.5), sound(1.0, SPEECH), sound(0.3, LEFT_IN_THE_AIR), sound(1.2))               # half the patience: its words are whole
        c.until("heard")
        self.assertEqual(c.got[-2]["why"], "over")

    def test_a_long_turn_is_written_a_part_at_a_time(self):
        c = self.client()
        heard, hear = [], self.voice.hear
        self.voice.hear = lambda pcm, lang, live: heard.append(round(len(pcm) / 32000, 1)) or hear(pcm, lang, live)
        c.hear(sound(0.5), sound(9.0, SPEECH), sound(0.3), sound(2.0, SPEECH), sound(0.3), sound(2.0, CUT), sound(0.3), sound(1.2, SPEECH), sound(0.5))
        out = c.until("heard")
        self.assertEqual(c.kinds(), ["ready", "speech", "speech", "speech", "speech", "turn", "heard"])
        self.assertEqual(heard, [9.6, 2.4, 4.7, 6.2])                                                 # the 9 s once; what follows with what precedes it
        self.assertEqual(out["text"], "9.6 s fr. 6.2 s fr.")
        self.assertAlmostEqual(out["seconds"], 15.7, delta=0.1)

    def test_a_listener_s_hum(self):
        c = self.client()
        c.hear(sound(0.5), sound(0.6, HUM), sound(0.4))
        c.until("silence")                                                                            # at the pause: the voice goes on
        self.assertEqual(c.kinds(), ["ready", "speech", "silence"])
        c.hear(sound(2.5))
        self.assertEqual(c.until("heard")["text"], "")
        self.assertNotIn("turn", c.kinds())
        c.hear(sound(0.6, HUM), sound(0.5), sound(1.0, SPEECH), sound(0.5))                           # « hum… oui, voilà. »: one turn
        self.assertTrue(c.until("heard")["text"].endswith("s fr."))

    def test_a_sneeze(self):
        c = self.client()
        c.hear(sound(0.5), sound(0.5, NOISE), sound(0.4))                                             # a voice, for the detectors
        c.until("silence")
        c.hear(sound(2.5))
        self.assertEqual(c.until("heard")["text"], "")
        self.assertNotIn("turn", c.kinds())

    def test_either_language(self):
        self.voice.change({"language": "auto"})
        c = self.client(start={"tongue": "en"})                                                       # the page's
        self.assertEqual((c.ready["lang"], c.ready["tongue"]), ("auto", "en"))
        c.hear(sound(0.5), sound(0.6, SPEECH), sound(0.5))                                            # a few words: in the conversation's language
        self.assertRegex(c.until("heard")["text"], r"^1\.[123] s en\.$")
        c.hear(sound(0.5), sound(3.0, SPEECH), sound(0.5))                                            # a sentence: in its own
        heard = c.until("heard")
        self.assertEqual((heard["text"][3:], heard["lang"]), (" s auto.", None))
        said, hear = ["Quelle heure est-il, et que fait-on ce soir ?"], self.voice.hear
        self.voice.hear = lambda pcm, lang, live: {**hear(pcm, lang, live), "text": said[0]}
        c.hear(sound(0.5), sound(3.0, SPEECH), sound(0.5))
        self.assertEqual(c.until("heard")["lang"], "fr")                                              # the conversation goes on in French
        self.voice.hear = hear
        c.hear(sound(0.5), sound(0.6, SPEECH), sound(0.5))
        self.assertRegex(c.until("heard")["text"], r"^1\.[123] s fr\.$")
        c = self.client(start={"tongue": "xx"})
        self.assertEqual(c.ready["tongue"], "fr")

    def test_a_noise(self):
        c = self.client()
        c.hear(sound(0.5), sound(0.1, SPEECH), sound(0.5))
        c.until("silence")
        self.assertNotIn("turn", c.kinds())

    def test_push_to_talk(self):
        c = self.client(hold=True)
        self.assertTrue(c.ready["hold"])
        c.hear(sound(0.3), sound(1.0, SPEECH), sound(3.0), sound(1.0, SPEECH))
        c.tell("commit")
        heard = c.until("heard")
        self.assertEqual(c.kinds(), ["ready", "speech", "turn", "heard"])
        self.assertAlmostEqual(heard["seconds"], 5.3, delta=0.1)
        c.tell("commit")
        c.until("silence")


class Speaking(Case):
    def test_an_interruption(self):
        c = self.client()
        c.tell("say", id=1, text="Une phrase slowly " + "mot " * 60 + ". Une autre. ")
        c.until("saying")
        while not c.sounds(1):
            c.next()
        c.tell("playing", on=True)
        c.hear(sound(0.2, SPEECH), sound(0.4))                                                       # too short to interrupt
        c.hear(sound(0.6, SPEECH))
        c.until("speech")
        c.tell("hush")
        c.tell("say", id=1, text="encore. ")                                                         # what was still on its way
        c.tell("say", id=2, text="Nouvelle réponse. ")
        c.tell("said", id=2)
        c.until("spoken")
        self.assertLess(c.sounds(1), 4.0)                                                            # of 5 s: cut
        self.assertEqual(c.kinds().count("saying"), 2)
        self.assertAlmostEqual(c.sounds(2), 0.16 + AROUND, places=2)
        order = [m[0] for m in c.got if isinstance(m, tuple)]
        self.assertEqual(order, sorted(order))                                                       # nothing of 1 after 2 began

    def test_the_voice_in_its_own_microphone(self):
        alike = [0.97]
        with mock.patch.object(voice_session.Echo, "likeness", lambda echo, pcm, at, there=True: (alike[0], 0.12)):
            c = self.client()
            c.tell("say", id=1, text="Bonjour.")
            c.tell("said", id=1)
            c.until("spoken")
            c.tell("playing", on=True)

            def loudspeaker(until):
                for _ in range(400):
                    c.hear(sound(0.032, SPEECH))
                    time.sleep(0.004)                                        # a turn it begins is forgotten before the next
                    if until():
                        return
            got = threading.Thread(target=c.until, args=("echo",))           # told once, after a second and a half of it
            got.start()
            loudspeaker(lambda: not got.is_alive())
            self.assertNotIn("speech", c.kinds())                            # nobody: the voice goes on
            alike[0] = 0.4                                                   # someone speaks over it
            got = threading.Thread(target=c.until, args=("speech",))
            got.start()
            loudspeaker(lambda: not got.is_alive())
            c.hear(sound(0.6, SPEECH), sound(0.8))
            heard = c.until("heard")
            self.assertLess(heard["seconds"], 1.5)                           # the echo is not in their turn
            self.assertEqual(c.kinds().count("echo"), 1)

    def test_an_answer_is_read_in_its_own_language(self):
        said, say = [], self.voice.say
        self.voice.say = lambda text, lang, voice=None, lead=0.0: said.append((lang, text)) or say(text, lang, voice, lead)

        def answer(c, ident, *pieces):
            said.clear()
            for p in pieces:
                c.tell("say", id=ident, text=p)
            c.tell("said", id=ident)
            c.until("spoken")
            return list(said)
        self.voice.change({"language": "auto"})
        c = self.client(start={"tongue": "en"})
        self.assertEqual(answer(c, 1, "Bonjour ! ", "Il est 14 h 30. "), [("fr", "Bonjour !"), ("fr", "Il est quatorze heures trente.")])
        self.assertEqual(answer(c, 2, "Paris. ", "It is 3 pm in the city. "), [("en", "Paris."), ("en", "It is three pm in the city.")])
        # one word does not change the reader in the middle of an answer, a sentence does
        self.assertEqual([x for x, _ in answer(c, 3, "En anglais, on dit ceci. ", "Hello! ", "How are you, and what do you do? ", "Voilà. ",
                                               "C'est ce que dit un Anglais. ")], ["fr", "fr", "en", "en", "fr"])
        self.voice.here.discard("voice:en")                                                          # no voice for it: the one there is
        c = self.client(start={"tongue": "en"})
        self.assertEqual(c.ready["tongue"], "fr")
        self.assertEqual([x for x, _ in answer(c, 1, "Paris. ", "How are you, and what do you do? ")], ["fr", "fr"])
        self.voice.here.add("voice:en")
        self.voice.change({"language": "fr"})
        c = self.client()
        self.assertEqual([x for x, _ in answer(c, 1, "How are you, and what do you do? ")], ["fr"])   # the language set

    def test_it_does_not_run_far_ahead(self):
        with mock.patch.object(voice_session, "AHEAD_S", 1.0):
            c = self.client()
            c.tell("say", id=1, text="mot " * 40 + ". ")
            c.tell("said", id=1)
            time.sleep(1.5)
            c.ws.ping()
            while c.sounds(1) < 1.0:
                c.next()
            c.ws.sock.settimeout(0.5)
            self.assertIsNone(c.ws.receive())                                                        # it waits to be heard
            self.assertLess(c.sounds(1), 1.2)

    def test_heard_it_goes_on(self):
        with mock.patch.object(voice_session, "AHEAD_S", 1.0):
            c = self.client()
            c.tell("say", id=1, text="mot " * 40 + ". ")
            c.tell("said", id=1)
            for s in (1.0, 2.0, 3.0):
                while c.sounds(1) < s:
                    c.next()
                c.tell("played", id=1, s=s)
            self.assertAlmostEqual(c.until("spoken")["s"], 40 * 0.08 + AROUND, places=2)

    def straying(self, *likes, pieces=4, wait=0.0, endless=False):
        """A voice that may lose its sentence: each time it says one, a little louder (endless: the second sentence does not stop, the first
        time); what the ear thinks of them, one after the other."""
        calls, likes = [], list(likes)

        def say(text, lang, voice=None, lead=0.0):
            calls.append(text)
            try:
                for _ in range(300 if endless and calls.count(text) == 1 and len(calls) == 2 else pieces):
                    time.sleep(wait)
                    yield np.full(2400, 1000 * calls.count(text), dtype="<i2").tobytes()     # a tenth of a second
            except GeneratorExit:
                calls.append("stopped")
                raise
        for name, what in (("say", say), ("strays", lambda lang: True), ("said_like", lambda pcm, text, lang: likes.pop(0))):
            p = mock.patch.object(self.voice, name, what)
            p.start()
            self.addCleanup(p.stop)
        return calls, likes

    def levels(self, c, ident):
        """What was heard of an answer: the level of each tenth of a second."""
        return [int(x) // 1000 for m in c.got if isinstance(m, tuple) and m[0] == ident for x in np.frombuffer(m[2], "<i2")[::2400]]

    def test_a_lost_sentence_is_said_again(self):
        calls, likes = self.straying(0.3, 0.97, pieces=20)
        c = self.client()
        c.tell("say", id=1, text="Une première phrase. Une deuxième. ")
        c.tell("said", id=1)
        self.assertEqual(c.until("spoken")["s"], 4.0)
        # the first at once, as it was made; the second whole, once the ear had written it: its second time
        self.assertEqual(calls, ["Une première phrase.", "Une deuxième.", "Une deuxième."])
        self.assertEqual(self.levels(c, 1), [1] * 20 + [2] * 20)
        self.assertEqual(likes, [])

    def test_the_closest_is_kept(self):
        calls, _ = self.straying(0.5, 0.2, 0.4, pieces=20)
        c = self.client()
        c.tell("say", id=1, text="Une première phrase. Une deuxième. ")
        c.tell("said", id=1)
        c.until("spoken")
        self.assertEqual((calls.count("Une deuxième."), self.levels(c, 1)), (3, [1] * 40))

    def test_a_name_is_not_said_three_times(self):
        calls, _ = self.straying(0.7, 0.68, pieces=20)                       # the ear spells it its own way, both times
        c = self.client()
        c.tell("say", id=1, text="Une première phrase. Une deuxième. ")
        c.tell("said", id=1)
        c.until("spoken")
        self.assertEqual((calls.count("Une deuxième."), self.levels(c, 1)), (2, [1] * 40))

    def test_one_that_does_not_stop_is_cut(self):
        calls, likes = self.straying(0.95, pieces=20, endless=True)          # half a minute of it: no need to hear that it is lost
        c = self.client()
        c.tell("say", id=1, text="Une première phrase. Une deuxième. ")
        c.tell("said", id=1)
        self.assertEqual(c.until("spoken")["s"], 4.0)
        self.assertEqual(calls, ["Une première phrase.", "Une deuxième.", "stopped", "Une deuxième."])
        self.assertEqual((self.levels(c, 1), likes), ([1] * 20 + [2] * 20, []))

    def late(self, *likes):
        """An answer whose first sentence has been heard whole when the ear says what it thinks of the second; the times that one was said."""
        calls, _ = self.straying(pieces=20)
        c, likes = self.client(), list(likes)

        def said_like(pcm, text, lang):
            c.tell("played", id=1, s=2.0)
            time.sleep(0.2)
            return likes.pop(0)
        with mock.patch.object(self.voice, "said_like", said_like):
            c.tell("say", id=1, text="Une première phrase. Une deuxième. ")
            c.tell("said", id=1)
            c.until("spoken")
        return calls.count("Une deuxième."), self.levels(c, 1)[20:]

    def test_a_lost_one_is_waited_for(self):
        self.assertEqual(self.late(0.2, 0.97), (2, [2] * 20))                # other words: a silence is better
        self.assertEqual(self.late(0.2, 0.4), (2, [2] * 20))                 # once, not for ever
        self.assertEqual(self.late(0.8), (1, [1] * 20))                      # a word too many: it is said as it is

    def test_no_time_to_check(self):
        calls, _ = self.straying(pieces=3)                                   # 0.3 s of it ahead: the second goes at once, the ear is not asked
        c = self.client()
        c.tell("say", id=1, text="Une première phrase. Une deuxième. ")
        c.tell("said", id=1)
        self.assertEqual(c.until("spoken")["s"], 0.6)
        self.assertEqual(calls, ["Une première phrase.", "Une deuxième."])

    def test_interrupted_while_it_is_checked(self):
        calls, _ = self.straying(0.95, pieces=30, wait=0.02)
        c = self.client()
        c.tell("say", id=1, text="Une première phrase. Une deuxième. ")
        c.tell("said", id=1)
        for _ in range(400):
            if "Une deuxième." in calls:
                break
            time.sleep(0.01)
        c.tell("hush")
        c.tell("say", id=2, text="Autre chose. ")
        c.tell("said", id=2)
        self.assertEqual(c.until("spoken")["id"], 2)
        self.assertEqual(calls, ["Une première phrase.", "Une deuxième.", "stopped", "Autre chose."])
        self.assertEqual(len(self.levels(c, 1)), 30)                         # nothing of the second was sent

    def test_an_answer_with_nothing_to_say(self):
        c = self.client()
        c.tell("say", id=1, text="```python\nprint(1)\n```\n🙂\n")
        c.tell("said", id=1)
        self.assertEqual(c.until("spoken")["s"], 0.0)
        self.assertNotIn("saying", c.kinds())


    def test_each_sentence_ends(self):
        c = self.client()
        c.tell("say", id=1, text="Une première phrase. Une deuxième phrase. ")
        c.tell("said", id=1)
        c.until("spoken")
        got = [m if isinstance(m, tuple) else (m["type"], m.get("k")) for m in c.got[1:]]
        self.assertEqual([x for i, x in enumerate(got) if len(x) == 2], [("saying", 0), ("sent", 0), ("saying", 1), ("sent", 1), ("spoken", None)])
        self.assertEqual({x[1] for x in got[got.index(("saying", 0)): got.index(("sent", 0))] if len(x) == 3}, {0})

    def test_one_that_is_cut_does_not(self):
        c = self.client()
        c.tell("say", id=1, text="slowly " * 50 + ". ")
        c.until("saying")
        c.tell("hush")
        c.tell("say", id=2, text="Autre chose. ")
        c.tell("said", id=2)
        c.until("spoken")
        self.assertEqual([(m["id"], m["k"]) for m in c.got if isinstance(m, dict) and m["type"] == "sent"], [(2, 0)])


class Trouble(Case):
    def test_signs_of_life_from_the_start(self):
        """The companions take a while to start: the client knows that its link is good."""
        warm = self.voice.warm
        with mock.patch.object(voice_session, "ALIVE_S", 0.05), mock.patch.object(self.voice, "warm", lambda *a: (time.sleep(0.5), warm(*a))):
            c = Client(self, self.port)
            c.until("ready")
            self.assertGreater(c.alive, 4)

    def test_wrong_messages(self):
        c = self.client()
        for text in ("not json", "[]", '{"type": "other"}', '{"type": "say"}', '{"type": "say", "id": 0, "text": "x"}',
                     '{"type": "say", "id": true, "text": "x"}', '{"type": "say", "id": 1, "text": 3}', '{"type": "played", "id": 1}'):
            c.ws.send_text(text)
            self.assertEqual(c.until("error")["what"], "message", text)
        c.tell("say", id=5, text="Bien. ")
        c.tell("said", id=5)
        c.until("spoken")
        c.tell("say", id=4, text="Trop tard. ")
        self.assertEqual(c.until("error")["what"], "message")

    def test_the_detectors_stop(self):
        c = self.client()
        self.voice.detectors.proc.kill()
        c.until("silence")
        c.hear(sound(0.5), sound(1.0, SPEECH), sound(0.5))
        self.assertTrue(c.until("heard")["text"])

    def test_the_voice_stops(self):
        c = self.client()
        for _, _, m in self.voice.mouths.values():
            m.proc.kill()
            m.proc.wait()
        c.tell("say", id=1, text="Une. Deux. ")
        c.tell("said", id=1)
        c.until("spoken")                                                                            # started again
        self.voice.here.discard("voice:fr")
        for _, _, m in self.voice.mouths.values():
            m.proc.kill()
            m.proc.wait()
        c.tell("say", id=2, text="Trois. Quatre. ")
        e = c.until("error")
        self.assertEqual((e["what"], e["code"]), ("voice", "missing"))
        c.hear(sound(0.5), sound(1.0, SPEECH), sound(0.5))
        c.until("heard")                                                                             # it still listens
        self.assertEqual(c.kinds().count("error"), 1)                                                # said once, not a sentence

    def test_a_missing_ear(self):
        self.voice.here -= {"ear:cohere-nano"}
        c = Client(self, self.port)
        e = c.until("error")
        self.assertEqual((e["what"], e["code"], e["place"]["engine"]), ("start", "missing", "cohere-nano"))
        self.assertEqual(c.next()["type"], "closed")
        self.assertEqual(self.voice.sessions, set())

    def test_what_nobody_expected(self):
        c = self.client()
        with mock.patch("traceback.print_exc") as said, mock.patch.object(self.voice, "hear", side_effect=TypeError("a defect")):
            c.hear(sound(0.5), sound(1.0, SPEECH), sound(0.5))
            e = c.until("error")
            self.assertEqual((e["what"], e["message"]), ("listen", "a defect"))
            self.assertEqual(c.until("bye")["why"], "broken")                                        # not a page that waits for ever
            self.assertEqual(c.next()["type"], "closed")
        said.assert_called_once()

    def test_the_client_leaves(self):
        c = self.client()
        c.tell("say", id=1, text="slowly " * 50 + ". ")
        c.until("saying")
        c.close()
        end = time.monotonic() + 5
        while self.voice.sessions and time.monotonic() < end:
            time.sleep(0.02)
        self.assertEqual(self.voice.sessions, set())
        self.assertEqual(self.voice.detectors.mics, {})

    def test_turned_off_meanwhile(self):
        c = self.client()
        self.voice.change({"on": False})
        self.assertEqual(c.until("bye")["why"], "off")
        self.assertEqual(c.next(), {"type": "closed", "code": 1001})
        c = Client(self, self.port)
        self.assertEqual(c.until("error")["code"], "off")


class TalkOverRequests(Talk):
    """The whole of it again, for a browser that refuses the WebSocket (serve/voice_http.py)."""
    CLIENT = PlainClient


class SpeakingOverRequests(Speaking):
    CLIENT = PlainClient


class Requests(Case):
    CLIENT = PlainClient

    def test_the_client_leaves(self):
        c = self.client()
        self.assertEqual(len(self.voice.sessions), 1)
        self.assertEqual(list(self.voice.talks), [c.ws.id])
        c.ws.close()                                                         # it says so
        for _ in range(100):
            if not self.voice.sessions and not self.voice.talks:
                break
            time.sleep(0.02)
        self.assertEqual((len(self.voice.sessions), self.voice.talks), (0, {}))

    def test_the_client_vanishes(self):
        with mock.patch.object(voice_session, "ALIVE_S", 0.1):
            c = self.client()
            c.ws.down.sock and c.ws.down.sock.close()
            c.ws.rfile.close()                                               # the answer's connection cut, nothing said
            for _ in range(200):
                if not self.voice.sessions:
                    break
                time.sleep(0.02)
            self.assertEqual(len(self.voice.sessions), 0)                    # seen at the next sign of life

    def test_signs_of_life(self):
        with mock.patch.object(voice_session, "ALIVE_S", 0.05), mock.patch.object(voice_session, "SILENT_S", 0.5):
            c = self.client()
            got = threading.Thread(target=c.until, args=("bye",))            # it says nothing, but gives them back
            got.start()
            end = time.monotonic() + 1.2
            while time.monotonic() < end:
                self.assertEqual(len(self.voice.sessions), 1)
                time.sleep(0.05)
            self.voice.change({"on": False})
            got.join(5)
            self.assertGreater(c.alive, 10)

    def test_what_is_refused(self):
        c = self.client()
        self.assertEqual(c.ws.post(b"B\x05\0\0\0abc"), 400)                  # longer than its request
        self.assertEqual(c.ws.post(b"Z\0\0\0\0"), 400)
        self.assertEqual(c.ws.post(b"T\x01\0\0\0\xff"), 400)                 # not a text
        self.assertEqual(c.ws.post(b"", "nobody"), 404)
        self.assertEqual(c.ws.post(b""), 204)
        c.ws.send_text("{")                                                  # a wrong message is said, as over a WebSocket
        self.assertEqual(c.until("error")["what"], "message")
        for start, headers, status in (({"type": "hello"}, {}, 400), ({"type": "start"}, {"Origin": "https://elsewhere.example"}, 403)):
            o = OverRequests(self.port, start, headers)
            self.addCleanup(o.down.close)
            self.assertEqual(o.status, status)

    def test_turned_off_meanwhile(self):
        c = self.client()
        self.voice.change({"on": False})
        self.assertEqual(c.until("bye")["why"], "off")
        self.assertEqual((c.next()["type"], c.ws.close_code), ("closed", 1001))
        self.assertEqual(c.ws.post(b""), 404)


class RequestsWithAKey(Case):
    key = "secret"

    def test_the_key_is_the_request_s(self):
        o = OverRequests(self.port, {"type": "start"})
        self.addCleanup(o.down.close)
        self.assertEqual(o.status, 401)
        c = PlainClient(self, self.port, headers={"Authorization": "Bearer secret"})
        self.assertEqual(c.until("ready")["lang"], "fr")


class Who(Case):
    def get(self, path="/api/voice/ws", **headers):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        c.request("GET", path, headers=headers)
        r = c.getresponse()
        out = r.status, json.loads(r.read() or b"null")
        c.close()
        return out

    HELLO = {"Upgrade": "websocket", "Connection": "Upgrade", "Sec-WebSocket-Version": "13",
             "Sec-WebSocket-Key": "dGhlIHNhbXBsZSBub25jZQ=="}

    def test_only_the_server_s_own_page(self):
        self.assertEqual(self.get()[0], 426)
        self.assertEqual(self.get(**self.HELLO, Origin="https://elsewhere.example")[0], 403)
        self.assertEqual(self.get(**self.HELLO, Origin="null")[0], 403)
        self.svc.trusted_origins = ["https://elsewhere.example"]
        with mock.patch.object(websocket, "upgrade", side_effect=ConnectionError):                   # it would be let in
            with self.assertRaises((http.client.HTTPException, ConnectionError)):
                self.get(**self.HELLO, Origin="https://elsewhere.example")

    def test_the_first_message(self):
        c = Client(self, self.port, start=False)
        c.tell("say", id=1, text="x")
        self.assertEqual(c.next(), {"type": "closed", "code": 1008})

    def test_not_too_many(self):
        cs = [self.client() for _ in range(4)]
        extra = Client(self, self.port)
        self.assertEqual(extra.until("error")["code"], "busy")
        cs[0].close()
        end = time.monotonic() + 5
        while len(self.voice.sessions) > 3 and time.monotonic() < end:
            time.sleep(0.02)
        self.client()

    def test_no_voice(self):
        self.router.voice = None
        self.assertEqual(self.get(**self.HELLO)[0], 404)
        self.assertEqual(self.get("/api/voice"), (200, {"configured": False}))


class WithAKey(Case):
    key = "clé-secrète"

    def test_the_key_comes_first(self):
        c = Client(self, self.port, key=self.key)
        c.until("ready")
        for kw in ({}, {"key": "wrong"}, {"key": None}):
            c = Client(self, self.port, **kw)
            self.assertEqual(c.next(), {"type": "closed", "code": 1008}, kw)


class Routes(Case):
    def call(self, method, path, body=None, **headers):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        c.request(method, path, json.dumps(body) if body is not None else None, {"Content-Type": "application/json", **headers})
        r = c.getresponse()
        raw = r.read()
        c.close()
        return r.status, raw if r.getheader("Content-Type") == "audio/wav" else json.loads(raw)

    def test_the_settings(self):
        code, s = self.call("GET", "/api/voice")
        self.assertEqual((code, s["configured"], s["settings"]["language"]), (200, True, "fr"))
        code, s = self.call("POST", "/api/voice", {"voice": {"fr": "pocket:lola"}})
        self.assertEqual((code, s["settings"]["voice"]["fr"]), (200, "pocket:lola"))
        code, e = self.call("POST", "/api/voice", {"voice": {"fr": "pocket:nobody"}})
        self.assertEqual(code, 400)
        self.assertIn("nobody", e["error"]["message"])
        self.assertEqual(self.call("POST", "/api/voice", {"on": False}, Origin="https://elsewhere.example")[0], 403)
        self.assertTrue(self.voice.on)
        m = self.call("GET", "/metrics")[1]
        self.assertEqual(m["voice"], {"on": True, "rev": self.voice.rev, "sessions": 0, "https": False})

    def test_a_sample(self):
        code, wav = self.call("POST", "/api/voice/sample", {"voice": "pocket:alba", "lang": "fr"})
        self.assertEqual((code, wav[:4], wav[8:16]), (200, b"RIFF", b"WAVEfmt "))
        self.assertEqual(self.call("POST", "/api/voice/sample", {"voice": "pocket:nobody", "lang": "fr"})[0], 400)

    def test_the_files(self):
        with mock.patch.object(self.voice.installer, "start", return_value={"state": "starting"}) as start:
            self.assertEqual(self.call("POST", "/api/voice/install", {"items": ["voice:en"], "accept": True})[0], 202)
        self.assertEqual(start.call_args[0], (["voice:en"], True))
        self.voice.here.discard("voice:en")
        self.assertEqual(self.call("POST", "/api/voice/install", {"items": ["voice:en"]})[0], 400)    # the licenses first
        self.assertEqual(self.call("POST", "/api/voice/install", {"items": ["http://x/y"], "accept": True})[0], 400)
        self.assertEqual(self.call("POST", "/api/voice/install/cancel", {})[0], 200)
        self.assertEqual(self.call("POST", "/api/voice/remove", {"item": "../x"})[0], 400)


if __name__ == "__main__":
    unittest.main()
