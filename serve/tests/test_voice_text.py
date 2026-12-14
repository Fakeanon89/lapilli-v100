"""(Lapilli, v0.14, the voice) What the voice says: numbers, times, dates and units in words, the Markdown taken off, and the
stream cut into sentences while the model writes. Pocket TTS reads no digit at all (measured: « au 12 mars à 15 h » came out
as noise), so the guarantee below matters: in French and English, no digit is ever left."""
import re
import time
import unittest

from serve import voice_text as vt


class FrenchNumbers(unittest.TestCase):
    def test_the_hard_ones(self):
        for n, words in ((0, "zéro"), (16, "seize"), (17, "dix-sept"), (21, "vingt et un"), (22, "vingt-deux"), (70, "soixante-dix"),
                         (71, "soixante et onze"), (72, "soixante-douze"), (80, "quatre-vingts"), (81, "quatre-vingt-un"),
                         (91, "quatre-vingt-onze"), (99, "quatre-vingt-dix-neuf"), (100, "cent"), (101, "cent un"),
                         (180, "cent quatre-vingts"), (200, "deux cents"), (201, "deux cent un"), (1000, "mille"),
                         (1980, "mille neuf cent quatre-vingts"), (2000, "deux mille"), (2026, "deux mille vingt-six"),
                         (200_000, "deux cent mille"), (1_000_000, "un million"), (3_200_000, "trois millions deux cent mille")):
            self.assertEqual(vt.fr_number(n), words, n)
        self.assertEqual(vt.fr_number(21, feminine=True), "vingt et une")
        self.assertEqual(vt.fr_number(-7), "moins sept")

    def test_ordinals(self):
        for n, words in ((1, "premier"), (2, "deuxième"), (5, "cinquième"), (9, "neuvième"), (21, "vingt et unième"),
                         (80, "quatre-vingtième"), (100, "centième")):
            self.assertEqual(vt.fr_ordinal(n), words, n)
        self.assertEqual(vt.fr_ordinal(1, feminine=True), "première")


class FrenchText(unittest.TestCase):
    def says(self, written, spoken):
        self.assertEqual(vt.spoken(written, "fr"), spoken, written)

    def test_times_dates_phones(self):
        self.says("Le rendez-vous est fixé au 12 mars à 15 h, au 3e étage.",
                  "Le rendez-vous est fixé au douze mars à quinze heures, au troisième étage.")
        self.says("À 14h30, puis à 9 h 05.", "À quatorze heures trente, puis à neuf heures cinq.")
        self.says("Il est 1 h, ou 0h15.", "Il est une heure, ou zéro heure quinze.")
        self.says("Le 01/12/2026, ou 2026-12-12.", "Le premier décembre deux mille vingt-six, ou douze décembre deux mille vingt-six.")
        self.says("le 12/03", "le douze mars.")
        self.says("Appelle le 06 12 34 56 78.", "Appelle le zéro six, douze, trente-quatre, cinquante-six, soixante-dix-huit.")
        self.says("Le 1er janvier, la 1re fois, le 21e jour.", "Le premier janvier, la première fois, le vingt et unième jour.")

    def test_ranges_units_signs(self):
        self.says("Entre 14h-16h.", "Entre quatorze heures et seize heures.")
        self.says("De 10-20 % en 5-10 min.", "De dix à vingt pour cent en cinq à dix minutes.")
        self.says("3,5 km à 70 °C, 1 ms, 21 min, 2 Go, 5 €, -3 °C.",
                  "trois virgule cinq kilomètres à soixante-dix degrés Celsius, une milliseconde, vingt et une minutes, "
                  "deux gigaoctets, cinq euros, moins trois degrés Celsius.")
        self.says("2 998 jetons/s, n°5, R&D, 2 + 2 = 4.",
                  "deux mille neuf cent quatre-vingt-dix-huit jetons par seconde, numéro cinq, R et D, deux plus deux égale quatre.")

    def test_names_and_versions(self):
        self.says("La V100 fait tourner Qwen3.6-35B-A3B, v0.13.0, GPT-4 et x86 à 16K.",
                  "La V cent fait tourner Qwen trois point six trente-cinq B A trois B, v zéro point treize point zéro, GPT quatre "
                  "et x quatre-vingt-six à seize K.")

    def test_markdown_is_not_read(self):
        self.says("## Titre\n\nVoici **deux** `points` :\n- un\n- [lien](https://exemple.fr/a?b=1)\n\n```python\nprint(42)\n```\n"
                  "| A | B |\n|---|---|\n| 1 | 2 |\n\nFin 🙂 https://exemple.fr",
                  "Titre. Voici deux points : un. lien. A, B. un, deux. Fin.")


class EnglishText(unittest.TestCase):
    def says(self, written, spoken):
        self.assertEqual(vt.spoken(written, "en"), spoken, written)

    def test_numbers(self):
        self.says("It reads 2,998 tokens/s at 16K, 10-20% faster.",
                  "It reads two thousand nine hundred ninety-eight tokens per second at sixteen K, ten to twenty percent faster.")
        self.says("Between 3:05-4:00, the 2nd run took 1.5 s.",
                  "Between three oh five and four o'clock, the second run took one point five seconds.")
        self.says("On 2026-12-12, the 21st test.", "On December twelfth, two thousand twenty-six, the twenty-first test.")
        self.assertEqual(vt.en_ordinal(1), "first")
        self.assertEqual(vt.en_ordinal(20), "twentieth")
        self.assertEqual(vt.en_ordinal(12), "twelfth")


class NoDigitIsLeft(unittest.TestCase):
    def test_french_and_english(self):
        texts = ["Le 12 mars à 15 h", "06 12 34 56 78", "V100, A3B, RTX 5090, mp4, 4K", "3/4 de 1 000 000", "192.168.1.1:8080",
                 "v0.13.0-v100.1", "10^3 et 2^10", "Q4_K_M, IQ4_XS", "1,234.56", "0,05 %", "2026-12-12T00:35:45", "« 14h30 » ?",
                 "x=3.14159265358979", "commit ef26df5b9", "100 %", "H2O, CO2", "$5.50 ou 12,99 €", "1ère, 2ème, 3e", "007"]
        for lang in ("fr", "en"):
            for x in texts:
                said = vt.spoken(x, lang)
                self.assertFalse(re.search(r"\d", said), f"{lang}: {x!r} -> {said!r}")

    def test_other_languages_are_left_alone(self):
        self.assertEqual(vt.normalize("Am 12. März um 15 Uhr", "de"), "Am 12. März um 15 Uhr")


class TheStream(unittest.TestCase):
    TEXT = ("Bonjour ! M. Dupont arrive à 15 h. Voici un exemple, e.g. celui-ci :\n```python\nprint('3. non')\n```\n"
            "Il y a deux points :\n1. Le premier. Il est court.\n2. Le second, qui est beaucoup plus long, avec des virgules, "
            "des détails et encore des mots.\n\nVoilà, c'est tout.")

    def pieces(self, text, step, lang="fr"):
        s = vt.Sentences(lang)
        out = []
        for i in range(0, len(text), step):
            out += s.feed(text[i:i + step])
        return out + s.flush()

    def test_nothing_is_lost_whatever_the_steps(self):
        want = " ".join(re.sub(r"(?s)```.*?```", "", self.TEXT).split())                               # but the code, which is not said
        for step in (1, 2, 3, 7, 50, 1000):
            got = " ".join(" ".join(self.pieces(self.TEXT, step)).split())
            self.assertEqual(got, want, f"step {step}")

    def test_the_first_sentence_leaves_at_once(self):
        s = vt.Sentences("fr")
        self.assertEqual(s.feed("Bonjour"), [])
        self.assertEqual(s.feed(" !"), [])
        self.assertEqual(s.feed(" Je"), ["Bonjour !"])             # the end needs what follows to be sure

    def test_a_long_first_sentence_leaves_at_a_comma(self):
        s = vt.Sentences("fr")
        out = s.feed("Je regarde ça tout de suite, et je te réponds dès que le modèle a fini de lire le message entier")
        self.assertEqual(out, ["Je regarde ça tout de suite,"])

    def test_abbreviations_and_decimals_do_not_cut(self):
        # each sentence leaves as soon as it ends (the voice does not wait), never inside « M. » or « 1,8 »
        self.assertEqual(self.pieces("M. Dupont est là. Il mesure 1,8 m. Voilà.", 1), ["M. Dupont est là.", "Il mesure 1,8 m.", "Voilà."])
        self.assertEqual(self.pieces("It is 3.5 times faster, e.g. here. Done.", 1, "en")[0], "It is 3.5 times faster, e.g. here.")

    def test_the_sentences_before_a_code_block_are_not_held(self):
        s = vt.Sentences("fr")
        self.assertEqual(s.feed("Voici le code"), [])
        self.assertEqual(s.feed(" :\n```python\nprint("), ["Voici le code :"])
        self.assertEqual(s.feed("1)\n"), [])
        self.assertEqual(s.feed("```\nFin. "), ["Fin."])

    def test_what_follows_a_code_block_is_said(self):
        for code in ("```python\nprint('Hello. World')  # Trois. Oui. Non ?\n```", "~~~\na. b. c.\n~~~", "```` md\n```\nOui. Non.\n```\n````", "  ```\nUn. Deux.\n\n  ```  ",
                     "```npm install. Voilà. ```", "```\n" + "x = 1. y = 2. " * 400 + "\n```"):
            text = f"Voici le code. Le voilà :\n{code}\nEt ensuite, c'est fini. Tu vois ? Oui."
            for step in (1, 2, 5, 11, 100000):
                said = " ".join(self.pieces(text, step))
                self.assertEqual(" ".join(said.split()), "Voici le code. Le voilà : Et ensuite, c'est fini. Tu vois ? Oui.", (code[:30], step))
        for step in (1, 7, 1000):                                                                     # one that never closes takes the rest
            self.assertEqual(" ".join(self.pieces("Voilà :\n```python\nprint(1). Oui. \n# fin", step)), "Voilà :")
        self.assertEqual(self.pieces("Tape `ls`, puis ```cat```. Voilà.", 1)[-1], "Voilà.")             # in a sentence: no block
        for text, want in (("Lance-le.\n```npm start``` démarre le serveur. Voilà.", "Lance-le. démarre le serveur. Voilà."),       # the rest of its line
                           ("Le titre.\n```\nTitre\n~~~~~\n```\nLa suite. Oui.", "Le titre. La suite. Oui."),                        # marks that close nothing
                           ("Voici.\r\n```\r\nx = 1. y.\r\n```\r\nIl le règle. C'est tout.\r\n", "Voici. Il le règle. C'est tout."),      # Windows' line ends
                           ("Un.\n```a. b``` deux.\n```c. d``` trois", "Un. deux. trois")):
            for step in (1, 2, 3, 4, 6, 9, 1000):
                self.assertEqual(" ".join(" ".join(self.pieces(text, step)).split()), want, (text, step))
            lines = vt.Sentences("fr")
            got = [p for line in text.splitlines(keepends=True) for p in lines.feed(line)] + lines.flush()
            self.assertEqual(" ".join(" ".join(got).split()), want, text)

    def test_an_address_is_not_said(self):
        key = "a1b2c3d4" * 60
        for text in (f"Voir https://x.example/{key}/{key} et voilà. Oui.", f"Voir (www.x.example/{key}). Ensuite, oui."):
            for step in (1, 3, 8, 50, 5000):
                said = " ".join(vt.spoken(p, "fr") for p in self.pieces(text, step))
                self.assertNotIn("b deux", said, (text[:40], step))                                     # none of its letters
                self.assertRegex(said, r"(voilà\. Oui|Ensuite, oui)\.$", (text[:40], step))

    def test_a_long_first_sentence(self):
        for text in ("Il était une fois, dans un pays lointain, un roi " + "qui marchait, et marchait encore " * 130 + "jusqu'au soir. Fin.", "x" * 65000 + ", oui."):
            pieces = self.pieces(text, len(text))
            self.assertLessEqual(max(map(len, pieces)), vt.NEAR)
            self.assertEqual("".join("".join(pieces).split()), "".join(text.split()))

    def test_a_long_text_costs_its_length(self):
        texts = ["Il pleut, et le vent souffle encore sur la plage. " * 1300, "x" * 65536, "a1" * 32768, "Voilà une phrase sans aucune fin " * 1900, "```\n" + "z = 1. " * 9000,
                 "x" * 65000 + ", oui.", "https://x.fr/" + "a1" * 30000, "mmm " * 16000 + "oui", "9" * 65536, "1 234 567 890 123 456 789 " * 2500, "- un\n" * 13000, "**a " * 16000, "[a](" * 16000, "<b" * 30000, "a-" * 32000]
        for text in texts:
            t0 = time.process_time()
            pieces = self.pieces(text, len(text))
            said = [vt.spoken(p, lang) for p in pieces for lang in ("fr", "en")]
            self.assertLess(time.process_time() - t0, 3.0, text[:20])                                   # it was up to 49 s
            self.assertTrue(all(len(p) <= vt.NEAR for p in pieces), text[:20])
            self.assertFalse(any(c.isdigit() for s in said for c in s), text[:20])

    def test_a_long_hum_is_read_at_once(self):
        t0 = time.process_time()
        for w in ("mmm", "mm-hmm", "euh", "ha"):
            vt.without_fillers("Alors " + f"{w} " * 400 + "d'accord.")
        self.assertLess(time.process_time() - t0, 1.0)                                                # eighteen took a quarter of a second, each two more, nine times that
        self.assertEqual(vt.without_fillers("Alors mmm mmm mmm d'accord."), "Alors d'accord.")


class Heard(unittest.TestCase):
    """Words as the ears wrote them of real spoken requests (MInDS-14, CC BY 4.0), up to a pause."""

    def test_words_left_in_the_air(self):
        for s in ("Bonjour, j'appelle car j'aimerais...", "Est-ce que ma carte me permet de faire des...", "Bonjour. J'appelle pour demander si ma carte",
                  "Combien je peux retirer maximum au", "l'argent qui est disponible pour mes futurs achats,", "Le montant de la facture est…",
                  "Can you tell me if my", "Ich möchte wissen, ob"):
            self.assertTrue(vt.unfinished(s), s)
        for s in ("J'avais changé d'adresse euh.", "Le montant que je peux retirer euh ?", "Euh, hum.", "I want to pay, um."):       # they look for a word
            self.assertTrue(vt.unfinished(s), s)

    def test_whole_sentences(self):
        for s in ("Oui.", "Je souhaite changer mon adresse.", "Quelle heure est-il ?", "Merci beaucoup !", "Il a dit « non ».", "Elle a dit : « Non. »", "(Oui.)",
                  "Je voudrais en annuler un.", "Where are you from?", "你好。", ""):
            self.assertFalse(vt.unfinished(s), s)



class Fillers(unittest.TestCase):
    def test_what_was_said_is_written_without_them(self):                 # as the ear wrote people who spoke to a bank (MInDS-14)
        for raw, want in (
                ("Bonjour, euh j'appelle euh car j'aimerais euh.", "Bonjour, j'appelle car j'aimerais…"),
                ("Donc voilà, euh, je voulais savoir euh... si c'est possible.", "Donc voilà, je voulais savoir si c'est possible."),
                ("Euh je n'arrive plus à l'utiliser.", "Je n'arrive plus à l'utiliser."), ("Hum, oui.", "Oui."), ("Oui euh, non.", "Oui, non."),
                ("C'est fait. Euh vous voulez autre chose ?", "C'est fait. Vous voulez autre chose ?"), ("Non euh euh, si.", "Non, si."),
                ("Je vous appelle car je suis euh je suis partie en Suède.", "Je vous appelle car je suis partie en Suède."),
                ("au niveau des des retraits, et et si je peux", "Au niveau des retraits, et si je peux"), ("Euh...", ""), ("Euh, hum.", ""),
                ("Pouvez-vous pouvez-vous m'aider ?", "Pouvez-vous m'aider ?"), ("Est-ce que est-ce qu'on peut", "Est-ce que est-ce qu'on peut"),
                ("I would like I would like to pay.", "I would like to pay."),
                ("I I want to, um, pay my my bill, uh.", "I want to, pay my bill…")):
            self.assertEqual(vt.without_fillers(raw), want)

    def test_words_are_left_alone(self):
        for s in ("Nous nous sommes vus, vous vous trompez.", "Le museum et l'humeur du maximum.", "Il est très très tard.", "Non, non.", "Ah bon ?",
                  "L'été, c'est où ?", "Hein ?", "D'un euro à l'autre.", "Hello there.",
                  "Mon code est 12 34 12 34.", "Le vingt-deux vingt-deux.", "Zéro six zéro six douze."):
            self.assertEqual(vt.without_fillers(s), s)


class SaidOverIt(unittest.TestCase):
    def test_what_is_for_the_voice(self):
        said = ["Oui, un seul, à seize heures.", "Veux-tu que je te prévienne un quart d'heure avant ?"]
        for text, lang, before, want in (("Stop !", "fr", said, True), ("Attends…", "fr", said[:1], True), ("Non, merci.", "fr", said[:1], True), ("Arrête, j'ai compris.", "fr", [], True),
                                         ("Oui.", "fr", said, True), ("Oui.", "fr", said[:1], False),                  # an answer, when it has asked
                                         ("D'accord.", "fr", said, True), ("D'accord ?", "fr", said[:1], False),
                                         ("C'est ça ?", "fr", said, False), ("Voilà.", "fr", said, False), ("", "fr", said, False),
                                         ("Non.", "fr", ["Non, je ne crois pas."], False),                              # its own word, come back
                                         ("Wait!", "en", ["It is sunny."], True), ("Yes.", "en", ["Do you want more?"], True), ("Yes.", "en", ["It is sunny."], False),
                                         ("Stop.", "de", [], False)):
            self.assertEqual(vt.meant(text, lang, before), want, (text, before))


if __name__ == "__main__":
    unittest.main()
