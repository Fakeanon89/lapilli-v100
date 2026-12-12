"""(Lapilli, v0.14, the voice) What the voice says, made from what the model writes.

A model writes for the eye: Markdown, code, links, numbers in digits, units, emojis. Some voices read none of it (Pocket TTS
reads "au 12 mars à 15 h" as noise, measured on the 240), and none should read a code block aloud. This module makes the
spoken text, in three steps, all plain functions:
  - speakable(text): the Markdown taken off (headings, emphasis, list markers, tables, links kept as their words, bare
    addresses and HTML dropped, code blocks dropped, inline code kept as its words), emojis dropped;
  - normalize(text, lang): numbers, ordinals, decimals, times, percents, degrees, currencies and common units in words, for
    French ("fr") and English ("en"); another language keeps its digits (a voice of that language reads them, or not);
  - Sentences: the stream cut into sentences as the model writes, so the voice speaks the first one while the model is still
    writing; the first comes as soon as it can, the next ones are whole sentences.
Nothing here changes what the model writes or what the page shows: only what the voice says."""
from __future__ import annotations

import re
import unicodedata

# ---------------------------------------------------------------------------------------------------------------- French
_FR_UNITS = ["zéro", "un", "deux", "trois", "quatre", "cinq", "six", "sept", "huit", "neuf", "dix", "onze", "douze",
             "treize", "quatorze", "quinze", "seize"]
_FR_TENS = {2: "vingt", 3: "trente", 4: "quarante", 5: "cinquante", 6: "soixante"}


def _fr_below_100(n: int) -> str:
    if n <= 16:
        return _FR_UNITS[n]
    if n < 20:
        return "dix-" + _FR_UNITS[n - 10]
    tens, unit = divmod(n, 10)
    if tens in _FR_TENS:
        if unit == 0:
            return _FR_TENS[tens]
        if unit == 1:
            return _FR_TENS[tens] + " et un"
        return _FR_TENS[tens] + "-" + _FR_UNITS[unit]
    if tens == 7:                                       # 70-79: soixante-dix, soixante et onze, soixante-douze…
        return "soixante et onze" if unit == 1 else "soixante-" + _fr_below_100(10 + unit)
    if n == 80:                                         # 80-99: quatre-vingts, quatre-vingt-un, quatre-vingt-dix…
        return "quatre-vingts"
    return "quatre-vingt-" + _fr_below_100(n - 80)


def _fr_below_1000(n: int, final: bool) -> str:
    hundreds, rest = divmod(n, 100)
    if hundreds == 0:
        return _fr_below_100(rest)
    head = "cent" if hundreds == 1 else _FR_UNITS[hundreds] + " cent"
    if rest == 0:
        # « deux cents », but « deux cent mille » : cent takes an s only at the very end of the number
        return head + ("s" if hundreds > 1 and final else "")
    return head + " " + _fr_below_100(rest)


def fr_number(n: int, feminine: bool = False) -> str:
    """A whole number in French words (« vingt et une » when feminine: « vingt et une heures »)."""
    if n < 0:
        return "moins " + fr_number(-n, feminine)
    if n == 0:
        return "zéro"
    parts = []
    for size, one, many in ((10 ** 9, "un milliard", "milliards"), (10 ** 6, "un million", "millions")):
        q, n = divmod(n, size)
        if q:
            parts.append(one if q == 1 else fr_number(q) + " " + many)
    q, n = divmod(n, 1000)
    if q:
        parts.append("mille" if q == 1 else _fr_below_1000(q, final=False) + " mille")
    if n:
        parts.append(_fr_below_1000(n, final=True))
    words = " ".join(parts)
    if feminine and (words == "un" or words.endswith(" un") or words.endswith("-un")):
        words = words[:-2] + "une"
    return words


def fr_ordinal(n: int, feminine: bool = False) -> str:
    if n == 1:
        return "première" if feminine else "premier"
    w = fr_number(n)
    if w.endswith("cinq"):
        return w + "uième"
    if w.endswith("neuf"):
        return w[:-1] + "vième"
    if w.endswith("quatre-vingts") or w.endswith("cents"):
        w = w[:-1]
    if w.endswith("e"):
        w = w[:-1]
    return w + "ième"


# --------------------------------------------------------------------------------------------------------------- English
_EN_UNITS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
             "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
_EN_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]


def _en_below_1000(n: int) -> str:
    hundreds, rest = divmod(n, 100)
    words = []
    if hundreds:
        words.append(_EN_UNITS[hundreds] + " hundred")
    if rest:
        if rest < 20:
            words.append(_EN_UNITS[rest])
        else:
            t, u = divmod(rest, 10)
            words.append(_EN_TENS[t] + ("-" + _EN_UNITS[u] if u else ""))
    return " ".join(words)


def en_number(n: int) -> str:
    if n < 0:
        return "minus " + en_number(-n)
    if n == 0:
        return "zero"
    parts = []
    for size, name in ((10 ** 12, "trillion"), (10 ** 9, "billion"), (10 ** 6, "million"), (1000, "thousand")):
        q, n = divmod(n, size)
        if q:
            parts.append(_en_below_1000(q) + " " + name)
    if n:
        parts.append(_en_below_1000(n))
    return " ".join(parts)


def en_ordinal(n: int) -> str:
    w = en_number(n)
    for end, repl in (("one", "first"), ("two", "second"), ("three", "third"), ("five", "fifth"), ("eight", "eighth"),
                      ("nine", "ninth"), ("twelve", "twelfth")):
        if w.endswith(end):
            return w[: -len(end)] + repl
    if w.endswith("y"):
        return w[:-1] + "ieth"
    return w + "th"


def number_words(n: int, lang: str, feminine: bool = False) -> str:
    return fr_number(n, feminine) if lang == "fr" else en_number(n)


# -------------------------------------------------------------------------------------------------------- Markdown → words
_FENCE = re.compile(r"(^|\n)[ \t]*(```|~~~)[^\n]*\n.*?(\n[ \t]*\2[ \t]*(?=\n|$)|$)", re.S)
_LINK = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")
_URL = re.compile(r"\b(?:https?://|www\.)\S+", re.I)
_HTML = re.compile(r"</?[A-Za-z][^>]*>")
_EMPH = re.compile(r"(\*\*|__|\*|_|~~)(?=\S)(.+?)(?<=\S)\1")
_HEAD = re.compile(r"^[ \t]*#{1,6}[ \t]+", re.M)
_ITEM = re.compile(r"^[ \t]*(?:[-*+•]|\d{1,3}[.)])[ \t]+", re.M)
_QUOTE = re.compile(r"^[ \t]*>[ \t]?", re.M)
_RULE = re.compile(r"^[ \t]*(?:[-*_][ \t]*){3,}$", re.M)
_TABLE_SEP = re.compile(r"^[ \t]*\|?[ \t]*:?-{2,}:?[ \t]*(\|[ \t]*:?-{2,}:?[ \t]*)*\|?[ \t]*$", re.M)


def _is_emoji(ch: str) -> bool:
    o = ord(ch)
    return (0x1F000 <= o <= 0x1FAFF or 0x2600 <= o <= 0x27BF or 0xFE00 <= o <= 0xFE0F or o == 0x200D
            or 0x1F1E6 <= o <= 0x1F1FF or 0xE0020 <= o <= 0xE007F)


def speakable(text: str) -> str:
    """The words of a Markdown answer, for a voice: no code blocks, no markup, no addresses, no emojis. Lines become
    sentences (an item of a list, a line of a table, a heading: each ends with a full stop if it had none)."""
    t = _FENCE.sub(r"\1", text)
    t = _LINK.sub(r"\1", t)
    t = _URL.sub("", t)
    t = _HTML.sub("", t)
    t = _RULE.sub("", t)
    t = _TABLE_SEP.sub("", t)
    t = _HEAD.sub("", t)
    t = _QUOTE.sub("", t)
    t = _ITEM.sub("", t)
    for _ in range(2):                                   # **bold *with italic* inside**
        t = _EMPH.sub(r"\2", t)
    t = t.replace("`", "")
    t = "".join(ch for ch in t if not _is_emoji(ch))
    lines = []
    for line in t.split("\n"):
        line = line.strip().strip("|").strip()
        if not line:
            continue
        line = re.sub(r"\s*\|\s*", ", ", line)          # a table row: its cells, one after the other
        if not re.search(r"[.!?…:;,]$", line):
            line += "."
        lines.append(line)
    return re.sub(r"[ \t]{2,}", " ", " ".join(lines)).strip()


# ---------------------------------------------------------------------------------------------------------- numbers → words
_NBSP = "   "
_UNITS = {   # symbol: (fr singular, fr plural, en singular, en plural)
    "km": ("kilomètre", "kilomètres", "kilometer", "kilometers"), "cm": ("centimètre", "centimètres", "centimeter", "centimeters"),
    "mm": ("millimètre", "millimètres", "millimeter", "millimeters"), "kg": ("kilo", "kilos", "kilogram", "kilograms"),
    "Go": ("gigaoctet", "gigaoctets", "gigabyte", "gigabytes"), "Mo": ("mégaoctet", "mégaoctets", "megabyte", "megabytes"),
    "Ko": ("kilooctet", "kilooctets", "kilobyte", "kilobytes"), "To": ("téraoctet", "téraoctets", "terabyte", "terabytes"),
    "GB": ("gigaoctet", "gigaoctets", "gigabyte", "gigabytes"), "MB": ("mégaoctet", "mégaoctets", "megabyte", "megabytes"),
    "Gio": ("gibioctet", "gibioctets", "gibibyte", "gibibytes"), "Mio": ("mébioctet", "mébioctets", "mebibyte", "mebibytes"),
    "GiB": ("gibioctet", "gibioctets", "gibibyte", "gibibytes"), "MiB": ("mébioctet", "mébioctets", "mebibyte", "mebibytes"),
    "s": ("seconde", "secondes", "second", "seconds"), "ms": ("milliseconde", "millisecondes", "millisecond", "milliseconds"), "min": ("minute", "minutes", "minute", "minutes"),
    "km/h": ("kilomètre heure", "kilomètres heure", "kilometer per hour", "kilometers per hour"),
    "W": ("watt", "watts", "watt", "watts"), "kW": ("kilowatt", "kilowatts", "kilowatt", "kilowatts"),
    "V": ("volt", "volts", "volt", "volts"), "Hz": ("hertz", "hertz", "hertz", "hertz"),
    "MHz": ("mégahertz", "mégahertz", "megahertz", "megahertz"), "GHz": ("gigahertz", "gigahertz", "gigahertz", "gigahertz"),
    "€": ("euro", "euros", "euro", "euros"), "$": ("dollar", "dollars", "dollar", "dollars"),
    "£": ("livre", "livres", "pound", "pounds"), "%": ("pour cent", "pour cent", "percent", "percent"),
    "°C": ("degré Celsius", "degrés Celsius", "degree Celsius", "degrees Celsius"),
    "°F": ("degré Fahrenheit", "degrés Fahrenheit", "degree Fahrenheit", "degrees Fahrenheit"),
    "°": ("degré", "degrés", "degree", "degrees"),
}
_FR_FEMININE = {"s", "ms", "min", "£"}
_UNIT_RE = "|".join(re.escape(u) for u in sorted(_UNITS, key=len, reverse=True))
# a number: digits grouped by spaces (French) or commas (English) or plain, then a decimal part ("," in French, "." in English)
_NUM_FR = rf"\d{{1,3}}(?:[ {_NBSP}]\d{{3}})+|\d+"
_NUM_EN = r"\d{1,3}(?:,\d{3})+|\d+"


def _int(s: str) -> int:
    return int(re.sub(rf"[ ,{_NBSP}]", "", s))


def _decimal_words(whole: str, frac: str, lang: str) -> str:
    sep = " virgule " if lang == "fr" else " point "
    if len(frac) <= 2 and not frac.startswith("0"):
        return number_words(_int(whole), lang) + sep + number_words(int(frac), lang)
    return number_words(_int(whole), lang) + sep + " ".join(number_words(int(d), lang) for d in frac)


def _unit_words(value_words: str, n_is_one: bool, unit: str, lang: str) -> str:
    fs, fp, es, ep = _UNITS[unit]
    if lang == "fr":
        return value_words + " " + (fs if n_is_one else fp)
    return value_words + " " + (es if n_is_one else ep)


def normalize(text: str, lang: str) -> str:
    """Numbers and their signs in words, for French and English; other languages: the text as it is."""
    if lang not in ("fr", "en"):
        return text
    t = unicodedata.normalize("NFC", text)
    num = _NUM_FR if lang == "fr" else _NUM_EN
    dec = "," if lang == "fr" else r"\."

    t = _dates(t, lang)
    t = _names(t)
    # more than fifteen digits (a serial number, 2^64 written out) are said one by one: nobody hears quintillions
    t = re.sub(rf"(?<!\d)\d{{1,3}}(?:{f'[ {_NBSP}]' if lang == 'fr' else ','}\d{{3}}){{5,}}(?!\d)|\d{{16,}}", lambda m: " ".join(re.sub(r"\D", "", m.group(0))), t)
    if lang == "fr":        # a French phone number, read pair by pair: « zéro six, douze, trente-quatre… »
        t = re.sub(rf"(?<!\d)0\d(?:[ .{_NBSP}]?\d{{2}}){{4}}(?!\d)", _fr_phone, t)
    t = re.sub(rf"\b[nN]°[ {_NBSP}]?(?=\d)", "numéro " if lang == "fr" else "number ", t)
    # a range: « 10-20 % », « 14h-16h » : « de … à … » would guess the sentence, « à » / « to » between the two does not
    t = re.sub(rf"(?<![\w.,:-])(\d[\d {_NBSP},.:]*(?:h\d{{0,2}})?)[ {_NBSP}]?[-–][ {_NBSP}]?(?=\d)",
               lambda m: m.group(1) + _range_word(m, lang), t)

    # dotted versions first (« v0.13.0 », « 3.6.1 », and in French « 3.6 », which is never a decimal there)
    def version(m):
        nums = m.group(2).split(".")
        return ("v " if m.group(1) else "") + " point ".join(number_words(int(x), lang) for x in nums)
    t = re.sub(r"\b(v)?(\d+(?:\.\d+){2,})\b", version, t)
    if lang == "fr":
        t = re.sub(r"\b(v)?(\d+\.\d+)\b", version, t)

    # times
    if lang == "fr":
        def heure(m):
            h, mn = int(m.group(1)), m.group(2)
            if h > 24 or (mn and int(mn) > 59):
                return m.group(0)
            w = fr_number(h, feminine=True) + (" heure" if h <= 1 else " heures")
            return w + (" " + fr_number(int(mn), feminine=True) if mn and int(mn) else "")
        t = re.sub(r"\b(\d{1,2})[ " + _NBSP + r"]?h(?:[ " + _NBSP + r"]?(\d{2}))?\b", heure, t)
        t = re.sub(r"\b(\d{1,2}):(\d{2})\b", heure, t)
    else:
        def hour(m):
            h, mn = int(m.group(1)), int(m.group(2))
            if h > 24 or mn > 59:
                return m.group(0)
            return en_number(h) + (" o'clock" if mn == 0 else (" oh " + en_number(mn) if mn < 10 else " " + en_number(mn)))
        t = re.sub(r"\b(\d{1,2}):(\d{2})\b", hour, t)

    # ordinals: 1er, 1re, 2e, 3ème, 21e (French) ; 1st, 2nd, 3rd, 4th (English)
    if lang == "fr":
        t = re.sub(r"\b(\d+)(er|re|ère|e|ème|eme)\b",
                   lambda m: fr_ordinal(int(m.group(1)), feminine=m.group(2) in ("re", "ère")), t)
    else:
        t = re.sub(r"\b(\d+)(st|nd|rd|th)\b", lambda m: en_ordinal(int(m.group(1))), t)

    # currencies written before the number ($5, €12)
    t = re.sub(rf"([$€£])[ {_NBSP}]?({num})(?:{dec}(\d+))?\b",
               lambda m: _amount(m.group(2), m.group(3), m.group(1), lang), t)
    # a number, its decimals, and a unit or a sign after it
    t = re.sub(rf"(?<![\w.,])(-)?({num})(?:{dec}(\d+))?(?:[ {_NBSP}]?({_UNIT_RE})(?![A-Za-zÀ-ÿ]))?",
               lambda m: _number_and_unit(m, lang), t)
    t = re.sub(r"(?<=[A-Za-zÀ-ÿ])/s\b", " par seconde" if lang == "fr" else " per second", t)
    # signs between words
    signs = {"&": (" et ", " and "), "≈": (" environ ", " about "), "×": (" fois ", " times "),
             "=": (" égale ", " equals "), "→": (", ", ", "), "⇒": (", ", ", "), "≥": (" supérieur ou égal à ", " at least "),
             "≤": (" inférieur ou égal à ", " at most "), "+": (" plus ", " plus "), "@": (" arobase ", " at ")}
    for s, (fr, en) in signs.items():
        t = t.replace(s, fr if lang == "fr" else en)
    # whatever digits are left stand inside a name (« V100 », « Qwen3 », « A3B », « x86 ») or a fraction (« 3/4 »): said as
    # words, set apart from the letters around them. After this, no digit remains: a voice that reads none has none to meet
    # (a name's digits are still read as a number: « V cent », « A trois B »)
    t = re.sub(r"(\d+)[ ]?/[ ]?(\d+)",
               lambda m: number_words(int(m.group(1)), lang) + (" sur " if lang == "fr" else " over ") + number_words(int(m.group(2)), lang), t)
    t = re.sub(r"\d+", lambda m: " " + (number_words(int(m.group(0)), lang) if len(m.group(0)) <= 9
                                         else " ".join(number_words(int(d), lang) for d in m.group(0))) + " ", t)
    t = re.sub(r"[ \t]+([.,…)])", r"\1", t)                # « V cent . » → « V cent. » (French keeps its « : », « ? »)
    return re.sub(r"[ \t]{2,}", " ", t).strip()


_MONTHS_FR = ["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août", "septembre", "octobre", "novembre",
              "décembre"]
_MONTHS_EN = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November",
              "December"]


def _date(day: int, month: int, year: int | None, lang: str) -> str | None:
    if not (1 <= month <= 12 and 1 <= day <= 31) or (year is not None and not 1000 <= year <= 2999):
        return None
    if lang == "fr":
        d = "premier" if day == 1 else fr_number(day)
        return d + " " + _MONTHS_FR[month - 1] + (" " + fr_number(year) if year is not None else "")
    return _MONTHS_EN[month - 1] + " " + en_ordinal(day) + (", " + en_number(year) if year is not None else "")


def _dates(t: str, lang: str) -> str:
    """Dates written in digits: « 2026-12-12 » (ISO, every language), « 12/03/2026 » and « le 12/03 » (French, day first)."""
    def iso(m):
        return _date(int(m.group(3)), int(m.group(2)), int(m.group(1)), lang) or m.group(0)
    t = re.sub(r"\b(\d{4})-(\d{2})-(\d{2})\b", iso, t)
    if lang == "fr":
        def fr(m):
            y = m.group(3)
            year = None if y is None else (int(y) if len(y) == 4 else 2000 + int(y))
            return _date(int(m.group(1)), int(m.group(2)), year, lang) or m.group(0)
        t = re.sub(r"\b(\d{1,2})/(\d{1,2})/(\d{4}|\d{2})\b", fr, t)
        t = re.sub(r"(?i)(?<=\ble )(\d{1,2})/(\d{1,2})()(?![/\d])", lambda m: _date(int(m.group(1)), int(m.group(2)), None, lang) or m.group(0), t)
    return t


# a name with digits in it: two letters or more then a digit (« Qwen3.6-35B », « GPT-4 », « mp4 »), or one letter that is
# neither an hour's h nor a version's v directly before a digit (« A3B », « V100 », « x86 », « Q4_K_M »)
_NAME = re.compile(r"(?<![\w.])(?=[\w.\-]*(?:[A-Za-zÀ-ÿ]{2,}-?\d|[A-Za-gi-uw-zÀ-ÿ]\d))[A-Za-zÀ-ÿ][\w.\-]*\w")


def _names(t: str) -> str:
    """« Qwen3.6-35B-A3B » → « Qwen 3.6 35 B A 3 B »: the parts of a name set apart, its numbers left for the rules below."""
    def split(m):
        s = re.sub(r"[-_]", " ", m.group(0))
        s = re.sub(r"(?<=[A-Za-zÀ-ÿ])(?=\d)", " ", s)
        return re.sub(r"(?<=\d)(?=[A-Za-zÀ-ÿ])", " ", s)
    return _NAME.sub(split, t)


def _fr_phone(m) -> str:
    digits = re.sub(r"\D", "", m.group(0))
    pairs = [digits[i:i + 2] for i in range(0, 10, 2)]
    return ", ".join(("zéro " + fr_number(int(p[1])) if p[0] == "0" and p[1] != "0" else "zéro zéro" if p == "00"
                      else fr_number(int(p))) for p in pairs)


def _range_word(m, lang: str) -> str:
    before = m.string[: m.start()].rstrip().lower()
    if lang == "fr":
        return " et " if before.endswith("entre") else " à "
    return " and " if before.endswith("between") else " to "


def _amount(whole: str, frac: str | None, unit: str, lang: str) -> str:
    n = _int(whole)
    words = _decimal_words(whole, frac, lang) if frac else number_words(n, lang)
    return _unit_words(words, n == 1 and not frac, unit, lang)


def _number_and_unit(m, lang: str) -> str:
    w = _number_words(m, lang)
    after = m.string[m.end(): m.end() + 1]
    return w + " " if after.isalpha() else w            # « 16K » → « seize K », « 35B » → « trente-cinq B »


def _number_words(m, lang: str) -> str:
    minus, whole, frac, unit = m.group(1), m.group(2), m.group(3), m.group(4)
    n = _int(whole)
    feminine = lang == "fr" and unit in _FR_FEMININE       # « une milliseconde », « vingt et une minutes »
    words = _decimal_words(whole, frac, lang) if frac else number_words(n, lang, feminine)
    if minus:
        words = ("moins " if lang == "fr" else "minus ") + words
    if unit:
        return _unit_words(words, n == 1 and not frac, unit, lang)
    return words


# ------------------------------------------------------------------------------------------------------------ sentences
_ABBREV_FR = ("M.", "Mme.", "Mlle.", "Dr.", "p.", "ex.", "cf.", "env.", "av.", "apr.", "J.-C.", "etc.")
_ABBREV_EN = ("Mr.", "Mrs.", "Ms.", "Dr.", "St.", "e.g.", "i.e.", "etc.", "vs.", "approx.")
_END = re.compile(r"[.!?…]+[\"'»”)\]]*(?=\s)|\n{2,}|\n(?=[ \t]*(?:[-*+•]|\d{1,3}[.)])[ \t])")


_OPENS = re.compile(r"(?:^|\n)[ \t]*(?=```|~~~)")           # a code block, at the start of a line
_MARKS = re.compile(r"`{3,}|~{3,}")
_MAY_CLOSE = re.compile(r"\n[ \t]*[`~]*[ \t]*\Z")
LONG, NEAR = 300, 400                        # characters: past the first, a sentence is cut; its end is looked for up to the second


class Sentences:
    """The model's text as it comes, cut into what the voice can say. feed(delta) gives the sentences that are complete;
    flush() gives the rest at the end. The FIRST piece leaves as soon as a sentence ends, or, past 60 characters with no end
    yet, at a comma: the voice starts early. The next pieces are whole sentences, short ones kept together up to ~220
    characters, a long one cut at its last comma or space past 300. Code blocks are dropped as they come: they are not said.
    The pieces are the raw text: speakable() and normalize() come after. Each piece costs the same, however long the text."""

    def __init__(self, lang: str = "fr"):
        self.lang = lang
        self.buf = ""
        self.first = True
        self.fence: str | None = None                        # the marks of the code block that is open; "": its first line is not whole yet

    def _in_code(self, last: bool = False) -> bool:
        """Drop what has come of the open code block; last: nothing more comes. True: it goes on."""
        if not self.fence:
            marks = _MARKS.match(self.buf)[0]
            first, line, rest = self.buf[len(marks):].partition("\n")
            end = re.search(marks + "`*", first) if marks[0] == "`" else None
            if end and (line or last or end.end() < len(first)):       # « ```npm install``` puis… »: opened and closed on its line
                self.buf, self.fence = first[end.end():] + line + rest, None
                return False
            if not line:
                return True
            self.buf, self.fence = line + rest, marks
        m = re.search(rf"\n[ \t]*{self.fence}{self.fence[0]}*[ \t]*(?=\n)", self.buf)        # as many marks, or more
        if m is None:
            m = _MAY_CLOSE.search(self.buf)                  # of the last line, only what may still be its end
            self.buf = m[0] if m else ""
            return True
        self.buf, self.fence = self.buf[m.end():], None
        return False

    def _cuts(self) -> list[int]:
        """Where the next sentences end, among those near enough to go in one piece."""
        cuts = []
        abbrev = _ABBREV_FR if self.lang == "fr" else _ABBREV_EN
        for m in _END.finditer(self.buf, 0, NEAR):
            end = m.end()
            before = self.buf[:end].rstrip()
            word = before.split()[-1] if before.split() else ""
            if word in abbrev or re.search(r"\d[.,]$", before):     # « M. Dupont », « 3. » of a list number
                continue
            cuts.append(end)
        return cuts

    def feed(self, delta: str) -> list[str]:
        self.buf += delta.replace("\r", "")                  # Windows' line ends
        out: list[str] = []
        while self.fence is None or not self._in_code():
            m = _OPENS.search(self.buf)
            if m is None:
                return out + self._pieces()
            # the sentences before the code go now, the last one even unfinished
            code, self.buf = self.buf[m.end():], self.buf[: m.end()]
            out += self._pieces()
            rest = self.buf.strip()
            if rest:
                out.append(rest)
                self.first = False
            self.buf, self.fence = code, ""
        return out

    def _pieces(self) -> list[str]:
        out = []
        while True:
            cuts = [c for c in self._cuts() if c > 0]
            if not cuts:
                if self.first and len(self.buf) > 60:
                    i = self.buf.rfind(", ", 0, LONG)
                    if i > 20:
                        out.append(self.buf[: i + 1].strip())
                        self.buf = self.buf[i + 1:]
                        self.first = False
                        continue
                if len(self.buf) > LONG:
                    i = max(self.buf.rfind(", ", 0, LONG), self.buf.rfind(" ", 0, LONG))
                    if i <= 0:                               # as many letters in a row
                        address = _URL.search(self.buf)
                        if address and address.start() < LONG:         # it is not said, nor what still comes of it
                            out += [self.buf[: address.start()].strip()]
                            self.buf = self.buf[address.end():] or "www.x"
                            continue
                        i = LONG - 1                         # a key: a part at a time
                    out.append(self.buf[: i + 1].strip())
                    self.buf = self.buf[i + 1:]
                    continue
                break
            if self.first:
                piece, self.buf = self.buf[: cuts[0]], self.buf[cuts[0]:]
                self.first = False
            else:
                # keep whole sentences together up to ~220 characters, but never hold a sentence that is complete
                # and already long: at most 220, at least one sentence
                k = cuts[0]
                for c in cuts[1:]:
                    if c <= 220:
                        k = c
                piece, self.buf = self.buf[:k], self.buf[k:]
            if piece.strip():
                out.append(piece.strip())
        return [p for p in out if p]

    def flush(self) -> list[str]:
        out: list[str] = []
        while self.fence is not None and not self._in_code(last=True):
            out += self.feed("")
        rest, self.buf = "" if self.fence is not None else self.buf.strip(), ""
        self.fence = None
        return [*out, rest] if rest else out


def spoken(piece: str, lang: str) -> str:
    """One piece of the answer, as the voice says it. A sentence that a rule here cannot read is said as it is written: it does not end
    the conversation."""
    words = speakable(piece)
    try:
        return normalize(words, lang)
    except Exception as e:
        print(f"[server] warn: voice: a sentence is said as it is written ({type(e).__name__}: {e})", flush=True)
        return words


# --------------------------------------------------------------------------------------------- what was heard: a whole sentence?
# the sounds of someone who looks for a word
_FILLER = r"(?:e+u+h+|h+e+u+|h+u*m+|mm+|m+h+m+|u+h+m*|u+m+|ä+h+m*|e+h+m+)"          # each can be matched in one way only: see voice.hums
_FILLERS = rf"(?<![\w'’-]){_FILLER}(?:[\s,.…]+{_FILLER})*(?![\w'’-])"
_LAST_FILLER = re.compile(rf"(?:^|[\s,.…]){_FILLER}[\s.,…?!]*$", re.IGNORECASE)
_A_FILLER = re.compile(rf"([,;.?!]|^)?\s*{_FILLERS}\s*([,;]|\.\.\.|…)?\s*(\w?)", re.IGNORECASE)
_AGAIN = re.compile(rf"\b([\w'’-]+(?:\s+[\w'’-]+){{0,3}})[\s,]+{_FILLERS}[\s,]+\1\b", re.IGNORECASE)     # « je suis, euh, je suis »
# several words said twice in a row, « pouvez-vous pouvez-vous »: a stammer too, unless they are figures someone dictates
_TWICE = re.compile(r"\b(\w+['’-][\w'’-]+|[\w'’-]+(?:\s+[\w'’-]+){1,3})\s+\1\b", re.IGNORECASE)
_FIGURES = frozenset("""zéro un une deux trois quatre cinq six sept huit neuf dix onze douze treize quatorze quinze seize vingt vingts trente quarante cinquante
                        soixante cent cents mille et zero oh one two three four five seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen
                        seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety hundred thousand and""".split())
# one small word said twice: never « nous nous », « vous vous », « très très »
_STAMMER = re.compile(r"\b(je|tu|il|elle|on|le|la|les|un|une|des|du|de|et|que|qui|à|au|aux|dans|pour|sur|avec|mon|ma|mes|ce|cette|est|the|an?|and|of|to|"
                      r"in|is|i|it|my|for|on|with)(?:\s+\1\b)+", re.IGNORECASE)


def unfinished(text: str) -> bool:
    """Whether the words heard so far stop in the middle of a sentence, as the ear wrote them word for word: it ends a whole one with a
    point, and one left in the air with « ... », a comma or nothing; and a person who ends on « euh » goes on. Measured on 447 pauses of
    people who spoke French to a bank (MInDS-14): it says so of 53 of the 193 in the middle of a request, 16 of them for the « euh », and
    of none of the 254 ends; a list of words that cannot end a sentence added nothing to that."""
    said = text.strip().rstrip("\"'»”) ")
    return bool(said) and (said.endswith(("...", "…")) or said[-1] not in ".?!。？！" or bool(_LAST_FILLER.search(said)))


# what someone says to stop a voice, or to answer what it has just asked
_STOP = {"fr": "stop arrête arrêtez arrêter non attends attendez attendre pause tais taisez chut silence pardon quoi hé minute seconde instant",
         "en": "stop no wait hold pause quiet shut hush silence sorry what hey hang enough minute second moment"}
_ANSWER = {"fr": "oui ouais non ok okay accord volontiers", "en": "yes yeah yep no nope ok okay sure"}
_STOPS, _ANSWERS = ({lang: frozenset(words.split()) for lang, words in x.items()} for x in (_STOP, _ANSWER))


def meant(text: str, lang: str, said: list[str]) -> bool:
    """Whether a word or two said over a voice are for it: they tell it to stop, « Stop ! », « Attends… », or answer what it has just
    asked, « Oui. ». said: its sentences so far; a word it has just said itself is its own."""
    words, its = set(re.findall(r"\w+", text.lower())), set(re.findall(r"\w+", " ".join(said[-2:]).lower()))
    asked = any(s.rstrip().endswith("?") for s in said[-2:])
    return bool((words - its) & _STOPS.get(lang, frozenset())) or asked and bool(words & _ANSWERS.get(lang, frozenset()))


def without_fillers(text: str) -> str:
    """What was said as one would write it down: no « euh », no small word said twice; « j'aimerais euh. » is « j'aimerais… »."""
    left = bool(_LAST_FILLER.search(text))

    def gone(m) -> str:
        before, after, letter = m[1], m[2], m[3]
        if before is not None and before not in ",;":        # the first word of a sentence: the next one is
            return f"{before} {letter.upper()}"
        return f"{before or (after if after in (',', ';') else '')} {letter}"
    text = _A_FILLER.sub(gone, _AGAIN.sub(r"\1", text))
    text = _TWICE.sub(lambda m: m[0] if all(w.isdigit() or w in _FIGURES for w in re.findall(r"\w+", m[1].lower())) else m[1], text)
    text = re.sub(r"\s+([,;.…])", r"\1", re.sub(r"\s+", " ", _STAMMER.sub(r"\1", text))).strip(" ,;")
    if left:
        text = text.rstrip(" ,;.?!…") + "…"
    return text[:1].upper() + text[1:] if any(c.isalnum() for c in text) else ""


# ---------------------------------------------------------------------------------------------------- what language a text is in
# words of one of the two and never of the other (« on », « a », « as », « or » are left out). On 1,131 spoken requests (MInDS-14) the first
# word tells the right language of 89%, the first three of 98%, and never the wrong one
_COMMON = {"fr": frozenset("""le la les un une des du de et est en que qui ne pas pour dans sur au aux avec ce cette il elle je tu nous vous ils mais où
                              plus oui non merci bonjour bonsoir salut pourquoi comment quand quel quelle quoi ça c' j' l' d' qu' n' s' m' t' accord
                              voilà bien très ai ont sont suis sommes êtes fait faire dit peut peux veux voudrais tout tous toute rien ici là alors donc
                              si se sa ses mon ma mes ta tes leur notre votre être avoir été par sans moi toi lui ou cela ceci aussi""".split()),
           "en": frozenset("""the of and is are in to that it for with this you he she we they not be was were have has had i yes no thanks thank hello
                              hi why how when what where which who please well very do does did can could would should will my your his her our their
                              its i' it' that' what' don' can' let' isn' doesn' didn' won' there' he' she' we' you' they' from at by there here been
                              about just like know think want need get so if then""".split())}


def guess_language(text: str, lead: int = 1) -> str | None:
    """The language of a text, of those the voices speak: the one whose most common words it holds most of. None when nothing tells
    it (a name, a number), or when it does not lead the next one by this many words."""
    words = re.findall(r"[^\W\d_]+'?", text.lower().replace("’", "'"))     # « c' » is French, « it' » English
    count = sorted(((sum(w in common for w in words), lang) for lang, common in _COMMON.items()), reverse=True)
    return count[0][1] if count[0][0] - count[1][0] >= lead else None
