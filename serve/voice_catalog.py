"""(Lapilli, v0.14, the voice) The voices and the ears: what each is, which languages it knows, who made it and under which
license, and the files it needs. The files themselves (addresses, sizes, SHA-256) are serve/voice_files.py's, data only.

A voice is written "engine:name": "pocket:estelle" (Pocket TTS, on the processor), "pocket-24l:estelle" (its larger model, which
its authors give as a preview), "qwen3:ryan" and "qwen3-1.7b:ryan" (Qwen3-TTS, best on a card). Pocket TTS has one model per
language and the same 27 voices in each: a voice recorded in English speaks French too, with its accent; Qwen3-TTS's nine speakers
come with the model and speak its ten languages. The licenses of Pocket's voices are those of their recordings, from Kyutai's own pages
(kyutai/tts-voices and Pocket TTS's README): most are free, two forbid a commercial use, and for two nothing is said; the page
shows it beside the voice.

An ITEM is what the page downloads in one click; files(item) gives what it needs, where each file goes in the voice folder."""
from __future__ import annotations

import sys
from dataclasses import dataclass

from serve import voice_files as F

# ------------------------------------------------------------------------------------------------------------- languages
# the languages the voice speaks AND whose numbers, times and units serve/voice_text.py says (no digit is left to a voice
# that reads none): code -> its name in itself, Pocket TTS's own default voice for it
LANGUAGES = {"fr": ("Français", "estelle"), "en": ("English", "alba")}

# ---------------------------------------------------------------------------------------------------------------- licenses
LICENSES = {   # key -> its name, its address, whether a commercial use is allowed (None: nothing is said)
    "cc0": ("CC0 1.0", "https://creativecommons.org/publicdomain/zero/1.0/", True),
    "cc-by-4.0": ("CC BY 4.0", "https://creativecommons.org/licenses/by/4.0/", True),
    "cc-by-nc-4.0": ("CC BY-NC 4.0", "https://creativecommons.org/licenses/by-nc/4.0/", False),
    "unsaid": ("not stated by its authors", "https://github.com/kyutai-labs/pocket-tts#readme", None),
    "mit": ("MIT", "https://opensource.org/license/mit", True),
    "bsd-2": ("BSD 2-Clause", "https://opensource.org/license/bsd-2-clause", True),
    "apache-2.0": ("Apache 2.0", "https://www.apache.org/licenses/LICENSE-2.0", True),
    "psf": ("Python Software Foundation License", "https://docs.python.org/3.11/license.html", True),
}

# Pocket TTS's voices: the language it was recorded in, the recording's license, where it comes from
_VCTK, _ZERO, _GIFT = "VCTK (University of Edinburgh)", "Voice-Zero, from LibriVox", "Unmute Voice Donation Project"
VOICES = {
    "estelle": ("fr", "cc0", "Kyutai"), "alba": ("en", "cc-by-4.0", "Alba MacKenna"),
    "anna": ("en", "cc-by-4.0", _VCTK), "azelma": ("en", "cc-by-4.0", _VCTK), "bill_boerst": ("en", "cc0", _ZERO),
    "caro_davy": ("en", "cc0", _ZERO), "charles": ("en", "cc-by-4.0", _VCTK),
    "cosette": ("en", "cc-by-nc-4.0", "Expresso (Meta)"), "daan": ("nl", "cc-by-4.0", "CML-TTS"),
    "eponine": ("en", "cc-by-4.0", _VCTK), "eve": ("en", "cc-by-4.0", _VCTK), "fantine": ("en", "cc-by-4.0", _VCTK),
    "george": ("en", "cc-by-4.0", _VCTK), "giovanni": ("it", "cc0", "Mozilla Common Voice"),
    "jane": ("en", "cc-by-4.0", _VCTK), "javert": ("en", "cc0", _GIFT), "jean": ("en", "cc-by-nc-4.0", "EARS"),
    "juergen": ("de", "unsaid", "Kyutai"), "lola": ("es", "cc0", "Mozilla Common Voice"), "marius": ("en", "cc0", _GIFT),
    "mary": ("en", "cc-by-4.0", _VCTK), "michael": ("en", "cc-by-4.0", _VCTK), "paul": ("en", "cc-by-4.0", _VCTK),
    "peter_yearsley": ("en", "cc0", _ZERO), "rafael": ("pt", "unsaid", "Kyutai"), "stuart_bell": ("en", "cc0", _ZERO),
    "vera": ("en", "cc-by-4.0", _VCTK),
}
# Qwen3-TTS's speakers: the language of each, as its card says
QWEN3 = {"aiden": "en", "dylan": "zh", "eric": "zh", "ono_anna": "ja", "ryan": "en", "serena": "zh", "sohee": "ko", "uncle_fu": "zh", "vivian": "zh"}
QWEN3_MODELS = {"qwen3": "Qwen3-TTS 0.6B", "qwen3-1.7b": "Qwen3-TTS 1.7B"}     # the second follows an instruction on how to speak
# how each draws its sounds, when not as its authors set it (0.9). On a V100, 288 sentences in French by the nine voices: the 0.6B loses none of them
# at 0.9 and three at 0.7; the 1.7B nine, up to sixteen seconds of gibberish, and five at 0.7
QWEN3_DRAWS = {"qwen3-1.7b": {"temperature": 0.7, "code_predictor_temperature": 0.7}}
QWEN3_FIRST = {"fr": "serena", "en": "aiden"}        # the first one heard: no word wrong in eight sentences, as the large ear writes them
QWEN3_LANGUAGES = ("de", "en", "es", "fr", "it", "ja", "ko", "pt", "ru", "zh")

# what brings each voice to the same level (-22 dB where it speaks), in dB: they were 17 dB apart, measured on eight sentences in
# French and eight in English; held so that no peak passes -1 dB
GAINS_DB = {
    "alba": -4.5, "anna": -4, "azelma": -3, "bill_boerst": 4, "caro_davy": 2, "charles": -0.5, "cosette": 6.5, "daan": 2,
    "eponine": -2.5, "estelle": -2.5, "eve": -2, "fantine": -3.5, "george": -3, "giovanni": 3, "jane": -2.5,
    "javert": 4.5, "jean": -4, "juergen": 5.5, "lola": -2, "marius": 8, "mary": -3, "michael": -2, "paul": -3,
    "peter_yearsley": 7.5, "rafael": 5, "stuart_bell": 12, "vera": -2.5,
}
QWEN3_GAINS_DB = {"aiden": -4.5, "dylan": 4.0, "eric": 0.5, "ono_anna": 7.0, "ryan": 0.5, "serena": 3.0, "sohee": -1.5, "uncle_fu": -3.0, "vivian": -2.5}


# -------------------------------------------------------------------------------------------------------------------- ears
@dataclass(frozen=True)
class Ear:
    label: str
    by: str
    license: str
    languages: tuple                         # it can be told one of them, or finds it by itself


# Why these, measured on recordings in French: 80 short sentences and 120 long ones of people (FLEURS), one-word answers said by 27 voices
#                                                  words wrong, short / long     right answers of 324     time for 3 s / 11 s of speech
#   Cohere Transcribe 2.0 nano, 6 threads              3.0% / 4.4%                     287                    0.15 s / 0.43 s
#   Cohere Transcribe 2.0, the large one, 10 threads   2.9% / 3.0%                     -                      0.56 s / 1.43 s
#   Canary 1B v2 (int8), 6 threads                     4.2% / 5.9%                     248                    0.20 s / 0.71 s
#   Parakeet TDT 0.6B v3 (int8), 6 threads             5.7% / 6.7%                     194                    0.15 s / 0.30 s
# and the nano holds 0.6 GB of memory where Canary held 2.3. Both of Cohere's write the points that say a sentence is whole.
_COHERE = ("ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh")
EARS = {
    "cohere-nano": Ear("Cohere Transcribe 2.0 nano", "Cohere Labs", "apache-2.0", _COHERE),
    "cohere": Ear("Cohere Transcribe 2.0", "Cohere Labs", "apache-2.0", _COHERE),
}


# ------------------------------------------------------------------------------------------------------------- the items
@dataclass(frozen=True)
class File:
    name: str                                # what the page calls it while it downloads
    url: str
    size: int
    sha256: str
    dest: str                                # in the voice folder: the file itself, or the folder an archive opens in
    unpack: bool = False                     # an archive (.zip, .whl, .tar.gz): opened, then removed


def platform() -> str:
    """The programs' platform: "windows" or "linux" (x86-64, the only machines a V100 sits in that this server runs on)."""
    return "windows" if sys.platform == "win32" else "linux"


def _leaf(url: str) -> str:
    from urllib.parse import unquote
    return unquote(url.rsplit("/", 1)[1])


def _repo(key: str, folder: str) -> list[File]:
    repo, rev, files = F.REPOS[key]
    return [File(p, F.HF.format(repo=repo, rev=rev, path=p), size, sha, f"{folder}/{p}") for p, (size, sha) in files.items()]


def runtime_folder() -> str:
    return f"runtime/{F.RUNTIME_VERSION}"


def listen_files(plat: str) -> list[File]:
    """What listens, whatever the ear: its own Python and packages, the speech and the end-of-sentence detectors."""
    base, out = runtime_folder(), []
    for i, (url, size, sha) in enumerate(F.RUNTIME[plat]):
        # the Python archive holds a "python" folder; a wheel is a zip of packages
        out.append(File(_leaf(url), url, size, sha, base if i == 0 else f"{base}/packages", True))
    url, size, sha = F.SILERO_VAD
    out.append(File("silero-vad-6.3.onnx", url, size, sha, "listen/silero-vad-6.3.onnx"))
    return out + _repo("smart-turn", "listen")


def filter_files() -> list[File]:
    """What listens to one voice only: VoxLock's two graphs, and what makes the print of a voice."""
    repo, rev, files = F.REPOS["voxlock"]
    out = [File(f"voxlock {_leaf(p)}", F.HF.format(repo=repo, rev=rev, path=p), size, sha, f"{FILTER_FOLDER}/{_leaf(p)}") for p, (size, sha) in files.items()]
    url, size, sha = F.VOICE_PRINT
    return [*out, File("campplus-zh-en.onnx", url, size, sha, f"{FILTER_FOLDER}/{VOICE_PRINT}")]


def speech_files(plat: str) -> list[File]:
    """speech.cpp, as its author publishes it: what runs the ears and Qwen3-TTS's voices on the processor, where this server was not
    given its own build (bin/speech, which runs on the cards too)."""
    url, size, sha = F.PROGRAMS["speech"][plat]
    return [File(_leaf(url), url, size, sha, SPEECH_FOLDER, True)]


def pocket_files(key: str, plat: str) -> list[File]:
    """A language of Pocket TTS: the program, the model, its configuration, the 27 voices."""
    folder, (cfg_url, cfg_size, cfg_sha), model, voices = F.POCKET[key]
    repo, rev = F.POCKET_REPO
    url, size, sha = F.PROGRAMS["pocket-tts"][plat]
    out = [File(_leaf(url), url, size, sha, "programs/pocket-tts-3.3.0", True),
           File("config.yaml", cfg_url, cfg_size, cfg_sha, f"pocket/{key}/config.yaml")]
    out += [File(f"{key} {p}", F.HF.format(repo=repo, rev=rev, path=f"{folder}/{p}"), size, sha, f"pocket/{key}/{p}")
            for p, (size, sha) in model.items() if p != "tokenizer.model"]       # the configuration reads tokenizer.json
    out += [File(f"{key} {v}", F.HF.format(repo=repo, rev=rev, path=f"{folder}/embeddings/{v}.safetensors"), size, sha,
                 f"pocket/{key}/voices/{v}.safetensors") for v, (size, sha) in voices.items()]
    return out


@dataclass(frozen=True)
class Item:
    key: str
    kind: str                                # "listen", "filter", "ear" or "voice"
    label: str
    licenses: tuple                          # of what it downloads, the recordings' apart (each voice says its own)
    files: tuple


SPEECH_FOLDER = "programs/speech-0.17.0"
FILTER_FOLDER, VOICE_PRINT = "filter/voxlock-v2", "campplus-zh-en.onnx"


def items(plat: str | None = None, speech: bool = True) -> dict[str, Item]:
    """What the page may download, in the order it shows it. speech: with speech.cpp's own release, for a server without its build."""
    plat = plat or platform()
    program = speech_files(plat) if speech else []
    out = [Item("listen", "listen", "Listening: speech and end-of-sentence detection", ("mit", "bsd-2", "psf"),
                tuple(listen_files(plat))),
           Item("filter", "filter", "One voice among others: VoxLock v2", ("apache-2.0",), tuple(filter_files()))]
    for key, ear in EARS.items():
        out.append(Item(f"ear:{key}", "ear", ear.label, (ear.license, "mit"), (*program, *_repo(key, f"ears/{key}"))))
    for code, (label, _) in LANGUAGES.items():
        for key in (code, code + "-24l"):
            if key in F.POCKET:
                out.append(Item(f"voice:{key}", "voice", label, ("cc-by-4.0", "mit"), tuple(pocket_files(key, plat))))
    for key, label in QWEN3_MODELS.items():
        out.append(Item(f"voice:{key}", "voice", label, ("apache-2.0", "mit"), (*program, *_repo(key, key))))
    return {i.key: i for i in out}


# -------------------------------------------------------------------------------------------------------- a voice's name
ENGINES = {"pocket": "", "pocket-24l": "-24l"}         # Pocket TTS's: engine -> what its language keys end with


def voice_item(voice: str, lang: str) -> str:
    """The item that holds a voice ("pocket:estelle") in a language; ValueError for one that does not exist."""
    engine, _, name = voice.partition(":")
    if engine in QWEN3_MODELS and name in QWEN3:
        if lang not in LANGUAGES or lang not in QWEN3_LANGUAGES:
            raise ValueError(f"voice: {voice!r} does not speak {lang!r}")
        return f"voice:{engine}"
    if engine not in ENGINES or name not in VOICES:
        raise ValueError(f"voice: {voice!r} is not one of this server's voices")
    key = lang + ENGINES[engine]
    if lang not in LANGUAGES or key not in F.POCKET:
        raise ValueError(f"voice: {voice!r} does not speak {lang!r}")
    return f"voice:{key}"


def full_name(name: str) -> str:
    """A voice as it is written here, from its name alone (« Ono Anna ») or whole already (« qwen3-1.7b:ryan »)."""
    if ":" in name:
        return name
    name = name.strip().lower().replace(" ", "_")
    return f"{'qwen3' if name in QWEN3 else 'pocket'}:{name}"


def gain(voice: str) -> float:
    """What a voice's samples are multiplied by."""
    engine, _, name = voice.partition(":")
    return 10 ** ((GAINS_DB if engine in ENGINES else QWEN3_GAINS_DB).get(name, 0.0) / 20)


def default_voice(lang: str, engine: str = "pocket") -> str:
    """An engine's first voice in a language; "" when it does not speak it."""
    if engine in QWEN3_MODELS:
        return f"{engine}:{QWEN3_FIRST.get(lang, 'serena')}" if lang in QWEN3_LANGUAGES else ""
    return f"{engine}:{LANGUAGES[lang][1]}" if lang + ENGINES[engine] in F.POCKET else ""


def voices() -> list[dict]:
    """Every voice for the page: "engine:name", its languages, the one it was recorded in, its license and its source."""
    out = []
    for engine, end in ENGINES.items():
        langs = [c for c in LANGUAGES if c + end in F.POCKET]
        for name, (native, lic, source) in VOICES.items():
            label, url, commercial = LICENSES[lic]
            out.append({"id": f"{engine}:{name}", "engine": engine, "name": name.replace("_", " ").title(), "languages": langs,
                        "native": native, "source": source, "license": label, "license_url": url, "commercial": commercial,
                        "preview": bool(end)})
    label, url, commercial = LICENSES["apache-2.0"]
    for engine in QWEN3_MODELS:
        out += [{"id": f"{engine}:{name}", "engine": engine, "name": name.replace("_", " ").title(), "languages": [c for c in LANGUAGES if c in QWEN3_LANGUAGES],
                 "native": native, "source": "Qwen", "license": label, "license_url": url, "commercial": commercial, "preview": False}
                for name, native in QWEN3.items()]
    return out
