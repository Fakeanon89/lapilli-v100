"""(Lapilli, v0.14, the voice) The ear that runs on the processor, inside the listening companion (serve/voice_listen.py): NVIDIA's
Canary 1B v2 or Parakeet TDT 0.6B v3, their int8 exports run by onnx-asr (MIT) on ONNX Runtime.

Why two, measured on this machine's processor (4 threads) on French:
                                   Canary 1B v2 (told French)     Parakeet v3 (guesses the language)
  120 whole sentences of FLEURS    5.9% of the words wrong        6.7%
  80 short ones, a real voice      4.2%                           5.7%
  one-word answers, 27 voices      « Non. » right 27 times of 27  0 of 27 (« No. »); « Oui. » 27 against 17
  time for 5 s of speech           0.5 s                          0.2 s
Canary never leaves the language it is told, so it is the ear as soon as the language is set. Parakeet is the one that finds the
language by itself."""
from __future__ import annotations

KINDS = {"canary-1b-v2": "nemo-canary-1b-v2", "parakeet-v3": "nemo-parakeet-tdt-0.6b-v3"}
TOKENS_A_SECOND = 12                         # nobody speaks faster (French: 4 to 7 of this model's tokens a second)


class OnnxEar:
    def __init__(self, kind: str, folder: str, threads: int):
        import numpy as np
        import onnx_asr
        import onnxruntime as ort

        from serve.voice_listen import options
        self.name = kind
        self.told = kind.startswith("canary")
        self.model = onnx_asr.load_model(KINDS[kind], folder, quantization="int8", sess_options=options(ort, threads),
                                         providers=["CPUExecutionProvider"])
        self.hear(np.zeros(16000, dtype=np.float32), "en")                     # the first run allocates: now, not in a sentence

    def hear(self, sound, lang: str) -> dict:
        """{"text"} and, when it was told one, {"lang"}."""
        if not self.told:
            return {"text": " ".join(self.model.recognize(sound, sample_rate=16000).split())}
        if lang == "auto":
            raise ValueError("this ear must be told the language")
        # Canary writes word after word, and can go round in circles on a sound cut in the middle of a word (seen: 41 s for a
        # sentence of 3 s, up to its 1,024 tokens): it is given the tokens this much speech can hold, no more
        bound = 18 + int(len(sound) / 16000 * TOKENS_A_SECOND)                 # 10 tokens of them are its instructions
        self.model.asr.config["max_sequence_length"] = bound
        text = self.model.recognize(sound, sample_rate=16000, language=lang, target_language=lang)
        return {"text": unwound(text), "lang": lang}


def unwound(text: str) -> str:
    """The text without what turns round at its end: words that repeat with the same period three times or more (the bound may cut
    the last round anywhere) are said once."""
    words = text.split()
    for period in range(1, min(8, len(words) // 3) + 1):
        start = len(words) - period                          # where the repetition starts, going back
        while start > 0 and words[start - 1] == words[start - 1 + period]:
            start -= 1
        if len(words) - start >= 3 * period:
            return " ".join(words[: start + period])
    return " ".join(words)
