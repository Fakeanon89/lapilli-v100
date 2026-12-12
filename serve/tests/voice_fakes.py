"""What the voice's tests share: a voice folder whose programs are the stand-ins of fixtures/voice, a machine with two cards, and
a client that speaks the voice's WebSocket."""
import json
import os
import struct
import sys
import time
from pathlib import Path
from unittest import mock

import numpy as np

from serve import voice_companions as K
from serve.util import websocket
from serve.voice import Voice, VoiceConfig
from serve.voice_place import Card
from serve.voice_sound import AFTER, BEFORE, RATE, STEP

HERE = Path(__file__).parent / "fixtures" / "voice"
CONFIG = """weights_path: hf://x/model.safetensors@1
weights_path_without_voice_cloning: hf://x/model.safetensors@1
flow_lm:
  lookup_table:
    tokenizer_path: hf://x/tokenizer.json@1
"""
EVERYTHING = {"listen", "ear:cohere-nano", "ear:cohere", "voice:fr", "voice:fr-24l", "voice:en", "voice:qwen3", "voice:qwen3-1.7b"}
SMALL_EAR = EVERYTHING - {"ear:cohere"}      # the processor's alone: no card is chosen for it


class Svc:
    """A chat model of the router, as the voice looks at it: its cards, whether it is loaded."""

    def __init__(self, cards, loaded=True):
        self.gpu_indices, self._loaded, self.loading = cards, loaded, False

    def loaded(self):
        return self._loaded


class OneRouter:
    images = None

    def __init__(self, *svcs):
        self.engines = list(svcs)

    def shown(self):
        return self.engines[0]

    def replicas_for(self, s):
        return (s,)


def a_voice(case, folder, router, here=EVERYTHING, fixed=None, cards=((0, 10000), (1, 32000))):
    """A Voice whose files are "here" and whose programs are the stand-ins; cards: (index, free MiB)."""
    folder = Path(folder)
    for f in ("listen/silero-vad-6.3.onnx", "listen/smart-turn-v3.2-cpu.onnx"):
        (folder / f).parent.mkdir(parents=True, exist_ok=True)
        (folder / f).write_bytes(b"x")
    for key in ("fr", "fr-24l", "en"):
        (folder / "pocket" / key / "voices").mkdir(parents=True, exist_ok=True)
        (folder / "pocket" / key / "config.yaml").write_text(CONFIG, encoding="utf-8")
        for name in ("estelle", "alba", "lola"):
            (folder / "pocket" / key / "voices" / f"{name}.safetensors").write_bytes(b"x")
    for key in ("ears/cohere-nano", "ears/cohere", "qwen3", "qwen3-1.7b"):
        (folder / key).mkdir(parents=True, exist_ok=True)
        (folder / key / "model-Q8_0.gguf").write_bytes(b"x")
    here = set(here)
    for target, name, value in ((K, "clean_env", lambda **more: {**os.environ, **more}),      # numpy is this interpreter's here
                                (Voice, "_python", lambda self: (sys.executable, str(HERE / "packages"))),
                                (Voice, "_pocket", lambda self, item: [sys.executable, str(HERE / "fake_pocket_tts.py")]),
                                (Voice, "ram_free_mib", staticmethod(lambda: 64000))):
        p = mock.patch.object(target, name, value)
        p.start()
        case.addCleanup(p.stop)
    v = Voice(VoiceConfig(str(folder), [sys.executable, str(HERE / "fake_speech.py")], fixed or {}), router, folder / "kept" / "voice.json")
    v.installer.installed = lambda key: key in here
    v.cards = lambda: [Card(i, free, i in v._held()) for i, free in cards]
    case.addCleanup(v.close)
    v.here = here
    return v


def sound(seconds, level=0):
    return np.full(round(seconds * 16000), level, dtype="<i2").tobytes()


SPEECH = 5000                                # what the stand-ins take for a sentence said whole
LEFT_IN_THE_AIR, CUT, HUM = 9000, 7000, 3000 # a voice that does not sound finished; words that stop in the middle; « hum, hum »
NOISE = 11000                                # a sneeze: the detectors take it for a voice, the ear for a word, never the same
AROUND = (BEFORE + AFTER) * STEP / RATE      # what is kept of the silences around a sentence said


class Client:
    """A page's side of the conversation; what comes is kept in order, sounds as (id, k, bytes)."""

    def __init__(self, case, port, start=None, **kw):
        self.case, self.got = case, []
        self.ws = websocket.connect("127.0.0.1", port, "/api/voice/ws", timeout=10)
        case.addCleanup(self.close)
        if start is not False:
            self.tell("start", **(start or {}), **kw)

    def close(self):
        self.ws.close()
        self.ws.rfile.close()
        self.ws.sock.close()

    def tell(self, kind, **kw):
        self.ws.send_text(json.dumps({"type": kind, **kw}))

    def hear(self, *sounds):
        """The microphone: as a page sends it, 32 ms at a time (here as fast as it goes)."""
        pcm = b"".join(sounds)
        for i in range(0, len(pcm), 1024):
            self.ws.send_binary(pcm[i:i + 1024])

    def next(self):
        m = self.ws.receive()
        if m is None:
            m = {"type": "closed", "code": self.ws.close_code}
        elif isinstance(m, bytes):
            m = (*struct.unpack("<II", m[:8]), m[8:])
        else:
            m = json.loads(m)
        self.got.append(m)
        return m

    def until(self, kind, seconds=10.0):
        """The next message of this type; what came before it stays in got."""
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            m = self.next()
            if isinstance(m, dict) and m["type"] == kind:
                return m
            if isinstance(m, dict) and m["type"] == "closed":
                break
        self.case.fail(f"no {kind!r}: {[x if isinstance(x, dict) else x[:2] for x in self.got[-12:]]}")

    def kinds(self):
        return [m["type"] for m in self.got if isinstance(m, dict)]

    def sounds(self, ident):
        """The seconds of sound got of an answer."""
        return sum(len(m[2]) for m in self.got if isinstance(m, tuple) and m[0] == ident) / 48000
