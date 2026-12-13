"""(Lapilli, v0.14, the voice) A room for the filter's tests: voices that are tones, spoken in syllables, and the listening companion's own
stand-in for ONNX Runtime (fixtures/voice/packages), whose network lets one tone through."""
import importlib.util
import tempfile
from pathlib import Path

import numpy as np

from serve.voice_hearing import Tools
from serve.voice_isolate import Isolator, Prints

RATE, FRAME = 16000, 512
_spec = importlib.util.spec_from_file_location("fake_onnxruntime", Path(__file__).parent / "fixtures/voice/packages/onnxruntime/__init__.py")
ort = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ort)

ME, TV, OTHER = 10, 48, 24                   # voices: the number of their tone, 31.25 Hz each


def voice(tone, seconds, level):
    """Someone who talks without a pause: syllables of 192 ms, 64 ms apart."""
    t = np.arange(round(seconds * RATE))
    return np.sin(2 * np.pi * tone * 31.25 * t / RATE) * level * (t % 4096 < 3072)


def room(seconds, *said, fan=0.0):
    """said: (tone, when it starts, for how long, its level); fan: the level of a noise that never stops, which nobody takes for speech and
    the network takes away; the microphone's samples."""
    x = np.sin(2 * np.pi * TV * 31.25 * np.arange(round(seconds * RATE)) / RATE) * fan
    for tone, at, long, level in said:
        a = round(at * RATE) // FRAME * FRAME
        x[a: a + round(long * RATE)] += voice(tone, long, level)
    return np.clip(np.round(x * 32768), -32768, 32767).astype("<i2")


def session(name):
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / name
        path.write_bytes(b"x")
        return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def detector():
    """Speech is a loud frame, whatever the voice. As the real one does, it takes whole frames only."""
    def heard(frame):
        assert len(frame) == FRAME, len(frame)
        return 0.95 if np.abs(frame).max() > 0.02 * 32768 else 0.02
    return heard


def strict(x):
    """Prints that say one thing: whose tone it is, whatever the syllables."""
    return np.eye(3, dtype=np.float32)[{ME: 0, OTHER: 1}.get(ort.tone(np.asarray(x, dtype=np.float32)), 2)]


def tools(apart=lambda f: f(), prints=None, over=0.97):
    return Tools(detector, lambda sound: over, Isolator(session("enroll.onnx"), session("chunk_int8.onnx")), prints or Prints(session("print.onnx")), apart)
