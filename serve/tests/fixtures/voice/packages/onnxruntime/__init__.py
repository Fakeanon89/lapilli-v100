"""A stand-in for ONNX Runtime, for the listening companion's tests. A voice here is a tone: the speech detector hears speech in a loud
frame; the end-of-sentence one says "over" unless the sound ends high (a question left in the air: its last samples are above 0.25); the
filter's network lets one tone through, the one of the sample it was given, and silences the others; a print says which tone it is."""
import os
import threading

import numpy as np

__version__ = "0.0-fake"
_WINDOW = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(512) / 512)) ** 2


class ExecutionMode:
    ORT_SEQUENTIAL = 0


class SessionOptions:
    def add_session_config_entry(self, key, value):
        pass


class Input:
    def __init__(self, name, shape=None):
        self.name, self.shape = name, shape


def tone(x):
    """The loudest frequency of a sound, in steps of 31.25 Hz; 0 in silence."""
    n = len(x) // 512 * 512
    if not n or np.abs(x).max() < 1e-3:
        return 0
    return int(np.abs(np.fft.rfft(x[:n].reshape(-1, 512) * np.hanning(512), axis=1)).sum(axis=0).argmax())


class InferenceSession:
    memory = threading.local()                                # each microphone has its thread

    def __init__(self, path, options=None, providers=None):
        assert providers == ["CPUExecutionProvider"]
        self.name = os.path.basename(path)                    # not the whole path: a temporary folder may have these letters in its name
        open(path, "rb").close()                              # a missing file fails here, as the real one

    def get_inputs(self):
        return [Input("wav"), Input("h", [6, 32, 256]), Input("c", [6, 32, 256])] if "chunk" in self.name else [Input("x")]

    def run(self, names, feeds):
        if "enroll" in self.name:
            assert feeds["enroll"].shape == (1, 48000) and feeds["enroll"].dtype == np.float32
            return [np.array([tone(feeds["enroll"][0])]), np.zeros(1), np.zeros(1)]
        if "chunk" in self.name:
            x = feeds["wav"][0]
            k = (len(x) - 512) // 128 + 1
            assert feeds["wav"].dtype == np.float32 and len(x) == (k - 1) * 128 + 512
            frames = np.stack([x[i * 128: i * 128 + 512] for i in range(k)])
            mine = np.array(["open" in self.name or abs(tone(f) - feeds["enroll_n"][0]) <= 1 for f in frames])
            return [(frames * _WINDOW * -2 * mine[:, None]).astype(np.float32)[None], feeds["h"], feeds["c"]]
        if "print" in self.name or "campplus" in self.name:
            bands = feeds["x"][0].std(axis=0)                 # those where the sound comes and goes most
            return [(bands / (bands.max() + 1e-9))[None] ** 60]
        if "vad" not in self.name:
            f = feeds["input_features"]
            assert f.shape == (1, 80, 800) and f.dtype == np.float32
            return [np.array([[0.05 if getattr(self.memory, "unfinished", False) else 0.97]], dtype=np.float32)]
        x = feeds["input"]
        assert x.shape == (1, 576) and feeds["state"].shape == (2, 1, 128) and int(feeds["sr"]) == 16000
        if abs(x).max() > 0.05:
            InferenceSession.memory.unfinished = bool(abs(x[0, -512:]).max() > 0.25)
        return [np.array([[0.95 if abs(x[0, -512:]).max() > 0.05 else 0.02]], dtype=np.float32), feeds["state"]]
