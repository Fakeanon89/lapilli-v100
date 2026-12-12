"""A stand-in for ONNX Runtime, for the listening companion's tests: the speech detector hears speech in a loud frame, the
end-of-sentence one says "over" unless the sound ends high (a question left in the air: its last samples are 9000)."""
import os

import numpy as np

__version__ = "0.0-fake"


class ExecutionMode:
    ORT_SEQUENTIAL = 0


class SessionOptions:
    def add_session_config_entry(self, key, value):
        pass


class InferenceSession:
    def __init__(self, path, options=None, providers=None):
        assert providers == ["CPUExecutionProvider"]
        self.vad = "vad" in os.path.basename(path)            # not the whole path: a temporary folder may have these letters in its name
        open(path, "rb").close()                              # a missing file fails here, as the real one

    def run(self, names, feeds):
        if not self.vad:
            f = feeds["input_features"]
            assert f.shape == (1, 80, 800) and f.dtype == np.float32
            return [np.array([[0.05 if InferenceSession.unfinished else 0.97]], dtype=np.float32)]
        x = feeds["input"]
        assert x.shape == (1, 576) and feeds["state"].shape == (2, 1, 128) and int(feeds["sr"]) == 16000
        InferenceSession.unfinished = bool(abs(x[0, -512:]).max() > 0.25) if abs(x).max() > 0.05 else InferenceSession.unfinished
        return [np.array([[0.95 if abs(x[0, -512:]).max() > 0.05 else 0.02]], dtype=np.float32), feeds["state"]]

    unfinished = False
