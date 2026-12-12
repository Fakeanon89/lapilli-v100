"""A stand-in for onnx-asr: the ear says how long the sound was and what it was asked."""
import types


class Model:
    asr = types.SimpleNamespace(config={})

    def recognize(self, sound, sample_rate=None, **kw):
        if len(sound) == 8000:
            raise RuntimeError("a sound it cannot read")
        return f" {len(sound) / sample_rate:.1f} s  {kw.get('language')}"


def load_model(kind, path, quantization=None, sess_options=None, providers=None):
    assert quantization == "int8" and kind.startswith("nemo-")
    return Model()
