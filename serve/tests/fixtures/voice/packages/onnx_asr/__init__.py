"""A stand-in for onnx-asr: the ear says how long the sound was and what it was asked, as a whole sentence; a sound that ends on
7000s is a sentence cut in its middle, one that never passes 3000 a hum."""
import types


class Model:
    asr = types.SimpleNamespace(config={})

    def recognize(self, sound, sample_rate=None, **kw):
        if len(sound) == 8000:
            raise RuntimeError("a sound it cannot read")
        level = abs(sound)
        if 0.05 < level.max() < 0.1:
            return " Hum, hum."
        cut = ((level[-sample_rate:] > 0.2) & (level[-sample_rate:] < 0.22)).any()
        return f" {len(sound) / sample_rate:.1f} s  {kw.get('language')}{'...' if cut else '.'}"


def load_model(kind, path, quantization=None, sess_options=None, providers=None):
    assert quantization == "int8" and kind.startswith("nemo-")
    return Model()
