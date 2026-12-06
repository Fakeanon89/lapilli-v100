"""The DFlash 2 drafter's record for a qwen4exp pack: the settings read from its config.json."""
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import dflash2_attach as D  # noqa: E402


class Rope(unittest.TestCase):
    def test_top_level(self):
        self.assertEqual(D.rope_theta({"rope_theta": 10000.0}), 10000.0)

    def test_rope_parameters(self):   # transformers 5
        self.assertEqual(D.rope_theta({"rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"}}), 10000.0)

    def test_refused(self):
        for cfg in ({}, {"rope_parameters": {"rope_theta": 1e6, "rope_type": "yarn"}},
                    {"rope_theta": 1e4, "partial_rotary_factor": 0.5}):
            with self.assertRaises(SystemExit):
                D.rope_theta(cfg)


class Record(unittest.TestCase):
    """(Lapilli) The whole record of a one-layer drafter, whichever way its config writes the RoPE."""
    H, VOCAB = 8, 32
    CFG = {"architectures": ["DFlash2DraftModel"], "num_hidden_layers": 1, "hidden_size": H, "vocab_size": VOCAB,
           "layer_types": ["sliding_attention"], "sliding_window": 64, "num_attention_heads": 2, "num_key_value_heads": 1,
           "head_dim": 4, "intermediate_size": 16,
           "dflash_config": {"conv_kernel_size": 2, "target_layer_ids": [0, 2], "block_size": 8, "mask_token_id": 3,
                             "conv_group_size": 4, "selector_rank": 2, "selector_top_k": 4}}

    def record(self, **rope):
        head, data = {}, b""
        for name in sorted(D.wanted(1)):
            shape = [self.H, 2 * self.H] if name == "fc.weight" else [2]
            n = 2 * shape[0] * (shape[1] if len(shape) > 1 else 1)
            head[name] = {"dtype": "BF16", "shape": shape, "data_offsets": [len(data), len(data) + n]}
            data += b"\0" * n
        text = json.dumps(head).encode()
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "model.safetensors"
            path.write_bytes(struct.pack("<Q", len(text)) + text + data)
            return D.dflash2_record(path, {**self.CFG, **rope}, self.H, self.VOCAB, 4)

    def test_both_layouts_give_the_same_record(self):
        old = self.record(rope_theta=1000000.0)
        self.assertEqual(old["rope_theta"], 1000000.0)
        self.assertEqual(self.record(rope_parameters={"rope_theta": 1000000.0, "rope_type": "default"}), old)


if __name__ == "__main__":
    unittest.main()
