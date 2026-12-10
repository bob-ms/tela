import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from convert_comfy_te import convert


class ConvertComfyTe(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.dir = Path(root.name)

    def source(self, prefix):
        weight = torch.zeros(2, 256)
        weight[0, 0] = 16
        base = prefix + "layers.0.self_attn.q_proj"
        path = self.dir / "test_fp8_scaled.safetensors"
        save_file({
            prefix + "embed_tokens.weight": torch.ones(3, 256, dtype=torch.bfloat16),
            prefix + "layers.0.input_layernorm.weight": torch.ones(256, dtype=torch.bfloat16),
            base + ".weight": weight.to(torch.float8_e4m3fn),
            base + ".weight_scale": torch.tensor(0.25),
            base + ".comfy_quant": torch.tensor(list(b'{"format":"float8_e4m3fn","full_precision_matrix_mult":false}'),
                                               dtype=torch.uint8),
            "model.visual.patch_embed.proj.weight": torch.ones((2, 3, 2, 16, 16), dtype=torch.bfloat16),
            "model.visual.blocks.23.attn.qkv.bias": torch.arange(6, dtype=torch.bfloat16),
            "model.visual.deepstack_merger_list.2.norm.weight": torch.ones(8, dtype=torch.bfloat16),
        }, path)
        return path

    def test_huihui_bf16_dequantizes_and_hashes_only_text_tensors(self):
        prefix = "model.language_model."
        path = self.dir / "bf16.safetensors"
        convert(self.source(prefix), path, "bf16")
        key = prefix + "layers.0.self_attn.q_proj.weight"
        with safe_open(path, framework="pt") as result:
            self.assertEqual(len(result.keys()), 3)
            weight = result.get_tensor(key)
            self.assertEqual(weight.dtype, torch.bfloat16)
            expected = torch.zeros_like(weight)
            expected[0, 0] = 4
            self.assertTrue(torch.equal(weight, expected))
        hashes = json.loads(path.with_suffix(".sha256.json").read_text())
        digest = hashlib.sha256(weight.view(torch.uint8).numpy().tobytes()).hexdigest()
        self.assertEqual(hashes[key], digest)

    def test_stock_int8_rotates_before_quantizing_and_preserves_embedding(self):
        prefix = "model."
        path = self.dir / "int8.safetensors"
        convert(self.source(prefix), path, "int8_convrot")
        key = prefix + "layers.0.self_attn.q_proj"
        with safe_open(path, framework="pt") as result:
            weight = result.get_tensor(key + ".weight")
            scale = result.get_tensor(key + ".weight_scale")
            self.assertEqual(weight.dtype, torch.int8)
            self.assertEqual(scale.shape, (2, 1))
            self.assertAlmostEqual(scale[0, 0].item(), 0.25 / 127)
            self.assertTrue(torch.isfinite(scale).all())
            self.assertFalse(torch.any(weight[1]))
            for i, code in enumerate(weight[0].tolist()):
                negatives = ((i >> 6) == 3) + (((i >> 4) & 3) == 3) + (((i >> 2) & 3) == 3) + ((i & 3) == 3)
                self.assertEqual(code, (-1) ** negatives * 127)
            self.assertEqual(result.get_tensor(prefix + "embed_tokens.weight").dtype, torch.bfloat16)

    def assert_vision_preserved(self, precision):
        source = self.source("model.")
        path = self.dir / f"grounded_{precision}.safetensors"
        convert(source, path, precision, vision=True)
        hashes = json.loads(path.with_suffix(".sha256.json").read_text())
        with safe_open(path, framework="pt") as result, safe_open(source, framework="pt") as stock:
            for key in ("model.visual.patch_embed.proj.weight", "model.visual.blocks.23.attn.qkv.bias",
                        "model.visual.deepstack_merger_list.2.norm.weight"):
                weight = result.get_tensor(key)
                self.assertEqual(weight.dtype, torch.bfloat16)
                self.assertTrue(torch.equal(weight, stock.get_tensor(key)))
                self.assertEqual(hashes[key], hashlib.sha256(weight.view(torch.uint8).numpy()).hexdigest())

    def test_grounded_bf16_preserves_vision_weights_and_biases_with_hashes(self):
        self.assert_vision_preserved("bf16")

    def test_grounded_int8_preserves_vision_weights_and_biases_with_hashes(self):
        self.assert_vision_preserved("int8_convrot")


if __name__ == "__main__":
    unittest.main()
