import hashlib
import struct

import torch

SEEDS = (0, 7, 77, 880012, 0xFEDCBA9876543210)
SHAPES = ((5,), (16,), (17,), (1, 16, 158, 204), (1, 16, 128, 224), (1, 16, 198, 352), (1, 16, 1, 198, 352))
EDGE_ELEMS = 64

assert torch.version.git_version == "5c4886908584029761b579af026dcfb627c84070"
assert torch.backends.cpu.get_cpu_capability() == "AVX2"

for shape in SHAPES:
    label = "[" + ",".join(map(str, shape)) + "]"
    for seed in SEEDS:
        generator = torch.manual_seed(seed)
        noise = torch.randn(shape, dtype=torch.float32, generator=generator, device="cpu")
        raw = noise.numpy().astype("<f4", copy=False).tobytes()
        edge_bytes = EDGE_ELEMS * 4
        edges = raw if len(raw) <= 2 * edge_bytes else raw[:edge_bytes] + raw[-edge_bytes:]
        bits = [f"0x{word:08x}" for (word,) in struct.iter_unpack("<I", edges)]
        print(f'  {{"{label}", {noise.numel()}, 0x{seed:x}ULL, "{hashlib.sha256(raw).hexdigest()}", {{')
        for i in range(0, len(bits), 8):
            print("    " + ", ".join(bits[i : i + 8]) + ",")
        print("  }},")
