#!/usr/bin/env python3
"""Convert ComfyUI Qwen3-VL fp8_scaled language weights and optionally retain the BF16 vision tower."""

import argparse
import hashlib
import json
import math
import os
import struct
import sys
import tempfile
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path

import torch
from safetensors import safe_open

DTYPE_BYTES = {"I8": 1, "BF16": 2, "F32": 4}
LM_PREFIXES = ("model.language_model.", "model.")
VISION_PREFIXES = ("model.visual.", "visual.")


@dataclass(frozen=True)
class Tensor:
    key: str
    dtype: str
    shape: list[int]
    source: str


def tensors(source, int8):
    keys = set(source.keys())
    roots = [p for p in LM_PREFIXES if p + "embed_tokens.weight" in keys]
    if len(roots) != 1:
        raise ValueError("expected exactly one Qwen3-VL language prefix")
    root = roots[0]
    for key in sorted(keys):
        if not key.startswith(root) or not key.endswith(".weight"):
            continue
        suffix = key[len(root):]
        if suffix not in {"embed_tokens.weight", "norm.weight"} and not suffix.startswith("layers."):
            continue
        info = source.get_slice(key)
        shape = info.get_shape()
        dtype = info.get_dtype()
        if dtype == "BF16":
            yield Tensor(key, dtype, shape, key)
        elif dtype == "F8_E4M3" and len(shape) == 2:
            yield Tensor(key, "I8" if int8 else "BF16", shape, key)
            if int8:
                yield Tensor(key + "_scale", "F32", [shape[0], 1], key)
        else:
            raise ValueError(f"{key}: unsupported source {dtype} {shape}")


def vision_tensors(source):
    keys = source.keys()
    roots = [p for p in VISION_PREFIXES if p + "patch_embed.proj.weight" in keys]
    if len(roots) != 1:
        raise ValueError("expected exactly one Qwen3-VL vision tower")
    for key in keys:
        if not key.startswith(roots[0]):
            continue
        info = source.get_slice(key)
        if info.get_dtype() != "BF16":
            raise ValueError(f"{key}: expected BF16 vision weight")
        yield Tensor(key, "BF16", info.get_shape(), key)


def convrot():
    h4 = torch.full((4, 4), 0.5) - torch.eye(4).flip(1)
    h16 = torch.kron(h4, h4)
    return torch.kron(h16, h16)


def convert_weight(source, key, rotation):
    weight = source.get_tensor(key)
    if weight.dtype == torch.bfloat16:
        return {key: weight}
    scale = source.get_tensor(key + "_scale")
    if scale.dtype != torch.float32 or scale.ndim != 0 or not math.isfinite(scale.item()) or scale <= 0:
        raise ValueError(f"{key}_scale: expected a positive scalar F32")
    weight = weight.float().mul_(scale)
    if rotation is None:
        return {key: weight.to(torch.bfloat16)}
    if weight.shape[1] % rotation.shape[0]:
        raise ValueError(f"{key}: ConvRot requires columns divisible by {rotation.shape[0]}")
    rotated = (weight.view(-1, rotation.shape[0]) @ rotation).view_as(weight)
    peak = rotated.abs().amax(dim=1, keepdim=True).clamp_min_(1e-30)
    codes = rotated.mul_(127.0 / peak).round_().clamp_(-127, 127).to(torch.int8)
    return {key: codes, key + "_scale": peak / 127.0}


def write_checkpoint(source, specs, output, rotation):
    header = {"__metadata__": {"format": "pt"}}
    offset = 0
    for spec in specs:
        size = math.prod(spec.shape) * DTYPE_BYTES[spec.dtype]
        header[spec.key] = {"dtype": spec.dtype, "shape": spec.shape, "data_offsets": [offset, offset + size]}
        offset += size
    encoded = json.dumps(header, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    hashes = {}
    with tempfile.NamedTemporaryFile(dir=output.parent, prefix=output.name + ".", delete=False) as fp:
        temp = Path(fp.name)
        try:
            fp.write(struct.pack("<Q", len(encoded)))
            fp.write(encoded)
            data_begin = fp.tell()
            by_source = sorted(specs, key=lambda spec: spec.source)
            for key, group in groupby(by_source, key=lambda spec: spec.source):
                converted = convert_weight(source, key, rotation)
                for spec in group:
                    raw = memoryview(converted[spec.key].view(torch.uint8).numpy()).cast("B")
                    start, end = header[spec.key]["data_offsets"]
                    if len(raw) != end - start:
                        raise ValueError(f"{spec.key}: unexpected output size {len(raw)}")
                    fp.seek(data_begin + start)
                    fp.write(raw)
                    hashes[spec.key] = hashlib.sha256(raw).hexdigest()
            fp.flush()
            os.fsync(fp.fileno())
            fp.close()
            os.replace(temp, output)
        finally:
            temp.unlink(missing_ok=True)
    return hashes


def convert(source_path: Path, output: Path, precision: str, *, vision=False):
    if sys.byteorder != "little":
        raise RuntimeError("safetensors conversion requires a little-endian host")
    int8 = precision == "int8_convrot"
    rotation = convrot() if int8 else None
    output.parent.mkdir(parents=True, exist_ok=True)
    with safe_open(source_path, framework="pt") as source:
        specs = list(tensors(source, int8))
        if vision:
            specs.extend(vision_tensors(source))
        specs.sort(key=lambda spec: (-DTYPE_BYTES[spec.dtype], spec.key))
        hashes = write_checkpoint(source, specs, output, rotation)
    output.with_suffix(".sha256.json").write_text(json.dumps(hashes, indent=2, sort_keys=True) + "\n")
    print(f"{source_path.name} -> {output}: {len(hashes)} tensors", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="+")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--precision", choices=("bf16", "int8_convrot", "both"), default="both")
    parser.add_argument("--vision", action="store_true", help="include the BF16 vision tower")
    args = parser.parse_args()
    modes = ("bf16", "int8_convrot") if args.precision == "both" else (args.precision,)
    for mode in modes:
        for source in args.source:
            name = source.stem.removesuffix("-fp8_scaled").removesuffix("_fp8_scaled")
            if args.vision:
                name += "_grounded"
            convert(source, args.output_dir / f"{name}_{mode}.safetensors", mode, vision=args.vision)


if __name__ == "__main__":
    main()
