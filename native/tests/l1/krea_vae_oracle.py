#!/usr/bin/env python3
import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from safetensors.torch import load_file, save_file

import comfy.latent_formats
import comfy.sd
import comfy.utils


def capture(case, output, weights, encode, dtype):
    sampler = load_file(case / "dump/rest/sampler.safetensors")["output"]
    if sampler.ndim == 4:
        sampler = sampler.unsqueeze(2)
    if sampler.ndim != 5 or sampler.shape[:3] != (1, 16, 1):
        raise ValueError(f"Expected a single Wan 2.1 latent, got {sampler.shape}")
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(str(weights), safe_load=True), dtype=dtype)
    latent = comfy.latent_formats.Wan21().process_out(sampler.float())
    images = vae.decode(latent)
    if images.ndim == 5 and images.shape[1] == 1:
        images = images.squeeze(1)
    tensors = {
        "raw_decode_input": latent.float().squeeze(2).contiguous().cpu(),
        "normalized_sampler_output": sampler.float().squeeze(2).contiguous().cpu(),
        "rgb_decoded": images.movedim(-1, 1).float().contiguous().cpu(),
    }
    if encode:
        with Image.open(case / "exact-1/render.png") as png:
            pixels = torch.from_numpy(np.array(png.convert("RGB"))).float().unsqueeze(0) / 255.0
        encoded = vae.encode(pixels)
        tensors["rgb_encode_input"] = pixels.movedim(-1, 1).contiguous().cpu()
        tensors["raw_posterior_mean"] = encoded.float().squeeze(2).contiguous().cpu()
    if not all(torch.isfinite(tensor).all() for tensor in tensors.values()):
        raise ValueError("non-finite oracle output")
    for name, tensor in tensors.items():
        print(name, tuple(tensor.shape), flush=True)
    save_file(tensors, output, metadata={"vae_dtype": str(vae.vae_dtype), "vae": weights.name})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("case", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--weights", type=Path, default=Path("/comfyui/models/vae/qwen_image_vae.safetensors"))
    parser.add_argument("--encode", action="store_true")
    parser.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    args = parser.parse_args()
    if args.dtype == "float32":
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
    with torch.inference_mode():
        capture(args.case, args.output, args.weights, args.encode, getattr(torch, args.dtype))


if __name__ == "__main__":
    main()
