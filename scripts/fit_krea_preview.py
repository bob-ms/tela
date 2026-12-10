#!/usr/bin/env python3
"""Fit normalized Krea x0 to RGB8 using the Stage 0 Krea VAE safetensors oracles."""

import argparse
import sys

import numpy as np
from safetensors.numpy import load_file


def samples(path):
    pair = load_file(path)
    latent = pair["normalized_sampler_output"].squeeze(0)
    rgb = pair["rgb_decoded"].squeeze(0)
    channels, height, width = latent.shape
    if channels != 16 or rgb.shape != (3, height * 8, width * 8):
        raise ValueError(f"{path}: expected a 16-channel latent and matching 8x RGB decode")
    x = np.ones((height * width, channels + 1), dtype=np.float64)
    x[:, :-1] = latent.reshape(channels, -1).T
    y = np.clip(rgb, 0, 1).reshape(3, height, 8, width, 8).mean(axis=(2, 4)).reshape(3, -1).T * 255
    return x, y


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", nargs="+", help="VAE oracle files (pass the four stage0/vae/fp32/*.safetensors)")
    args = parser.parse_args()
    inputs, targets = zip(*(samples(path) for path in args.pairs))
    x, y = np.concatenate(inputs), np.concatenate(targets)
    coeffs, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
    if rank != x.shape[1]:
        raise ValueError("latent samples do not span the affine fit")
    rmse = np.mean((np.clip(x @ coeffs, 0, 255) - y) ** 2) ** 0.5
    print(f"{len(args.pairs)} renders, {len(x)} cells, clipped training RMSE {rmse:.2f} RGB levels", file=sys.stderr)
    print("inline constexpr float k_krea_latent_to_rgb[3][16] = {")
    for channel in coeffs[:-1].T:
        for i in (0, 8):
            print(("    {" if i == 0 else "     ") + ", ".join(f"{v:+.6f}f" for v in channel[i:i + 8]) +
                  ("," if i == 0 else "},"))
    print("};")
    print("inline constexpr float k_krea_latent_to_rgb_bias[3] = {" + ", ".join(f"{v:+.6f}f" for v in coeffs[-1]) + "};")


if __name__ == "__main__":
    main()
