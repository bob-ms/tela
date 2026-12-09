#!/usr/bin/env python3
"""Capture the native Wan 2.2 VAE bit-exact fixtures and their provenance."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def manifest(path, commit, weights):
    with path.open("rb") as file:
        header = json.loads(file.read(struct.unpack("<Q", file.read(8))[0]))
        runtime = header.pop("__metadata__")
        data_offset = file.tell()
        tensors = {}
        for name, tensor in header.items():
            start, end = tensor["data_offsets"]
            file.seek(data_offset + start)
            tensors[name] = {
                "shape": tensor["shape"],
                "dtype": tensor["dtype"],
                "sha256": hashlib.sha256(file.read(end - start)).hexdigest(),
            }
    return {
        "tela_commit": commit,
        "runtime": runtime,
        "weights": {
            role: {"file": str(weight), "sha256": sha256(weight)}
            for role, weight in weights.items()
        },
        "safetensors_sha256": sha256(path),
        "tensors": tensors,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path, help="path to test_wan22_bit_exact")
    parser.add_argument("--commit", required=True, help="tela source commit used to build the binary")
    parser.add_argument("--output-dir", type=Path, help="new directory (default: $H3_DATA/goldens/wan22)")
    args = parser.parse_args()
    data = os.environ.get("H3_DATA")
    if not data:
        parser.error("set H3_DATA to the fixture root")
    output = args.output_dir or Path(data) / "goldens/wan22"
    if output.exists():
        parser.error(f"{output} already exists; choose a new --output-dir")
    weights = {"wan22": Path(os.environ.get("WAN_VAE_PATH") or Path(data) / "Wan2.2_VAE.safetensors")}
    if light := os.environ.get("LIGHTVAE_PATH"):
        weights["lightvae"] = Path(light)

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as staging:
        capture = Path(staging) / "wan22"
        capture.mkdir()
        path = capture / "wan22.safetensors"
        subprocess.run([args.binary.resolve(), "--capture", path], check=True)
        record = manifest(path, args.commit, weights)
        (capture / "manifest.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        capture.rename(output)
    print(output)


if __name__ == "__main__":
    main()
