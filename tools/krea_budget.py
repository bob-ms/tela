#!/usr/bin/env python3
"""Krea 2 VRAM and streaming budget for vert's 4070 (stage 0 of docs/plans/2026-12-09-krea2-native.md).

Weight bytes come from the safetensors headers. Activation bytes follow the buffer layout tela's H3 DiT already
uses (fp32 residual rows, bf16 normed input, q/k/v, gate, attention and projection outputs, a token-chunked
SwiGLU scratch), sized for Krea's shapes. The card's side comes from tools/krea_probe.sh: free memory after the
CUDA context with the card's other idle tenants present, pinned upload time of one DiT block, and INT8 GEMM time
of one block's linears at each shape's token count. Attention time is an estimate: dense FLOPs at half the
probe's FP8 GEMM ceiling.

    tools/krea_budget.py --probe /data/fast/tela/krea-probe/4070.json [--models DIR] [--json]
"""

import argparse
import json
import math
import struct
from pathlib import Path

GIB = 1 << 30
MIB = 1 << 20

DIT = "diffusion_models/Krea 2/realistic/SICK_OLLIE_Krea2-int8_convrot.safetensors"
TE = "text_encoders/qwen3vl_4b_fp8_scaled.safetensors"
VAE = "vae/qwen_image_vae.safetensors"
LORAS = {
    "identity edit v1.2 (LoRA r256)": "loras/Krea 2/krea2_identity_edit_v1_2.safetensors",
    "ReDiverse (LoRA r32)": "loras/Krea 2/rediverse/krea-2-rediverse-comfy.safetensors",
    "realism V2 (LoKr)": "loras/Krea 2/style/Krea2-realism-V2.safetensors",
    "b3rt0 v10 (LoKr)": "loras/Krea 2/character/b3rt0/b3rt0_lokr_v10_000003000.safetensors",
    "Mercy (LoRA)": "loras/Krea 2/character/mercy_OW_krea2_sickollie.safetensors",
}

D, KV, F, BLOCKS, HEAD_DIM = 6144, 1536, 16384, 28, 128
TE_LAYERS_TAPPED = 35  # taps are the states entering blocks 2..35, so block 35 never runs
SWIGLU_CHUNK = 4096  # tokens per MLP chunk, as H3's swiglu_chunk
ATTENTION_EFFICIENCY = 0.5  # flash attention against the FP8 GEMM ceiling
SCRATCH_MIB = 512  # tela's own context extras: cuBLAS-free kernels, flash workspace, staging


def header(path: Path) -> dict:
    with path.open("rb") as stream:
        (size,) = struct.unpack("<Q", stream.read(8))
        table = json.loads(stream.read(size))
    table.pop("__metadata__", None)
    return table


def nbytes(entry: dict) -> int:
    start, end = entry["data_offsets"]
    return end - start


def dit_weights(models: Path) -> dict:
    table = header(models / DIT)
    blocks = sum(nbytes(v) for k, v in table.items() if ".blocks." in k)
    once = sum(nbytes(v) for k, v in table.items() if k.split(".")[2] in ("tmlp", "tproj", "txtmlp"))
    rest = sum(nbytes(v) for v in table.values()) - blocks - once
    return {"blocks": blocks, "per_block": blocks // BLOCKS, "once_per_request": once, "rest": rest}


def te_weights(models: Path) -> dict:
    layers = [0] * 36
    embed = vision = 0
    for key, entry in header(models / TE).items():
        parts = key.split(".")
        if "visual" in key:
            vision += nbytes(entry)
        elif "layers" in parts:
            layers[int(parts[parts.index("layers") + 1])] += nbytes(entry)
        elif "embed_tokens" in key:
            embed += nbytes(entry)
    return {"tapped_layers": sum(layers[:TE_LAYERS_TAPPED]), "embed": embed, "vision": vision}


def file_bytes(models: Path, name: str) -> int:
    return sum(nbytes(v) for v in header(models / name).values())


def branch_bytes(models: Path, name: str) -> int:
    """Bytes of a LoRA's factors held as bf16 branches: F32 files halve."""
    return sum(nbytes(v) // (2 if v["dtype"] == "F32" else 1) for v in header(models / name).values())


def activations(tokens: int) -> int:
    return (tokens * D * 4  # residual rows, fp32
            + tokens * D * 2  # normed, modulated input, bf16
            + tokens * (D + 2 * KV) * 2  # q, k, v
            + 3 * tokens * D * 2  # output gate, attention out, projection out
            + min(tokens, SWIGLU_CHUNK) * (2 * F * 2 + F)  # SwiGLU chunk: bf16 gate and up, int8 activation
            + tokens * (D + 4))  # int8 activations and per-token scales


def vae_decode_bytes(width: int, height: int) -> int:
    """Wan 2.1 decoder, untiled: about four bf16 96-channel tensors live at full resolution in a residual block."""
    return 4 * width * height * 96 * 2


def latent_tokens(width: int, height: int) -> int:
    return (width // 16) * (height // 16)


def qwen_vision_tokens(long_side_px: int, aspect: float) -> int:
    return math.ceil(long_side_px / 28) * math.ceil(round(long_side_px / aspect) / 28)


SHAPES = {
    # Scene: 98 text tokens measured on the stage-0 prompt (dump/te.safetensors); the worst LoRA set gen sends.
    "scene 2816x1584": {"image": latent_tokens(2816, 1584), "refs": 0, "text": 98, "decode": (2816, 1584),
                        "steps": 9, "branches": ("ReDiverse (LoRA r32)", "realism V2 (LoKr)", "b3rt0 v10 (LoKr)")},
    "scene 1632x1264": {"image": latent_tokens(1632, 1264), "refs": 0, "text": 98, "decode": (1632, 1264),
                        "steps": 9, "branches": ("ReDiverse (LoRA r32)", "realism V2 (LoKr)", "b3rt0 v10 (LoKr)")},
    # Regional: target and the scene reference at 2048x1152; caption about 300 tokens plus the scene grounded at
    # 1024; identity edit and two region LoRAs.
    "regional 2048x1152": {"image": latent_tokens(2048, 1152), "refs": latent_tokens(2048, 1152),
                           "text": 300 + qwen_vision_tokens(1024, 16 / 9), "decode": (2048, 1152), "steps": 12,
                           "branches": ("identity edit v1.2 (LoRA r256)", "b3rt0 v10 (LoKr)", "Mercy (LoRA)")},
    # Face pass: a 2 MP crop target (gen: target 4096, max_mp 2), the crop as aligned source and the reference
    # beside it; prompt about 100 tokens plus crop and reference grounded at 768.
    "face pass 2 MP crop": {"image": 2_000_000 // 256, "refs": 2 * (2_000_000 // 256),
                            "text": 100 + 2 * qwen_vision_tokens(768, 1.0), "decode": (1632, 1225), "steps": 12,
                            "branches": ("identity edit v1.2 (LoRA r256)", "b3rt0 v10 (LoKr)")},
}


def probe_block(probe: dict, tokens: int) -> dict:
    return min(probe["blocks"], key=lambda b: abs(b["tokens"] - tokens))


def budget(models: Path, probe: dict) -> dict:
    dit, te = dit_weights(models), te_weights(models)
    vae = file_bytes(models, VAE)
    loras = {name: branch_bytes(models, path) for name, path in LORAS.items()}
    usable = probe["free_after_context_mib"] * MIB - SCRATCH_MIB * MIB
    upload_s_per_byte = probe["block_upload_ms"] / 1e3 / probe["block_bytes"]
    ring = 2 * dit["per_block"]
    rows = {}
    for name, shape in SHAPES.items():
        tokens = shape["image"] + shape["refs"] + shape["text"]
        act = activations(tokens)
        branches = sum(loras[b] for b in shape["branches"])
        fixed = dit["rest"] + vae + ring
        room = usable - fixed - act - branches
        resident = max(0, min(BLOCKS, room // dit["per_block"]))
        block = probe_block(probe, tokens)
        attention_ms = 4.0 * tokens * tokens * D / (ATTENTION_EFFICIENCY * probe["fp8_dense_tops_8192"] * 1e12) * 1e3
        compute_ms = block["linears_warm_ms"] + attention_ms
        stall_ms = max(0.0, probe["block_upload_ms"] - compute_ms)
        streamed = BLOCKS - resident
        width, height = shape["decode"]
        rows[name] = {
            "tokens": tokens, "activations": act, "branches": branches, "branch_set": shape["branches"],
            "resident_blocks": int(resident), "streamed_blocks": int(streamed),
            "block_compute_ms": compute_ms, "forward_ms": BLOCKS * compute_ms + streamed * stall_ms,
            "stream_stall_per_request_s": shape["steps"] * streamed * stall_ms / 1e3,
            "vae_decode_untiled": vae_decode_bytes(width, height),
            "vae_room_with_dit_resident": usable - fixed - resident * dit["per_block"] - branches,
        }
    return {
        "dit": dit, "te": te, "vae": vae, "loras": loras, "usable": usable, "ring": ring, "probe": probe,
        "cold_dit_upload_s": dit["blocks"] * upload_s_per_byte,
        "te_upload_s": te["tapped_layers"] * upload_s_per_byte,
        "once_upload_s": dit["once_per_request"] * upload_s_per_byte,
        "shapes": rows,
    }


def gib(value: float) -> str:
    return f"{value / GIB:.2f}"


def markdown(b: dict) -> str:
    dit, te, probe = b["dit"], b["te"], b["probe"]
    lines = [
        f"Card: {probe['device']} (sm_{probe['sm']}), {probe['free_after_context_mib']} MiB free after the CUDA "
        f"context with its idle tenants present; usable {gib(b['usable'])} GiB after {SCRATCH_MIB} MiB of tela "
        f"scratch. Upload {probe['upload_gb_s']:.2f} GB/s pinned ({probe['block_upload_ms']:.0f} ms per "
        f"{dit['per_block'] / MIB:.0f} MiB block). INT8 GEMM {probe['blocks'][1]['int8_tops']:.0f} TOPS, FP8 "
        f"{probe['fp8_dense_tops_8192']:.0f} TFLOP/s.",
        "",
        "| Weights | GiB | Upload s | Placement |",
        "| :--- | ---: | ---: | :--- |",
        f"| DiT blocks, 28 x int8 | {gib(dit['blocks'])} | {b['cold_dit_upload_s']:.1f} | resident prefix, streamed tail |",
        f"| DiT tmlp, tproj, txtmlp, bf16 | {gib(dit['once_per_request'])} | {b['once_upload_s']:.1f} | "
        "evaluated once per request for every sigma and the prompt, then dropped |",
        f"| DiT first, last, txtfusion, norms | {gib(dit['rest'])} | | resident |",
        f"| DiT stream ring, 2 blocks | {gib(b['ring'])} | | resident |",
        f"| TE layers 0-34 | {gib(te['tapped_layers'])} | {b['te_upload_s']:.1f} | see the plan |",
        f"| TE embeddings, bf16 | {gib(te['embed'])} | | host gather |",
        f"| TE vision tower, bf16 (stage 2) | {gib(te['vision'])} | | with the TE |",
        f"| Wan 2.1 VAE, bf16 | {gib(b['vae'])} | | resident |",
    ]
    for name, size in b["loras"].items():
        lines.append(f"| {name} branch factors | {gib(size)} | | resident while used |")
    lines += ["", "| Shape | Tokens | Activations GiB | Branches GiB | Resident blocks | Block compute ms | "
              "Forward s | Stream stall s/request | VAE decode untiled GiB | VAE room GiB |",
              "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name, r in b["shapes"].items():
        lines.append(
            f"| {name} | {r['tokens']} | {gib(r['activations'])} | {gib(r['branches'])} | "
            f"{r['resident_blocks']} / {BLOCKS} | {r['block_compute_ms']:.0f} | {r['forward_ms'] / 1e3:.1f} | "
            f"{r['stream_stall_per_request_s']:.1f} | {gib(r['vae_decode_untiled'])} | "
            f"{gib(r['vae_room_with_dit_resident'])} |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--probe", type=Path, default=Path("/data/fast/tela/krea-probe/4070.json"))
    parser.add_argument("--models", type=Path, default=Path("/data/fast/comfyui/models"))
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    result = budget(args.models, json.loads(args.probe.read_text()))
    print(json.dumps(result, indent=2) if args.json else markdown(result))


if __name__ == "__main__":
    main()
