#!/usr/bin/env python3
"""Run inside ComfyUI on its leased GPU: capture_krea_grounded.py CANONICAL_DIR OUT_DIR SCENES_MD."""

import gc
import hashlib
import importlib
import json
import sys
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
from safetensors.torch import save_file


def image(path):
    return torch.from_numpy(np.array(Image.open(path).convert("RGB"))).unsqueeze(0)


def k2_caption(clip, scenes):
    regional = importlib.import_module("krea2-regional-multilora.krea2_regional_multilora_v12")
    description = scenes.read_text().split("K2 LF1 description:", 1)[1].split("```text\n", 1)[1].split("```", 1)[0].strip()
    elements = [{"bbox": [80, 70, 800, 330]}, {"bbox": [80, 350, 800, 620]}]
    builder = {"high_level_description": description, "compositional_deconstruction": {
        "elements": elements, "background": "background is from reference photo 1"}}
    regions = [
        {"lora": "Krea 2/character/mercy_OW_krea2_sickollie.safetensors", "strength": 1.4, "prompt": "mercy, a woman"},
        {"lora": "Krea 2/character/b3rt0/b3rt0_lokr_v10_000002500.safetensors", "strength": 1., "prompt": "b3rt0, a man"},
    ]
    return regional._compile_unified_plan(clip, json.dumps(builder), json.dumps(regions)).prompt


def capture(clip, caption, raw, cap):
    edit = importlib.import_module("comfyui-krea2edit").Krea2EditGroundedEncode()
    vision = clip.cond_stage_model.qwen3vl_4b.transformer.visual
    tensors = {}
    grids = []

    def hook(_, args, output):
        merged, deepstack = output
        grids.append(args[1].flatten().cpu().tolist())
        for key, value in zip(("merged", "deepstack0", "deepstack1", "deepstack2"), (merged, *deepstack)):
            tensors.setdefault(key, []).append(value.float().cpu())

    imgs = [x.float() / 255 for x in raw]
    for picture, pixels in enumerate(raw):
        tensors[f"rgb{picture}"] = pixels[0].contiguous()
    t0 = perf_counter()
    with vision.register_forward_hook(hook):
        (conditioning,) = edit.encode(clip, caption, *imgs, grounding_px=cap)
    (context, _), = conditioning
    taps = context.reshape(context.shape[1], 12, -1).transpose(0, 1).float().cpu().contiguous()
    tensors["taps"] = taps
    seconds = perf_counter() - t0
    tokens = clip.tokenize(caption, images=[edit._prep(x, cap) for x in imgs], llama_template=edit._template(len(imgs)))
    ids = []
    grid_iter = iter(grids)
    for token, *_ in tokens["qwen3vl_4b"][0]:
        if isinstance(token, dict):
            _, h, w = next(grid_iter)
            ids.extend([151655] * ((h // 2) * (w // 2)))
        else:
            ids.append(token)
    tensors["ids"] = torch.tensor(ids, dtype=torch.int32)
    for key in ("merged", "deepstack0", "deepstack1", "deepstack2"):
        tensors[key] = torch.cat(tensors[key]).contiguous()
    assert len(ids) - taps.shape[1] == 34
    return tensors, {"seconds": seconds, "grids_thw": grids, "conditioning_begin": 34, "conditioning_rows": taps.shape[1]}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main(canonical, output, scenes):
    import comfy.model_management as mm
    import comfy.ops
    import comfy.sd
    import folder_paths

    path = Path(folder_paths.get_full_path_or_raise("text_encoders", "qwen3vl_4b_fp8_scaled.safetensors"))
    names = ["scene-2816x1584-s7.png", "mercy-ref.png"]
    raw = [image(canonical / name) for name in names]
    cases = {"k2-1024": (raw[:1], 1024), "k2-two-768": (raw, 768)}
    manifest = {"source": path.name, "source_sha256": digest(path), "torch": torch.__version__,
                "images_sha256": {name: digest(canonical / name) for name in names}, "cases": {}}
    baseline = {}
    detect = comfy.sd.llama_detect
    output.mkdir(parents=True, exist_ok=True)
    for fp32 in (False, True):
        with patch.object(comfy.sd, "llama_detect", lambda state: {**detect(state), "dtype_llama": torch.float32}
                          if fp32 else detect(state)):
            clip = comfy.sd.load_clip([str(path)], clip_type=comfy.sd.CLIPType.KREA2,
                                      model_options={"dtype": torch.float32} if fp32 else {})
        for module in clip.cond_stage_model.modules():
            if isinstance(module, comfy.ops.MixedPrecisionOp):
                module._full_precision_mm = True
        caption = k2_caption(clip, scenes)
        (output / "caption.txt").write_text(caption)
        for name, (pixels, cap) in cases.items():
            tensors, stats = capture(clip, caption, pixels, cap)
            if not fp32:
                baseline[name] = tensors
                manifest["cases"][name] = {"grounding_px": cap, **stats}
                save_file(tensors, output / f"{name}.safetensors")
            else:
                want = baseline[name]
                bars = {k: float(torch.linalg.vector_norm(tensors[k] - want[k]) / torch.linalg.vector_norm(want[k]))
                        for k in ("merged", "deepstack0", "deepstack1", "deepstack2", "taps")}
                manifest["cases"][name].update(fp32_seconds=stats["seconds"], fp32_rel_l2=bars)
                save_file({k: tensors[k] for k in bars}, output / f"{name}-fp32.safetensors")
            print(name, fp32, stats, flush=True)
        mm.unload_all_models()
        del clip
        gc.collect()
        mm.soft_empty_cache()
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    canonical, output, scenes = map(Path, sys.argv[1:])
    sys.argv = sys.argv[:1]
    sys.path[:0] = ["/comfyui", "/comfyui/custom_nodes"]
    torch.set_num_threads(4)
    with torch.inference_mode():
        main(canonical, output, scenes)
