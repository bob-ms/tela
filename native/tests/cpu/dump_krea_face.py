import argparse
import ast
import logging
import sys
from contextlib import redirect_stdout
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import comfy.utils
import numpy as np
import torch
from PIL import Image
from safetensors.numpy import save


def definitions(path, names, **scope):
    tree = ast.parse(Path(path).read_text())
    tree.body = [node for node in tree.body if getattr(node, "name", None) in names]
    assert {node.name for node in tree.body} == set(names)
    exec(compile(tree, path, "exec"), scope)
    return [scope[name] for name in names]


def rgb8(image):
    return (image.numpy() * 255).clip(0, 255).astype(np.uint8)


def image(rgb):
    return torch.from_numpy(rgb.astype(np.float32) / 255.0).unsqueeze(0)


def fixture(frame, subject, boxes, target, max_mp):
    crop_of, upscale_of = definitions(
        "custom_nodes/bobms_nodes/face_masks.py", ["crop_of", "upscale_of"]
    )
    (match,) = definitions(
        "custom_nodes/comfyui-kjnodes/nodes/image_nodes.py", ["ColorMatch"],
        torch=torch, logging=logging,
    )
    (paste,) = definitions("comfy_extras/nodes_mask.py", ["composite"], torch=torch, comfy=comfy)
    tensors = {"frame": frame, "target": np.array(target, np.int32), "max_mp": np.array(max_mp)}
    onto = image(frame)
    h, w = frame.shape[:2]
    for slot, box in enumerate(boxes):
        x, y, cw, ch = crop_of(box, w, h)
        uw, uh = upscale_of(cw, ch, target, max_mp)
        crop = image(frame[y:y + ch, x:x + cw])
        up = comfy.utils.lanczos(crop.movedim(-1, 1), uw, uh).movedim(1, -1).contiguous()
        render = (up.flip((2,)) * torch.tensor([1.2, 0.82, 0.63]) - 0.04).clamp(0, 1)
        down = comfy.utils.lanczos(render.movedim(-1, 1), cw, ch).movedim(1, -1).contiguous()
        # ColorMatch may replace zeros through a NumPy view; keep each oracle input unchanged.
        matched = match().colormatch(crop.clone(), down.clone(), "reinhard", multithread=False)[0]
        yy, xx = np.indices((ch, cw), dtype=np.float32)
        mask = np.clip((1 - ((xx / cw - .5)**2 + (yy / ch - .5)**2) * 4) * 1.5, 0, 1)
        onto = paste(onto.movedim(-1, 1), matched.movedim(-1, 1), x, y,
                     torch.from_numpy(mask).unsqueeze(0), 1).movedim(1, -1)
        data = dict(box=np.array(box, np.float64), geom=np.array([x, y, cw, ch, uw, uh], np.int32),
                    crop=rgb8(crop[0]), up=rgb8(up[0]), render=rgb8(render[0]), down=rgb8(down[0]), match=matched[0].numpy(),
                    mask=mask, paste=rgb8(onto[0]))
        data.update(fit_fixture(up, subject, uh, uw))
        tensors.update({f"{slot}.{name}": np.ascontiguousarray(value) for name, value in data.items()})
    return tensors


def fit_fixture(up, subject, h, w):
    def interpolate(cropped, **options):
        y, x = divmod(cropped.storage_offset() // 3, source.shape[2])
        rect[:] = [x, y, cropped.shape[-1], cropped.shape[-2]]
        return torch.nn.functional.interpolate(cropped, **options)

    fit, offset, grid, place = definitions(
        "custom_nodes/comfyui-krea2edit/__init__.py",
        ["_fit_encode_image", "_imgids_offset", "_imgids", "_place_refs"],
        F=SimpleNamespace(interpolate=interpolate), torch=torch,
    )
    vae = SimpleNamespace(encode=lambda pixels: pixels)
    rect = []
    source = up
    a = fit(source, vae, h // 8, w // 8, {}, (), "fit")
    source = image(subject)
    b = fit(source, vae, h // 8, w // 8, {}, (), "fit")
    th, tw = h // 16, w // 16
    refs = [offset(1, i, ref.shape[1] // 16, ref.shape[2] // 16, th, tw, "cpu")
            for i, ref in enumerate((a, b), 1)]
    a_ids, b_ids = place(refs, ["aligned", "beside"], th, tw)
    aligned = torch.cat([torch.zeros(1, 3, 3), a_ids, refs[1], grid(1, 0, th, tw, "cpu")], dim=1)
    beside = aligned.clone()
    beside[:, 3 + a_ids.shape[1]:3 + a_ids.shape[1] + b_ids.shape[1]] = b_ids
    return dict(subject=subject, fit_rect=np.array(rect, np.int32), fit=b[0].numpy(),
                aligned=aligned[0].numpy(), beside=beside[0].numpy())


def synthetic():
    rng = np.random.default_rng(307)
    frame = rng.integers(0, 256, (39, 57, 3), dtype=np.uint8)
    frame[3:7, 5:12] = 0
    portrait = rng.integers(0, 256, (21, 9, 3), dtype=np.uint8)
    near = rng.integers(0, 256, (52, 49, 3), dtype=np.uint8)
    thin = rng.integers(0, 256, (5, 49, 3), dtype=np.uint8)
    tall_frame = rng.integers(0, 256, (70, 26, 3), dtype=np.uint8)
    return [fixture(frame, portrait, [(1.4, .5, 16.9, 17.8), (21.6, 10.4, 45.2, 34.9)], 48, .0016),
            fixture(frame, near, [(2, 4, 18, 21)], 32, .003),
            fixture(frame, thin, [(2, 4, 18, 21)], 32, .003),
            fixture(frame[:, :39].copy(), near, [(3, 2, 35, 35)], 32, .0008),
            fixture(tall_frame, portrait, [(7, 14, 15, 54)], 32, .006)]


def real(path):
    frame = np.array(Image.open(sys.stdin.buffer if str(path) == "-" else path).convert("RGB"))
    h, w = frame.shape[:2]
    # These are deterministic windows on the golden, not detections or Stage 3 sampler results.
    boxes = [(w * .36, h * .29, w * .51, h * .58), (w * .51, h * .32, w * .64, h * .56)]
    return [fixture(frame, frame[h // 8:3 * h // 4, w // 4:w // 2], boxes, 4096, 2.0)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--golden", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    assert version("color-matcher") == "0.6.0"
    with redirect_stdout(sys.stderr):
        cases = real(args.golden) if args.golden else synthetic()
    output = {f"{i}.{key}": value for i, case in enumerate(cases) for key, value in case.items()}
    sys.stdout.buffer.write(save(output, {p: version(p) for p in ("torch", "numpy", "pillow", "color-matcher")}))


if __name__ == "__main__":
    main()
