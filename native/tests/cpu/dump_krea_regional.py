import importlib
import inspect
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import comfy.options

CANONICAL = sys.argv.pop()
comfy.options.enable_args_parsing()

import numpy as np
from PIL import Image
import torch
from comfy.text_encoders.krea2 import Krea2Tokenizer
from comfy.text_encoders.qwen_vl import process_qwen2vl_images
from comfy_extras.nodes_images import ImageCrop


def node(package, folder, module):
    if package not in sys.modules:
        sys.modules[package] = ModuleType(package)
        sys.modules[package].__path__ = [str(Path.cwd() / "custom_nodes" / folder)]
    return importlib.import_module(f"{package}.{module}")


def regional(version):
    return node("regional", "krea2-regional-multilora", f"krea2_regional_multilora_{version}")


v12, v9, v7 = map(regional, ("v12", "v9", "v7"))
builder = node("kj_nodes", "comfyui-kjnodes", "nodes.ideogram4_nodes").Ideogram4PromptBuilderKJ


def canonical_prompts(doc):
    section = doc.split("### Krea K2 / K3:", 1)[1].split("### Krea K4:", 1)[0]
    return [p.split("\n```", 1)[0] for p in section.split("```text\n")[1:]]


def regions(boxes, prompts, strengths):
    loras = ("Krea 2/character/mercy_OW_krea2_sickollie.safetensors",
             "Krea 2/character/b3rt0/b3rt0_lokr_v10_000002500.safetensors")
    return [dict(lora=loras[i], strength=strength, prompt=prompt,
                 box=dict(zip(("x", "y", "w", "h", "desc"), box)))
            for i, (box, prompt, strength) in enumerate(zip(boxes, prompts, strengths, strict=True))]


def build(width, height, description, slots):
    elements = [dict(slot["box"], type="obj", text="", palette=[]) for slot in slots]
    prompt, _, boxes, _, _ = builder.execute(
        width=width, height=height, high_level_description=description,
        background="background is from reference photo 1", style={"style": "none"},
        elements_data=json.dumps(elements), output_format="compact", coord_mode="normalized",
        bbox_order="yx", bg_brightness=25,
    ).result
    return prompt, boxes


def grounding(clip, scene, prompt):
    prepped = v7._prep_ground_img(scene, 1024)
    pairs, = clip.tokenize(prompt, images=[prepped], llama_template=v7._grounding_template(1))["qwen3vl_4b"]
    image, = (token["data"] for token, _ in pairs if isinstance(token, dict))
    _, grid = process_qwen2vl_images(image, patch_size=16, image_mean=[0.5]*3, image_std=[0.5]*3)
    t, h, w = map(int, grid[0])
    assert h % 2 == w % 2 == 0
    ids = [token for token, _ in pairs]
    start = ids.index(151644, ids.index(151644) + 1) + 3
    assert ids[start - 2:start] == [872, 198] and ids[start] == 151652
    return len(pairs) - start + t * h * w // 4 - 1


def arm(clip, plan, rows, boxes, width, height, text_rows):
    slots = [i for i, row in enumerate(rows) if row["strength"] != 0]
    frame = v9._normalize_bboxes(boxes)
    pairs = v9.Krea2RegionalMultiLoRAV9._pair_boxes(rows, frame, width, height, lambda row: row["strength"] != 0)
    norm = [box for _, box in pairs]
    positive = [[torch.arange(text_rows, dtype=torch.float32).reshape(1, text_rows, 1),
                 {"attention_mask": torch.ones(1, text_rows)}]]
    with patch.object(v9, "_encode_text", return_value=[[torch.full((1, 3, 1), -1.0), {}]]):
        appended, spans = v9._append_spatial_conditioning(clip, positive, [rows[i]["prompt"] for i in slots])
    model = v12.Krea2RegionalMultiLoRAV12()
    model._v12_plan = plan
    with patch.object(v9.Krea2RegionalMultiLoRAV9, "_arm_regional_loras") as arm_parent:
        model._arm_regional_loras(None, [row for row, _ in pairs], norm, width, height,
                                  0.08, 0.0, 1.1, session_kwargs={"spatial_token_ranges": spans})
    trimmed = v12._trim_conditioning(appended, model._v12_base_text_len)
    assert torch.equal(trimmed[0][0], positive[0][0])
    assert torch.equal(trimmed[0][1]["attention_mask"], positive[0][1]["attention_mask"])
    kwargs = arm_parent.call_args.kwargs
    session = kwargs["session_cls"](None, [], norm, 0.08, 0.0, width, height, **kwargs["session_kwargs"])
    session._layer_map = {}
    session._prepare(torch.device("cpu"), None)
    assert tuple(slots) == plan.indices
    return session


def routing(session, scene_rows):
    length = session.unified_text_len + scene_rows + session.n_img
    tokens = torch.arange(length)
    q = torch.zeros((1, 1, length, 128), dtype=torch.bfloat16)

    def capture_owner(mask_mod, _b, _h, _q, _k, device):
        assert device.type == "cpu"
        return inspect.getclosurevars(mask_mod).nonlocals["owner"](tokens)

    with patch.object(v12, "_CREATE_BLOCK_MASK_V12", capture_owner), \
         patch.object(v12, "_FLEX_ATTENTION_V12", lambda _q, _k, value, _mask, _scale: value):
        session._attention(None, q, q, q, 1, skip_reshape=True, skip_output_reshape=True)
    owners, flags_q, flags_k = session._unified_cache["block_mask", length, "cpu"]
    count = len(session.unified_spans)
    assert torch.equal(flags_q[..., :count], flags_k[..., count:])
    assert torch.equal(flags_q[..., count:], flags_k[..., :count])
    weights = 2 ** torch.arange(count)
    membership = (flags_q.view(length, 2, count).sum(1) * weights).sum(-1).int()
    return owners.tolist(), membership.tolist()


def rle(values):
    from itertools import groupby
    return [(len(list(run)), value) for value, run in groupby(values)]


def emit_runs(name, kind, values):
    print(f"constexpr Run<{kind}> {name}[] = {{")
    runs = [f"{{{count}, {value}}}" for count, value in rle(values)]
    for i in range(0, len(runs), 6):
        print("    " + ", ".join(runs[i:i + 6]) + ",")
    print("};")


def bits(values):
    return [f"0x{x:08x}" for x in values.float().contiguous().numpy().view(np.uint32).ravel()]


def emit_case(name, description, slots, width, height, scene, clip):
    builder_prompt, boxes = build(width, height, description, slots)
    plan = v12._compile_unified_plan(clip, builder_prompt, json.dumps(slots))
    text_rows = grounding(clip, v7._cover_resize(scene, width, height), plan.prompt)
    session = arm(clip, plan, slots, boxes, width, height, text_rows)
    owners, flags = routing(session, session.n_img)
    raw = session._build_masks_now(height // 16, width // 16)
    winner = torch.stack(raw).bfloat16().argmax(dim=0)
    emit_runs(f"k_{name}_owner", "std::uint8_t", owners)
    emit_runs(f"k_{name}_members", "std::uint8_t", flags)
    for i, mask in enumerate(raw):
        emit_runs(f"k_{name}_mask{i}", "std::uint32_t", bits(mask * (winner == i)))
    print(f"const Case k_{name}{{\n    {width}, {height}, {text_rows}, {text_rows - plan.tail_len - plan.user_len},")
    print(f'    R"fixture({description})fixture",\n    {{')
    for slot in slots:
        box = slot["box"]
        print(f'        {{{{{json.dumps(slot["lora"])}, {slot["strength"]}, {json.dumps(slot["prompt"])}}}, '
              f'{{{box["x"]}, {box["y"]}, {box["w"]}, {box["h"]}, {json.dumps(box["desc"])}}}}},')
    print(f'    }},\n    R"fixture({builder_prompt})fixture",\n    R"fixture({plan.prompt})fixture",')
    print("    {" + ", ".join(f"{{{a}, {b}}}" for a, b in plan.spans) + "},")
    print("    {" + ", ".join(f"{{{a}, {b}}}" for a, b in session.unified_spans) + "},")
    print(f"    k_{name}_owner, k_{name}_members, {{")
    for i, slot in enumerate(plan.indices):
        short = session._full_mask(i, 12, 3).flatten()
        assert torch.all(short == short[0])
        full = session._full_mask(i, len(owners), 3).flatten()
        assert full[:-session.n_img].count_nonzero() == 0
        assert torch.equal(full[-session.n_img:], session._masks_d[i])
        print(f"        {{{slot}, k_{name}_mask{i}, {bits(short[:1])[0]}}},")
    print("    }};")


def emit_images():
    image = torch.arange(3 * 4 * 3, dtype=torch.float32).reshape(1, 3, 4, 3) / 64
    cover = v7._cover_resize(image, 4, 5)
    crop = ImageCrop.execute(cover, width=2, height=5, x=1, y=0).result[0]
    emit_runs("k_image_source", "std::uint32_t", bits(image))
    emit_runs("k_image_cover", "std::uint32_t", bits(cover))
    emit_runs("k_image_crop", "std::uint32_t", bits(crop))


def main():
    assert "--cpu" in sys.argv and not torch.cuda.is_available()
    torch.set_num_threads(1)
    scene = torch.from_numpy(np.array(Image.open(sys.stdin.buffer).convert("RGB"))).float()[None] / 255
    clip = SimpleNamespace(tokenize=Krea2Tokenizer().tokenize_with_weights)
    woman, man = "mercy, a woman", "b3rt0, a man"
    strengths = 1.4, 1.0
    lf1, lf2b = canonical_prompts(CANONICAL)
    print("// Generated by dump_krea_regional.py.")
    emit_case("lf1", lf1, regions([(0.07, 0.08, 0.26, 0.72, "woman"), (0.35, 0.08, 0.27, 0.72, "man")], (woman, man), strengths), 2048, 1152, scene, clip)
    emit_case("lf2b", lf2b, regions([(0.10, 0.08, 0.36, 0.72, "woman"), (0.47, 0.08, 0.27, 0.72, "man")], (woman, man), strengths), 2048, 1152, scene, clip)
    emit_case("single", "Exactly one actor taking a selfie in a close-up.", regions([(0.6455, 0.68, 0.1845, 0.22, "woman")], ("A woman.",), (1.4,)), 256, 192, scene, clip)
    emit_case("overlap", "Just the two actors sitting together on the couch", regions([(0.21, 0.08, 0.48, 0.55, "woman"), (0.41, 0.16, 0.42, 0.52, "man")], (woman, man), strengths), 256, 192, scene, clip)
    emit_case("adjacent", "A selfie", regions([(0.01, 0.08, 0.49, 0.72, "woman"), (0.50, 0.08, 0.47, 0.72, "man")], (woman, man), strengths), 256, 192, scene, clip)
    emit_case("ties", "A pair of actors", regions([(0.18, 0.17, 0.39, 0.27, "woman"), (0.18, 0.17, 0.39, 0.27, "man")], (woman, man), strengths), 256, 192, scene, clip)
    emit_images()


if __name__ == "__main__":
    main()
