#!/usr/bin/env python3
import argparse
import hashlib
import json
import tempfile
from pathlib import Path

FACE = "ultralytics/bbox/face_yolov8m.pt"
PERSON = "ultralytics/segm/person_yolov8m-seg.pt"
PARSER = "face_parsing/model.safetensors"
CONFIG = "face_parsing/config.json"
PROCESSOR = "face_parsing/preprocessor_config.json"
SHA256 = {
    FACE: "f02b8a23e6f12bd2c1b1f6714f66f984c728fa41ed749d033e7d6dea511ef70c",
    PERSON: "9d881ec50b831f546e37977081b18f4e3bf65664aec163f97a311b0955499795",
    PARSER: "c2bec795a8c243db71bd95be538fd62559003566466c71237e45c99b920f4b62",
    CONFIG: "01d82e818569beda6aec804642e34ce187bed43326337d52ce370ff015964d68",
    PROCESSOR: "e5a25d8fc054bf780be930e161b47d188bec1b0bf0a44fd5fdfb3f3312c0be0b",
}


def write_weights(path, tensors, **metadata):
    from safetensors.torch import save_file

    with tempfile.TemporaryDirectory(dir=path.parent) as staging:
        temp = Path(staging) / path.name
        save_file(tensors, temp, metadata=metadata)
        temp.replace(path)


def convert_yolo(models, name, dst):
    import torch
    from ultralytics import YOLO

    with torch.inference_mode():
        model = YOLO(models / name).model.cpu().float().eval().fuse(verbose=False)
        weights = {key: value.contiguous() for key, value in model.state_dict().items()}
        if name == PERSON:
            key = "model.22.proto.upsample.weight"
            source = weights.pop(key)
            weights["model.22.proto.expand.weight"] = source.permute(1, 2, 3, 0).reshape(-1, source.shape[0]).contiguous()
    write_weights(dst, weights, sha256=SHA256[name])


def convert_parser(models, dst):
    from safetensors.torch import load_file
    from torch.nn.utils.fusion import fuse_conv_bn_weights

    weights = load_file(models / PARSER)
    bn = "decode_head.batch_norm."
    conv = "decode_head.linear_fuse."
    weights[conv + "weight"], weights[conv + "bias"] = fuse_conv_bn_weights(
        weights[conv + "weight"], None, weights[bn + "running_mean"], weights[bn + "running_var"],
        1e-5, weights[bn + "weight"], weights[bn + "bias"],
    )
    write_weights(dst, {name: value for name, value in weights.items() if not name.startswith(bn)},
                  sha256=SHA256[PARSER], config=json.dumps(json.loads((models / CONFIG).read_text())),
                  processor=json.dumps(json.loads((models / PROCESSOR).read_text())))


def convert(models: Path, output: Path):
    for name, digest in SHA256.items():
        path = models / name
        with path.open("rb") as file:
            actual = hashlib.file_digest(file, "sha256").hexdigest()
        if actual != digest:
            raise ValueError(f"{path}: SHA256 mismatch (expected {digest}, got {actual})")

    output.mkdir(parents=True, exist_ok=True)
    convert_yolo(models, FACE, output / "face.safetensors")
    convert_yolo(models, PERSON, output / "person.safetensors")
    convert_parser(models, output / "parser.safetensors")


def main():
    cli = argparse.ArgumentParser(description="Convert pinned ComfyUI face-mask models to Tela safetensors")
    cli.add_argument("models", type=Path, help="ComfyUI models directory")
    cli.add_argument("output", type=Path, help="Tela models directory's facemask/ subdirectory")
    args = cli.parse_args()
    convert(args.models, args.output)


if __name__ == "__main__":
    main()
