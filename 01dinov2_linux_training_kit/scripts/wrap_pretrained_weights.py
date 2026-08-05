#!/usr/bin/env python3
# Copyright (c) 2026
# SPDX-License-Identifier: MIT

"""Convert a DINOv2 backbone/teacher checkpoint for SSL initialization."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from pathlib import Path

import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create the {'model': backbone_state_dict} format expected by "
            "cfg.student.pretrained_weights."
        )
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--checkpoint-key",
        choices=("auto", "none", "model", "teacher"),
        default="auto",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def select_state_dict(obj: object, checkpoint_key: str) -> Mapping[str, object]:
    if not isinstance(obj, Mapping):
        raise TypeError("checkpoint is not a mapping")

    if checkpoint_key == "auto":
        if "teacher" in obj and isinstance(obj["teacher"], Mapping):
            checkpoint_key = "teacher"
        elif "model" in obj and isinstance(obj["model"], Mapping):
            checkpoint_key = "model"
        else:
            checkpoint_key = "none"

    if checkpoint_key != "none":
        if checkpoint_key not in obj or not isinstance(obj[checkpoint_key], Mapping):
            raise KeyError(f"checkpoint does not contain mapping key {checkpoint_key!r}")
        obj = obj[checkpoint_key]

    if not obj:
        raise ValueError("selected state dict is empty")
    if not all(isinstance(key, str) for key in obj):
        raise TypeError("state-dict keys must be strings")
    return obj


def clean_backbone_state_dict(
    state_dict: Mapping[str, object],
) -> dict[str, object]:
    keys = list(state_dict)
    contains_backbone_prefix = any("backbone." in key for key in keys)
    cleaned: dict[str, object] = {}

    for key, value in state_dict.items():
        new_key = key
        if contains_backbone_prefix:
            if "backbone." not in new_key:
                continue
            new_key = new_key.split("backbone.", 1)[1]

        while new_key.startswith("module."):
            new_key = new_key[len("module.") :]
        while new_key.startswith("_fsdp_wrapped_module."):
            new_key = new_key[len("_fsdp_wrapped_module.") :]

        if new_key.startswith(("dino_head.", "ibot_head.")):
            continue
        cleaned[new_key] = value

    if not cleaned:
        raise ValueError("no backbone tensors remained after key normalization")
    return cleaned


def main() -> int:
    args = parse_args()
    input_path = args.input.expanduser().resolve()
    output_path = args.output.expanduser().resolve()
    if not input_path.is_file():
        raise FileNotFoundError(input_path)
    if output_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"output already exists: {output_path}\nUse --overwrite to replace it."
        )

    checkpoint = torch.load(input_path, map_location="cpu")
    selected = select_state_dict(checkpoint, args.checkpoint_key)
    backbone = clean_backbone_state_dict(selected)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": backbone}, output_path)

    print(f"input: {input_path}")
    print(f"output: {output_path}")
    print(f"backbone entries: {len(backbone):,}")
    print("first keys:")
    for key in list(backbone)[:8]:
        print(f"  {key}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

