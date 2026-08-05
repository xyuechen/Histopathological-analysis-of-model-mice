#!/usr/bin/env python3
# Copyright (c) 2026
# SPDX-License-Identifier: MIT

"""Create a small deterministic RGB dataset for a DINOv2 smoke test."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

from PIL import Image, ImageDraw


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create synthetic demo images.")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=17)
    return parser.parse_args()


def make_image(size: int, index: int, rng: random.Random) -> Image.Image:
    background = tuple(rng.randrange(32, 224) for _ in range(3))
    image = Image.new("RGB", (size, size), background)
    draw = ImageDraw.Draw(image)

    for shape_index in range(12):
        x0 = rng.randrange(0, size - 16)
        y0 = rng.randrange(0, size - 16)
        x1 = rng.randrange(x0 + 8, size)
        y1 = rng.randrange(y0 + 8, size)
        color = tuple(rng.randrange(256) for _ in range(3))
        if (index + shape_index) % 2:
            draw.ellipse((x0, y0, x1, y1), outline=color, width=3)
        else:
            draw.rectangle((x0, y0, x1, y1), outline=color, width=3)

    draw.text((8, 8), f"demo-{index:04d}", fill=(255, 255, 255))
    return image


def main() -> int:
    args = parse_args()
    root = args.root.expanduser().resolve()
    if args.count < 4:
        raise ValueError("--count must be at least 4")
    if args.size < 224:
        raise ValueError("--size must be at least 224")
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(
            f"demo root is not empty: {root}\nChoose a new directory."
        )

    rng = random.Random(args.seed)
    for index in range(args.count):
        group = root / f"group_{index % 4}"
        group.mkdir(parents=True, exist_ok=True)
        image = make_image(args.size, index, rng)
        image.save(group / f"image_{index:05d}.jpg", quality=92)

    print(f"created {args.count} demo images under {root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

