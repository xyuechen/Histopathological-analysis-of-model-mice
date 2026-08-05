#!/usr/bin/env python3
# Copyright (c) 2026
# SPDX-License-Identifier: MIT

"""Calculate DINOv2 step and pseudo-epoch settings from an image budget."""

from __future__ import annotations

import argparse
import math


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Calculate a DINOv2 schedule.")
    parser.add_argument("--num-images", type=int, required=True)
    parser.add_argument("--batch-per-gpu", type=int, required=True)
    parser.add_argument("--gpus", type=int, required=True)
    parser.add_argument("--passes", type=float, default=1.0)
    parser.add_argument("--official-epoch-length", type=int, default=1000)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    for name in ("num_images", "batch_per_gpu", "gpus", "official_epoch_length"):
        if getattr(args, name) <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    if args.passes <= 0:
        raise ValueError("--passes must be positive")

    global_batch = args.batch_per_gpu * args.gpus
    target_samples = math.ceil(args.num_images * args.passes)
    steps = math.ceil(target_samples / global_batch)
    optim_epochs = math.ceil(steps / args.official_epoch_length)
    configured_steps = optim_epochs * args.official_epoch_length
    configured_samples = configured_steps * global_batch

    print(f"global batch: {global_batch:,}")
    print(f"target source-image samples: {target_samples:,}")
    print(f"minimum steps: {steps:,}")
    print(f"train.OFFICIAL_EPOCH_LENGTH: {args.official_epoch_length:,}")
    print(f"suggested optim.epochs: {optim_epochs:,}")
    print(f"configured max_iter: {configured_steps:,}")
    print(f"configured source-image samples: {configured_samples:,}")
    print(
        "configured equivalent passes: "
        f"{configured_samples / args.num_images:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

