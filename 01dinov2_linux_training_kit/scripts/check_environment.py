#!/usr/bin/env python3
# Copyright (c) 2026
# SPDX-License-Identifier: MIT

"""Check the Python/CUDA environment used by the official DINOv2 repo."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check a DINOv2 environment.")
    parser.add_argument("--repo", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    repo = args.repo.expanduser().resolve()
    if not (repo / "dinov2" / "train" / "train.py").is_file():
        raise FileNotFoundError(f"not a DINOv2 checkout: {repo}")
    sys.path.insert(0, str(repo))

    import torch
    import torchvision
    import xformers

    print("torch:", torch.__version__)
    print("torchvision:", torchvision.__version__)
    print("xformers:", xformers.__version__)
    print("torch CUDA runtime:", torch.version.cuda)
    print("CUDA available:", torch.cuda.is_available())
    print("GPU count:", torch.cuda.device_count())

    if not torch.cuda.is_available():
        print("ERROR: CUDA is not available.", file=sys.stderr)
        return 1

    for index in range(torch.cuda.device_count()):
        properties = torch.cuda.get_device_properties(index)
        print(
            f"GPU {index}: {properties.name}; "
            f"{properties.total_memory / 1024**3:.1f} GiB"
        )

    from dinov2.data.datasets import ImageList

    print("ImageList registration:", ImageList.__name__)
    tensor = torch.randn(1024, 1024, device="cuda")
    result = tensor @ tensor
    torch.cuda.synchronize()
    print("CUDA matrix test:", tuple(result.shape))
    print("environment check: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

