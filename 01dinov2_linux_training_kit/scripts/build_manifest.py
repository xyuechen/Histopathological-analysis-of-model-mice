#!/usr/bin/env python3
# Copyright (c) 2026
# SPDX-License-Identifier: MIT

"""Build a deterministic, memory-mappable image manifest."""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image


DEFAULT_EXTENSIONS = (
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
    ".tif",
    ".tiff",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Scan an image tree and save relative paths in a .npy manifest."
    )
    parser.add_argument("--root", type=Path, required=True, help="Image tree root.")
    parser.add_argument("--output", type=Path, required=True, help="Output .npy file.")
    parser.add_argument(
        "--extensions",
        nargs="+",
        default=list(DEFAULT_EXTENSIONS),
        help="Case-insensitive image extensions.",
    )
    parser.add_argument(
        "--follow-symlinks",
        action="store_true",
        help="Follow directory symlinks while scanning.",
    )
    parser.add_argument(
        "--check-decode",
        type=int,
        default=100,
        help="Verify this many evenly spaced images after writing; 0 disables.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacing an existing manifest and metadata sidecar.",
    )
    return parser.parse_args()


def normalized_extensions(values: list[str]) -> frozenset[str]:
    result = set()
    for value in values:
        value = value.lower()
        if not value.startswith("."):
            value = "." + value
        result.add(value)
    if not result:
        raise ValueError("at least one extension is required")
    return frozenset(result)


def iter_relative_paths(
    root: Path,
    extensions: frozenset[str],
    follow_symlinks: bool,
) -> Iterator[str]:
    root_string = str(root)
    for directory, dirnames, filenames in os.walk(
        root_string,
        followlinks=follow_symlinks,
    ):
        dirnames.sort()
        filenames.sort()
        directory_path = Path(directory)
        for filename in filenames:
            if Path(filename).suffix.lower() not in extensions:
                continue
            full_path = directory_path / filename
            if not full_path.is_file():
                continue
            yield full_path.relative_to(root).as_posix()


def inspect_tree(
    root: Path,
    extensions: frozenset[str],
    follow_symlinks: bool,
) -> tuple[int, int]:
    count = 0
    max_bytes = 0
    for relative_path in iter_relative_paths(root, extensions, follow_symlinks):
        encoded = relative_path.encode("utf-8")
        count += 1
        max_bytes = max(max_bytes, len(encoded))
    if count == 0:
        raise RuntimeError(f"no supported images found under {root}")
    return count, max_bytes


def write_manifest(
    output: Path,
    root: Path,
    extensions: frozenset[str],
    follow_symlinks: bool,
    count: int,
    max_bytes: int,
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    entries = np.lib.format.open_memmap(
        output,
        mode="w+",
        dtype=f"S{max_bytes}",
        shape=(count,),
    )
    written = 0
    for written, relative_path in enumerate(
        iter_relative_paths(root, extensions, follow_symlinks),
        start=1,
    ):
        entries[written - 1] = relative_path.encode("utf-8")
    entries.flush()
    if written != count:
        raise RuntimeError(
            "image tree changed while the manifest was being built: "
            f"expected {count}, wrote {written}"
        )


def sample_indices(total: int, requested: int) -> list[int]:
    count = min(total, max(0, requested))
    if count == 0:
        return []
    if count == 1:
        return [0]
    return sorted(
        {
            round(index * (total - 1) / (count - 1))
            for index in range(count)
        }
    )


def verify_images(root: Path, output: Path, requested: int) -> int:
    entries = np.load(output, mmap_mode="r", allow_pickle=False)
    checked = 0
    for index in sample_indices(len(entries), requested):
        value = entries[index]
        relative_path = (
            value.decode("utf-8") if isinstance(value, bytes) else str(value)
        )
        image_path = root / relative_path
        try:
            with Image.open(image_path) as image:
                image.verify()
        except Exception as exc:
            raise RuntimeError(
                f"failed to decode manifest entry {index}: {image_path}"
            ) from exc
        checked += 1
    return checked


def main() -> int:
    args = parse_args()
    root = args.root.expanduser().resolve()
    output = args.output.expanduser().resolve()
    metadata_path = output.with_suffix(output.suffix + ".json")

    if not root.is_dir():
        raise FileNotFoundError(f"image root does not exist: {root}")
    if ":" in str(root) or ":" in str(output):
        raise ValueError(
            "DINOv2 dataset strings use ':' as a separator; choose paths "
            "without colon characters."
        )
    if (output.exists() or metadata_path.exists()) and not args.overwrite:
        raise FileExistsError(
            f"output already exists: {output}\nUse --overwrite to replace it."
        )

    extensions = normalized_extensions(args.extensions)
    count, max_bytes = inspect_tree(root, extensions, args.follow_symlinks)
    print(f"images found: {count:,}")
    print(f"maximum relative-path bytes: {max_bytes}")

    write_manifest(
        output,
        root,
        extensions,
        args.follow_symlinks,
        count,
        max_bytes,
    )
    checked = verify_images(root, output, args.check_decode)

    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "root_at_creation": str(root),
        "manifest": str(output),
        "image_count": count,
        "dtype": f"S{max_bytes}",
        "extensions": sorted(extensions),
        "decode_checked": checked,
    }
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(f"manifest saved: {output}")
    print(f"metadata saved: {metadata_path}")
    print(f"images decode-checked: {checked}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

