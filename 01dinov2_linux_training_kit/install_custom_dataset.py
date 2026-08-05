#!/usr/bin/env python3
# Copyright (c) 2026
# SPDX-License-Identifier: MIT

"""Install the ImageList dataset adapter into an official DINOv2 checkout."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional


VERIFIED_UPSTREAM_COMMIT = "7764ea0f912e53c92e82eb78a2a1631e92725fc8"

DATASET_IMPORT = "from .image_list import ImageList"
LOADER_IMPORT = "from .datasets import ImageList"
LOADER_BRANCH = (
    '    elif name == "ImageList":\n'
    "        class_ = ImageList\n"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Install/check the ImageList adapter in an official DINOv2 repo."
    )
    parser.add_argument(
        "--repo",
        type=Path,
        required=True,
        help="Path to the cloned facebookresearch/dinov2 repository.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Only check whether the adapter is installed; do not modify files.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace a conflicting image_list.py after creating a backup.",
    )
    return parser.parse_args()


def current_commit(repo: Path) -> Optional[str]:
    try:
        return subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def required_paths(repo: Path) -> tuple[Path, Path, Path]:
    dataset_dir = repo / "dinov2" / "data" / "datasets"
    return (
        dataset_dir / "__init__.py",
        repo / "dinov2" / "data" / "loaders.py",
        dataset_dir / "image_list.py",
    )


def validate_repo(repo: Path) -> tuple[Path, Path, Path]:
    repo = repo.expanduser().resolve()
    init_path, loaders_path, destination = required_paths(repo)
    missing = [
        str(path)
        for path in (init_path, loaders_path, repo / "dinov2" / "train" / "train.py")
        if not path.is_file()
    ]
    if missing:
        raise FileNotFoundError(
            "This does not look like an official DINOv2 checkout. Missing:\n  "
            + "\n  ".join(missing)
        )
    return init_path, loaders_path, destination


def backup_once(path: Path) -> Path:
    backup = path.with_name(path.name + ".before_image_list")
    if not backup.exists():
        shutil.copy2(path, backup)
    return backup


def append_import(path: Path, import_line: str) -> bool:
    text = path.read_text(encoding="utf-8")
    if import_line in text:
        return False
    backup_once(path)
    if not text.endswith("\n"):
        text += "\n"
    path.write_text(text + import_line + "\n", encoding="utf-8")
    return True


def patch_loaders(path: Path) -> bool:
    text = path.read_text(encoding="utf-8")
    changed = False

    if LOADER_IMPORT not in text:
        anchor = "from .samplers import EpochSampler, InfiniteSampler, ShardedInfiniteSampler\n"
        if anchor not in text:
            raise RuntimeError(
                "Could not find the expected import anchor in dinov2/data/loaders.py"
            )
        text = text.replace(anchor, LOADER_IMPORT + "\n" + anchor, 1)
        changed = True

    if 'name == "ImageList"' not in text:
        anchor = '    elif name == "HPAone":\n'
        if anchor not in text:
            raise RuntimeError(
                "Could not find the expected dataset branch anchor in "
                "dinov2/data/loaders.py"
            )
        text = text.replace(anchor, LOADER_BRANCH + anchor, 1)
        changed = True

    if changed:
        backup_once(path)
        path.write_text(text, encoding="utf-8")
    return changed


def check_installation(
    init_path: Path,
    loaders_path: Path,
    destination: Path,
    source: Path,
) -> list[str]:
    problems: list[str] = []
    if not destination.is_file():
        problems.append(f"missing dataset file: {destination}")
    elif destination.read_bytes() != source.read_bytes():
        problems.append(f"dataset file differs from this kit: {destination}")

    init_text = init_path.read_text(encoding="utf-8")
    if DATASET_IMPORT not in init_text:
        problems.append(f"missing `{DATASET_IMPORT}` in {init_path}")

    loader_text = loaders_path.read_text(encoding="utf-8")
    if LOADER_IMPORT not in loader_text:
        problems.append(f"missing `{LOADER_IMPORT}` in {loaders_path}")
    if 'name == "ImageList"' not in loader_text:
        problems.append(f"missing ImageList parser branch in {loaders_path}")
    return problems


def main() -> int:
    args = parse_args()
    repo = args.repo.expanduser().resolve()
    source = Path(__file__).resolve().parent / "src" / "image_list.py"
    init_path, loaders_path, destination = validate_repo(repo)

    commit = current_commit(repo)
    if commit:
        print(f"DINOv2 commit: {commit}")
        if commit != VERIFIED_UPSTREAM_COMMIT:
            print(
                "WARNING: this kit was verified against "
                f"{VERIFIED_UPSTREAM_COMMIT}; your checkout is different.",
                file=sys.stderr,
            )

    if args.check:
        problems = check_installation(init_path, loaders_path, destination, source)
        if problems:
            print("ImageList adapter is not ready:", file=sys.stderr)
            for problem in problems:
                print(f"  - {problem}", file=sys.stderr)
            return 1
        print("ImageList adapter check: OK")
        return 0

    if destination.exists() and destination.read_bytes() != source.read_bytes():
        if not args.force:
            print(
                f"Refusing to overwrite conflicting file: {destination}\n"
                "Use --force only after reviewing the existing file.",
                file=sys.stderr,
            )
            return 2
        backup_once(destination)

    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    changed_init = append_import(init_path, DATASET_IMPORT)
    changed_loaders = patch_loaders(loaders_path)

    problems = check_installation(init_path, loaders_path, destination, source)
    if problems:
        print("Installation did not pass verification:", file=sys.stderr)
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
        return 1

    print(f"Installed: {destination}")
    print(f"Updated dataset exports: {changed_init}")
    print(f"Updated dataset loader: {changed_loaders}")
    print("ImageList adapter installation: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
