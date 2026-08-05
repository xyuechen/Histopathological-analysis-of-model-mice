# Copyright (c) 2026
# SPDX-License-Identifier: MIT

"""Manifest-backed image dataset for DINOv2 self-supervised training."""

from __future__ import annotations

import os
from typing import Callable, Optional

import numpy as np

from .extended import ExtendedVisionDataset


class ImageList(ExtendedVisionDataset):
    """Read RGB images listed in a memory-mapped NumPy manifest.

    The manifest must be a one-dimensional ``.npy`` array containing paths
    relative to ``root``. Fixed-width byte strings (for example ``S128``) are
    recommended because they can be memory-mapped without pickle.
    """

    def __init__(
        self,
        *,
        root: str,
        extra: str,
        transforms: Optional[Callable] = None,
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
    ) -> None:
        super().__init__(
            root=root,
            transforms=transforms,
            transform=transform,
            target_transform=target_transform,
        )

        self._root = os.path.abspath(os.path.expanduser(root))
        self._manifest = os.path.abspath(os.path.expanduser(extra))

        if not os.path.isdir(self._root):
            raise FileNotFoundError(f"image root does not exist: {self._root}")
        if not os.path.isfile(self._manifest):
            raise FileNotFoundError(f"manifest does not exist: {self._manifest}")

        self._entries = np.load(self._manifest, mmap_mode="r", allow_pickle=False)
        if self._entries.ndim != 1:
            raise ValueError(
                f"manifest must be one-dimensional, got shape {self._entries.shape}"
            )
        if self._entries.dtype.kind not in ("S", "U"):
            raise TypeError(
                "manifest entries must be fixed-width byte or Unicode strings; "
                f"got dtype {self._entries.dtype}"
            )
        if len(self._entries) == 0:
            raise ValueError("manifest contains no images")

    def __len__(self) -> int:
        return int(self._entries.shape[0])

    def _relative_path(self, index: int) -> str:
        value = self._entries[index]
        if isinstance(value, bytes):
            value = value.decode("utf-8")
        relative_path = str(value)
        if os.path.isabs(relative_path):
            raise ValueError(
                f"manifest entry {index} is absolute; entries must be relative: "
                f"{relative_path}"
            )
        return relative_path

    def get_image_data(self, index: int) -> bytes:
        relative_path = self._relative_path(index)
        full_path = os.path.abspath(os.path.join(self._root, relative_path))

        try:
            if os.path.commonpath((self._root, full_path)) != self._root:
                raise ValueError(
                    f"manifest entry {index} escapes the image root: {relative_path}"
                )
        except ValueError as exc:
            raise ValueError(
                f"invalid manifest entry {index}: {relative_path}"
            ) from exc

        with open(full_path, "rb") as handle:
            return handle.read()

    def get_target(self, index: int) -> int:
        # DINOv2's SSL training path discards this target. Returning zero keeps
        # the dataset compatible with the ExtendedVisionDataset interface.
        return 0

