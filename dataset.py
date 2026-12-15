"""Dataset utilities for the canonical open/closed-eye classification contract."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset

CLASS_TO_IDX = {"open": 0, "closed": 1}
IDX_TO_CLASS = {0: "open", 1: "closed"}
IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".bmp"})


class DatasetValidationError(ValueError):
    """Raised when a required dataset directory or class is invalid."""


def image_paths_in(directory: Path) -> list[Path]:
    """Return supported image files directly inside a class directory."""
    return sorted(
        (
            path
            for path in directory.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        ),
        key=lambda path: path.name.lower(),
    )


def split_image_counts(root: Path) -> dict[str, int]:
    """Count supported images for both canonical classes in one split directory."""
    if not root.is_dir():
        raise DatasetValidationError(f"Dataset root does not exist: {root}")

    counts: dict[str, int] = {}
    for class_name in CLASS_TO_IDX:
        class_dir = root / class_name
        if not class_dir.is_dir():
            raise DatasetValidationError(
                f"Required class directory does not exist: {class_dir}"
            )
        counts[class_name] = len(image_paths_in(class_dir))
    return counts


def dataset_inventory(data_root: Path) -> dict[str, dict[str, int]]:
    """Return image counts for the train, validation, and test splits."""
    return {
        split_name: split_image_counts(data_root / split_name)
        for split_name in ("train", "val", "test")
    }


class EyeStateDataset(Dataset[tuple[Tensor | Image.Image, int]]):
    """Flat-directory eye-state dataset with an explicit, stable class mapping."""

    def __init__(
        self,
        root: Path | str,
        transform: Callable[[Image.Image], Tensor] | None = None,
    ) -> None:
        self.root = Path(root)
        self.transform = transform
        self.class_to_idx = CLASS_TO_IDX.copy()
        self.class_counts = split_image_counts(self.root)

        empty_classes = [
            class_name
            for class_name, image_count in self.class_counts.items()
            if image_count == 0
        ]
        if empty_classes:
            raise DatasetValidationError(
                "Dataset class has no supported images: " + ", ".join(empty_classes)
            )

        self.samples: list[tuple[Path, int]] = []
        for class_name, label in self.class_to_idx.items():
            for image_path in image_paths_in(self.root / class_name):
                self.samples.append((image_path, label))

        if not self.samples:
            raise DatasetValidationError(
                f"Dataset contains no supported images: {self.root}"
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[Tensor | Image.Image, int]:
        image_path, label = self.samples[index]
        with Image.open(image_path) as source_image:
            image = source_image.convert("RGB")

        if self.transform is not None:
            image = self.transform(image)
        return image, label
