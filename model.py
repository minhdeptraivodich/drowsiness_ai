"""ResNet18 eye-state classifier architecture and checkpoint helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn
from torchvision import models

from dataset import CLASS_TO_IDX

DEFAULT_INPUT_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_resnet18(num_classes: int = 2, pretrained: bool = True) -> nn.Module:
    """Create a ResNet18 backbone fine-tuned for binary open/closed-eye classification."""
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, num_classes)
    return model


def save_checkpoint(
    model: nn.Module,
    output_path: Path,
    *,
    input_size: int = DEFAULT_INPUT_SIZE,
    class_to_idx: dict[str, int] | None = None,
    normalization_mean: list[float] | None = None,
    normalization_std: list[float] | None = None,
    extra_metadata: dict[str, Any] | None = None,
) -> None:
    """Save model weights together with inference metadata."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "architecture": "resnet18",
        "model_state": model.state_dict(),
        "input_size": input_size,
        "class_to_idx": (class_to_idx or CLASS_TO_IDX).copy(),
        "normalization_mean": list(normalization_mean or IMAGENET_MEAN),
        "normalization_std": list(normalization_std or IMAGENET_STD),
    }
    if extra_metadata:
        payload.update(extra_metadata)
    torch.save(payload, output_path)


def load_checkpoint(
    checkpoint_path: Path | str,
    device: torch.device | str = "cpu",
) -> tuple[nn.Module, dict[str, Any]]:
    """Load a ResNet18 eye-state model and its metadata from a checkpoint file."""
    checkpoint = torch.load(
        checkpoint_path,
        map_location=torch.device(device),
        weights_only=False,
    )
    class_to_idx = checkpoint.get("class_to_idx", CLASS_TO_IDX.copy())
    model = build_resnet18(num_classes=len(class_to_idx), pretrained=False)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()
    return model, checkpoint
