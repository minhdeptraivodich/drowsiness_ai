"""Training and evaluation pipeline for the ResNet18 eye-state classifier."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms

from dataset import CLASS_TO_IDX, EyeStateDataset, dataset_inventory
from model import (
    DEFAULT_INPUT_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    build_resnet18,
    load_checkpoint,
    save_checkpoint,
)


def build_transforms(input_size: int = DEFAULT_INPUT_SIZE) -> transforms.Compose:
    """Canonical preprocessing pipeline: Resize(224x224) -> ToTensor -> ImageNet Normalize."""
    return transforms.Compose(
        [
            transforms.Resize((input_size, input_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    """Return (loss, accuracy) on a dataset split."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    matrix = torch.zeros((2, 2), dtype=torch.long)
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, memory_format=torch.channels_last)
            labels = labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            preds = outputs.argmax(dim=1)
            matrix += torch.bincount((2 * labels + preds).cpu(), minlength=4).view(2, 2)
            correct += (preds == labels).sum().item()
            total += batch_size

    tn, fp, fn, tp = matrix.flatten().tolist()
    print("Rows=true, columns=predicted [open, closed]", matrix.tolist())
    print(f"closed precision={tp/max(1,tp+fp):.5f} recall={tp/max(1,tp+fn):.5f} "
          f"F1={2*tp/max(1,2*tp+fp+fn):.5f}")
    avg_loss = total_loss / max(1, total)
    accuracy = correct / max(1, total)
    return avg_loss, accuracy


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[float, float]:
    """Run one full training epoch and return (loss, accuracy)."""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for step, (images, labels) in enumerate(loader, start=1):
        images = images.to(device, memory_format=torch.channels_last)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += batch_size

        if step % 50 == 0 or step == len(loader):
            print(
                f"  step {step}/{len(loader)} - "
                f"loss: {total_loss / total:.5f}, acc: {100.0 * correct / total:.2f}%"
            )

    return total_loss / max(1, total), correct / max(1, total)


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Train ResNet18 eye-state model.")
    parser.add_argument("--data-root", type=Path, default=base_dir / "data" / "mrl")
    parser.add_argument(
        "--output",
        type=Path,
        default=base_dir / "models" / "resnet18" / "eye_state.pth",
    )
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--input-size", type=int, default=DEFAULT_INPUT_SIZE)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Training device (cpu or cuda).",
    )
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--evaluate", type=Path, help="Evaluate an existing checkpoint without training")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("Epochs and batch size must be positive")
    torch.manual_seed(42)
    torch.set_num_threads(6)
    device = torch.device(args.device)
    if args.evaluate:
        model, metadata = load_checkpoint(args.evaluate, device)
        args.input_size = metadata["input_size"]
    transform = build_transforms(args.input_size)
    if args.archive:
        from archive_data import archive_splits
        if args.num_workers:
            parser.error("Use --num-workers 0 with --archive")
        train_ds, val_ds, test_ds = archive_splits(args.archive, transform)
    else:
        print(dataset_inventory(args.data_root))
        train_ds, val_ds, test_ds = [
            EyeStateDataset(args.data_root / split, transform=transform)
            for split in ("train", "val", "test")
        ]

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    if args.evaluate:
        model.to(memory_format=torch.channels_last)
        loss, accuracy = evaluate(model, test_loader, nn.CrossEntropyLoss(), device)
        print(f"[TEST] Test Loss={loss:.5f}, Test Acc={100 * accuracy:.2f}%")
        return
    print(f"[INFO] Training ResNet18 on device: {device}")
    model = build_resnet18(
        num_classes=len(CLASS_TO_IDX),
        pretrained=not args.no_pretrained,
    ).to(device)

    model.to(memory_format=torch.channels_last)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_val_acc = -1.0
    for epoch in range(1, args.epochs + 1):
        print(f"[EPOCH {epoch}/{args.epochs}]")
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        print(
            f"[RESULT] Epoch {epoch}: "
            f"Train Loss={train_loss:.5f}, Train Acc={100.0 * train_acc:.2f}% | "
            f"Val Loss={val_loss:.5f}, Val Acc={100.0 * val_acc:.2f}%"
        )

        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            save_checkpoint(
                model,
                args.output,
                input_size=args.input_size,
                class_to_idx=CLASS_TO_IDX,
                normalization_mean=IMAGENET_MEAN,
                normalization_std=IMAGENET_STD,
                extra_metadata={
                    "epoch": epoch,
                    "val_loss": val_loss,
                    "val_accuracy": val_acc,
                },
            )
            print(f"[INFO] Saved best checkpoint to {args.output}")

    model, _ = load_checkpoint(args.output, device)
    model.to(memory_format=torch.channels_last)
    test_loss, test_acc = evaluate(model, test_loader, criterion, device)
    print(f"[TEST] Test Loss={test_loss:.5f}, Test Acc={100.0 * test_acc:.2f}%")


if __name__ == "__main__":
    main()
