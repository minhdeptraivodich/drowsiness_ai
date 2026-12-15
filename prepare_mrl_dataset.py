"""Prepare MRL Eye Dataset into subject-based train/val/test splits.

MRL filename convention:
    <subject_id>_<image_id>_<gender>_<glasses>_<eye_state>_<reflections>_<lighting>_<sensor>.png
    Example: s0001_00001_0_0_0_0_0_01.png
      - eye_state == "0" -> closed
      - eye_state == "1" -> open
"""

from __future__ import annotations

import argparse
import random
import shutil
from collections import defaultdict
from pathlib import Path

IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".bmp"})
MRL_STATE_TO_CLASS = {"0": "closed", "1": "open"}


def parse_mrl_filename(path: Path) -> tuple[str, str] | None:
    """Return (subject_id, class_name) for a valid MRL Eye Dataset image."""
    parts = path.stem.split("_")
    if len(parts) < 5:
        return None
    subject_id = parts[0]
    eye_state = parts[4]
    class_name = MRL_STATE_TO_CLASS.get(eye_state)
    if not subject_id or class_name is None:
        return None
    return subject_id, class_name


def prepare_dataset(
    raw_dir: Path,
    output_dir: Path,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
    clean: bool = False,
) -> dict[str, dict[str, int]]:
    if not raw_dir.is_dir():
        raise FileNotFoundError(f"Raw MRL dataset directory not found: {raw_dir}")
    if train_ratio <= 0 or val_ratio <= 0 or (train_ratio + val_ratio) >= 1.0:
        raise ValueError("train_ratio and val_ratio must be > 0 and sum to < 1.0")

    by_subject: dict[str, list[tuple[Path, str]]] = defaultdict(list)
    skipped = 0
    for path in raw_dir.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        parsed = parse_mrl_filename(path)
        if parsed is None:
            skipped += 1
            continue
        subject_id, class_name = parsed
        by_subject[subject_id].append((path, class_name))

    subjects = sorted(by_subject.keys())
    if len(subjects) < 3:
        raise RuntimeError(
            f"Need at least 3 distinct subjects for train/val/test split, found {len(subjects)}"
        )

    rng = random.Random(seed)
    rng.shuffle(subjects)

    n_total = len(subjects)
    n_train = max(1, int(n_total * train_ratio))
    n_val = max(1, int(n_total * val_ratio))
    if n_train + n_val >= n_total:
        n_train = max(1, n_total - 2)
        n_val = 1

    split_subjects = {
        "train": subjects[:n_train],
        "val": subjects[n_train : n_train + n_val],
        "test": subjects[n_train + n_val :],
    }

    if clean and output_dir.exists():
        shutil.rmtree(output_dir)

    counts: dict[str, dict[str, int]] = {}
    for split_name, split_subject_ids in split_subjects.items():
        counts[split_name] = {"open": 0, "closed": 0}
        for class_name in ("open", "closed"):
            (output_dir / split_name / class_name).mkdir(parents=True, exist_ok=True)

        for subject_id in split_subject_ids:
            for src_path, class_name in by_subject[subject_id]:
                dst_path = output_dir / split_name / class_name / src_path.name
                shutil.copy2(src_path, dst_path)
                counts[split_name][class_name] += 1

    print(
        f"[INFO] Subjects: total={n_total} (train={len(split_subjects['train'])}, "
        f"val={len(split_subjects['val'])}, test={len(split_subjects['test'])})"
    )
    if skipped:
        print(f"[WARN] Skipped {skipped} image(s) not matching MRL naming convention.")
    for split_name, split_counts in counts.items():
        print(f"[INFO] {split_name}: open={split_counts['open']}, closed={split_counts['closed']}")
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Subject-based split for MRL Eye Dataset."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        required=True,
        help="Path to extracted MRL Eye Dataset directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "data" / "mrl",
        help="Output directory containing train/val/test splits.",
    )
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Remove existing output directory before copying files.",
    )
    args = parser.parse_args()

    prepare_dataset(
        raw_dir=args.raw_dir,
        output_dir=args.output_dir,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed,
        clean=args.clean,
    )


if __name__ == "__main__":
    main()
