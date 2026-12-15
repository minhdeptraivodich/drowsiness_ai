"""Read the official MRL archive without extracting thousands of files."""
import hashlib
import random
import zipfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from torch.utils.data import Dataset

from dataset import CLASS_TO_IDX
from prepare_mrl_dataset import parse_mrl_filename


class ArchiveEyes(Dataset):
    def __init__(self, archive, samples, transform):
        self.archive = archive
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        name, label = self.samples[index]
        encoded = np.frombuffer(self.archive.read(name), dtype=np.uint8)
        gray = cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)
        return self.transform(Image.fromarray(gray).convert("RGB")), label


def archive_splits(path, transform):
    with path.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    if digest != "17ff89928005cb6e63a53fe020e419060279ff59e57555cfa49693fc1865fdfc":
        raise ValueError("Expected the original mrlEyes_2018_01.zip archive")
    archive = zipfile.ZipFile(path)
    groups = {}
    for name in sorted(archive.namelist()):
        if name.lower().endswith(".png"):
            subject, label = parse_mrl_filename(Path(name))
            groups.setdefault(subject, []).append((name, CLASS_TO_IDX[label]))
    ids = sorted(groups)
    random.Random(42).shuffle(ids)
    a = int(len(ids) * .70)
    b = a + int(len(ids) * .15)
    result = []
    for split, subjects in zip(("train", "val", "test"), (ids[:a], ids[a:b], ids[b:])):
        samples = [sample for subject in subjects for sample in groups[subject]]
        print(split, subjects, len(samples), "closed", sum(y for _, y in samples))
        result.append(ArchiveEyes(archive, samples, transform))
    return result
