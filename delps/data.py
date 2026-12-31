"""Read existing splits without regenerating them or loading pickle files."""

import csv
import json
import random
from collections import defaultdict
from pathlib import Path

from PIL import Image

DOMAINS = (
    "CHMNIST",
    "COVID_19",
    "DermaMNIST",
    "KneeXray",
    "Kvasir",
    "LungColon",
    "OCTMNIST",
    "RETINA",
)
SITES = ("D7pt_C", "D7pt_D", "MILK10k", "PH2")


def split(root, domain):
    folder = root / domain
    raw = json.loads((folder / f"split_{domain}.json").read_text())
    groups = {}
    labels = {}
    for part in ("train", "test"):
        groups[part] = defaultdict(list)
        for path, label, name in raw[part]:
            name = name.replace("_", " ")
            if labels.setdefault(label, name) != name:
                raise ValueError(f"Inconsistent class {label} in {domain}")
            if Path(path).is_absolute() or ".." in Path(path).parts:
                raise ValueError(f"Expected an image path relative to {domain}")
            groups[part][label].append(folder / domain / path)
    train_paths = {path for paths in groups["train"].values() for path in paths}
    if any(path in train_paths for paths in groups["test"].values() for path in paths):
        raise ValueError(f"Train/test path overlap in {domain}")
    if len(set(labels.values())) != len(labels):
        raise ValueError(f"Duplicate class names in {domain}")
    return tuple({labels[i]: g[i] for i in sorted(labels)} for g in groups.values())


def support(groups, shots, seed):
    rng = random.Random(seed)
    selected = {}
    for name, paths in groups.items():
        if len(set(paths)) < shots:
            raise ValueError(f"{name} has fewer than {shots} distinct training images")
        selected[name] = rng.sample(list(dict.fromkeys(paths)), shots)
    return selected


def protocol(root, mode, source):
    train, test = split(root, source)
    if mode == "base":
        mid = (len(train) + 1) // 2
        if mid < 2 or mid == len(train):
            raise ValueError("Need at least two base classes and one novel class")
        base = list(train)[:mid]
        return {n: train[n] for n in base}, {
            "base": {n: test[n] for n in base},
            "novel": {n: test[n] for n in list(train)[mid:]},
        }
    targets = SITES if mode == "site" else [d for d in DOMAINS if d != source]
    tests = {source: test}
    for name in targets:
        tests[name] = site(root, name) if mode == "site" else split(root, name)[1]
    return train, tests


class Images:
    def __init__(self, groups, transform):
        self.items = [(p, i) for i, paths in enumerate(groups.values()) for p in paths]
        self.transform = transform
        if not groups or not all(groups.values()):
            raise ValueError("Empty class or split")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        path, label = self.items[index]
        with Image.open(path) as image:
            return self.transform(image.convert("RGB")), label


def rows(path):
    with path.open(encoding="utf-8-sig") as stream:
        yield from csv.DictReader(stream)


def site(root, name):
    """Align the original target diagnoses to the DermaMNIST vocabulary."""
    groups = defaultdict(list)
    if name.startswith("D7pt"):
        folder = root / "Derm7pt/release_v0"
        field = "clinic" if name == "D7pt_C" else "derm"
        labels = {
            "melanoma": "melanoma",
            "nevus": "melanocytic nevus",
            "naevus": "melanocytic nevus",
            "basal cell carcinoma": "basal cell carcinoma",
            "vascular": "vascular lesion",
            "dermatofibroma": "dermatofibroma",
        }
        for row in rows(folder / "meta/meta.csv"):
            diagnosis = row["diagnosis"].lower()
            if not row[field] or "metastasis" in diagnosis:
                continue
            for keyword, label in labels.items():
                if keyword in diagnosis:
                    path = folder / "images" / row[field]
                    if not path.exists():
                        path = (
                            path.parent.with_name(path.parent.name.upper()) / path.name
                        )
                    groups[label].append(path)
                    break
    elif name == "MILK10k":
        folder = root / name
        labels = {
            "AKIEC": "actinic keratosis",
            "BCC": "basal cell carcinoma",
            "BKL": "benign keratosis",
            "DF": "dermatofibroma",
            "NV": "melanocytic nevus",
            "MEL": "melanoma",
            "VASC": "vascular lesion",
        }
        classes = {}
        for row in rows(folder / "MILK10k_Training_GroundTruth.csv"):
            for key, label in labels.items():
                if float(row[key] or 0) == 1:
                    classes[row["lesion_id"]] = label
                    break
        for row in rows(folder / "MILK10k_Training_Metadata.csv"):
            lesion = row["lesion_id"]
            if row["image_type"] == "dermoscopic" and lesion in classes:
                groups[classes[lesion]].append(
                    folder
                    / "MILK10k_Training_Input"
                    / lesion
                    / (row["isic_id"] + ".jpg")
                )
    elif name == "PH2":
        from openpyxl import load_workbook

        book = load_workbook(
            root / name / "PH2_dataset.xlsx", read_only=True, data_only=True
        )
        for row in book.active.iter_rows(min_row=14, values_only=True):
            if "IMD" in str(row[0]) and "X" in row[2:5]:
                label = "melanoma" if row[4] == "X" else "melanocytic nevus"
                groups[label].append(root / name / "trainx" / f"{row[0]}.bmp")
        book.close()
    if not groups:
        raise ValueError(f"No matched images in {name}")
    return dict(sorted(groups.items()))
