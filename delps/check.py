"""Check dataset paths, splits and teacher descriptions."""

import argparse
import json
from pathlib import Path

from .data import DOMAINS, SITES, site, split


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--descriptions", required=True, type=Path)
    p.add_argument("--all-files", action="store_true")
    a = p.parse_args()
    pool = json.loads(a.descriptions.read_text())
    problems = []
    for name in DOMAINS + SITES:
        if name in DOMAINS:
            train, test = split(a.root, name)
            base = list(train)[: (len(train) + 1) // 2]
            for label in train if name in ("OCTMNIST", "DermaMNIST") else base:
                count = len(
                    {" ".join(t.split()) for t in pool.get(label, []) if t.strip()}
                )
                if count < 30:
                    problems.append(
                        f"{name} / {label}: {count} unique, need {30 - count} more"
                    )
                if len(set(train[label])) < 16:
                    problems.append(f"{name} / {label}: insufficient training data")
        else:
            train, test = {}, site(a.root, name)
        print(name, len(test), "classes,", sum(map(len, test.values())), "test images")
        for group in (train, test):
            for label, paths in group.items():
                if not paths:
                    problems.append(f"Empty class {name} / {label}")
                for path in paths if a.all_files else paths[:1]:
                    if not path.is_file():
                        problems.append(f"Missing {path}")
    if problems:
        raise SystemExit("\n".join(problems))


if __name__ == "__main__":
    main()
