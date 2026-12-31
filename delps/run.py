"""Train on support images only. Evaluate each label space with a fresh classifier."""

import argparse
import json
import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import transforms as T

from .data import DOMAINS, Images, protocol, support
from .model import DeLPS, update


def arguments():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--descriptions", type=Path)
    p.add_argument("--out", type=Path, default=Path("runs"))
    p.add_argument("--mode", choices=["base", "modality", "site"], default="base")
    p.add_argument("--source", choices=DOMAINS)
    p.add_argument(
        "--shared", action="store_true", help="Use one source-mean context (w/o CSC)"
    )
    p.add_argument(
        "--allow-duplicates",
        action="store_true",
        help="Allow repeated descriptions when fewer than K are distinct",
    )
    p.add_argument(
        "--smoke",
        action="store_true",
        help="One update and one image per test class, for software checks only",
    )
    p.add_argument(
        "--eval",
        type=Path,
        metavar="CHECKPOINT",
        help="Evaluate a saved prompt without training",
    )
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    p.add_argument("--epochs", type=int)
    for key, value in {
        "length": 8,
        "semantic": 3,
        "style": 2,
        "hidden": 8,
        "shots": 16,
        "k": 30,
        "batch": 4,
        "workers": 2,
        "eval_batch": 32,
        "tau": 0.07,
        "kd": 1.0,
        "orth": 0.01,
        "decouple": 0.01,
        "lr": 0.0025,
    }.items():
        p.add_argument("--" + key.replace("_", "-"), type=type(value), default=value)
    a = p.parse_args()
    if a.eval:
        saved = json.loads(a.eval.with_name("config.json").read_text())
        for key in (
            "source",
            "mode",
            "length",
            "semantic",
            "style",
            "hidden",
            "shared",
            "smoke",
        ):
            setattr(a, key, saved[key])
        a.seeds = [saved["seed"]]
    elif not a.descriptions:
        p.error("--descriptions is required for training")
    fixed = {"modality": "OCTMNIST", "site": "DermaMNIST"}.get(a.mode)
    if fixed and a.source and a.source != fixed:
        p.error(f"{a.mode} requires {fixed}")
    a.source = a.source or fixed or "CHMNIST"
    if a.epochs is None:
        a.epochs = 50 if a.mode == "base" else 100
    if min(a.epochs, a.shots, a.batch, a.eval_batch, a.k, a.tau, a.lr) <= 0 or len(
        set(a.seeds)
    ) != len(a.seeds):
        p.error("Use positive hyperparameters and distinct seeds")
    return a


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, default=str, allow_nan=False) + "\n")


def candidates(a, names):
    raw = json.loads(a.descriptions.read_text())
    result = {}
    for name in names:
        values = raw.get(name, [])
        if not isinstance(values, list) or not all(isinstance(t, str) for t in values):
            raise ValueError(f"Expected a list of descriptions for {name}")
        texts = [" ".join(t.split()) for t in values if t.strip()]
        unique = list(dict.fromkeys(texts))
        if len(unique) < a.k:
            if not a.allow_duplicates or len(texts) < a.k:
                raise ValueError(
                    f"{name}: need {a.k} distinct descriptions, found {len(unique)}"
                )
            print(
                f"{name}: using repeated descriptions ({len(unique)} distinct).",
                flush=True,
            )
            unique = texts
        result[name] = unique
    return result


@torch.no_grad()
def build_bank(model, groups, pool, preprocess, a, out):
    bank = []
    chosen = {}
    for name, paths in groups.items():
        batches = DataLoader(Images({name: paths}, preprocess), batch_size=a.eval_batch)
        features = torch.cat([model.images(x) for x, _ in batches])
        vectors, chosen[name] = model.select(pool[name], features, a.k)
        bank.append(vectors)
    dump(out / "selected.json", chosen)
    return torch.stack(bank)


def train(model, groups, pool, preprocess, a, out, seed):
    shots = support(groups, a.shots, seed)
    dump(
        out / "support.json",
        {n: [str(p.relative_to(a.root)) for p in paths] for n, paths in shots.items()},
    )
    bank = build_bank(model, shots, pool, preprocess, a, out)
    transform = T.Compose(
        [
            T.RandomResizedCrop(224, interpolation=T.InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize(
                (0.48145466, 0.4578275, 0.40821073),
                (0.26862954, 0.26130258, 0.27577711),
            ),
        ]
    )
    loader = DataLoader(
        Images(shots, transform),
        batch_size=a.batch,
        shuffle=True,
        num_workers=a.workers,
    )
    optimizer = torch.optim.SGD(model.prompt.parameters(), lr=a.lr)
    for epoch in range(1, 2 if a.smoke else a.epochs + 1):
        losses = []
        for x, y in loader:
            losses.append(
                update(
                    model,
                    optimizer,
                    model.images(x),
                    y.to(a.device),
                    bank,
                    a.tau,
                    a.kd,
                    a.orth,
                    a.decouple,
                )
            )
            if a.smoke:
                break
        means = torch.stack(losses).mean(0)
        if not torch.isfinite(means).all():
            raise FloatingPointError(f"Nonfinite loss at epoch {epoch}")
        row = dict(
            epoch=epoch, **dict(zip(["ce", "kl", "orth", "decouple"], means.tolist()))
        )
        print(seed, row, flush=True)
        with (out / "history.jsonl").open("a") as stream:
            print(json.dumps(row), file=stream)
        tmp = out / "prompt.tmp"
        torch.save(model.prompt.state_dict(), tmp)
        tmp.replace(out / "prompt.pt")


@torch.no_grad()
def evaluate(model, tests, preprocess, a):
    scores = {}
    for domain, groups in tests.items():
        model.set_classes(list(groups))
        classifier = model.classifier()
        if a.smoke:
            groups = {n: v[:1] for n, v in groups.items()}
        data = Images(groups, preprocess)
        correct = 0
        for x, y in DataLoader(data, batch_size=a.eval_batch, num_workers=a.workers):
            pred = (model.images(x) @ classifier.T).argmax(1)
            correct += (pred.cpu() == y).sum().item()
        scores[domain] = 100 * correct / len(data)
    if a.mode == "base":
        scores["HM"] = harmonic(scores)
    else:
        scores["target_mean"] = sum(v for k, v in scores.items() if k != a.source) / (
            len(scores) - 1
        )
    return scores


def harmonic(scores):
    b, n = scores["base"], scores["novel"]
    return 2 * b * n / (b + n) if b + n else 0.0


def main():
    import clip

    a = arguments()
    groups, tests = protocol(a.root, a.mode, a.source)
    if not a.eval:
        pool = candidates(a, groups)
    tag = f"{a.mode}-{a.source}-" + ("shared" if a.shared else "csc")
    if a.smoke:
        tag += "-smoke"
    if a.eval:
        tag += "-eval"
    folder = a.out / tag
    seeds = [folder / f"seed-{s}" for s in a.seeds]
    if any(d.exists() for d in seeds):
        raise FileExistsError("Run already exists. Choose a fresh --out directory.")
    backbone, preprocess = clip.load("ViT-B/16", device=a.device, jit=False)
    backbone.float().eval()
    results = []
    for seed, out in zip(a.seeds, seeds):
        random.seed(seed)
        torch.manual_seed(seed)
        out.mkdir(parents=True)
        model = DeLPS(
            backbone,
            clip.tokenize,
            a.length,
            hidden=a.hidden,
            semantic=a.semantic,
            style=a.style,
            shared=a.shared,
        )
        model.set_classes(list(groups))
        count = sum(p.numel() for p in model.prompt.parameters())
        dump(
            out / "config.json",
            dict(
                vars(a),
                seed=seed,
                params=count,
                classes=list(groups),
                torch_version=torch.__version__,
            ),
        )
        print(tag, seed, "trainable parameters", count, flush=True)
        if a.eval:
            model.prompt.load_state_dict(
                torch.load(a.eval, map_location=a.device, weights_only=True)
            )
        else:
            train(model, groups, pool, preprocess, a, out, seed)
        scores = evaluate(model, tests, preprocess, a)
        results.append(scores)
        dump(out / "metrics.json", scores)
        print(tag, seed, scores, flush=True)
    mean = {k: sum(s[k] for s in results) / len(results) for k in results[0]}
    if a.mode == "base":
        mean["HM_of_means"] = harmonic(mean)
    dump(folder / ("summary-" + "-".join(map(str, a.seeds)) + ".json"), mean)
    print(tag, "mean", mean)


if __name__ == "__main__":
    main()
