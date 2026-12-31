# Training and Evaluation

Run from the repository root after [installation](INSTALL.md) and [data preparation](DATASETS.md).

```bash
export DATA="$PWD/data"
export TEXT="$PWD/private/candidates.json"
python -m delps.check --root "$DATA" --descriptions "$TEXT" --all-files
```

## Training

```bash
# Base-to-novel
python -m delps.run --root "$DATA" --descriptions "$TEXT" --source KneeXray

# Cross-modality
python -m delps.run --root "$DATA" --descriptions "$TEXT" --mode modality

# Cross-site
python -m delps.run --root "$DATA" --descriptions "$TEXT" --mode site
```

Add `--shared` for a unified context. To run all three protocols with both context settings, use

```bash
bash scripts/suite.sh --root "$DATA" --descriptions "$TEXT" --out runs/full
```

## Defaults

| Setting | Value |
|---|---|
| Backbone | CLIP ViT-B/16 |
| Context length / generator width | 8 / 8 |
| Semantic / style rank | 3 / 2 |
| Teacher descriptions per class / temperature | 30 / 0.07 |
| KL / orthogonality / decoupling weights | 1 / 0.01 / 0.01 |
| Optimizer / learning rate | SGD / 0.0025 |
| Batch size / shots per class | 4 / 16 |
| Base-to-novel / transfer epochs | 50 / 100 |
| Seeds | 1, 2, 3 |

## Evaluation

```bash
python -m delps.run --root "$DATA" --eval runs/base-KneeXray-csc/seed-1/prompt.pt
```

Keep `config.json` beside `prompt.pt`. Each seed directory contains `metrics.json`. The summary reports mean accuracy across seeds, mean per-seed HM, and the harmonic mean of the two mean accuracies (`HM_of_means`).
