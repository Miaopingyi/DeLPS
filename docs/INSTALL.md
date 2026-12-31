# Installation

Use Python 3.10 or 3.11 and a matching PyTorch and torchvision installation.

```bash
git clone https://github.com/Miaopingyi/DeLPS.git
cd DeLPS
python -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e .
```

CLIP downloads the ViT-B/16 weights on first use. See [Data Preparation](DATASETS.md) for the required inputs.
