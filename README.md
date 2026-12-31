# [ACM MM 2026] DeLPS

**Decoupled Low-Rank Prompt Subspace Learning for VLMs Adaptation in Biomedical Domain**

[Paper](https://doi.org/10.1145/3767308.3835481)

## Overview

DeLPS adapts frozen CLIP to biomedical image classification with low-rank text prompts. It separates class semantics from acquisition style to improve generalization across classes, imaging modalities, and clinical sites.

## Method

![DeLPS framework](assets/framework.png)

*Figure 2. DeLPS framework.*

A class-conditioned MLP generates prompt coefficients over semantic and style bases initialized by SVD. Distillation from CLIP-filtered descriptions guides the semantic basis. The style update projects the classification gradient onto the orthogonal complement of the semantic subspace.

## Supported Settings

| Setting | Source | Evaluation |
|---|---|---|
| Base-to-novel | 16 shots per base class | Base and novel classes on 8 datasets |
| Cross-modality | OCTMNIST | 7 target datasets |
| Cross-site | DermaMNIST | Derm7pt Clinical, Derm7pt Dermoscopic, MILK10k, PH2 |

## Results

Accuracies (%) from Tables 1–3 of the [paper](https://doi.org/10.1145/3767308.3835481), averaged over three 16-shot runs. Prompt-learning methods use class-specific contexts.

### Base-to-Novel Generalization

Average accuracy across eight datasets. HM is the harmonic mean of the average base and novel accuracies.

| Method | Base | Novel | HM |
|---|---:|---:|---:|
| CLIP | 39.60 | 37.71 | 38.63 |
| CoOp | 69.53 | 39.60 | 50.46 |
| ProGrad | 68.03 | 39.48 | 49.96 |
| KgCoOp | 64.41 | 34.06 | 44.56 |
| BiomedCoOp | <ins>75.01</ins> | <ins>40.22</ins> | <ins>52.36</ins> |
| **DeLPS** | **75.69** | **60.22** | **67.07** |

### Cross-Domain Generalization

The cross-modality mean excludes the source dataset.

| Protocol | Source | Target | CoOp | ProGrad | KgCoOp | BiomedCoOp | DeLPS |
|---|---|---|---:|---:|---:|---:|---:|
| Cross-modality | OCTMNIST | Mean of 7 targets | 21.16 | 22.49 | 23.65 | <ins>28.80</ins> | **34.91** |
| Cross-site | DermaMNIST | Derm7pt Clinical | 28.48 | 25.31 | 25.86 | <ins>30.63</ins> | **38.77** |
| Cross-site | DermaMNIST | Derm7pt Dermoscopic | 27.57 | 23.95 | 28.66 | <ins>32.75</ins> | **36.84** |
| Cross-site | DermaMNIST | MILK10k | 20.71 | **33.47** | 18.43 | 24.25 | <ins>32.14</ins> |
| Cross-site | DermaMNIST | PH2 | <ins>40.17</ins> | 39.83 | 26.17 | 37.75 | **41.27** |

## Getting Started

[Installation](docs/INSTALL.md) · [Data Preparation](docs/DATASETS.md) · [Training and Evaluation](docs/RUN.md)

[Model](delps/model.py) · [Training script](delps/run.py) · [Benchmark suite](scripts/suite.sh)

## Citation

```bibtex
@inproceedings{miao2026delps,
  title     = {Decoupled Low-Rank Prompt Subspace Learning for {VLMs} Adaptation in Biomedical Domain},
  author    = {Miao, Pingyi and Chen, Xianlai and Feng, Hao and Wang, Yunbo and An, Ying and Ren, Linan and Peng, Yuxin},
  booktitle = {Proceedings of the 34th ACM International Conference on Multimedia},
  pages     = {7766--7775},
  year      = {2026},
  doi       = {10.1145/3767308.3835481},
  url       = {https://doi.org/10.1145/3767308.3835481}
}
```

## Acknowledgements

We thank the authors of [CLIP](https://github.com/openai/CLIP), [CoOp](https://github.com/KaiyangZhou/CoOp), and [BiomedCoOp](https://github.com/HealthX-Lab/BiomedCoOp) for sharing their work.

## License

The code is released under the [MIT License](LICENSE). The framework figure is reproduced from [Miao et al., ACM MM 2026](https://doi.org/10.1145/3767308.3835481) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
