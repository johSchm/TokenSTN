# TokenSTN

[![arXiv](https://img.shields.io/badge/arXiv-2509.11218-b31b1b.svg)](https://arxiv.org/abs/2509.11218)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![ECCV BISCUIT Workshop](https://img.shields.io/badge/ECCV%20BISCUIT%20Workshop-Spotlight-blueviolet.svg)](https://arxiv.org/abs/2509.11218)

![Alt text](figures/pitcher.svg)

Official implementation of **[Geometrically Constrained and Token-Based Probabilistic Spatial Transformers]((https://arxiv.org/abs/2509.11218))**.

Accepted at the [ECCV](https://eccv.ecva.net/) [BISCUIT](https://rom42pla.github.io/biscuit_workshop/cfp/) Workshop as a Spotlight.

Johann Schmidt¹, Tom Siegl², Martin Becker³, Sebastian Stober¹
¹ Artificial Intelligence Lab, Otto-von-Guericke University Magdeburg, Germany
² University of Rostock, Germany
³ Becker Lab, University of Marburg, Germany

## 📝 Abstract
Spatial transformations such as rotation and scale obscure the morphological cues needed for accurate image classification. 
Careful consideration is required for reliable use in high stakes settings. 
A model should stay robust under such transformations, expose why a correction was applied, and signal when its input is ambiguous. 
While geometrically equivariant architectures provide a mathematically grounded solution, they often limit model flexibility through strict symmetry constraints and incur significant computational overhead. 
Spatial Transformer Networks (STNs) offer a data-driven, flexible alternative for learning pseudo-equivariances to affine transformations. 
However, STNs have historically been restricted to convolutional architectures and suffer from training instability.
To address this, we introduce a novel STN framework.  
It leverages the global modeling capabilities of transformers to regress the affine transformation acting on the input. 
For this, we decompose affine transformations into interpretable primitives, regressed under adaptable geometric constraints, thereby preventing the training instability typically caused by degenerate transformations. 
By sharing weights between the localization network and the classification backbone, the framework requires minimal computational overhead.
Extensive experiments on challenging insect biodiversity and medical imaging benchmarks demonstrate that our approach achieves superior predictive performance under diverse spatial transformations while maintaining high efficiency.

## 🧩 Architecture

![Alt text](figures/overview.svg)

## ⚙️ Installation
```
./install.sh
```
This creates a `venv/`, installs [MedViT](https://github.com/TomSiegl/MedViT-Package) (a pip-installable fork of [Omid-Nejati/MedViT](https://github.com/Omid-Nejati/MedViT)), and then the rest of `requirements.txt`.

Before running anything, point `src/config/local.py` at your local data and checkpoint directories.

## 🚀 Usage
Evaluation on the test set always runs after training/loading. Pass `--train` to train first.

```
venv/bin/python run.py -d retinamnist -b medvit_small -m stn --train --gpu 0
```
- `-d` / `--dataset`: `eu`, `ecu`, `mnist`, `fmnist`, `imagenet200`, `cifar10`, `stl10`, or one of the MedMNIST datasets (`pathmnist`, `chestmnist`, `dermamnist`, `octmnist`, `pneumoniamnist`, `retinamnist`, `breastmnist`, `bloodmnist`, `tissuemnist`, `organamnist`, `organcmnist`, `organsmnist`)
- `-b` / `--base`: downstream backbone, e.g. `medvit_small`
- `-m` / `--module`: pass any non-empty value to enable the STN; which variant is used (`mode`, `localization`, `en_heads`, bounding, sampling, …) is set in `src/config`
- `-g` / `--gpu`: one or more CUDA device ids
- `-t` / `--train`: train before evaluating

To evaluate an existing checkpoint instead of training:
```
venv/bin/python run.py -d retinamnist -b medvit_small -m stn -c base BASE_CKPT_NAME module MOD_CKPT_NAME
```
where the values after `base`/`module` are checkpoint folder names under `config.local.ckpt_dir/<dataset>/`.

## 🤝 Contribute

Spatial Transformer Networks (STNs), including TokenSTN, are susceptible to occasional mode collapse where output transformations converge to a constant state. Pinpointing the root cause requires further investigation. We welcome community insights and contributions to address this issue.

## 📚 Citation
```bibtex
@inproceedings{TokenSTN,
  title     = {Geometrically Constrained and Token-Based Probabilistic Spatial Transformers},
  author    = {Schmidt, Johann and Siegl, Tom and Becker, Martin and Stober, Sebastian},
  booktitle = {ECCV: BISCUIT Workshop},
  year      = {2026}
}
```

## 🙏 Acknowledgments
- Downstream model: [MedViT](https://github.com/Omid-Nejati/MedViT)
- Datasets: [MedMNIST](https://medmnist.com/)

## 📜 License
[MIT](LICENSE)
