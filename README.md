# Targeted Supervised Contrastive Learning for Fault Diagnosis in Infrared Imaging of Photovoltaic Modules

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22661384.svg)](https://doi.org/10.5281/zenodo.22661384)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Code, data splits and training logs for the paper *Targeted Supervised Contrastive
Learning for Fault Diagnosis in Infrared Imaging of Photovoltaic Modules* by
Hadi Farahani, Kourosh Parand and Parsa Askari (Shahid Beheshti University).

The method learns a fault-discriminative embedding of infrared PV module crops by
pulling each sample toward a fixed class target vector while separating classes
from one another, and then fits a linear classifier on the frozen encoder. The
class targets are what make the objective robust to the long tail: on the
InfraredSolarModules dataset the rarest fault class has 175 images against 10,000
nominal ones, a ratio of roughly 57:1.

| Task | Classes | Macro-F1 | Accuracy |
|------|---------|----------|----------|
| Task 1 — fault typing | 8 (faults only) | 83.49% | 84.83% |
| Task 2 — typing with nominal | 9 (faults + No-Anomaly) | 81.70% | 79.49% (balanced) |

The published CNN baseline on Task 1 reaches 78.85% accuracy, under five-fold
cross-validation against our single stratified hold-out.

## Repository layout

```
.
├── dataset/
│   ├── infrared_solar_modules/   raw InfraredSolarModules images + labels
│   └── partitions/               train / validation / test index files
├── logs/                         raw training logs
├── notebooks/
│   ├── 8_classes.ipynb           Task 1 — end-to-end training and evaluation
│   └── 9_classes.ipynb           Task 2 — end-to-end training and evaluation
├── results/
│   ├── 8_classes/                metrics, figures and checkpoints for Task 1
│   └── 9_classes/                metrics, figures and checkpoints for Task 2
└── utils/
    ├── losses.py                 targeted supervised contrastive loss
    ├── solar_utils.py            dataset, transforms, balanced sampler, metrics
    ├── trainer_8.py              training loop for Task 1
    └── trainer_9.py              training loop for Task 2
```

The two notebooks are the entry points. Everything in `utils/` is imported by them;
nothing there is meant to be run directly.

## Data

The InfraredSolarModules dataset is published by RaptorMaps under the MIT licence
and is **not redistributed here**. Download it separately:

```bash
git clone https://github.com/RaptorMaps/InfraredSolarModules.git \
  dataset/infrared_solar_modules
```

It contains around 20,000 crops of 24 × 40 pixels (height × width) across 12
classes; the per-class counts distributed with it sum to 20,006. The images are
distributed as rendered false-colour PNGs and are used directly as three-channel
input, since the colour map is a fixed, invertible function of apparent
temperature.

The paper uses nine of the twelve classes. *Cracking*, *Vegetation* and *Soiling*
are excluded throughout, following the protocol of Fonseca Alves et al.; Task 1
uses the remaining eight fault classes and Task 2 adds *No-Anomaly*.

`dataset/partitions/` holds the exact split indices used in the paper, so results
can be reproduced without re-running the split. The division is 72/8/20 —
a stratified 80/20 train/test split, with a further 10% of the training portion
held out for validation — stratified on the class label with seed 42. Hyperparameters
were selected on the validation partition only; the test partition was used solely
for the reported numbers.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Training was run on a single NVIDIA Tesla P100 (16 GB) on Kaggle.

## Running

Open either notebook and run it top to bottom:

- `notebooks/8_classes.ipynb` — Task 1, eight fault classes
- `notebooks/9_classes.ipynb` — Task 2, nine classes including *No-Anomaly*

Both follow the same two-stage schedule. Stage 1 trains the encoder and projection
head for 70 epochs with the targeted supervised contrastive loss; stage 2 freezes
the encoder and trains a linear classifier for 20 epochs.

### Configuration

| | |
|---|---|
| Optimizer | SGD, momentum 0.9, weight decay 1e-4 |
| Learning rate | 0.01, cosine annealing, `T_max = 70`, no restarts |
| Batch size | 256, class-balanced sampler |
| Epochs | 70 (stage 1) + 20 (stage 2) |
| Temperature τ | 0.07 |
| Target weight λ | 0.2 |
| k-positive cap | 6 |
| Embedding dim | 128 |
| Backbone | ResNet-18, ImageNet-pretrained, 3×3 stem, no max-pool |
| Input normalization | ImageNet channel statistics |

For Task 2 the first 20 epochs of stage 1 use λ = 0, so the k-positive term shapes
the embedding before target alignment is switched on. This prevents the dominant
nominal class from pulling the early geometry toward its own target.

### A note on the loss

The reference implementation of the targeted supervised contrastive loss contains a
parenthesization error, reported upstream at
[LTH14/targeted-supcon#12](https://github.com/LTH14/targeted-supcon/issues/12).
`utils/losses.py` implements the corrected form used in the paper.

## Results

`results/` contains the full logs of the reported runs — per-epoch metrics, the
alignment and uniformity diagnostics, confusion matrices and the embedding
projections. `logs/` holds the raw unprocessed output.

## Citation

```bibtex
@article{farahani_targeted_supcon_pv,
  title   = {Targeted Supervised Contrastive Learning for Fault Diagnosis in
             Infrared Imaging of Photovoltaic Modules},
  author  = {Farahani, Hadi and Parand, Kourosh and Askari, Parsa},
  journal = {TBD},
  year    = {TBD}
}
```

The archived release of this repository:

```bibtex
@software{farahani_targeted_supcon_pv_code,
  title     = {Targeted supervised contrastive learning for PV infrared fault
               diagnosis: code and split indices},
  author    = {Farahani, Hadi and Parand, Kourosh and Askari, Parsa},
  publisher = {Zenodo},
  year      = {2026},
  doi       = {10.5281/zenodo.22661384},
  url       = {https://doi.org/10.5281/zenodo.22661384}
}
```

The DOI above resolves to the latest release; v1.0.0 is the version used for the
reported results.

## Licence

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

The InfraredSolarModules dataset is not redistributed here. It is released
separately by RaptorMaps under the MIT License and is retrieved by the setup
script from its original source.