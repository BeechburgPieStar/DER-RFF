# Hyperbolic Prototype Learning with Dual-Evidence Rejection for Open-Set RF Fingerprinting

The PyTorch implementation of HyperRFF (Xinyang Da, Yu Wang) will be publicly available upon acceptance of the paper in IEEE Wireless Communications Letters.

## Introduction

Radio frequency fingerprint (RFF) identification in the open world must classify known emitters and reject emitters never seen during training. HyperRFF addresses this with three components:

- **Hyperbolic prototype learning.** Features are mapped onto a Lorentz hyperboloid and trained against fixed, equiangular class prototypes. The geodesic radius is preserved, so it carries information about known versus unknown samples.
- **Single- and multi-prototype inference.** One trained network supports two inference modes, with no retraining:
  - **HyperRFF-SP** scores samples with the global prototype of each class;
  - **HyperRFF-MP** scores samples with local prototypes selected from real training samples.
- **Hybrid EVT rejection.** An *Absolute* score (distance to the predicted class) and a *Competition* score (distance ratio to the nearest competing class) are each modeled with extreme value theory and then fused. The rejection threshold is calibrated on known validation data only.

## Code Structure

```text
HyperRFF/
├── HyperRFF_ADSB_opensource/        # ADS-B: 40 known / 10 unknown aircraft
│   ├── main.py                      # configuration, training, testing, summary
│   ├── requirements.txt
│   └── utils/
│       ├── dataset.py               # data loading and fixed open-set split
│       ├── geometry.py              # Lorentz (hyperbolic) operations
│       ├── model.py                 # CVCNN backbone and prototype model
│       ├── prototype.py             # local multi-prototype selection
│       ├── evt.py                   # hybrid EVT and threshold calibration
│       ├── open_set_metrics.py      # evaluation metrics
│       └── common.py                # seeding, data loaders, checkpoints
└── HyperRFF_ManyTx_opensource/      # WiSig ManyTx: 40 known / 10 unknown transmitters
    └── ...                          # same layout; only dataset.py differs
```

## Getting Started

**1. Install**

```bash
pip install -r HyperRFF_ADSB_opensource/requirements.txt   # numpy, scipy, scikit-learn, torch
```

**2. Prepare data**

```text
HyperRFF_ADSB_opensource/dataset/ADS-B/x_50.npy, y_50.npy
HyperRFF_ManyTx_opensource/dataset/ManyTx/non_equalized/date1/rx_<name>_data.pkl
```

**3. Run**

```bash
cd HyperRFF_ADSB_opensource        # or HyperRFF_ManyTx_opensource
for s in 2022 2023 2024 2025 2026; do
  python main.py --mode train --seed $s
  python main.py --mode test  --seed $s
done
python main.py --mode summary
```

What each mode does:

| Mode | What it does |
|---|---|
| `train` | Creates the fixed open-set split on first run. Trains the hyperbolic prototype network on known classes and keeps the model with the lowest validation loss. |
| `test` | Extracts features, then evaluates **HyperRFF-SP** and **HyperRFF-MP**: it fits the hybrid EVT on the known validation set, sets the threshold at 95% known acceptance, and tests on known and unknown emitters. |
| `summary` | Reports the mean ± std over all tested seeds. |

All hyperparameters are defined in `CONFIG` at the top of `main.py` and are shared by both datasets. Results are saved under `results/` and checkpoints under `checkpoints/`.

## Acknowledgements

We thank the authors of the following datasets.

- **ADS-B**: Y. Tu *et al.*, "Large-scale real-world radio signal recognition with deep learning," *Chinese Journal of Aeronautics*, 2022.
- **WiSig ManyTx**: S. Hanna, S. Karunaratne, and D. Cabric, "WiSig: A large-scale WiFi signal dataset for receiver and channel agnostic RF fingerprinting," *IEEE Access*, 2022. [[Download]](https://cores.ee.ucla.edu/downloads/datasets/wisig)

## Citation

If you find this work useful, please cite:

```bibtex
@article{da2026hyperrff,
  title   = {Hyperbolic Prototype Learning with Dual-Evidence Rejection for Open-Set RF Fingerprinting},
  author  = {Da, Xinyang and Wang, Yu},
  note    = {under review},
  year    = {2026}
}
```

## License

This project is released under the [MIT License](LICENSE).
