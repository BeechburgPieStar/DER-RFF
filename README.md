# Open-Set Radio Frequency Fingerprinting via Dual-Evidence Rejection

The PyTorch implementation of DER-RFF (Xinyang Da, Yu Wang) will be publicly available upon acceptance of the paper in IEEE Wireless Communications Letters.

## Introduction

Open-set radio frequency fingerprinting (RFF) aims to identify known emitters while rejecting previously unseen ones. Depending on their locations in the feature space, unknown samples may be better detected by their distance to a known class or by their relative proximity to competing classes. However, the more reliable criterion is difficult to determine without access to unknown samples during training.

We propose **Dual-Evidence Rejection (DER)**, an open-set RFF method that jointly exploits both types of evidence. DER consists of three main components:

- **Hyperbolic prototype learning.** Signal features are mapped to the Lorentz model of hyperbolic space, where fixed, equidistant simplex prototypes serve as class anchors for representation learning and candidate-class prediction.
- **Single- and multi-prototype representations.** A single trained network supports two variants without retraining:
  - **DER-SP** uses one fixed global prototype per class.
  - **DER-MP** uses multiple local prototypes selected from correctly classified training samples.
- **Evidence calibration and fusion.** Class-matching distance and inter-class competition are calibrated to a common probabilistic scale using empirical distributions and extreme value theory (EVT). The calibrated evidence is fused through a weighted geometric mean into a single acceptance score. The rejection threshold is determined using only known validation samples.

Experiments on **ADS-B** and **WiSig-ManyTx** demonstrate that DER improves the mean AUROC over the strongest baseline by up to 2.01 and 2.09 percentage points, respectively. Equal-weight fusion consistently achieves near-optimal performance across both datasets without requiring prior selection of either rejection criterion.

## Code Structure

```text
DER-RFF/
├── ADSB_opensource/        # ADS-B: 40 known / 10 unknown aircraft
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
└── ManyTx_opensource/      # WiSig ManyTx: 40 known / 10 unknown transmitters
    └── ...                          # same layout; only dataset.py differs
```

## How to run

```bash
for s in 2022 2023 2024 2025 2026; do
  python main.py --mode train --seed $s
  python main.py --mode test  --seed $s
done
python main.py --mode summary
```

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
