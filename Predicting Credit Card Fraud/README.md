# Predicting Credit Card Fraud — Kaggle Playground Series S6E11

[![Kaggle Competition](https://img.shields.io/badge/Kaggle-Playground%20S6E11-blue)](https://www.kaggle.com/competitions/playground-series-s6e11)
[![Metric](https://img.shields.io/badge/Metric-ROC--AUC-orange)]()
[![Best Private Score](https://img.shields.io/badge/Private%20LB-0.94836-success)]()

Self-contained ML pipeline for the **Kaggle Playground Series Season 6, Episode 11: Predicting Credit Card Fraud** competition — binary classification on a large, heavily imbalanced synthetic tabular dataset (~1.67% fraud, ~700k train / ~300k test).

**Final result: `submission_local_train_zones_v10.csv` — private LB 0.94836 / public LB 0.95140.**

---

## 1. Final approach (v10)

The winning submission is a **post-hoc consensus blend** of four self-trained pipelines, combined by hill-climbing (Caruana) on rank-space scores, followed by a zero-fraud zone floor:

| Component | Description |
|---|---|
| `v9hill` | Mega-blend of 33 deduplicated members cached from earlier full runs (per-value+digit TE, GLM-boosts, CatBoost, RealMLP/TabM, SplineGLM, aux trees) |
| `v7fin` | Final score of the megayak-style per-value+digit TE pipeline (public LB 0.95151) |
| `v8fin` | Final score of its extended variant (+CatBoost, extra joint keys, stronger NN) |
| `v6ens` | Ensemble score of an earlier GBDT+NN pipeline |

Hill-climb weights: `{v7: 0.333, v9hill: 0.667}` → zone floor (4 zero-fraud regions) → rank-normalized submission.

OOF+Zr (full-fit): **0.951448** — best honest estimate in the repo.

Key techniques across the member pipelines (all trained only on `train.csv`):

- **Per-value + digit target encoding** on all columns (smoothed, inner 5-fold, no leakage)
- **G-test joint keys** for non-additive column interactions
- **KCNT/CNT count features** (unsupervised frequency signals)
- **GLM-boost members** — shallow trees learning the residual of logistic models via `init_score`/`base_margin`
- **RealMLP / TabM** neural members with periodic numerical embeddings
- **Hill-climb blending** on rank-domain scores with nested honest OOF evaluation
- **Zero-fraud zone floor** — transaction regions with zero frauds in train forced below all predictions

## 2. Repository structure

```text
.
├── data/                        # train.csv, test.csv, sample_submission.csv (gitignored)
├── notebooks/
│   └── model_v10.ipynb          # single notebook reproducing the v10 submission
├── outputs/                     # OOF/test prediction caches (gitignored, required by v10)
│   ├── local_train_oof_test_v5.npz
│   ├── local_train_oof_test_v6.npz
│   ├── local_train_oof_test_v7.npz
│   └── local_train_oof_test_v8.npz
├── submissions/
│   ├── metadata.md
│   └── submission_local_train_zones_v10.csv   # FINAL submission
├── requirements.txt
└── README.md
```

## 3. Reproduce

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Open `notebooks/model_v10.ipynb` and **Run All** (~5 minutes — it loads the cached member predictions from `outputs/` and performs the final blend; no retraining needed).

The `outputs/*.npz` caches contain the out-of-fold and test predictions of all member models trained during the competition iterations. They are required to reproduce `submission_local_train_zones_v10.csv`.
