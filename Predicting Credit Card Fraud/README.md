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
| `v9hill` | Mega-blend of 33 deduplicated members cached from v5–v8 runs (per-value+digit TE, GLM-boosts, CatBoost, RealMLP/TabM, SplineGLM, aux trees) |
| `v7fin` | Final score of `model_v7.ipynb` — megayak-style per-value+digit target encoding stack (public LB 0.95151) |
| `v8fin` | Final score of `model_v8.ipynb` — v7 + CatBoost, extra joint keys, stronger NN |
| `v6ens` | Ensemble score of `model_v6.ipynb` |

Hill-climb weights: `{v7: 0.333, v9hill: 0.667}` → zone floor (4 zero-fraud regions) → rank-normalized submission.

OOF+Zr (full-fit): **0.951448** — best honest estimate in the repo.

## 2. Pipeline versions kept

| Notebook | Role |
|---|---|
| `notebooks/model_v7.ipynb` | Megayak-style per-value + digit TE stack: 71 TE keys, G-test joint keys, KCNT/CNT counts, GLM-boost members, RealMLP/TabM, zone floor |
| `notebooks/model_v8.ipynb` | v7 + 10 joint pairs, `cb_te` (CatBoost), `lgb_te50`, `glm_c1`, RS+QT NN features, RealMLP 2-seed |
| `notebooks/model_v9.ipynb` | Cross-version mega-blend: loads `outputs/*.npz` caches from v5–v8, dedupes 46→33 members, hill-climb on ranks |
| `notebooks/model_v10.ipynb` | **Final blend** producing `submission_local_train_zones_v10.csv` |

## 3. Repository structure

```text
.
├── data/                        # train.csv, test.csv, sample_submission.csv (gitignored)
├── notebooks/
│   ├── model_v7.ipynb           # base pipeline A (public LB 0.95151)
│   ├── model_v8.ipynb           # base pipeline B
│   ├── model_v9.ipynb           # mega-blend over v5–v8 member caches
│   └── model_v10.ipynb          # final consensus -> submission v10
├── outputs/                     # OOF/test prediction caches (gitignored, needed by v9/v10)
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

## 4. Reproduce

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121   # CUDA build
```

- `model_v9.ipynb` / `model_v10.ipynb` only need `data/` + `outputs/*.npz` (already present) — run in a few minutes.
- `model_v7.ipynb` / `model_v8.ipynb` retrain from scratch: ~3–5 h on a consumer GPU (`FAST_SMOKE` flag for a quick check).

All models are trained **only on `data/train.csv`** — no public prediction banks, no external kernels.
