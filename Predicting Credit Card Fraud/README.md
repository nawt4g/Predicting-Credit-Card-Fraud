# Predicting Credit Card Fraud — Kaggle Playground Series S6E11

[![Kaggle Competition](https://img.shields.io/badge/Kaggle-Playground%20S6E11-blue)](https://www.kaggle.com/competitions/playground-series-s6e11)
[![Metric](https://img.shields.io/badge/Metric-ROC--AUC-orange)]()
[![Best Public Score](https://img.shields.io/badge/Public%20LB-0.95078-success)]()

Self-contained ML pipeline for the **Kaggle Playground Series Season 6, Episode 11: Predicting Credit Card Fraud** competition — binary classification on a large, heavily imbalanced synthetic tabular dataset (~1.67% fraud).

---

## 1. Approach

Each notebook in `notebooks/` is a **fully self-contained training pipeline**: it loads `data/train.csv` / `data/test.csv`, engineers features, trains an ensemble out-of-fold, and writes a submission CSV. No external predictions or pre-trained artifacts are used.

| Version | File | Public LB | Key techniques |
|---|---|---|---|
| v1 | `notebooks/model.ipynb` | ~0.949 | Shallow GBDTs + RealMLP/TabM + logit stacker |
| v2 | `notebooks/model_v2.ipynb` | **0.95078** | + 57 digit/context TE keys, auxiliary velocity/amount models, `LGB_l2t`, `XGB_d1`, SplineGLM |
| v3 | `notebooks/model_v3.ipynb` | pending | + full-data refit (1.25× iters), GLM-boost (`base_margin`), triple-cross TE, count features, encoder-seed bagging |
| v4 | `notebooks/model_v4.ipynb` | pending | + LGB/XGB GLM-boost (`init_score`), digit forensics (`d1`/`d2`/`last3`), ~95 TE keys, nested convex + logit stack |
| v5 | `notebooks/model_v5.ipynb` | pending | + 7 domain ratio/interaction features (`speed_kmh`, `txn_density`, `amt_per_txn`, `card_age_ratio`, `amt_x_mrs`, `vel_x_dist`, `cvv_x_newmerch`) |

Shared components across versions:

- **Target encoding** on ~77 keys (categorical + digit decomposition of float columns) with out-of-fold smoothing — no label leakage.
- **Ensemble members**: LightGBM / XGBoost / CatBoost at multiple depths, a spline-feature logistic regression (SplineGLM), RealMLP and TabM neural nets.
- **Logit-rank stacking** with an OOF-chosen extrapolation candidate.
- **4-zone floor**: transaction zones with zero frauds in train are forced below all other predictions in the submission.

Reference notebooks from other competitors (used for technique mining only) live in `references/` — **25 notebooks, all training purely on `train.csv`**. Notebooks relying on public OOF/submission files, external datasets, external APIs (H2O), foundation models (FinTabFM) or GPT-2/language-model members were removed.

---

## 2. Repository Structure

```text
.
├── data/                     # train.csv, test.csv, sample_submission.csv (gitignored)
├── notebooks/
│   ├── model.ipynb           # v1 baseline
│   ├── model_v2.ipynb        # v2 — public LB 0.95078
│   ├── model_v3.ipynb        # v3
│   ├── model_v4.ipynb        # v4
│   └── model_v5.ipynb        # v5 — latest iteration
├── references/               # 25 pure-train third-party Kaggle notebooks
├── submissions/              # generated submission CSVs (gitignored) + metadata.md
├── outputs/                  # OOF/test prediction caches (gitignored)
├── requirements.txt          # pinned dependencies
└── README.md
```

---

## 3. Setup & Run

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
# Deep-learning members need the CUDA build of torch:
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
```

Download the competition data (requires Kaggle CLI):

```bash
kaggle competitions download -c playground-series-s6e11
unzip playground-series-s6e11.zip -d data/
```

Then open `notebooks/model_v5.ipynb` and **Run All**. Runtime is roughly 1.5–3 hours on a single consumer GPU (fold count and optional members can be reduced via the `FAST_SMOKE`, `TRAIN_AUX`, `TRAIN_GLM`, `TRAIN_TABM` flags in the first code cell).

Output: `submissions/submission_local_train_v5.csv` — upload to Kaggle for scoring.
