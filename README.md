# Credit Card Fraud Detection (Kaggle Playground S6E11)

[![Kaggle Competition](https://img.shields.io/badge/Kaggle-Playground%20S6E11-blue)](https://www.kaggle.com/competitions/playground-series-s6e11)
[![Metric](https://img.shields.io/badge/Metric-ROC--AUC-orange)]()
[![Private LB](https://img.shields.io/badge/Private%20LB-0.94836-success)]()

[Vietnamese version (README_vi.md)](README_vi.md)

Solution for the Kaggle Playground Series S6E11 binary classification task (~700k train rows, ~300k test rows, ~1.7% fraud rate), evaluated by ROC-AUC.

Final submission (`submissions/submission_final.csv`): **Private LB 0.94836** / **Public LB 0.95140**.

---

## Approach

Instead of relying on a single large model, we trained a diverse pool of models across four pipeline scripts (`tools/train_run1.py` to `tools/train_run4.py`), blended them in rank space, and applied a simple post-processing rule on zero-fraud regions.

### 1. Member pool & Stage-1 blend

- We load 46 OOF/test prediction arrays from `outputs/member_preds_*.npz` and drop exact duplicates, leaving **33 unique models**:
  - GBDTs: LightGBM, XGBoost, CatBoost (varying depths, seeds, and feature views)
  - Linear / GLM: SplineGLM and logistic regression on target-encoded + count features
  - GLM-boost: shallow trees trained on the residuals of logistic models using `init_score` / `base_margin`
  - Neural nets: RealMLP and TabM with periodic numerical embeddings
- We convert each model's predictions to normalized ranks and run Caruana hill-climbing on OOF to get the Stage-1 weights.

### 2. Stage-2 blend

The Stage-1 member blend is combined with three other final-level predictions (an earlier ensemble and two extended pipelines) using a second hill-climb, which settles on `{pipeline_A: 0.333, member_blend: 0.667}`.

### 3. Zero-fraud zone post-processing

Looking at the training set, there are specific regions with 0 fraud cases (very low `merchant_risk_score` and `velocity_score`, with no risk flags like VPN, foreign transaction, CVV retries, or prior disputes). In post-processing, we push test predictions falling into these zones below all other rows while keeping their relative order intact.

## Feature Engineering

- **Per-value target encoding**: computed inside inner folds with smoothing to avoid target leakage.
- **Digit-level / numeric breakdown**: splitting amounts and risk scores into integer parts, decimals/cents, and leading digits before target encoding.
- **Interaction keys**: candidate column pairs filtered by G-test so we only keep non-additive interactions.
- **Frequency / count features (KCNT / CNT)**: value counts computed across combined train + test (labels unused).
- **Neural embeddings**: periodic embeddings for continuous features and embeddings for high-cardinality categoricals in RealMLP and TabM.

## Project Structure

```text
.
├── data/                        # train.csv, test.csv, sample_submission.csv (gitignored)
├── notebooks/
│   └── model.ipynb              # runs blending + post-processing (or triggers full retrain)
├── tools/
│   ├── train_run1.py            # pipeline 1: GBDT + SplineGLM + GLM-boost + NN (10 members)
│   ├── train_run2.py            # pipeline 2: GBDT + GLM-seeded trees + NN (11 members)
│   ├── train_run3.py            # pipeline 3: TE stack + GLM-boost + NN (11 members)
│   └── train_run4.py            # pipeline 4: extended TE stack + CatBoost + NN (14 members)
├── outputs/                     # cached OOF/test .npz files (gitignored)
│   ├── member_preds_1.npz
│   ├── member_preds_2.npz
│   ├── member_preds_3.npz
│   └── member_preds_4.npz
├── submissions/
│   ├── metadata.md              # submission notes and CV/LB scores
│   └── submission_final.csv     # final submission (Private LB 0.94836)
├── requirements.txt
├── README.md
└── README_vi.md
```

## How to Run

Set up the environment:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Put `train.csv`, `test.csv`, and `sample_submission.csv` from Kaggle into `data/`.

### Option A: Blend only (~5 min)

If `outputs/member_preds_1.npz` through `member_preds_4.npz` are already present, open `notebooks/model.ipynb` and **Run All**. It will load the cached predictions, run both blend stages, apply the zone floor, and write `submissions/submission_final.csv`.

### Option B: Full retrain from scratch (~12-15 hours on GPU)

If any `member_preds_*.npz` file is missing, `notebooks/model.ipynb` will automatically run the corresponding `tools/train_run*.py` script. Existing caches are skipped, so you can resume if interrupted. You can also run each script manually from the repo root:

```bash
python tools/train_run1.py   # ~3h
python tools/train_run2.py   # ~3h
python tools/train_run3.py   # ~4h
python tools/train_run4.py   # ~4-5h
```

All models are trained only on `data/train.csv` with no external datasets or public predictions.
