# Credit Card Fraud Detection — Kaggle Playground Series S6E11

[![Kaggle Competition](https://img.shields.io/badge/Kaggle-Playground%20S6E11-blue)](https://www.kaggle.com/competitions/playground-series-s6e11)
[![Metric](https://img.shields.io/badge/Metric-ROC--AUC-orange)]()
[![Private LB](https://img.shields.io/badge/Private%20LB-0.94836-success)]()

End-to-end machine learning solution for **binary credit card fraud detection** on a large, heavily imbalanced synthetic tabular dataset (~700k train / ~300k test rows, ~1.7% fraud rate). Metric: **ROC-AUC**.

**Final result: `submissions/submission_final.csv` — private LB 0.94836 / public LB 0.95140.**

---

## 1. Approach

The final submission is a **two-stage ensemble** combining dozens of self-trained member models through rank-domain blending, followed by a domain-specific zero-fraud zone floor:

### Stage 1 — Member pool and first blend

- **46 member predictions** loaded from cached OOF/test arrays (`outputs/member_preds_*.npz`), deduplicated to **33 unique members** spanning:
  - Gradient boosting: LightGBM, XGBoost, CatBoost
  - Linear models on target-encoded features (SplineGLM, logistic regression)
  - GLM-boost members — shallow trees that learn residuals of logistic models via `init_score`/`base_margin`
  - Neural networks: RealMLP and TabM with periodic numerical embeddings
- **Caruana hill-climbing** on rank-transformed OOF predictions selects member weights, maximizing honest out-of-fold ROC-AUC (nested evaluation guards against overfitting the blend).

### Stage 2 — Final consensus

The stage-1 score is blended with three complementary final scores (an earlier ensemble and two extended pipelines) through a second hill-climb, producing weights `{pipeline_A: 0.333, member_blend: 0.667}`.

### Zero-fraud zone floor

Analysis of the training data revealed transaction regions with **zero observed frauds** (low `merchant_risk_score` × `velocity_score` combinations combined with clean behavioral flags). All test predictions inside these zones are forced below every other prediction — a monotone-safe adjustment that directly exploits the synthetic data generator's structure.

## 2. Feature engineering highlights

- **Per-value target encoding** on all columns with smoothing and inner-fold computation (leakage-free)
- **Digit-level target encoding** — cents/integer/leading-digit decompositions of numeric features
- **G-test selected joint keys** capturing non-additive column interactions
- **Frequency/count features** (KCNT/CNT) measuring how often each encoded value appears
- **Neural embeddings** for numerical features (periodic encodings) and high-cardinality categoricals

## 3. Repository structure

```text
.
├── data/                        # train.csv, test.csv, sample_submission.csv (gitignored)
├── notebooks/
│   └── model.ipynb              # reproduces the final submission end-to-end
├── tools/
│   ├── train_run1.py            # member pipeline 1 (GBDT + GLM + NN, 10 members)
│   ├── train_run2.py            # member pipeline 2 (GBDT + GLM-seeded + NN, 11 members)
│   ├── train_run3.py            # member pipeline 3 (TE stack + GLM-boost + NN, 11 members)
│   └── train_run4.py            # member pipeline 4 (extended TE stack + CatBoost + NN, 14 members)
├── outputs/                     # member OOF/test prediction caches (gitignored, required)
│   ├── member_preds_1.npz
│   ├── member_preds_2.npz
│   ├── member_preds_3.npz
│   └── member_preds_4.npz
├── submissions/
│   ├── metadata.md              # submission record & verification details
│   └── submission_final.csv     # FINAL submission (private LB 0.94836)
├── requirements.txt
└── README.md
```

## 4. Reproduce

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### Blend-only (~5 minutes)

Open `notebooks/model.ipynb` and **Run All**. The notebook loads the cached member predictions from `outputs/` and performs both blending stages.

### Full retrain from scratch (~12–15 h on a consumer GPU)

The same notebook detects missing caches and trains them automatically via `tools/train_run*.py` — each script is a standalone pipeline that writes its own `outputs/member_preds_*.npz`. Completed caches are skipped, so an interrupted run can simply be restarted. Individual pipelines can also be run directly:

```bash
python tools/train_run1.py   # ~3 h
python tools/train_run2.py   # ~3 h
python tools/train_run3.py   # ~4 h
python tools/train_run4.py   # ~4–5 h
```

All models were trained exclusively on `data/train.csv` — no external predictions or pretrained assets were used.
