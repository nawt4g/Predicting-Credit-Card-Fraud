# Predicting Credit Card Fraud — Kaggle Playground Series S6E11

[![Kaggle Public Score](https://img.shields.io/badge/Kaggle%20Public%20Score-0.94866-success)](https://www.kaggle.com/competitions/playground-series-s6e11)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![Primary Metric](https://img.shields.io/badge/Primary%20Metric-ROC--AUC-orange.svg)]()
[![Validation ROC-AUC](https://img.shields.io/badge/Holdout%20ROC--AUC-0.94752-brightgreen.svg)]()

Production and research codebase for the **Kaggle Playground Series Season 6, Episode 11: Predicting Credit Card Fraud** competition.

---

## 1. Project Overview

This repository contains the consolidated, production-grade Machine Learning pipeline developed across 9 evolutionary phases. The objective is to detect fraudulent credit card transactions within a large-scale, highly imbalanced synthetic tabular dataset.

The project achieves **0.94866 ROC-AUC** on the Kaggle Public Leaderboard via an ensemble of ultra-shallow gradient boosted trees, linear Bayesian target encodings, and neural tabular representations.

---

## 2. Competition Description

- **Competition:** [Kaggle Playground Series S6E11 — Predicting Credit Card Fraud](https://www.kaggle.com/competitions/playground-series-s6e11)
- **Problem Type:** Binary Classification (`is_fraud` $\in \{0, 1\}$)
- **Primary Evaluation Metric:** **ROC-AUC** (Area Under the Receiver Operating Characteristic Curve)
- **Secondary Evaluation Metric:** **PR-AUC** (Area Under the Precision-Recall Curve / Average Precision)
- **Challenge:** Detecting low-prevalence fraud (~1.67%) while avoiding the memorization of synthetic step boundaries produced by the underlying data generator.

---

## 3. Dataset Overview

- **Dataset Scale:**
  - Training dataset: **699,960** rows, 24 raw feature columns.
  - Test dataset: **299,984** rows, 24 raw feature columns.
  - Fraud Prevalence: **1.6708%** (Severe class imbalance: 11,695 positive fraud cases in training data).
- **Validation Architecture:**
  - Canonical 80% Train (`models/train_indices.npy`, 559,968 rows).
  - Canonical 20% Holdout (`models/valid_indices.npy`, 139,992 rows).
  - Stratified by `is_fraud` to preserve exact target prevalence across partitions.

### How to Obtain the Dataset
If working in a fresh clone where raw data is not checked into version control:
```bash
# Using Kaggle CLI
kaggle competitions download -c playground-series-s6e11
unzip playground-series-s6e11.zip -d data/
```
Ensure `data/train.csv` and `data/test.csv` exist before running data processing.

---

## 4. Current Best Approach

The current best approach is a **Convex Direct-AUC Blend of 10 Cross-Phase Models** (`Extended_10_Models`):
- **Core Insights:**
  1. **Ultra-Shallow Tree Depths:** Enforcing `num_leaves: 3` (LightGBM), `max_depth: 2` (XGBoost), and `depth: 4` (CatBoost) prevents memorizing synthetic generator seeds.
  2. **Sub-Cent Decimal Decomposition:** `amt_cents` and `hours_since_last_txn_cent` capture synthetic transaction timing artifacts.
  3. **Fold-Safe Bayesian Target Encoding:** Double-blind out-of-fold target encoding ($\alpha=50$) extracts high-cardinality merchant risk without leakage.
  4. **Direct-AUC Optimization:** Optimizing the Wilcoxon-Mann-Whitney rank statistic directly via Nelder-Mead simplex search.

### Two Preserved Submissions:
| Rank | Filename | Kaggle Public ROC-AUC | Local Holdout ROC-AUC | Strategy | Status |
|:---:|---|:---:|:---:|---|:---:|
| **1** | [submissions/best_submission_1.csv](file:///c:/Code/Predicting%20Credit%20Card%20Fraud/submissions/best_submission_1.csv) | **0.94866** | 0.947517 | Convex Direct-AUC Blend (10 models) | **VERIFIED** |
| **2** | [submissions/best_submission_2.csv](file:///c:/Code/Predicting%20Credit%20Card%20Fraud/submissions/best_submission_2.csv) | **0.94864** | 0.947520 | Super Stack V4 (8 Tree + Linear + Neural models) | **VERIFIED** |

Full cryptographic checksums and metadata are documented in [submissions/metadata.md](file:///c:/Code/Predicting%20Credit%20Card%20Fraud/submissions/metadata.md).

---

## 5. Repository Structure

```text
Predicting Credit Card Fraud/
├── README.md                               # Project documentation and entry point
├── .gitignore                              # Git exclusion rules
├── requirements.txt                        # Pinned production dependencies
├── configs/
│   └── best_model.yaml                     # Master model & ensemble configuration
├── data/
│   ├── train.csv                           # Raw Kaggle training data (699,960 rows)
│   ├── test.csv                            # Raw Kaggle test data (299,984 rows)
│   └── sample_submission.csv               # Sample submission format
├── docs/
│   ├── methodology.md                      # Complete end-to-end technical methodology
│   ├── feature_engineering.md              # Feature engineering compendium & catalog
│   ├── model_experiments.md                # Full experimental history & benchmark log
│   └── lessons_learned.md                  # What worked, what failed, and research takeaways
├── figures/
│   ├── model_comparison.png                # Multi-model holdout AUC comparison
│   ├── feature_importance.png              # Top feature importances
│   ├── roc_curves.png                      # ROC curves across model families
│   ├── pr_curves.png                       # Precision-Recall curves
│   ├── score_progression.png               # Score progression across phases 3–9
│   ├── model_diversity.png                 # Model error correlation matrix
│   ├── hard_fraud_distributions.png        # Feature distributions of missed fraud
│   └── bootstrap_distribution.png          # 1,000-iteration bootstrap significance CI
├── models/
│   ├── train_indices.npy                   # Canonical 80% train split indices
│   ├── valid_indices.npy                   # Canonical 20% holdout split indices
│   ├── best_model.joblib                   # Checkpoint of top individual tree model
│   ├── feature_metadata.json               # Schema metadata
│   └── preprocessor_*.joblib               # Fitted preprocessing transformers
├── notebooks/
│   ├── 01_exploratory_data_analysis.ipynb  # Interactive data & digit distribution EDA
│   └── 02_model_pipeline_and_evaluation.ipynb # Production pipeline & evaluation walkthrough
├── outputs/
│   └── .gitkeep                            # Placeholder for generated runtime outputs
├── src/
│   ├── __init__.py                         # Package declaration
│   ├── preprocessing.py                    # Data cleaning & ColumnTransformer pipelines
│   ├── features.py                         # Sub-cents, Bayesian TE, & interaction features
│   ├── models.py                           # Model factories (LightGBM, XGBoost, CatBoost, Linear, Neural)
│   ├── ensemble.py                         # Direct-AUC Nelder-Mead blend, Super Stacking, Rank Averaging
│   ├── evaluation.py                       # Fast ROC-AUC, PR-AUC, & Paired Stratified Bootstrap
│   ├── train.py                            # End-to-end CLI & programmatic training router
│   └── predict.py                          # Inference & submission verification pipeline
└── submissions/
    ├── best_submission_1.csv               # Rank 1 winning submission (0.94866, SHA256 verified)
    ├── best_submission_2.csv               # Rank 2 winning submission (0.94864, SHA256 verified)
    └── metadata.md                         # Detailed submission metadata and configurations
```

---

## 6. How to Reproduce & Verify

### Environment Setup
```bash
pip install -r requirements.txt
```

### 1. Verify Winning Phase 8 Submissions
To verify row counts, column structures, value constraints, and cryptographic SHA256 checksums of the winning competition submissions:
```bash
python src/predict.py --verify-best
```

### 2. Run Single Model Training
```bash
# Train ultra-shallow LightGBM
python src/train.py --model lightgbm --seed 42

# Train ultra-shallow XGBoost
python src/train.py --model xgboost --seed 42

# Train oblivious CatBoost
python src/train.py --model catboost --seed 42

# Train linear regularized model on target encodings
python src/train.py --model linear --seed 42
```

### 3. Generate Predictions on Test Set
```bash
python src/predict.py --model models/lightgbm_seed_42.joblib --output submissions/test_submission.csv
```

---

## 7. Key Findings & Research Takeaways

1. **Ultra-Shallow Tree Depths are Crucial:** Standard GBDT defaults (`num_leaves: 31`, `max_depth: 6`) memorize synthetic generator artifacts. Enforcing `num_leaves: 3` and `max_depth: 2` yielded an immediate **+0.00189 ROC-AUC gain**.
2. **Sub-Cent Decimal Decomposition:** `amt_cents` and `hours_since_last_txn_cent` capture the synthetic transaction generation clock and pricing dynamics, providing the single highest feature importance.
3. **Double-Blind Nested Bayesian Target Encoding:** Calculating target encodings inside inner training folds with empirical Bayes smoothing ($\alpha=50$) prevented target leakage on high-cardinality features.
4. **Direct-AUC Optimization Outperforms Log-Loss:** Directly optimizing the non-smooth Wilcoxon-Mann-Whitney rank statistic via Nelder-Mead simplex search achieved the winning score of **0.94866**.
