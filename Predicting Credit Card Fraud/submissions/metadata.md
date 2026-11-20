# SUBMISSION METADATA & COMPETITION HANDOVER RECORD
## Kaggle Playground Series S6E11 — Predicting Credit Card Fraud

---

## 1. Executive Summary: The Two Preserved Submissions

In accordance with competition rules and project handover requirements, the two highest-performing submissions produced during **Phase 8** have been preserved with verified cryptographic checksums and zero alterations to prediction values.

| Submission File | Original Filename | Kaggle Public ROC-AUC | Local Holdout ROC-AUC | Local Holdout PR-AUC | Meta-OOF ROC-AUC | Status |
|---|---|:---:|:---:|:---:|:---:|:---:|
| [best_submission_1.csv](file:///c:/Code/Predicting%20Credit%20Card%20Fraud/submissions/best_submission_1.csv) | `submission_phase8_cross_phase.csv` | **0.94866** | 0.947517 | **0.528836** | 0.948472 | **BEST (RANK 1)** |
| [best_submission_2.csv](file:///c:/Code/Predicting%20Credit%20Card%20Fraud/submissions/best_submission_2.csv) | `submission_phase8_super_ensemble.csv` | **0.94864** | **0.947520** | 0.528817 | **0.948485** | **SECOND (RANK 2)** |

> [!IMPORTANT]
> **Score Distinction Note:**
> - **Kaggle Public Score:** Evaluated on the Kaggle Public Leaderboard test partition ($N=299,984$ rows).
> - **Local Holdout Score:** Evaluated on the strictly separated 20% local validation partition ($N=139,992$ rows, `models/valid_indices.npy`).
> - **Meta-OOF Score:** Evaluated on out-of-fold cross-validation predictions within the 80% training partition ($N=559,968$ rows, `models/train_indices.npy`).
> - Never mix these quantities or compare them as if they were evaluated on the same data split.

---

## 2. Technical Profile: `best_submission_1.csv` (Rank 1 Best)

### 2.1. File Characteristics
- **Path:** `submissions/best_submission_1.csv`
- **Original Source Path:** `submissions/best/submission_phase8_cross_phase.csv`
- **Cryptographic SHA256:** `8284cc141c5fbbb9b5955d2626f9cf9cef5189ec2fa2e011628f4a9060262e9e`
- **Row Count:** Exactly 299,984 rows (+ 1 header row).
- **Columns:** `id` (integer), `is_fraud` (float64).
- **Prediction Distribution:**
  - Mean: **0.016501** (strictly aligned with ground truth positive rate of 0.016708)
  - Standard Deviation: 0.096324
  - Minimum: 0.000004
  - Median: 0.000842
  - Maximum: 0.999784

### 2.2. Underlying Model Architecture & Generation
- **Source Pipeline Script:** [src/cross_phase_super_ensemble.py](file:///c:/Code/Predicting%20Credit%20Card%20Fraud/src/cross_phase_super_ensemble.py)
- **Architecture:** Convex Direct-AUC Blend of 10 Cross-Phase Models (`Extended_10_Models`).
- **Optimization Strategy:** Nelder-Mead simplex optimization maximizing the Wilcoxon-Mann-Whitney direct surrogate of ROC-AUC subject to non-negative convex constraints ($\sum w_i = 1, w_i \ge 0$).
- **Constituent Weights:**
  $$\hat{y}_{\text{best\_1}} = 0.2821 \cdot \text{XGB}_{\text{d2}} + 0.2348 \cdot \text{CAT}_{\text{d4}} + 0.1376 \cdot \text{P5}_{\text{ens}} + 0.1265 \cdot \text{LGB}_{\text{s999}} + 0.1000 \cdot \text{TE}_{\text{LR}} + 0.0633 \cdot \text{XGB}_{\text{d3}} + 0.0558 \cdot \text{P7}_{\text{ens}}$$
  *(Remaining candidate models received 0.0000 weight).*

### 2.3. Feature Configuration
- Built upon the master 108 static feature matrix (`outputs/phase6/static_108_features.npz`) comprising:
  - 24 raw tabular features cleaned of missing values.
  - Sub-cent decimal decomposition features (`amt_cents`, `hours_since_last_txn_cent`, leading digits).
  - 6-key curated fold-safe Bayesian Target Encoding ($\alpha=50$) calculated inside inner CV folds.
  - Pairwise category risk interactions.

---

## 3. Technical Profile: `best_submission_2.csv` (Rank 2 Best)

### 3.1. File Characteristics
- **Path:** `submissions/best_submission_2.csv`
- **Original Source Path:** `submissions/best/submission_phase8_super_ensemble.csv`
- **Cryptographic SHA256:** `157104dba9c361238123f206fc12e086fb7ae43269b729b073568f03980d7c1d`
- **Row Count:** Exactly 299,984 rows (+ 1 header row).
- **Columns:** `id` (integer), `is_fraud` (float64).
- **Prediction Distribution:**
  - Mean: **0.016507**
  - Standard Deviation: 0.096410
  - Minimum: 0.000005
  - Median: 0.000848
  - Maximum: 0.999692

### 3.2. Underlying Model Architecture & Generation
- **Source Pipeline Script:** [src/ensemble_v4.py](file:///c:/Code/Predicting%20Credit%20Card%20Fraud/src/ensemble_v4.py)
- **Architecture:** Super Stack V4 (`ENS_V4_Super_Stack`) across 8 diverse models combining tree gradient boosting, linear L2 classifiers, and neural tabular MLP representations.
- **Constituent Weights:**
  $$\hat{y}_{\text{best\_2}} = 0.2837 \cdot \text{CAT}_{\text{d4}} + 0.2738 \cdot \text{XGB}_{\text{d2}} + 0.2292 \cdot \text{TE}_{\text{LR}} + 0.1091 \cdot \text{LGB}_{\text{5bag}} + 0.0885 \cdot \text{TE}_{\text{Bayes}} + 0.0157 \cdot \text{LogReg}_{\text{L2}}$$

---

## 4. Key Comparative Differences Between the Two Submissions

| Dimension | `best_submission_1.csv` | `best_submission_2.csv` | Key Analytical Takeaway |
|---|---|---|---|
| **Ensemble Paradigm** | Cross-phase blend of compound ensembles + atomic models | Pure atomic model stacking across 4 algorithmic families | `best_1` leverages historical ensemble stabilization; `best_2` builds directly on atomic model outputs. |
| **Linear Regularization** | 10.00% pure linear target encoding weight | **24.49%** linear weight (`TE_LR_6K` + `LogReg_L2`) | `best_2` relies significantly more on linear smoothing to temper tree step-functions. |
| **LightGBM Component** | Single seed 999 (leaves=3, weight 0.1265) | 5-seed bagged LightGBM (weight 0.1091) | Multi-seed bagging reduced tree variance in `best_2`. |
| **Holdout Performance** | ROC-AUC: 0.947517, PR-AUC: **0.528836** | ROC-AUC: **0.947520**, PR-AUC: 0.528817 | `best_1` is superior on Precision-Recall; `best_2` is marginally higher on Holdout ROC-AUC. |
| **Kaggle Public Score** | **0.94866** (Project Best) | 0.94864 (Project Second) | Strongest verified competition performance on public test partition. |
| **Prediction Correlation** | Pearson $r = 0.9984$, Spearman $\rho = 0.9981$ | Pearson $r = 0.9984$, Spearman $\rho = 0.9981$ | Extremely high alignment confirms mutual robustness with subtle boundary trade-offs. |

---

## 5. Verification & Exact Reproducibility Instructions

Both submissions can be regenerated without full model retraining by running their production scripts:

```bash
# To reproduce best_submission_1.csv (0.94866):
python src/cross_phase_super_ensemble.py

# To reproduce best_submission_2.csv (0.94864):
python src/ensemble_v4.py
```
Both scripts automatically read the constituent prediction arrays stored in `outputs/phase*/checkpoints/`, apply the verified optimal weights, and output identical files with matching SHA256 checksums.
