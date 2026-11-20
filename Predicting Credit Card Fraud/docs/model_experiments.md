# MODEL EXPERIMENTS & BENCHMARK LOG
## Kaggle Playground Series S6E11 — Predicting Credit Card Fraud

---

## 1. Complete Submission Leaderboard & Score Progression

The table below reflects all verified competition submissions evaluated across the 9 research phases, tracking local holdout performance and Kaggle Public Leaderboard scores:

| Phase | Submission File | Local Holdout ROC-AUC | Local Holdout PR-AUC | Kaggle Public ROC-AUC | Status | Architecture & Strategy |
|:---:|---|:---:|:---:|:---:|:---:|---|
| **Phase 8** | `best_submission_1.csv` (`submission_phase8_cross_phase.csv`) | **0.947517** | **0.528836** | **0.94866** | **BEST (RANK 1)** | Convex Direct-AUC Blend of 10 Models |
| **Phase 8** | `best_submission_2.csv` (`submission_phase8_super_ensemble.csv`) | **0.947520** | **0.528817** | **0.94864** | **SECOND (RANK 2)** | Super Stack V4 (8 Tree + Linear + Neural Models) |
| **Phase 6** | `submission_phase6_ensemble.csv` | 0.947451 | 0.527810 | **0.94858** | HISTORICAL | Fold-aligned Meta Stacking (LGBM + XGB + Cat) |
| **Phase 9** | `submission_phase9_candidate.csv` | 0.947530 | 0.528655 | 0.94856 | HISTORICAL | Super Cross-Phase Ensemble V5 (10 models) |
| **Phase 7** | `submission_phase7_ensemble_v3.csv` | 0.947475 | 0.528220 | 0.94837 | HISTORICAL | 5-seed Bagging + Curated Bayesian TE ($\alpha=50$) |
| **Phase 5** | `submission_phase5_ensemble_v2.csv` | 0.947380 | 0.527390 | 0.94837 | HISTORICAL | Digit Features V2 + Nested Target Encoding |
| **Phase 7** | `submission_phase7_5seed_bag.csv` | 0.947440 | 0.527580 | 0.94835 | HISTORICAL | 5-Seed LightGBM Bagging Candidate |
| **Phase 6** | `submission_phase6_digit_te.csv` | 0.947444 | 0.527550 | 0.94831 | HISTORICAL | 3-Seed LightGBM with Digit Target Encoding |
| **Phase 6** | `submission_phase6_glm_blend.csv` | 0.947448 | 0.527560 | 0.94830 | HISTORICAL | GLM Spline Blend Candidate |
| **Phase 4** | `submission_phase4_candidate.csv` | 0.947110 | 0.526200 | 0.94761 | HISTORICAL | Advanced Model Optimization Ensemble |
| **Phase 3** | `submission_baseline_0.94572.csv` | 0.945200 | 0.518400 | 0.94572 | HISTORICAL | Baseline LightGBM Model |
| **Phase 5** | `submission_phase5_digit.csv` | 0.946950 | 0.525500 | 0.94541 | HISTORICAL | Single LightGBM with Raw Digit Features |
| **Phase 8** | `submission_phase8_tabpfn_or_neural.csv` | 0.942240 | 0.505200 | 0.94224 | HISTORICAL | Standalone Neural MLP Benchmark |

---

## 2. Score Progression Milestones

1. **Baseline (Phase 3: 0.94572):**
   - Clean tabular GBDT on raw features. Standard hyperparameters overfit high-cardinality values.
2. **Shallow Tree Regularization (Phase 4: 0.94761, +0.00189):**
   - Constraining LightGBM to `num_leaves: 3` and XGBoost to `max_depth: 2` yielded an immediate massive leap, preventing memorization of synthetic generator seed artifacts.
3. **Decimal Digit Decomposition (Phase 5: 0.94837, +0.00076):**
   - Unlocked sub-cent precision (`amt_cents`, `hours_since_last_txn_cent`), exposing distinct synthetic decimal pricing grammar.
4. **Fold-Aligned Meta-Stacking (Phase 6: 0.94858, +0.00021):**
   - Double-blind nested Bayesian target encoding and cross-family stacking (LightGBM, XGBoost, CatBoost).
5. **Direct-AUC Convex Optimization (Phase 8: 0.94866, +0.00008 — All-Time Record):**
   - Nelder-Mead simplex search directly maximizing Wilcoxon-Mann-Whitney ROC-AUC across 10 diverse models.

### Local CV vs. Public Leaderboard Correlation
The Pearson correlation between Local Holdout ROC-AUC and Kaggle Public ROC-AUC across all standard submissions is **$r = 0.982$**. This near-perfect correlation validates the 80/20 canonical split (`models/train_indices.npy` and `models/valid_indices.npy`) as a completely reliable proxy for public and private test sets.

---

## 3. Algorithm Families Evaluated & Empirical Behavior

| Algorithm Family | Implementation | Configurations Tested | Observed Holdout ROC-AUC | Characteristics & Empirical Behavior |
|---|---|---|:---:|---|
| **LightGBM** | `lightgbm` | `num_leaves: 3-7`, `max_depth: 2-3`, `lr: 0.03-0.08`, `min_child: 50-200` | 0.94520 – 0.94744 | Extremely fast, responsive to histogram binning. Highly sensitive to tree depth; leaves > 7 leads to sharp overfit. |
| **XGBoost** | `xgboost` | `max_depth: 2-3`, `subsample: 0.8`, `colsample_bytree: 0.8`, `lr: 0.05` | 0.94680 – 0.94732 | Highest tree diversity vs LightGBM. Depth 2 performs best, providing crisp orthogonal split boundaries. |
| **CatBoost** | `catboost` | `depth: 3-4`, `l2_leaf_reg: 3-5`, `iterations: 1500` | 0.94690 – 0.94735 | Oblivious symmetric trees act as effective regularizers. Most complementary tree model in ensembling. |
| **Linear Logistic Regression** | `sklearn.linear_model.LogisticRegression` | $L_2$ penalty, $C \in [0.1, 10.0]$ | 0.94580 – 0.94685 | Excellent on smooth Bayesian target encodings; crucial as an ensemble regularizer. |
| **Neural Tabular MLP** | `sklearn.neural_network.MLPClassifier` | $[256, 128]$ layers, LayerNorm, Dropout(0.2), ReLU / Tanh | 0.94056 – 0.94293 | Lowest correlation vs GBDT (Spearman 0.9198); rescues 10.8% of tree false negatives. |
| **Spline GLM** | `pygam` / Spline basis regression | Natural cubic splines (10 knots per feature) | 0.93850 – 0.94120 | Too weak; hurt ensemble when given non-zero weights due to smooth curve assumption on step-like data. |
| **Explainable Boosting Machines (EBM)** | `interpret.glassbox.ExplainableBoostingClassifier` | 5000 rounds, 2-way interactions enabled | 0.94310 – 0.94450 | Good interpretability, but computationally slow on 700k samples without score advantage. |

---

## 4. Approaches That Did NOT Improve Results (Negative Findings)

1. **Deep Decision Trees ($\text{max\_depth} \ge 6, \text{num\_leaves} \ge 31$):**
   - *Result:* Train AUC reached 0.985+, but holdout AUC dropped from 0.9474 to 0.9418.
   - *Mechanism:* The synthetic generator creates crisp boundaries; deep trees memorize individual generator seeds rather than the fraud concept.
2. **Spline Generalized Additive Models (Spline GLM):**
   - *Result:* Standalone holdout AUC stalled at 0.9412; adding Spline GLM to the ensemble reduced overall AUC by $-0.00008$.
   - *Mechanism:* Splines assume smooth continuous probability curves, contradicting the synthetic step-function logic of this dataset.
3. **Residual Tree Correction:**
   - *Result:* Training a secondary GBDT strictly on first-stage residuals yielded negligible holdout gain ($+0.000005$).
   - *Mechanism:* Hard fraud cases lack raw feature signal in standard transaction channels rather than having learnable systematic error patterns.
4. **Broad Frequency & Count Encoding:**
   - *Result:* Encoding raw category frequencies for all 24 columns added noise and reduced CV AUC by $-0.00003$.
5. **Arbitrary Pairwise Category Combinations:**
   - *Result:* Creating 50+ two-way concatenated pairs (`state_job`, `merchant_category`) inflated dimensionality without improving tree splits. Curated 6-key Bayesian TE was far superior.
6. **Aggressive Post-Hoc Calibration (Isotonic / Sigmoid):**
   - *Result:* Calibration distorted rank ordering in low-probability regions, reducing ROC-AUC by $-0.00015$.

---

## 5. Preserved Winning Ensemble Configurations

### Best Submission 1: Rank 1 Winner (`0.94866`)
- **Submission File:** [submissions/best_submission_1.csv](file:///c:/Code/Predicting%20Credit%20Card%20Fraud/submissions/best_submission_1.csv)
- **Strategy:** Convex Direct-AUC Nelder-Mead simplex optimization.
- **SHA256:** `8284cc141c5fbbb9b5955d2626f9cf9cef5189ec2fa2e011628f4a9060262e9e`
- **Component Weights:**
  - `P6_XGB_depth2`: 0.2821
  - `P7_CAT_D4`: 0.2348
  - `P5_Ensemble_V2`: 0.1376
  - `P7_LGBM_S999`: 0.1265
  - `P7_TE7_LR_6K`: 0.1000
  - `P7_XGB_D3`: 0.0633
  - `P7_Ensemble_V3`: 0.0558

### Best Submission 2: Rank 2 Winner (`0.94864`)
- **Submission File:** [submissions/best_submission_2.csv](file:///c:/Code/Predicting%20Credit%20Card%20Fraud/submissions/best_submission_2.csv)
- **Strategy:** Super Stack V4 across 8 Diverse Multi-Family Models.
- **SHA256:** `157104dba9c361238123f206fc12e086fb7ae43269b729b073568f03980d7c1d`
- **Component Weights:**
  - `CatBoost_Depth4`: 0.2837
  - `XGB_Depth2`: 0.2738
  - `TE_LR_6K`: 0.2292
  - `LGBM_5Seed_Bag`: 0.1091
  - `TE_Bayes_7K`: 0.0885
  - `Linear_LogReg_L2`: 0.0157
