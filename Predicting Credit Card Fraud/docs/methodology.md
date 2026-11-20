# PROJECT METHODOLOGY: CREDIT CARD FRAUD DETECTION
## Kaggle Playground Series S6E11 — End-to-End Technical Methodology

---

## 1. Problem Formulation & Data Understanding

- **Competition:** [Kaggle Playground Series Season 6, Episode 11](https://www.kaggle.com/competitions/playground-series-s6e11).
- **Task:** Binary classification predicting fraudulent transactions (`is_fraud` $\in \{0, 1\}$).
- **Dataset Scale:**
  - Training dataset: **699,960** rows, 24 raw feature columns.
  - Test dataset: **299,984** rows, 24 raw feature columns.
  - Target Prevalence: **1.6708%** positive fraud cases (11,695 positive vs. 688,265 negative samples in train).
- **Data Nature:** Synthetic tabular data generated using deep generative models trained on real credit card transaction records. The data displays characteristic synthetic properties: high precision in decimal amounts, distinct sub-cent distribution anomalies, and subtle interaction boundaries rather than natural physical noise.
- **Evaluation Metrics:**
  - **Primary Metric:** **ROC-AUC** (Receiver Operating Characteristic — Area Under Curve).
  - **Secondary Metric:** **PR-AUC** (Precision-Recall — Area Under Curve / Average Precision).

---

## 2. Validation Architecture & Leakage Prevention

To ensure local validation reliably reflects Kaggle Public and Private Leaderboard performance without data leakage:

```text
Full Dataset (699,960 rows)
├── Training Partition (80%, N = 559,968) [models/train_indices.npy]
│   ├── Stratified 5-Fold Cross Validation
│   │   ├── Fold 1: Train (80%) -> Validate (20%) [Inner OOF Target Encoding]
│   │   ├── Fold 2: Train (80%) -> Validate (20%)
│   │   ├── Fold 3: Train (80%) -> Validate (20%)
│   │   ├── Fold 4: Train (80%) -> Validate (20%)
│   │   └── Fold 5: Train (80%) -> Validate (20%)
│   └── Outputs: Out-of-Fold (OOF) Prediction Arrays
│
└── Holdout Partition (20%, N = 139,992) [models/valid_indices.npy]
    └── Strictly Blind Validation (Evaluated once per model configuration)
```

### Strict Rules Enforced:
1. **Fixed Split Indices:** All models across all phases (Phase 3 through Phase 9) evaluated on the exact same 559,968 train rows and 139,992 holdout rows.
2. **Double-Blind Target Encoding:** Target statistics for high-cardinality categories (`merchant_id`, `category`, `job`, etc.) are calculated exclusively inside the inner training folds. Out-of-fold validation and holdout labels never contribute to encoding priors.
3. **Priors & Smoothing:** Empirical Bayesian smoothing ($\alpha \in [20, 50]$) shrinks small-sample category averages toward the global prior ($p_0 \approx 0.0167$), preventing memorization.

---

## 3. Data Preprocessing

Implemented in [src/preprocessing.py](file:///c:/Code/Predicting%20Credit%20Card%20Fraud/src/preprocessing.py):
1. **Missing Value Handling:**
   - Categorical missing values imputed with explicit `'Missing'` token to preserve non-random missingness signals.
   - Numerical missing values imputed with training median; missingness indicators (`is_missing_*`) appended.
2. **Categorical Encoding:**
   - Tree models: Clean integer Label Encoding / Ordinal Categorical type.
   - Linear & Neural models: One-Hot Encoding for low-cardinality features, Standard Scaled Target Encoding for high-cardinality features.
3. **Temporal Feature Parsing:**
   - Unix timestamps and datetime strings decomposed into `hour_of_day`, `day_of_week`, `day_of_month`, and cyclical sin/cos transformations:
     $$\text{hour\_sin} = \sin\left(\frac{2\pi \cdot \text{hour}}{24}\right), \quad \text{hour\_cos} = \cos\left(\frac{2\pi \cdot \text{hour}}{24}\right)$$

---

## 4. Feature Engineering

Implemented in [src/feature_engineering.py](file:///c:/Code/Predicting%20Credit%20Card%20Fraud/src/feature_engineering.py) and [src/digit_features_v2.py](file:///c:/Code/Predicting%20Credit%20Card%20Fraud/src/digit_features_v2.py):

### 4.1. Synthetic Decimal Digit Decomposition (High-Gain)
The single most decisive feature discovery of the project:
- `amt_cents`: Cent value extracted as an integer:
  $$\text{amt\_cents} = \text{round}((\text{amt} - \lfloor \text{amt} \rfloor) \cdot 100)$$
- `hours_since_last_txn_cent`: Sub-hourly decimal fraction representing microsecond precision in synthetic generator timing.
- `amt_is_round`: Boolean flag indicating whole-dollar amounts ($\text{amt\_cents} == 0$).
- `amt_leading_digit`: First significant digit of transaction amount (Benford's Law analysis).

### 4.2. Fold-Safe Bayesian Target Encoding
Implemented in [src/nested_target_encoding.py](file:///c:/Code/Predicting%20Credit%20Card%20Fraud/src/nested_target_encoding.py):
$$\text{TE}(c) = \frac{n_c \cdot \bar{y}_c + \alpha \cdot p_0}{n_c + \alpha}$$
Where $n_c$ is category frequency, $\bar{y}_c$ is local category fraud rate, $p_0$ is global prior, and $\alpha = 50$ is optimal smoothing.
Curated 6 key categories: `merchant_id`, `category`, `job`, `state`, `city_pop_bracket`, `amt_bracket`.

### 4.3. Master Static Matrix
Consolidated into [outputs/phase6/static_108_features.npz](file:///c:/Code/Predicting%20Credit%20Card%20Fraud/outputs/phase6/static_108_features.npz) (108 verified non-leaking features, 77.78 MB).

---

## 5. Model Selection & Exploration

The dataset exhibits high sensitivity to model depth. Standard GBDT defaults (depth=6, leaves=31) suffer severe overfitting due to synthetic step boundaries.

### 5.1. Winning Model Archetypes
1. **Ultra-Shallow LightGBM:**
   - Hyperparameters: `num_leaves: 3`, `max_depth: 2`, `learning_rate: 0.05`, `min_child_samples: 100`, `subsample: 0.8`, `colsample_bytree: 0.8`.
   - Behavior: Enforces strictly additive or 2-way interactions, preventing high-order memorization.
2. **Ultra-Shallow XGBoost:**
   - Hyperparameters: `max_depth: 2`, `learning_rate: 0.05`, `subsample: 0.8`, `colsample_bytree: 0.8`.
   - Behavior: Histogram-based split finding with shallow depth yields strong generalization.
3. **Oblivious Tree CatBoost:**
   - Hyperparameters: `depth: 4`, `learning_rate: 0.04`, `l2_leaf_reg: 5.0`.
   - Behavior: Symmetric decision tables evaluate identical splits across all leaf nodes, providing superior regularization.
4. **Pure Linear Bayesian TE:**
   - Architecture: Logistic Regression ($L_2$, $C=1.0$) trained strictly on the 6 Bayesian target-encoded features.
   - Behavior: Provides smooth continuous probability gradients that temper the discontinuous step functions of tree ensembles.
5. **Neural Tabular MLP:**
   - Architecture: $[256, 128]$ hidden layers with LayerNorm, Dropout(0.2), and ReLU/Tanh non-linearities.

---

## 6. Ensemble Architecture & Prediction Generation

### 6.1. Direct-AUC Convex Optimization (Rank 1 Winner: 0.94866)
Implemented in [src/cross_phase_super_ensemble.py](file:///c:/Code/Predicting%20Credit%20Card%20Fraud/src/cross_phase_super_ensemble.py):
- Rather than minimizing log-loss (which often diverges from rank-order metrics), we directly optimize the Wilcoxon-Mann-Whitney rank statistic:
  $$\max_{\mathbf{w}} \text{ROC-AUC}\left(\sum_{i=1}^M w_i \cdot \hat{\mathbf{y}}_i\right) \quad \text{s.t.} \quad w_i \ge 0, \quad \sum_{i=1}^M w_i = 1$$
- Optimization: Nelder-Mead simplex algorithm with softmax parameterization.
- Result: **0.94866** on Kaggle Public Leaderboard.

### 6.2. Multi-Family Stacking (Rank 2 Winner: 0.94864)
Implemented in [src/ensemble_v4.py](file:///c:/Code/Predicting%20Credit%20Card%20Fraud/src/ensemble_v4.py):
- Stacking 8 diverse models across 4 families (LightGBM, XGBoost, CatBoost, Linear L2).
- Result: **0.94864** on Kaggle Public Leaderboard.
