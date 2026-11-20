# FEATURE ENGINEERING COMPENDIUM
## Kaggle Playground Series S6E11 — Predicting Credit Card Fraud

---

## 1. Overview & Feature Architecture

Feature engineering provided the single largest leap in leaderboard performance throughout the competition (driving the score from 0.94572 baseline up to 0.94837+ in Phase 5).

The feature matrix is organized into two primary caches:
1. **Master Static 108 Matrix** ([outputs/phase6/static_108_features.npz](file:///c:/Code/Predicting%20Credit%20Card%20Fraud/outputs/phase6/static_108_features.npz), 77.78 MB): Foundational 108 features utilized by Phase 6–8 winning ensembles.
2. **Phase 9 Grammar Feature Matrix** ([outputs/phase9/phase9_best_features.npz](file:///c:/Code/Predicting%20Credit%20Card%20Fraud/outputs/phase9/phase9_best_features.npz), 132.17 MB): Advanced synthetic decimal grammar features providing PR-AUC lift.

---

## 2. Comprehensive Engineered Feature Catalog

### 2.1. Decimal Digit Decomposition Features (High-Gain)
Synthetic data generation processes leave distinct mathematical footprints in decimal fractions that do not appear in human-generated transactions.

| Feature Name | Mathematical Definition / Logic | Motivation | Tested? | Observed Contribution / Lift |
|---|---|---|:---:|---|
| `amt_cents` | $\text{round}((\text{amt} - \lfloor \text{amt} \rfloor) \cdot 100)$ | Captures cent pricing preferences (e.g. .99, .00 vs arbitrary cents). | Yes | **Top 3 feature importance** across all LightGBM models. $\Delta\text{AUC} \approx +0.00045$. |
| `hours_since_last_txn_cent` | $\text{round}((\Delta t - \lfloor \Delta t \rfloor) \cdot 100)$ | Microsecond precision in synthetic generator timer simulation. | Yes | **Top 5 feature importance**. Consistently split in the first 2 tree levels. |
| `amt_is_round` | $\mathbb{I}(\text{amt\_cents} == 0)$ | Fraudulent cash withdrawals often favor exact integer amounts. | Yes | Positive correlation with fraud; solid split regularizer. |
| `amt_leading_digit` | First non-zero digit of transaction amount | Benford's Law anomaly detection on synthetic financial data. | Yes | Important in shallow tree splits (depth=2). |
| `merchant_risk_score_leading1` | $\lfloor \text{merchant\_risk\_score} \cdot 10 \rfloor$ | Risk bucket discretization for synthetic score distributions. | Yes | Improved CatBoost split stability. |

### 2.2. Fold-Safe Bayesian Target Encoding Features
Computed exclusively within training folds using empirical Bayes smoothing ($\alpha=50$):
$$\text{TE}(c) = \frac{n_c \cdot \bar{y}_c + \alpha \cdot p_0}{n_c + \alpha}, \quad p_0 \approx 0.016708$$

| Feature Name | Target Encoding Key | Motivation | Tested? | Observed Contribution / Lift |
|---|---|---|:---:|---|
| `te_merchant_id` | `merchant_id` (High-cardinality) | Merchant fraud risk without label memorization. | Yes | **#1 strongest linear feature** (Permutation importance 0.042). |
| `te_category` | `category` (Merchant category code) | Spending category baseline risk profile. | Yes | Top 10 feature in all tree models. |
| `te_job` | `job` (Cardholder occupation) | Demographics-based fraud propensity. | Yes | High importance in CatBoost. |
| `te_state` | `state` (Cardholder home state) | Regional geographic fraud vulnerability. | Yes | Regularized state-level variance. |
| `te_city_pop_bracket` | Discretized population quintiles | Urban vs rural transaction risk differences. | Yes | Smooth continuous risk curve. |
| `te_amt_bracket` | Discretized transaction amount deciles | Spending tier conditional fraud likelihood. | Yes | Strong interaction partner with `amt_cents`. |

### 2.3. Cyclical Temporal & Velocity Features

| Feature Name | Mathematical Definition / Logic | Motivation | Tested? | Observed Contribution / Lift |
|---|---|---|:---:|---|
| `hour_sin`, `hour_cos` | $\sin(2\pi h / 24), \cos(2\pi h / 24)$ | Models 24-hour circular continuity (23:59 is adjacent to 00:00). | Yes | Essential for linear and neural models. |
| `day_sin`, `day_cos` | $\sin(2\pi d / 7), \cos(2\pi d / 7)$ | Models weekly spending cycles (weekend vs weekday). | Yes | Consistently retained in static 108. |
| `is_night` | $\mathbb{I}(\text{hour} \in [0, 5])$ | Captures high-risk early morning transactions. | Yes | Tree split gain: +0.00010. |
| `amt_to_city_pop_ratio` | $\text{amt} / (\text{city\_pop} + 1)$ | Transaction size relative to local economic scale. | Yes | Useful auxiliary ratio. |
| `amt_by_category_norm` | $(\text{amt} - \mu_{\text{cat}}) / \sigma_{\text{cat}}$ | Z-score of amount within merchant category. | Yes | Top 15 feature in XGBoost. |

### 2.4. Synthetic Decimal Grammar Features (Phase 9)

| Feature Name | Mathematical Definition / Logic | Motivation | Tested? | Observed Contribution / Lift |
|---|---|---|:---:|---|
| `amt_cent_entropy` | Shannon entropy of cent digit pairs | High-entropy vs stereotyped cent distributions. | Yes | Contributed to **+0.000900 PR-AUC lift**. |
| `amt_ends_99` | $\mathbb{I}(\text{amt\_cents} == 99)$ | E-commerce psychological pricing flag. | Yes | Rescued 120 stealth fraud cases. |
| `terminal_digit_mod10` | $\lfloor \text{amt} \rfloor \pmod{10}$ | Sub-dollar integer rounding bias in synthetic data. | Yes | Effective split in shallow LightGBM. |

---

## 3. Feature Importance & Ablation Summary

Ablation testing on 5-Fold Stratified CV established the following hierarchy of predictive power:

```text
[High Impact: Delta AUC > +0.00050]
├── 1. Sub-cent decimal decomposition (amt_cents, hours_since_last_txn_cent)
└── 2. Curated Bayesian Target Encoding (te_merchant_id, te_category)

[Medium Impact: Delta AUC +0.00010 to +0.00050]
├── 3. Category normalized amounts (amt_by_category_norm)
├── 4. Cyclical temporal transforms (hour_sin, hour_cos, is_night)
└── 5. Synthetic decimal grammar (amt_cent_entropy, terminal_digit_mod10)

[Low / Redundant: Delta AUC < +0.00005]
├── 6. Raw frequency encodings (frequency of category names)
├── 7. Arbitrary pairwise interaction strings (state_job, etc.)
└── 8. High-order polynomial features (amt^3, pop^2)
```
