# LESSONS LEARNED & RESEARCH INSIGHTS
## Kaggle Playground Series S6E11 — Predicting Credit Card Fraud

---

## 1. What Worked (High-Leverage Discoveries)

1. **Ultra-Shallow Tree Architectures:**
   - Standard GBDT defaults (`max_depth: 6`, `num_leaves: 31`) severely overfit synthetic tabular datasets. Restricting trees to `num_leaves: 3` (LightGBM), `max_depth: 2` (XGBoost), and `depth: 4` (CatBoost) yielded an immediate **+0.00189 ROC-AUC leap** by preventing high-order memorization of synthetic generator seeds.
2. **Decimal Digit Decomposition:**
   - Synthetic data generation algorithms leave mathematical artifacts in decimal fractions. Extracting `amt_cents` and `hours_since_last_txn_cent` unlocked the single highest-gain predictive signal in the competition (+0.00076 lift).
3. **Double-Blind Nested Bayesian Target Encoding:**
   - Calculating target encodings strictly inside inner CV folds with empirical Bayes smoothing ($\alpha=50$) allowed high-cardinality features (`merchant_id`, `category`, `job`) to contribute massive predictive power without target leakage.
4. **Multi-Family Architectural Diversity:**
   - Ensembling across fundamentally different algorithmic paradigms (oblivious symmetric trees in CatBoost, histogram split-finding in XGBoost, leaf-wise split-finding in LightGBM, linear L2 classifiers, and neural MLPs) consistently outperformed bagging dozens of seeds of a single model type.
5. **Direct-AUC Convex Optimization:**
   - Optimizing the Wilcoxon-Mann-Whitney rank statistic directly via Nelder-Mead simplex search surpassed standard log-loss minimization, producing the winning **0.94866** Kaggle public score.

---

## 2. What Did NOT Work (Negative Results & Dead Ends)

1. **Spline Generalized Additive Models (Spline GLM):**
   - Spline bases assume continuous curvature, which failed on synthetic step boundaries. Standalone AUC reached only 0.9412, and adding Spline GLM diluted tree ensemble performance.
2. **Residual Boosting / Error Correction:**
   - Training secondary models on first-stage residuals produced negligible improvement ($+0.000005$). Residuals were dominated by stealth fraud cases lacking standard channel features rather than learnable systematic patterns.
3. **Arbitrary Category Pair Combinations:**
   - Generating combinatoric pairs (`state_job`, `merchant_category`) increased feature dimensionality by 50+ columns while providing lower lift than the curated 6-key Bayesian target encoding.
4. **Broad Frequency Encoding:**
   - Frequency counts across all categorical columns introduced noise and slightly degraded CV performance ($-0.00003$).
5. **Post-Hoc Probability Calibration:**
   - Isotonic and sigmoid probability calibration distorted ranking in the critical lower-tail probabilities, harming overall ROC-AUC.

---

## 3. Potential Overfitting Risks & Mitigation Strategies

| Overfitting Risk | Severity | Mechanism | Implemented Mitigation |
|---|:---:|---|---|
| **Target Encoding Leakage** | **Critical** | Target stats computed across the full dataset memorize labels into feature columns. | Target encodings are computed strictly inside inner training folds; holdout and test labels never enter encoding lookups. |
| **Public LB Over-Optimization** | **High** | Submitting repeatedly to tune weights to the 30% public test partition causes private test shakeup. | Ensembles are selected strictly based on Local Holdout ROC-AUC / PR-AUC and 1,000-iteration Paired Stratified Bootstrap tests. |
| **Tree Depth Memorization** | **High** | Deep trees capture individual synthetic generator seed boundaries. | Strictly constrained tree depth (`max_depth: 2-4`, `num_leaves: 3-5`). |
| **Probability Scale Distortion** | **Medium** | Combining raw outputs of disparate models distorts probability scale. | Rank averaging and convex constrained blending ($\sum w_i = 1, w_i \ge 0$). |

---

## 4. Current Limitations & Opportunities for Improvement

1. **The "Stealth Domestic Takeover" Blind Spot:**
   - Phase 9 residual analysis revealed that **44.1% of missed fraud cases** (4,144 transactions) have 0 CVV retries, PIN/biometric authentication, and moderate amounts ($0.35 - 0.58$ risk score). Tree models fail here because no hard threshold separates them from legitimate users.
   - *Opportunity:* Build a dedicated secondary classifier focused strictly on low-friction, authorized transaction anomalies.
2. **Neural Representation Integration:**
   - The smooth neural network (`P9_NEURAL_TANH_SMOOTH`) successfully rescued 448 of these hard-fraud cases (10.81%) and achieved low correlation with LightGBM (Spearman 0.9198).
   - *Opportunity:* Optimize a non-linear meta-learner (e.g. multi-layer stacking or neural blender) that leverages neural predictions specifically when tree confidence is ambiguous ($\hat{y} \in [0.01, 0.10]$).
3. **Threshold & Ranking Post-Processing (Phase 10):**
   - Fine-tune percentile-based ranking transforms and examine extreme probability tail behavior before final submission selection.
