# Submission Metadata — Kaggle Playground Series S6E11

**Competition:** Predicting Credit Card Fraud (Playground Series, Season 6 Episode 11)
**Metric:** ROC-AUC | **Task:** Binary classification, ~1.7% fraud rate

---

## Final Submission

| Field | Value |
|---|---|
| File | `submissions/submission_final.csv` |
| Kaggle Public LB | **0.95140** |
| Kaggle Private LB | **0.94836** |
| Rows | 299,984 (+ header) |
| Columns | `id` (int), `is_fraud` (float) |
| Reproduce | `notebooks/model.ipynb` → Run All (~5 min) |

---

## Model Description

Two-stage rank-domain ensemble over self-trained member models, plus a zero-fraud zone floor.

### Member pool (33 unique models after deduplication)

| Family | Members | Notes |
|---|---|---|
| Gradient boosting | LightGBM, XGBoost, CatBoost | Multiple depths/seeds on raw and target-encoded views |
| GLM-boost | 4 variants | Trees learning residuals of logistic models (`init_score` / `base_margin`) |
| Linear/GLM | SplineGLM, logistic on counts | Strong standalone OOF (~0.951) |
| Neural nets | RealMLP, TabM | Periodic numerical embeddings, multi-seed bagging |
| Auxiliary | Frequency/count-feature trees | KCNT/CNT unsupervised signals |

### Blending

- **Stage 1:** Caruana hill-climb over rank-transformed member OOF predictions → member weights (top contributors ≈ 0.42 / 0.17 / 0.08 weights on GLM-boost and GBM members).
- **Stage 2:** Hill-climb over four final scores → `{pipeline_A: 0.333, member_blend: 0.667}`.
- **Zone floor:** four zero-fraud transaction regions identified in training (low merchant-risk × velocity-score surface with clean behavioral flags) are forced below all other test predictions.

### Honest evaluation

- Member OOF ROC-AUC range: 0.9486 – 0.9512
- Stage-1 blend nested OOF: **0.951291**
- Final submission OOF + zone floor: **0.951448**

All blend decisions were made with nested honest cross-validation; zone thresholds were derived only from training data.

## Compliance

- All models trained **exclusively on `data/train.csv`** — no public prediction banks, external kernels, or LLM-generated outputs.
- Member predictions are cached in `outputs/member_preds_*.npz` (gitignored); the notebook consumes them directly.
