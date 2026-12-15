# Dự đoán Gian lận Thẻ tín dụng (Kaggle Playground S6E11)

[![Kaggle Competition](https://img.shields.io/badge/Kaggle-Playground%20S6E11-blue)](https://www.kaggle.com/competitions/playground-series-s6e11)
[![Metric](https://img.shields.io/badge/Metric-ROC--AUC-orange)]()
[![Private LB](https://img.shields.io/badge/Private%20LB-0.94836-success)]()

<details>
<summary><b>🇬🇧 English</b></summary>

Solution for the Kaggle Playground Series S6E11 binary classification task (~700k train rows, ~300k test rows, ~1.7% fraud rate), evaluated by **ROC-AUC**.

Final submission (`submissions/submission_final.csv`): **Private LB 0.94836** / **Public LB 0.95140**.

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
└── README.md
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

</details>

---

Bài giải cho cuộc thi Kaggle Playground Series S6E11: bài toán phân loại nhị phân phát hiện giao dịch gian lận (~700k dòng train, ~300k dòng test, tỷ lệ fraud khoảng 1.7%), chấm điểm theo **ROC-AUC**.

Kết quả nộp cuối cùng (`submissions/submission_final.csv`): **Private LB 0.94836** / **Public LB 0.95140**.

## Hướng tiếp cận

Thay vì dùng một model đơn lẻ, tụi mình train nhiều họ model khác nhau qua 4 script (`tools/train_run1.py` đến `tools/train_run4.py`), sau đó blend theo thứ hạng (rank) và xử lý thêm hậu kỳ cho các vùng không có fraud.

### 1. Tập model thành phần & Blend vòng 1

- Đọc 46 mảng dự đoán OOF/test từ `outputs/member_preds_*.npz` và loại bỏ các mảng trùng nhau, còn lại **33 model riêng biệt**:
  - GBDT: LightGBM, XGBoost, CatBoost (thay đổi độ sâu, seed và tập feature)
  - Tuyến tính / GLM: SplineGLM và logistic regression trên các feature target-encoded + tần suất
  - GLM-boost: các cây nông học phần dư của model logistic thông qua `init_score` / `base_margin`
  - Neural net: RealMLP và TabM dùng periodic numerical embeddings
- Chuyển dự đoán của từng model sang rank chuẩn hóa rồi chạy Caruana hill-climbing trên OOF để tìm trọng số cho vòng 1.

### 2. Blend vòng 2

Lấy kết quả blend vòng 1 kết hợp với 3 dự đoán tổng hợp khác (một bản ensemble trước đó và hai pipeline mở rộng) bằng hill-climbing lần hai, thu được bộ trọng số `{pipeline_A: 0.333, member_blend: 0.667}`.

### 3. Hậu kỳ cho vùng 0-fraud

Khi phân tích tập train, có một số vùng giao dịch hoàn toàn không xuất hiện fraud (`merchant_risk_score` và `velocity_score` rất thấp, đồng thời không dính cờ rủi ro nào như VPN, giao dịch nước ngoài, nhập sai CVV hay tranh chấp trước đó). Ở bước hậu kỳ, toàn bộ mẫu test rơi vào các vùng này được đẩy xuống thấp hơn phần còn lại nhưng vẫn giữ nguyên thứ tự tương đối bên trong.

## Xử lý đặc trưng (Feature Engineering)

- **Target encoding theo từng giá trị**: tính trong các inner fold kèm smoothing để tránh rò rỉ dữ liệu.
- **Tách chữ số / thành phần số**: tách số tiền và điểm rủi ro thành phần nguyên, phần thập phân/cent và các chữ số đầu trước khi target encode.
- **Cặp feature tương tác**: chọn lọc các cặp cột tiềm năng bằng kiểm định G-test để chỉ giữ lại những tương tác phi tuyến thực sự có ích.
- **Feature đếm tần suất (KCNT / CNT)**: đếm số lần xuất hiện của giá trị trên tập train + test gộp chung (không đụng tới nhãn).
- **Neural embeddings**: dùng periodic embeddings cho biến liên tục và embedding cho biến phân loại nhiều giá trị trong RealMLP và TabM.

## Cấu trúc thư mục

```text
.
├── data/                        # train.csv, test.csv, sample_submission.csv (được gitignore)
├── notebooks/
│   └── model.ipynb              # chạy blend + hậu kỳ (hoặc tự động train lại nếu thiếu cache)
├── tools/
│   ├── train_run1.py            # pipeline 1: GBDT + SplineGLM + GLM-boost + NN (10 model)
│   ├── train_run2.py            # pipeline 2: GBDT + cây khởi tạo từ GLM + NN (11 model)
│   ├── train_run3.py            # pipeline 3: TE stack + GLM-boost + NN (11 model)
│   └── train_run4.py            # pipeline 4: TE stack mở rộng + CatBoost + NN (14 model)
├── outputs/                     # file .npz lưu dự đoán OOF/test (được gitignore)
│   ├── member_preds_1.npz
│   ├── member_preds_2.npz
│   ├── member_preds_3.npz
│   └── member_preds_4.npz
├── submissions/
│   ├── metadata.md              # ghi chú submission và điểm CV/LB
│   └── submission_final.csv     # file nộp cuối cùng (Private LB 0.94836)
├── requirements.txt
└── README.md
```

## Cách chạy

Cài đặt môi trường:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Tải `train.csv`, `test.csv`, `sample_submission.csv` từ Kaggle và bỏ vào thư mục `data/`.

### Cách 1: Chỉ chạy blend (~5 phút)

Nếu đã có sẵn các file `outputs/member_preds_1.npz` đến `member_preds_4.npz`, mở `notebooks/model.ipynb` và chọn **Run All**. Notebook sẽ đọc cache, chạy cả hai vòng blend, áp dụng hậu kỳ vùng 0-fraud và xuất ra `submissions/submission_final.csv`.

### Cách 2: Train lại từ đầu (~12-15 giờ trên GPU)

Nếu thiếu file `member_preds_*.npz` nào, `notebooks/model.ipynb` sẽ tự động gọi script `tools/train_run*.py` tương ứng để tạo lại. Các cache đã có sẵn sẽ được bỏ qua nên nếu bị ngắt giữa chừng vẫn chạy tiếp được. Bạn cũng có thể chạy lẻ từng script từ thư mục gốc:

```bash
python tools/train_run1.py   # ~3 giờ
python tools/train_run2.py   # ~3 giờ
python tools/train_run3.py   # ~4 giờ
python tools/train_run4.py   # ~4-5 giờ
```

Tất cả model đều chỉ train trên `data/train.csv`, không sử dụng dữ liệu ngoài hay file dự đoán công khai.
