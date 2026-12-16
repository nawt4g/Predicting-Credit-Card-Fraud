# Dự đoán gian lận thẻ tín dụng | Credit Card Fraud Prediction

[**Tiếng Việt**](#tieng-viet) · [**English**](#english) · [Cuộc thi Kaggle](https://www.kaggle.com/competitions/playground-series-s6e11)

<a id="tieng-viet"></a>

## 🇻🇳 Tiếng Việt

### Giới thiệu

Dự án xây dựng hệ thống phân loại giao dịch thẻ tín dụng có khả năng phát hiện gian lận cho cuộc thi [Kaggle Playground Series S6E11](https://www.kaggle.com/competitions/playground-series-s6e11). Tập dữ liệu có khoảng 700.000 giao dịch huấn luyện và 300.000 giao dịch kiểm tra, với tỷ lệ gian lận thấp. Vì vậy, dự án đánh giá mô hình bằng **ROC-AUC**, phù hợp với mục tiêu xếp hạng rủi ro.

Kết quả tệp nộp cuối: **Public LB 0.95140 · Private LB 0.94836**.

### Phương pháp

Dự án kết hợp nhiều họ mô hình thay vì phụ thuộc vào một mô hình đơn lẻ:

- **Mô hình cây tăng cường:** LightGBM, XGBoost và CatBoost với nhiều cấu hình và tập đặc trưng.
- **Mô hình tuyến tính:** SplineGLM và hồi quy logistic trên các đặc trưng được mã hóa.
- **GLM-boost:** cây học phần sai lệch còn lại từ mô hình logistic thông qua `init_score` hoặc `base_margin`.
- **Mạng nơ-ron:** RealMLP và TabM, sử dụng embedding phù hợp với dữ liệu dạng bảng.
- **Kết hợp mô hình:** dự đoán được chuyển thành thứ hạng chuẩn hóa; thuật toán Caruana hill-climbing chọn trọng số dựa trên dự đoán OOF.
- **Hậu xử lý:** các giao dịch test thuộc vùng không ghi nhận gian lận trong train được xếp dưới các giao dịch khác, đồng thời giữ thứ tự tương đối trong từng nhóm.

Bốn pipeline tạo ra tối đa 46 mảng dự đoán. Sau khi loại các dự đoán OOF trùng nhau, tập mô hình còn **33 thành phần khác biệt**.

### Tạo đặc trưng

- Mã hóa mục tiêu theo fold và làm trơn để hạn chế rò rỉ nhãn.
- Tạo đặc trưng từ phần nguyên, phần thập phân, chữ số đầu và tần suất xuất hiện.
- Xây dựng đặc trưng tương tác giữa các cặp biến; dùng kiểm định G-test để chọn tương tác có ích.
- Tạo đặc trưng tần suất trên train và test gộp mà không sử dụng nhãn.
- Dùng embedding cho biến số và biến phân loại trong các mạng nơ-ron.

### Cấu trúc dự án

```text
.
├── data/                        # Dữ liệu cuộc thi (không đưa vào Git)
├── notebooks/
│   └── model.ipynb              # Kết hợp dự đoán và tạo tệp nộp
├── tools/
│   ├── train_run1.py            # Pipeline mô hình 1
│   ├── train_run2.py            # Pipeline mô hình 2
│   ├── train_run3.py            # Pipeline mô hình 3
│   └── train_run4.py            # Pipeline mô hình 4
├── outputs/                     # Cache dự đoán OOF/test dạng .npz (không đưa vào Git)
├── submissions/
│   └── submission_final.csv     # Tệp dự đoán cuối cùng
├── requirements.txt
└── README.md
```

### Cài đặt và chạy

Tạo môi trường và cài các thư viện:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Tải `train.csv`, `test.csv` và `sample_submission.csv` từ [cuộc thi Kaggle](https://www.kaggle.com/competitions/playground-series-s6e11), rồi đặt vào thư mục `data/`.

Mở `notebooks/model.ipynb` và chọn **Run All**. Nếu cache `outputs/member_preds_1.npz` đến `outputs/member_preds_4.npz` đã có, notebook chỉ chạy bước kết hợp (khoảng 5 phút). Nếu thiếu cache, notebook tự chạy các pipeline cần thiết; huấn luyện lại toàn bộ dự kiến mất khoảng 12–15 giờ trên GPU.

Có thể chạy riêng từng pipeline từ thư mục gốc:

```bash
python tools/train_run1.py
python tools/train_run2.py
python tools/train_run3.py
python tools/train_run4.py
```

<a id="english"></a>

---

## EN English

### Introduction

This project develops a credit card fraud classification system for the [Kaggle Playground Series S6E11 competition](https://www.kaggle.com/competitions/playground-series-s6e11). The dataset contains roughly 700,000 training transactions and 300,000 test transactions, with a low fraud rate. We use **ROC-AUC** to evaluate how well the models rank transactions by fraud risk.

Final submission score: **Public LB 0.95140 · Private LB 0.94836**.

### Approach

The solution combines several model families rather than relying on a single estimator:

- **Gradient-boosted trees:** LightGBM, XGBoost, and CatBoost with varied configurations and feature sets.
- **Linear models:** SplineGLM and logistic regression over encoded features.
- **GLM-boost:** tree models learn residual signal from logistic models through `init_score` or `base_margin`.
- **Neural networks:** RealMLP and TabM with embeddings suited to tabular data.
- **Ensembling:** predictions are converted to normalized ranks; Caruana hill-climbing selects weights using out-of-fold (OOF) predictions.
- **Post-processing:** test transactions in regions with no observed fraud in the training data are ranked below other transactions, while preserving their relative order within each group.

The four pipelines produce up to 46 prediction arrays. After removing identical OOF predictions, the ensemble contains **33 distinct members**.

### Feature engineering

- Fold-based, smoothed target encoding to reduce label leakage.
- Integer, decimal, leading-digit, and frequency features.
- Pairwise interaction features, filtered with a G-test.
- Frequency features computed over combined train and test data without labels.
- Numerical and categorical embeddings for the neural networks.

### Project structure

```text
.
├── data/                        # Competition data (not tracked by Git)
├── notebooks/
│   └── model.ipynb              # Blending and submission generation
├── tools/
│   ├── train_run1.py            # Model pipeline 1
│   ├── train_run2.py            # Model pipeline 2
│   ├── train_run3.py            # Model pipeline 3
│   └── train_run4.py            # Model pipeline 4
├── outputs/                     # OOF/test prediction caches (.npz; not tracked by Git)
├── submissions/
│   └── submission_final.csv     # Final prediction file
├── requirements.txt
└── README.md
```

### Setup and usage

Create a virtual environment and install the dependencies:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Download `train.csv`, `test.csv`, and `sample_submission.csv` from the [Kaggle competition page](https://www.kaggle.com/competitions/playground-series-s6e11), then place them in `data/`.

Open `notebooks/model.ipynb` and select **Run All**. If the caches `outputs/member_preds_1.npz` through `outputs/member_preds_4.npz` are present, the notebook only runs the blending steps (about 5 minutes). Missing caches are generated by the required training pipelines; a full retrain is estimated to take 12–15 hours on a GPU.

You can also run each pipeline from the repository root:

```bash
python tools/train_run1.py
python tools/train_run2.py
python tools/train_run3.py
python tools/train_run4.py
```

[↑ Lên đầu trang / Back to top](#dự-đoán-gian-lận-thẻ-tín-dụng--credit-card-fraud-prediction)
