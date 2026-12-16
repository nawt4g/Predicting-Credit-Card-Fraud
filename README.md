# Dự đoán gian lận thẻ tín dụng

Lời giải cho cuộc thi Kaggle Playground Series S6E11, bài toán phân loại giao dịch gian lận. Tập dữ liệu có khoảng 700.000 dòng huấn luyện, 300.000 dòng kiểm tra và tỷ lệ giao dịch gian lận khoảng 1,7%. Chỉ số đánh giá là **ROC-AUC**.

Kết quả của tệp nộp cuối cùng (`submissions/submission_final.csv`): **Private LB 0.94836**, **Public LB 0.95140**.

## Tổng quan phương pháp

Thay vì phụ thuộc vào một mô hình duy nhất, dự án huấn luyện nhiều mô hình trên bốn pipeline, sau đó kết hợp dự đoán theo thứ hạng. Bước hậu xử lý cuối cùng sử dụng các vùng không ghi nhận gian lận trong tập huấn luyện.

### 1. Tập mô hình và kết hợp vòng một

- Nạp 46 mảng dự đoán OOF và test từ `outputs/member_preds_*.npz`. Sau khi loại các mảng dự đoán trùng khớp, còn **33 mô hình khác biệt**:
  - **GBDT:** LightGBM, XGBoost và CatBoost với độ sâu, seed và tập đặc trưng khác nhau.
  - **Mô hình tuyến tính/GLM:** SplineGLM và hồi quy logistic trên đặc trưng mã hóa mục tiêu, đặc trưng tần suất.
  - **GLM-boost:** cây nông học tiếp phần sai lệch còn lại từ mô hình logistic, dùng `init_score` hoặc `base_margin`.
  - **Mạng nơ-ron:** RealMLP và TabM, có embedding tuần hoàn cho các biến số liên tục.
- Chuyển dự đoán thành thứ hạng chuẩn hóa, sau đó dùng thuật toán Caruana hill-climbing trên dự đoán OOF để tìm trọng số kết hợp vòng một.

### 2. Kết hợp vòng hai

Kết hợp dự đoán của vòng một với các dự đoán tổng hợp từ những pipeline trước đó. Hill-climbing trên OOF chọn trọng số cho từng nguồn dự đoán.

### 3. Hậu xử lý vùng không có gian lận

Phân tích tập huấn luyện cho thấy có những vùng đặc trưng không ghi nhận giao dịch gian lận, chủ yếu khi `merchant_risk_score` và `velocity_score` thấp, đồng thời không có các dấu hiệu rủi ro như VPN, giao dịch quốc tế, nhập lại CVV hay tranh chấp trước đó. Các dự đoán test thuộc những vùng này được đưa xuống dưới các dự đoán còn lại, trong khi thứ tự tương đối bên trong từng nhóm được giữ nguyên.

## Tạo đặc trưng

- **Mã hóa mục tiêu (target encoding):** tính bên trong các fold, có làm trơn để hạn chế rò rỉ nhãn.
- **Tách chữ số và thành phần số:** tạo đặc trưng từ phần nguyên, phần thập phân/cent và chữ số đầu của số tiền hoặc điểm rủi ro.
- **Đặc trưng tương tác:** tạo các khóa từ cặp biến ứng viên; dùng kiểm định G-test để chọn tương tác có thông tin bổ sung.
- **Đặc trưng tần suất (KCNT/CNT):** đếm số lần xuất hiện của giá trị trên train và test gộp, không sử dụng nhãn.
- **Embedding cho mạng nơ-ron:** biểu diễn biến liên tục bằng periodic embedding và biến phân loại nhiều giá trị bằng embedding trong RealMLP và TabM.

## Cấu trúc dự án

```text
.
├── data/                        # Dữ liệu Kaggle: train.csv, test.csv, sample_submission.csv
├── notebooks/
│   └── model.ipynb              # Kết hợp dự đoán, hậu xử lý và tạo tệp nộp
├── tools/
│   ├── train_run1.py            # GBDT, SplineGLM, GLM-boost và RealMLP/TabM (10 mô hình)
│   ├── train_run2.py            # GBDT, cây khởi tạo từ GLM và mạng nơ-ron (11 mô hình)
│   ├── train_run3.py            # Target encoding, GLM-boost và mạng nơ-ron (11 mô hình)
│   └── train_run4.py            # Target encoding mở rộng, CatBoost và mạng nơ-ron (14 mô hình)
├── outputs/                     # Cache dự đoán OOF/test dạng .npz
│   ├── member_preds_1.npz
│   ├── member_preds_2.npz
│   ├── member_preds_3.npz
│   └── member_preds_4.npz
├── submissions/
│   └── submission_final.csv     # Tệp dự đoán cuối cùng
├── requirements.txt
└── README.md
```

Thư mục `data/` và `outputs/` được Git bỏ qua. Cần tự cung cấp dữ liệu Kaggle và tạo lại cache dự đoán khi chạy huấn luyện.

## Cài đặt và chạy

Tạo môi trường Python và cài các thư viện:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Đặt `train.csv`, `test.csv` và `sample_submission.csv` vào thư mục `data/`.

### Chỉ kết hợp dự đoán (khoảng 5 phút)

Nếu đã có đủ các cache `outputs/member_preds_1.npz` đến `outputs/member_preds_4.npz`, mở `notebooks/model.ipynb` và chọn **Run All**. Notebook sẽ nạp dự đoán, thực hiện hai vòng kết hợp, hậu xử lý vùng không có gian lận và ghi `submissions/submission_final.csv`.

### Huấn luyện lại từ đầu (khoảng 12–15 giờ trên GPU)

Khi thiếu cache, notebook tự chạy script tương ứng trong `tools/`. Cache đã có sẽ được giữ lại để có thể tiếp tục sau khi quá trình bị gián đoạn. Có thể chạy riêng từng pipeline từ thư mục gốc dự án:

```bash
python tools/train_run1.py   # khoảng 3 giờ
python tools/train_run2.py   # khoảng 3 giờ
python tools/train_run3.py   # khoảng 4 giờ
python tools/train_run4.py   # khoảng 4–5 giờ
```

Các mô hình chỉ được huấn luyện trên `data/train.csv`; không sử dụng dữ liệu ngoài hoặc dự đoán công khai.
