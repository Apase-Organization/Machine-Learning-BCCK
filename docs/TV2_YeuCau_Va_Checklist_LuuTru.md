# Learning Radar — Yêu cầu công việc & Checklist lưu trữ cho Thành viên 2

## 1. Nhiệm vụ của Thành viên 2 (theo `Learning_Radar.md`)

- **Vai trò:** Mô hình đa nhiệm (Multi-task Decision Tree & Multi-task Random Forest).
- **Công việc chính:**
  1. Khảo sát và trình bày ngắn 3 phương án: Decision Tree đa nhiệm, hai Random Forest độc lập (TV1), Random Forest đa nhiệm (mô hình chính).
  2. Cài đặt **cây quyết định đa nhiệm** (chia nút bằng tổng có trọng số giữa mức giảm Gini và mức giảm MSE đã chuẩn hóa theo thang đo từ **Train**). Tại mỗi lá lưu đồng thời xác suất trượt (`p_fail`) và điểm trung bình (`pred_score`).
  3. Kiểm thử cây đa nhiệm trên một tập dữ liệu nhỏ (sanity check: kiểm tra chia nút, lá, trường hợp mẫu thuần/nhỏ hơn `min_samples_leaf`, đầu ra đúng miền `[0, 1]` và `[0, 100]`).
  4. Mở rộng thành **Random Forest đa nhiệm** bằng bootstrap và chọn ngẫu nhiên tập con đặc trưng tại mỗi nút; lấy trung bình `p_fail` và `pred_score` từ các cây; áp ngưỡng cảnh báo chọn trên **Validation**.
  5. Thử cấu hình gọn (30 và 60 cây; độ sâu 4 và 8; `min_samples_leaf = 10`; có thể thử điều chỉnh trọng số Gini/MSE trên Validation nếu muốn).
  6. Bàn giao mã nguồn/notebook, cấu hình đã chốt, toàn bộ log thực nghiệm và **tệp dự báo theo cùng ID** cho Thành viên 3.
- **Phần báo cáo & thuyết trình:** Thuật toán đa nhiệm, sơ đồ mô hình, và so sánh cây đa nhiệm với rừng đa nhiệm.

## 2. Có nên copy notebook `.ipynb` của Thành viên 1?

- **Không nên chạy lại toàn bộ tiền xử lý OULAD thô từ đầu.** Nếu copy nguyên code xử lý dữ liệu thô, rất dễ lệch phiên bản hoặc vô tình sửa logic lọc mẫu/tính đặc trưng khiến TV2 và TV1/TV3 không còn so sánh trên cùng dữ liệu.
- **Cách làm khuyến nghị:** Có thể tham khảo bố cục notebook gọn gàng của TV1 để tạo `ML_BCCK/src/notebooks/Thanh_vien_2.ipynb`, nhưng **đọc trực tiếp** `ML_BCCK/data/processed/features_labels.csv` và giữ nguyên cột `split`, `id_assessment`, 6 đặc trưng (`active_days`, `total_clicks`, `clicks_w1`..`clicks_w4`) cùng 2 nhãn (`fail`, `score`). Khi cần đối chiếu với mô hình đối chứng của TV1, đọc thêm `ML_BCCK/evidence/TV1/rf_predictions.csv`.

---

## 3. Checklist đầy đủ những gì cần lưu lại khi huấn luyện

### Nhóm 1. Dữ liệu

| Hạng mục | Nội dung cần lưu cụ thể cho TV2 | Nơi lưu đề xuất |
|---|---|---|
| Nguồn & phiên bản / hash dataset | Đường dẫn đầu vào `data/processed/features_labels.csv` và SHA-256 (hiện tại: `7c06520f925308c6b17e0e20aabe12b92a3ec76cee5d48505695c3dc74a4eda3`); hash đối chiếu `rf_predictions.csv` (`c904df739b9240d521ca604ce6dc653631e05fff4b7a639658539512f40f9936`) | `run_metadata.json` |
| Số mẫu & số feature | Tổng `2.047` mẫu (`Train: 749`, `Validation: 472`, `Test: 826`), `6` feature tương tác tuần 1–4 | `data_summary.json` |
| Phân bố nhãn `fail` | Tỷ lệ lớp `0` / `1` riêng cho Train, Validation, Test (`fail` hiện tại: Train `18,96%`, Val `24,36%`, Test `17,55%`) | `data_summary.json` |
| Phân bố target `score` | `count`, `mean`, `std`, `min`, `25%`, `median`, `75%`, `max` cho Train, Validation, Test | `data_summary.json` |
| Cách chia tập | Chia **theo thời gian** (`2013J` Train, `2014B` Validation, `2014J` Test) — ghi rõ không dùng k-fold ngẫu nhiên và không stratify để tránh rò rỉ tương lai | `data_summary.json` |
| Tiền xử lý | Ghi rõ: không cần encoding (6 feature đều là số), không cần chuẩn hóa cho cây, không có missing value trong `features_labels.csv` (đã điền 0 ở TV1), không dùng SMOTE; **chỉ chuẩn hóa thang đo Gini/MSE bằng dữ liệu Train** (lưu giá trị `gini_scale`, `mse_scale` của từng run/root) | `run_metadata.json` + code |

### Nhóm 2. Cấu hình mô hình

| Hạng mục | Nội dung cần lưu | Nơi lưu đề xuất |
|---|---|---|
| Siêu tham số cây & rừng đa nhiệm | `n_estimators` (1 cho DT; 30, 60 cho RF), `max_depth` (4, 8), `max_features` (vd `sqrt`, `2`, `3`, `all`), `min_samples_split`, `min_samples_leaf` (`10`), `bootstrap` (`True`/`False`), `max_samples` (nếu có), `criterion` (Gini + MSE chuẩn hóa), `class_weight` (nếu dùng, mặc định `None`), `w_clf` và `w_reg` (trọng số hai nhiệm vụ, mặc định `0.5 / 0.5` hoặc `1.0 / 1.0`) | `model_configs.json` / `tuning_results.csv` |
| Seed / `random_state` | Seed chính (`42`) và danh sách multi-seed nếu chạy kiểm tra độ ổn định (vd `[0, 1, 2, 42, 100]`) | `run_metadata.json` |
| Môi trường thực thi | Phiên bản `Python`, `numpy`, `pandas`, `scikit-learn`, `matplotlib`, `joblib` (có thể xuất thêm `pip freeze` ngắn gọn) | `run_metadata.json` / `requirements.txt` |

### Nhóm 3. Quá trình tuning

| Hạng mục | Nội dung cần lưu | Nơi lưu đề xuất |
|---|---|---|
| Phương pháp & không gian tìm kiếm | Grid search trên tập Validation cố định (vì chia theo thời gian 1 đợt Train / 1 đợt Val / 1 đợt Test): liệt kê rõ toàn bộ giá trị `n_estimators`, `max_depth`, `max_features`, `w_clf/w_reg`, tổng số lần thử | `tuning_results.csv` |
| Metric chọn mô hình & ngưỡng | Chọn cấu hình theo **F1 lớp trượt (`fail=1`)** trên Validation; dùng **MAE** phân xử khi F1 tương đương. Ghi rõ ngưỡng cảnh báo tối ưu tìm được trên Validation cho từng cấu hình | `tuning_results.csv` |
| Kết quả đầy đủ mọi cấu hình (tương đương `cv_results_`) | Mỗi dòng là 1 cấu hình: toàn bộ tham số, `threshold`, **Train** metrics, **Validation** metrics (F1, Precision, Recall, ROC-AUC, PR-AUC, MAE, RMSE, R2), **OOB** (nếu tính cho RF), `train_time_sec` | `tuning_results.csv` |
| Ghi chú nếu thử trọng số Gini/MSE | Lưu bảng riêng so sánh các cặp `(w_clf, w_reg)` (ví dụ `0.5/0.5`, `0.7/0.3`, `0.3/0.7`) để chứng minh cải tiến nếu có | `weight_ablation.csv` (tùy chọn) |

### Nhóm 4. Kết quả đánh giá

> Lưu ý: Theo `Learning_Radar.md`, **không gộp F1 và MAE thành một điểm chung**.

| Nhóm chỉ số | Chi tiết cần lưu cho cả DT đa nhiệm và RF đa nhiệm | Nơi lưu đề xuất |
|---|---|---|
| Mốc so sánh (Baseline) | Ghi nhận hoặc nạp từ TV1/TV3 để đối chiếu cùng bảng: Dummy (lớp phổ biến / trung vị Train), hai RF độc lập (`evidence/TV1/rf_predictions.csv`), (tùy chọn: Logistic Regression / Decision Tree sklearn mặc định) | `metrics_summary.csv` |
| Classification (`fail`) | `Accuracy`, `Precision`, `Recall`, `F1` (lớp `fail=1`), `ROC-AUC`, `PR-AUC` (Average Precision — quan trọng khi lệch lớp `~18–24%`), `confusion_matrix` (`[[TN, FP], [FN, TP]]`) | `metrics_summary.csv` + `confusion_matrix_*.csv` |
| Regression (`score`) | `MAE`, `RMSE`, `R2` | `metrics_summary.csv` |
| Train vs Validation / OOB vs Test | Bắt buộc lưu đủ cả 3 tập (**Train**, **Validation**, **OOB** nếu bật cho RF, **Test**) để đánh giá mức độ overfit (ví dụ DT depth 8 so với RF) | `metrics_summary.csv` |
| Mean ± std qua nhiều seed | Chạy cấu hình đã chốt (cả DT nếu có randomness và RF) với ít nhất 5 seed (vd `[0, 1, 2, 42, 100]`), lưu kết quả từng seed và dòng tổng hợp `mean`, `std` cho Val/Test F1, Recall, PR-AUC, MAE, RMSE | `multiseed_results.csv` |
| Dự báo theo ID (bàn giao TV3) | Bắt buộc khớp đúng khóa và thứ tự cột với TV1 để TV3 nối bảng dễ dàng (xem mục 4 bên dưới) | `dt_predictions.csv`, `rf_mt_predictions.csv` |

### Nhóm 5. Phân tích

| Hạng mục | Nội dung cần lưu | Nơi lưu đề xuất |
|---|---|---|
| Feature importance | **Permutation importance** tính trên tập **Validation/Test** (riêng cho nhiệm vụ phân loại `fail` — theo PR-AUC hoặc F1, và riêng cho nhiệm vụ hồi quy `score` — theo MAE). Nếu có thể, vẽ kèm biểu đồ cột so sánh và ghi rõ seed/số lần lặp (`n_repeats`). (Nếu dùng importance mặc định theo impurity thì chỉ tham khảo và nêu rõ hạn chế thiên vị.) | `permutation_importance.csv` + `docs/report/TV2/charts/feature_importance.png` |
| Phân tích lỗi (Error analysis) | Thống kê sai sót trên tập Validation/Test theo từng nhóm cụ thể: nhóm lớp thật (`Pass`/`Distinction` vs `Fail`), nhóm tương tác thấp (vd `total_clicks` dưới phân vị 25% hoặc `active_days == 0`), nhóm học viên điểm cao nhưng vẫn trượt hoặc ngược lại. **Ghi rõ số mẫu `n` của từng nhóm** (không kết luận mạnh nếu nhóm nhỏ) | `error_analysis.csv` + nhận xét trong `docs/report/TV2/` |
| Ngưỡng quyết định | So sánh ngắn gọn ngưỡng mặc định `0.5` với ngưỡng chọn trên Validation (vì tỷ lệ trượt thấp ~19%, ngưỡng `0.5` thường bỏ sót rất nhiều ca trượt). Có thể lưu biểu đồ Precision-Recall curve và F1 theo ngưỡng trên Validation | `threshold_curve_val.csv` + `docs/report/TV2/charts/pr_curve.png` |

### Nhóm 6. Tái lập và triển khai

| Hạng mục | Nội dung cần lưu | Nơi lưu đề xuất |
|---|---|---|
| File mô hình đã huấn luyện | Lưu bằng `joblib.dump(...)` gồm mô hình DT đa nhiệm tốt nhất, mô hình RF đa nhiệm tốt nhất, kèm metadata tiền xử lý/tham số chuẩn hóa (`gini_scale`, `mse_scale`, danh sách `features`, `threshold`, `seed`) | `models/dt_multitask.joblib`, `models/rf_multitask.joblib` |
| Code / phiên bản / commit hash | Nếu dự án dùng Git thì lưu `git rev-parse --short HEAD`; hiện tại thư mục `ML_BCCK/` chưa là repo Git nên lưu **SHA-256 của notebook/script `.py`** + timestamp chạy | `run_metadata.json` |
| Thời gian & dung lượng | `train_time_sec`, `predict_time_ms` (hoặc giây trên Validation + Test, kèm `ms/mẫu`), kích thước tệp `.joblib` tính bằng byte/KB | `run_metadata.json` / `metrics_summary.csv` |

---

## 4. Schema chuẩn của tệp dự báo bàn giao cho Thành viên 3

Để Thành viên 3 nối trực tiếp với `data/processed/features_labels.csv` và `evidence/TV1/rf_predictions.csv`, hai tệp `dt_predictions.csv` và `rf_mt_predictions.csv` phải giữ đúng 8 cột sau (lọc `split` trong `{Validation, Test}`, tổng `1.298` dòng):

```text
code_module,code_presentation,id_student,split,id_assessment,p_fail,pred_fail,pred_score
```

- `p_fail`: xác suất trượt ước lượng trong `[0, 1]`.
- `pred_fail`: nhãn cảnh báo nhị phân `0`/`1`, tính bằng `(p_fail >= threshold_val).astype(int)`.
- `pred_score`: điểm dự báo trong `[0, 100]`.
- Kiểm tra bắt buộc trước khi bàn giao: không có giá trị `NaN`, không trùng khóa `(code_module, code_presentation, id_student)`, khớp đủ `472` dòng Validation và `826` dòng Test.

---

## 5. Cấu trúc thư mục đầu ra đề xuất cho Thành viên 2

Sơ đồ dưới đây ghi lại cấu trúc bàn giao ban đầu. Xem [README](../README.md) để biết vị trí hiện tại của mã nguồn và tài liệu.

```text
ML_BCCK/
├── evidence/
│   └── TV2/
│       ├── Thanh_vien_2.ipynb          (notebook huấn luyện, đã Run All & lưu output)
│       ├── multitask_tree.py           (mã cây & rừng đa nhiệm nếu tách module cho gọn)
│       ├── sanity_check_output.txt     (kết quả test cây đa nhiệm trên tập nhỏ)
│       ├── dt_predictions.csv          (dự báo Validation + Test của DT đa nhiệm)
│       ├── rf_mt_predictions.csv       (dự báo Validation + Test của RF đa nhiệm)
│       ├── tuning_results.csv          (toàn bộ cấu hình + Train/Val/OOB + threshold)
│       ├── metrics_summary.csv         (tổng hợp Train/Val/Test + baseline TV1)
│       ├── multiseed_results.csv       (mean ± std qua nhiều seed)
│       ├── permutation_importance.csv  (độ quan trọng đặc trưng trên Val/Test)
│       ├── error_analysis.csv          (phân tích lỗi theo nhóm + số mẫu)
│       ├── threshold_curve_val.csv     (dữ liệu đường cong Precision/Recall/F1)
│       ├── data_summary.json           (số mẫu, phân bố fail/score, split)
│       ├── run_metadata.json           (hash dataset, hash code, phiên bản thư viện, thời gian, dung lượng)
│       ├── requirements.txt            (phiên bản thư viện chính xác)
│       └── models/
│           ├── dt_multitask.joblib
│           └── rf_multitask.joblib
└── docs/report/
    └── TV2/
        ├── Report_ThanhVien2.md        (báo cáo phần thuật toán, sơ đồ, thực nghiệm TV2)
        ├── Chuong_3_Mo_hinh_trien_khai.md
        ├── architecture/               (sơ đồ Chương 3: DOT, SVG và PNG)
        └── charts/                     (cây đã huấn luyện và biểu đồ thực nghiệm)
```
