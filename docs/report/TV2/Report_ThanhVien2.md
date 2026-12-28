# Learning Radar — Báo cáo thành viên 2

Bản nội dung để ghép vào báo cáo cuối kỳ: [Chương 3 — Mô hình triển khai](Chuong_3_Mo_hinh_trien_khai.md).

## 1. Mục tiêu và khảo sát ba phương án

Thành viên 2 phụ trách cài đặt **mô hình đa nhiệm** dùng chung một cấu trúc cây để dự báo đồng thời:

- **Xác suất trượt cuối môn** (`p_fail` trong `[0, 1]`) và nhãn cảnh báo (`pred_fail`).
- **Điểm bài đánh giá mục tiêu** (`pred_score` trong `[0, 100]`, hạn nộp ngày 33).

Toàn bộ thực nghiệm dùng trực tiếp bảng dữ liệu bàn giao từ Thành viên 1 (`data/processed/features_labels.csv`, SHA-256 `7c06520f...a4eda3`), giữ nguyên cách chia theo thời gian (`2013J` Train: 749, `2014B` Validation: 472, `2014J` Test: 826) và 6 đặc trưng tương tác tuần 1–4.

| Phương án | Cách hoạt động | Ưu / nhược điểm | Vai trò |
|---|---|---|---|
| Decision Tree đa nhiệm | Một cây chia nút theo tổng Gini + MSE chuẩn hóa; mỗi lá trả `p_fail` và `pred_score`. | Dễ vẽ và giải thích, nhưng phương sai cao và dễ quá khớp khi tăng độ sâu. | Mốc đối chiếu đơn cây |
| Hai Random Forest độc lập (TV1) | Hai rừng `scikit-learn` huấn luyện riêng cho `fail` và `score`. | Tối ưu riêng cho từng nhiệm vụ nhưng không dùng chung cấu trúc cây. | Đối chứng chính từ TV1 |
| Random Forest đa nhiệm | Tập hợp nhiều cây đa nhiệm huấn luyện trên mẫu bootstrap, chọn ngẫu nhiên tập con đặc trưng tại mỗi nút. | Ổn định hơn một cây đơn, giữ một mô hình chung cho cả hai đầu ra. | **Mô hình chính (TV2)** |

## 2. Thiết kế thuật toán và kiểm thử đơn vị

### 2.1. Tiêu chí chia nút đa nhiệm

Tại mỗi nút, thuật toán chọn đặc trưng `j` và ngưỡng `t` tối đa hóa tổng có trọng số giữa mức giảm Gini (nhiệm vụ phân loại) và mức giảm MSE (nhiệm vụ hồi quy), đã chuẩn hóa bằng thang đo tính **chỉ trên tập Train**:

- `gini_scale = 2 × p_train × (1 - p_train) = 0,3073`
- `mse_scale = Var(score_train) = 164,1146`
- `score_split = w_clf × (Gini_gain / gini_scale) + w_reg × (MSE_gain / mse_scale)`

Mặc định hai nhiệm vụ có trọng số bằng nhau (`w_clf = 0,5`, `w_reg = 0,5`). Tại mỗi lá, mô hình lưu `p_fail` là tỷ lệ trượt trong lá và `pred_score` là điểm trung bình trong lá (giới hạn về `[0, 100]`).

### 2.2. Mở rộng thành Random Forest đa nhiệm

- Huấn luyện `n_estimators` cây trên các mẫu bootstrap (`bootstrap = True`).
- Ở mỗi nút, chọn ngẫu nhiên `max_features` đặc trưng (`sqrt` = 2 hoặc `3` trên 6 đặc trưng).
- Dùng chung `gini_scale` và `mse_scale` từ tập Train gốc cho mọi cây.
- Tính đồng thời dự báo **Out-Of-Bag (OOB)** trên các mẫu không nằm trong bootstrap để theo dõi mức độ quá khớp ngay trên Train.

### 2.3. Kiểm thử trên dữ liệu nhỏ (Sanity Check)

Trong `src/multitask_tree.py` (chạy lại bằng `python src/multitask_tree.py`), cây và rừng đa nhiệm đạt độ chính xác phân loại `1,000` trên tập dữ liệu giả 100 mẫu có biên `x1 < 40`, cắt đúng tại `x1_clicks <= 39,51`, rồi tiếp tục tách theo MSE ở các nút thuần phân loại để dự báo điểm (DT MAE `3,06`; RF MAE `4,84`, OOB MAE `5,57`). Các kiểm tra biên đầu ra `[0, 1]`, `[0, 100]` và điều kiện dừng `min_samples_leaf` đều vượt qua.

![Hình 1. Minh họa cấu trúc Decision Tree đa nhiệm (3 tầng đầu, dữ liệu Train)](charts/tree_diagram.png)

## 3. Quá trình tuning trên tập Validation

Tổng cộng **20 cấu hình** được đánh giá (12 cấu hình `DT_multitask`, 8 cấu hình `RF_multitask`) bằng grid search trên tập Validation cố định (không dùng k-fold ngẫu nhiên để tránh rò rỉ thời gian). Cấu hình được chọn theo **F1 lớp trượt giảm dần**, phân xử hòa bằng **MAE tăng dần**.

| Mô hình | Cấu hình thắng (Validation) | Ngưỡng `p_fail` | Train F1 | OOB F1 | Val F1 | Val PR-AUC | Train MAE | OOB MAE | Val MAE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DT đa nhiệm | depth `3`, `w=(0.5, 0.5)`, leaf `10` | 0,1985 | 0,439 | — | 0,489 | 0,421 | 8,51 | — | 9,20 |
| RF đa nhiệm | `30` cây, depth `4`, `max_features=3`, leaf `10` | 0,2302 | 0,529 | 0,430 | **0,491** | 0,436 | 8,30 | 8,85 | **9,12** |

Nhận xét từ bảng `tuning/tuning_results.csv`:

- Khi tăng độ sâu `DT_multitask` từ `3` lên `8`, Train R² tăng từ `0,203` lên `0,329` nhưng Validation R² tụt xuống `-0,049` và Validation MAE tăng lên `9,78` — dấu hiệu quá khớp rõ rệt ở cây đơn sâu.
- Với `RF_multitask`, các cấu hình depth `4` ổn định hơn depth `8` (Val F1 `0,491` vs `0,479`, Val MAE `9,12` vs `9,18–9,27`, OOB gần Validation hơn).

## 4. Kết quả trên tập Test và so sánh bốn phương án

| Mô hình | Ngưỡng | F1 | Recall | Precision | PR-AUC | ROC-AUC | MAE | RMSE | R² |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dummy baseline (lớp phổ biến / trung vị Train) | 0,500 | 0,000 | 0,0% | 0,0% | 0,176 | 0,500 | **8,33** | 11,36 | -0,001 |
| RF độc lập (TV1) | 0,219 | **0,388** | **61,4%** | **28,3%** | **0,329** | **0,675** | 8,99 | 11,25 | 0,017 |
| DT đa nhiệm (TV2) | 0,198 | 0,336 | 63,4% | 22,9% | 0,290 | 0,650 | 9,05 | 11,33 | 0,003 |
| **RF đa nhiệm (TV2)** | **0,230** | 0,373 | 55,2% | 28,2% | 0,295 | 0,664 | 8,97 | **11,15** | **0,035** |
| RF đa nhiệm (ngưỡng mặc định 0,50) | 0,500 | 0,095 | 5,5% | 33,3% | 0,295 | 0,664 | 8,97 | 11,15 | 0,035 |

**Ma trận nhầm lẫn trên Test — RF đa nhiệm (ngưỡng `0,2302`)**

| Kết quả thực tế | Dự báo qua môn | Dự báo trượt môn | Tổng |
|---|---:|---:|---:|
| Qua môn | 477 | 204 | 681 |
| Trượt môn | 65 | 80 | 145 |
| **Tổng** | **542** | **284** | **826** |

**Những phát hiện chính:**

1. **RF đa nhiệm vượt trội so với DT đa nhiệm** trên cả hai nhiệm vụ (Test F1 `+0,037`, PR-AUC `+0,005`, ROC-AUC `+0,014`, MAE `-0,081`, RMSE `-0,183`, R² từ `0,003` lên `0,035`).
2. **So với hai RF độc lập (TV1):** RF đa nhiệm **tốt hơn nhẹ về hồi quy** (MAE `8,97` vs `8,99`, RMSE `11,15` vs `11,25`, R² `0,035` vs `0,017`), trong khi hai RF độc lập **nhỉnh hơn về phân loại** (F1 `0,388` vs `0,373`, PR-AUC `0,329` vs `0,295`). Điều này cho thấy việc dùng chung cấu trúc cây tạo sự đánh đổi nhẹ giữa hai mục tiêu nhưng vẫn giữ hiệu năng rất gần hai rừng riêng chỉ với một mô hình duy nhất.
3. **Về mốc Dummy hồi quy:** Dự báo hằng số trung vị Train (`88` điểm) đạt MAE thấp hơn (`8,33`) do phân bố điểm lệch phải quanh `88–91`, nhưng RMSE cao hơn (`11,36`) và R² âm (`-0,001`). Do đó cần báo cáo đồng thời MAE, RMSE và R² thay vì chỉ nhìn riêng MAE.
4. **Độ ổn định qua 5 seed (`[0, 1, 2, 42, 100]`):** RF đa nhiệm đạt Test F1 = **`0,3712 ± 0,0038`**, Recall = `0,5531 ± 0,0685`, PR-AUC = `0,2972 ± 0,0090`, MAE = **`8,9606 ± 0,0508`**, RMSE = `11,1301 ± 0,0697`.
5. **Thử nghiệm trọng số Gini/MSE (`diagnostics/weight_ablation.csv`):** Thay đổi `(w_clf, w_reg)` từ `(1,0; 0,0)` đến `(0,0; 1,0)` chỉ làm Test F1 dao động trong `0,368–0,380` và MAE trong `8,92–8,97`, cho thấy với 6 đặc trưng tương tác hiện tại hai nhiệm vụ có hướng chia nút tương đối đồng nhất.

## 5. Phân tích đặc trưng, ngưỡng cảnh báo và lỗi

![Hình 2. Permutation Importance trên tập Validation của RF đa nhiệm](charts/feature_importance.png)

- **Feature importance (hoán vị 25 lần trên Validation):** `total_clicks` là đặc trưng quan trọng nhất cho cả phân loại (`PR-AUC` giảm `0,081 ± 0,020`) lẫn hồi quy (`MAE` tăng `0,79 ± 0,13` điểm). Theo sau là `clicks_w4` và `active_days` / `clicks_w3`.

![Hình 3. Đường cong Precision-Recall và lựa chọn ngưỡng trên Validation](charts/pr_curve.png)

- **Ngưỡng cảnh báo:** Do tỷ lệ trượt chỉ `17,6–24,4%`, ngưỡng mặc định `0,50` chỉ bắt được `8 / 145` ca trượt (Recall `5,5%`). Chọn ngưỡng trên Validation (`0,230`) nâng Recall lên `55,2%` (`80 / 145`) và F1 lên `0,373`.
- **Phân tích lỗi trên Test (`diagnostics/error_analysis.csv`):**
  - Nhóm ít tương tác (`total_clicks <= 219`, `n = 256`): tỷ lệ trượt thực tế `30,1%`, mô hình cảnh báo `79,7%` (tỷ lệ dương tính giả trong nhóm cao `52,7%`, MAE `12,11`).
  - Nhóm tương tác cao hơn (`total_clicks > 219`, `n = 570`): tỷ lệ trượt `11,9%`, độ chính xác `77,9%`, MAE `7,56`.
  - Nhóm không hoạt động (`active_days == 0`, `n = 9`): cỡ mẫu rất nhỏ nên không kết luận mạnh; cả 9 đều bị cảnh báo trượt (thực tế `4/9` trượt, MAE `14,05`).
  - Nhóm điểm thấp (`score < 60`, `n = 27`): mô hình dự báo trung bình `75,9` so với thực tế `50,6` (MAE `25,34`) — hiện tượng hồi quy về trung bình ở phần đuôi dữ liệu ít mẫu.

## 6. Tái lập, thời gian chạy và bàn giao cho Thành viên 3

Môi trường thực thi: Python `3.12.14`, NumPy `2.5.5`, pandas `3.1.1`, scikit-learn `1.9.1`, Matplotlib `3.11.2`, joblib `1.6.0`.

- **Thời gian & dung lượng:**
  - `DT_multitask`: huấn luyện `0,004 s`, dung lượng `dt_multitask.joblib` = `2,9 KB`.
  - `RF_multitask`: huấn luyện `0,119 s`, dự báo Val+Test `0,030 s` (`0,023 ms/mẫu`), dung lượng `rf_multitask.joblib` = `107,2 KB`.
- **Tệp bàn giao chính trong `ML_BCCK/evidence/TV2/`:**
  - `multitask_tree.py`, `run_tv2.py`, `Thanh_vien_2.ipynb` (đã chạy hết và lưu output).
  - `predictions/dt_predictions.csv`, `predictions/rf_mt_predictions.csv` (đúng schema 8 cột khớp `TV1/rf_predictions.csv`: `472` dòng Validation + `826` dòng Test = `1.298` dòng).
  - `tuning/tuning_results.csv`, `diagnostics/weight_ablation.csv`, `metrics/metrics_summary.csv`, `diagnostics/multiseed_results.csv`, `diagnostics/permutation_importance.csv`, `diagnostics/error_analysis.csv`, `diagnostics/threshold_curve_val.csv`.
  - `metadata/data_summary.json`, `metadata/run_metadata.json`. Xem `requirements.txt` ở gốc dự án.
  - `models/dt_multitask.joblib`, `models/rf_multitask.joblib` (kèm `features`, `threshold`, `gini_scale`, `mse_scale`, `params`).


## 7. Kết quả tối ưu Round 2 và các thử nghiệm mở rộng

Toàn bộ kết quả Round 1 được giữ nguyên. Round 2 mở rộng tìm kiếm lên **171 cấu hình** `RF_multitask` (vẫn trên đúng 6 đặc trưng gốc để so sánh công bằng với TV1, **mọi lựa chọn chốt hoàn toàn trên Validation `2014B`**). Kịch bản chạy: `src/optimize_tv2.py`.

![Hình 4. So sánh trước và sau tối ưu Round 2 trên 6 đặc trưng gốc](charts/optimization_comparison.png)

### 7.1. So sánh Round 1, Round 2 và TV1 (6 đặc trưng gốc)

| Mô hình | Val F1 | Val PR-AUC | Val MAE | Test F1 | Test Recall | Test PR-AUC | Test ROC-AUC | Test MAE | Test RMSE | Test R² |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RF độc lập (TV1) | 0,484 | 0,452 | 9,17 | **0,388** | 61,4% | **0,329** | **0,675** | 8,99 | 11,25 | 0,017 |
| RF đa nhiệm v1 (`30`, d4, leaf10, mf3) | **0,491** | 0,436 | **9,12** | 0,373 | 55,2% | 0,295 | 0,664 | 8,97 | 11,15 | 0,035 |
| RF đa nhiệm v2 — chọn Val F1 (`60`, d4, leaf10, mf3) | 0,490 | 0,447 | 9,12 | 0,368 | **62,8%** | 0,309 | 0,668 | **8,94** | 11,12 | 0,040 |
| RF đa nhiệm v2 — chọn Val PR-AUC (`100`, d4, leaf15, mf3) | 0,478 | **0,464** | 9,14 | 0,369 | 53,8% | 0,306 | 0,669 | 8,97 | **11,05** | **0,052** |

### 7.2. Độ ổn định qua 5 seed (`[0, 1, 2, 42, 100]`) của cấu hình v2

| Phiên bản | Test F1 (Val raw thr) | Test F1 (Val smooth thr) | Test F1 (OOB thr) | Test PR-AUC | Test MAE | Test RMSE |
|---|---:|---:|---:|---:|---:|---:|
| v1 (`30` cây) | `0,3712 ± 0,0038` | — | — | `0,2972 ± 0,0090` | `8,9606 ± 0,0508` | `11,1301 ± 0,0697` |
| **v2 (`60` cây)** | **`0,3761 ± 0,0052`** | `0,3755 ± 0,0064` | **`0,3769 ± 0,0052`** | **`0,3056 ± 0,0048`** | **`8,9465 ± 0,0529`** | **`11,1076 ± 0,0577`** |

Tăng từ 30 lên 60 cây giúp **giảm gần một nửa độ lệch chuẩn của PR-AUC** (từ `0,0090` xuống `0,0048`) và cải thiện đồng thời trung bình Test F1, PR-AUC, MAE và RMSE. Dùng ngưỡng từ OOB trên Train cũng cho F1 ổn định tương đương ngưỡng trên Validation.

### 7.3. Thử nghiệm đặc trưng dẫn xuất (tách riêng khỏi so sánh công bằng với TV1)

Lưu ý: ở bảng ablation này, `max_features = max(2, int(sqrt(n_features)))` (với 6 đặc trưng thì `max_features = 2`).

| Bộ đặc trưng | Số feature | Val F1 | Val PR-AUC | Val MAE | Test F1 | Test PR-AUC | Test MAE | Test R² |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 6 đặc trưng gốc (TV1, `mf=2`) | 6 | 0,476 | 0,442 | 9,17 | **0,384** | 0,315 | 8,90 | 0,060 |
| 6 gốc + `clicks_per_active_day` | 7 | 0,470 | **0,457** | 9,12 | 0,373 | **0,341** | 8,93 | 0,054 |
| 6 gốc + `late_minus_early` + `w4_share` | 8 | **0,491** | 0,448 | 9,09 | 0,356 | 0,329 | **8,90** | 0,059 |
| 6 gốc + `weekly_std` + `zero_weeks` | 8 | 0,490 | 0,449 | 9,08 | 0,370 | 0,329 | 8,91 | **0,063** |
| 6 gốc + cả 7 đặc trưng dẫn xuất | 13 | 0,480 | 0,439 | **9,06** | 0,365 | 0,326 | 8,94 | 0,042 |

Đặc biệt, riêng `clicks_per_active_day` giúp đẩy Test PR-AUC lên **`0,341`** (cao hơn cả mô hình TV1 `0,329`). Tuy nhiên, để giữ so sánh công bằng trên đúng 6 đặc trưng chung của nhóm, kết quả này chỉ dùng để đề xuất hướng cải tiến tiếp theo.

### 7.4. Kiểm tra hiệu chỉnh xác suất (Platt Scaling trên Validation)

| Biến thể | Ngưỡng | Test Brier | Test Log-loss | Test ROC-AUC | Test PR-AUC | Test F1 |
|---|---:|---:|---:|---:|---:|---:|
| RF v2 gốc (chưa hiệu chỉnh) | 0,190 | **0,1397** | **0,4470** | 0,6677 | 0,3089 | 0,3684 |
| RF v2 + Platt (fit trên Validation) | 0,209 | 0,1424 | 0,4528 | 0,6677 | 0,3089 | 0,3684 |

Hiệu chỉnh Platt trên Validation (`2014B`) làm Brier và Log-loss trên Test (`2014J`) xấu hơn nhẹ do tỷ lệ trượt giữa hai đợt lệch nhau (`24,4%` ở Validation so với `17,6%` ở Test). Vì vậy giữ nguyên xác suất gốc của `RF_multitask_v2` và tiếp tục ghi chú rõ rằng xác suất chưa được hiệu chỉnh toàn diện qua nhiều đợt.

### 7.5. Tệp bổ sung Round 2 trong `ML_BCCK/evidence/TV2/`

- `optimize_tv2.py`
- `tuning/tuning_round2_results.csv` (toàn bộ `171` cấu hình)
- `diagnostics/multiseed_round2_results.csv` (5 seed, so sánh 3 cách chọn ngưỡng)
- `diagnostics/feature_ablation_results.csv`, `diagnostics/calibration_check.csv`
- `metrics/optimization_comparison.csv`, `metadata/optimization_round2_metadata.json`
- `predictions/rf_mt_v2_predictions.csv`, `models/rf_multitask_v2.joblib`
- Biểu đồ: `ML_BCCK/docs/report/TV2/charts/optimization_comparison.png`


## 8. Kết quả tối ưu Round 3 (Track A: 6 đặc trưng gốc | Track B: mở rộng ≤ tuần 4)

Round 3 chạy tổng cộng **280 cấu hình** (`112` cấu hình Track A + `168` cấu hình Track B), giữ nguyên toàn bộ kết quả Round 1 và Round 2. Mọi lựa chọn cấu hình và ngưỡng đều chốt hoàn toàn trên **Validation (`2014B`)**. Kịch bản chạy: `src/optimize_round3.py`.

![Hình 5. So sánh TV1 và cả 3 vòng tối ưu TV2](charts/optimization_round3.png)

### 8.1. Bảng so sánh toàn bộ 3 vòng tối ưu

| Mô hình | Val F1 | Val PR-AUC | Val MAE | Test F1 | Test Recall | Test PR-AUC | Test ROC-AUC | Test MAE | Test RMSE | Test R² |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RF độc lập (TV1, 6f) | 0,484 | 0,452 | 9,17 | **0,388** | 61,4% | 0,329 | 0,675 | 8,99 | 11,25 | 0,017 |
| RF đa nhiệm v1 (6f) | 0,491 | 0,436 | 9,12 | 0,373 | 55,2% | 0,295 | 0,664 | 8,97 | 11,15 | 0,035 |
| RF đa nhiệm v2 — Val F1 (6f) | 0,490 | 0,447 | 9,12 | 0,368 | **62,8%** | 0,309 | 0,668 | 8,94 | 11,12 | 0,040 |
| RF đa nhiệm v2 — Val PR-AUC (6f) | 0,478 | 0,464 | 9,14 | 0,369 | 53,8% | 0,306 | 0,669 | 8,97 | **11,05** | **0,052** |
| **Track A v3 base6 — Val F1 (`60`, d4, l12, mf3)** | 0,493 | 0,444 | 9,13 | 0,377 | 54,5% | 0,307 | 0,666 | **8,93** | 11,09 | 0,045 |
| Track B v3 ext — Val F1 (`B2_base6_plus_precourse`, 7f) | **0,520** | 0,460 | 9,10 | 0,376 | 54,5% | 0,319 | **0,679** | 8,98 | 11,11 | 0,041 |
| **Track B v3 ext — Val PR-AUC (`B2_base6_plus_precourse`, 7f)** | 0,495 | **0,484** | **9,10** | 0,382 | 60,7% | **0,334** | 0,678 | 8,99 | 11,09 | 0,045 |

### 8.2. Độ ổn định qua 5 seed (`[0, 1, 2, 42, 100]`)

| Nhánh | Test F1 (mean ± std) | Test Recall | Test PR-AUC | Test MAE | Test RMSE |
|---|---:|---:|---:|---:|---:|
| Track A (`v3_base6`, 6 đặc trưng gốc) | `0,3712 ± 0,0120` | `0,5600 ± 0,0542` | `0,3039 ± 0,0090` | `8,9437 ± 0,0581` | `11,1044 ± 0,0662` |
| **Track B (`v3_ext_PRAUC`, + `pre_course_clicks`, 7f)** | **`0,3828 ± 0,0060`** | **`0,5862 ± 0,0272`** | **`0,3295 ± 0,0080`** | `8,9605 ± 0,0264` | **`11,0651 ± 0,0263`** |

### 8.3. Kết luận rút ra từ Round 3

- **Track A (6 đặc trưng gốc):** Xác nhận đã chạm trần thông tin của 6 cột gốc — dù Validation F1 nhích nhẹ (`0,493`), trung bình 5 seed trên Test (`0,3712 ± 0,0120`) không vượt Round 2 (`0,3761 ± 0,0052`).
- **Track B (mở rộng hợp lệ ≤ ngày 27):** Gói đặc trưng đơn giản nhất **`B2_base6_plus_precourse`** (6 gốc + `pre_course_clicks` từ ngày `-18` đến `-1`, **không rò rỉ tương lai**) tạo bước nhảy rõ rệt và ổn định:
  - Validation PR-AUC tăng từ `0,464` -> **`0,484`** (vượt TV1 `0,452`).
  - Validation F1 tăng lên **`0,520`** (mốc chọn F1).
  - Test 5-seed mean vượt Track A trên mọi chỉ số phân loại (F1 `+0,0116`, PR-AUC `+0,0256`, độ lệch chuẩn giảm một nửa) và **vượt nhẹ TV1** về PR-AUC (`0,3295` vs `0,3292`), ROC-AUC (`0,6782` vs `0,6747`), MAE (`8,9605` vs `8,9922`) và RMSE (`11,0651` vs `11,2544`).
- Lưu ý: Track B là **thử nghiệm mở rộng tách riêng**. Khi so sánh công bằng trên đúng 6 đặc trưng gốc với TV1, nhóm vẫn dùng **`RF_multitask_v2` (60 cây, depth 4, leaf 10, `mf=3`)** làm mốc chính; nếu cả nhóm thống nhất bổ sung `pre_course_clicks` vào bộ dữ liệu chung thì có thể dùng **`RF_multitask_v3_ext`**.

### 8.4. Tệp bổ sung Round 3 trong `ML_BCCK/evidence/TV2/`

- `optimize_round3.py`
- `features_labels_extended_r3.csv` (bảng đặc trưng mở rộng tách riêng, không ghi đè TV1)
- `tuning/tuning_round3_base_results.csv` (`112` cấu hình Track A, đủ từng tham số & metric)
- `tuning/tuning_round3_extended_results.csv` (`168` cấu hình Track B, đủ từng tham số & metric)
- `diagnostics/multiseed_round3_results.csv`, `metrics/optimization_round3_comparison.csv`, `metadata/optimization_round3_metadata.json`
- `predictions/rf_mt_v3_base_predictions.csv`, `predictions/rf_mt_v3_ext_predictions.csv` (khớp schema 8 cột TV1)
- `models/rf_multitask_v3_base.joblib`, `models/rf_multitask_v3_ext.joblib`
- Biểu đồ: `ML_BCCK/docs/report/TV2/charts/optimization_round3.png`
