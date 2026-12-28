# Giải thích Metric, Seed và Diễn biến Huấn luyện (Learning Radar — TV2)

Tài liệu này lưu lại phần giải thích ngắn gọn, dễ thuyết trình cho các chỉ số đánh giá (metric), khái niệm `seed` (`random_state`), và tiến trình cải thiện mô hình qua từng bước thực nghiệm của Thành viên 2.

---

## 1. Các metric phân loại (dự báo `fail`: trượt = 1, qua môn = 0)

Trên tập Test `2014J` (`826` học viên), chỉ có **`145` học viên thực sự trượt (`17,6%`)** và `681` học viên qua môn. Vì dữ liệu lệch lớp, không thể chỉ dựa vào Accuracy.

| Metric | Công thức / cách hiểu | Ý nghĩa trong Learning Radar |
|---|---|---|
| **Precision** | `TP / (TP + FP)` | Trong số học viên bị gắn cờ cảnh báo trượt, bao nhiêu % thực sự trượt. Cao thì giảng viên đỡ tốn công rà soát nhầm. |
| **Recall** | `TP / (TP + FN)` | Trong số học viên thực sự trượt, mô hình phát hiện được bao nhiêu %. Cao thì ít bỏ sót học viên gặp nguy cơ. |
| **F1-score** | `2 × (Precision × Recall) / (Precision + Recall)` | Trung bình điều hòa cân bằng giữa Precision và Recall. Là chỉ số **chính** để chọn cấu hình và ngưỡng cảnh báo trên Validation. |
| **ROC-AUC** | Diện tích dưới đường cong ROC (`0,5 – 1,0`) | Đo khả năng xếp hạng học viên trượt có `p_fail` cao hơn học viên qua môn, không phụ thuộc ngưỡng. `0,5` là đoán ngẫu nhiên. |
| **PR-AUC** (Average Precision) | Diện tích dưới đường cong Precision-Recall | Tập trung trực tiếp vào lớp thiểu số (`fail = 1`), phản ánh thực chất hơn ROC-AUC khi lệch lớp. Mốc đoán mò bằng đúng tỷ lệ trượt (`0,176` trên Test; `0,244` trên Validation). |
| **Accuracy** | `(TP + TN) / tổng mẫu` | Dễ gây hiểu nhầm khi lệch lớp. Ví dụ mô hình đoán tất cả qua môn vẫn đạt Accuracy `82,4%` nhưng Recall = `0%`. |
| **Brier score & Log-loss** | Sai số giữa xác suất `p_fail` dự báo và nhãn `0`/`1` | Đo độ "thật" (hiệu chỉnh) của xác suất dự báo. **Càng thấp càng tốt**. |

---

## 2. Các metric hồi quy (dự báo `score`: điểm bài mục tiêu `0–100`)

| Metric | Cách hiểu | Lưu ý khi đọc kết quả |
|---|---|---|
| **MAE** | Trung bình độ lệch tuyệt đối `|y_true - y_pred|` | `MAE = 8,94` nghĩa là dự báo lệch trung bình ~`8,94` điểm. Dễ hiểu, ít nhạy cảm với ngoại lệ. |
| **RMSE** | Căn bậc hai trung bình bình phương sai số | Phạt **nặng hơn** các ca đoán sai lớn (vd thực tế `50` điểm nhưng dự báo `76`). **Càng thấp càng tốt**. |
| **R²** | Hệ số xác định so với việc luôn đoán trung bình | `R² = 0`: ngang đoán trung bình; `R² < 0`: tệ hơn đoán trung bình; `R² > 0`: có học được tín hiệu thực sự. |

---

## 3. `Seed` là gì? Tại sao phải chạy nhiều seed?

- **`seed` (`random_state`)** là mã khởi tạo cho bộ sinh số ngẫu nhiên.
- Trong **Random Forest**, mỗi lần huấn luyện có 2 nguồn ngẫu nhiên:
  1. **Bootstrap:** rút ngẫu nhiên mẫu từ Train (có hoàn lại) cho từng cây.
  2. **Chọn tập con đặc trưng:** ở mỗi nút chỉ xét ngẫu nhiên `max_features` cột (vd 3 trên 6 cột).
- **Lợi ích của dùng cố định 1 seed (vd `42`):** đảm bảo ai chạy lại cũng thu được đúng kết quả giống nhau (*tái lập / reproducible*).
- **Lợi ích của chạy 5 seed (`[0, 1, 2, 42, 100]`):** báo cáo `mean ± std` để chứng minh kết quả cải thiện là **ổn định thực sự**, không phải do may mắn trúng một seed đẹp. `std` càng nhỏ thì mô hình càng ổn định.

---

## 4. Diễn biến quá trình huấn luyện qua từng metric

1. **Dummy baseline (mốc sàn — đoán lớp phổ biến & điểm trung vị Train):**
   - Test: `F1 = 0,000`, `Recall = 0%`, `PR-AUC = 0,176`, `ROC-AUC = 0,500`, `MAE = 8,33`, `RMSE = 11,36`, `R² = -0,001`.
   - Bài học: Không thể chỉ nhìn riêng Accuracy (`82,4%`) hay MAE (`8,33`, do phân bố điểm lệch quanh `88–91`).

2. **Decision Tree đa nhiệm (1 cây đơn, depth 3, leaf 10, seed 42):**
   - Test: `F1 = 0,336`, `Recall = 63,4%`, `Precision = 22,9%`, `PR-AUC = 0,290`, `ROC-AUC = 0,650`, `MAE = 9,05`, `RMSE = 11,33`, `R² = 0,003`.
   - Bài học: Cây đơn đã học được tín hiệu (`PR-AUC` tăng từ `0,176` lên `0,290`), nhưng dễ quá khớp khi tăng độ sâu (`depth = 8` làm Val `R²` tụt xuống `-0,049`).

3. **Random Forest đa nhiệm v1 (`30` cây, depth 4, leaf 10, `max_features = 3`):**
   - Test (seed 42): `F1 = 0,373`, `Recall = 55,2%`, `PR-AUC = 0,295`, `ROC-AUC = 0,664`, `MAE = 8,97`, `RMSE = 11,15`, `R² = 0,035`.
   - 5 seed: `F1 = 0,3712 ± 0,0038`, `PR-AUC = 0,2972 ± 0,0090`, `MAE = 8,9606 ± 0,0508`, `RMSE = 11,1301 ± 0,0697`.
   - Kiểm chứng ngưỡng: dùng ngưỡng mặc định `0,50` chỉ đạt `Recall = 5,5%` (`F1 = 0,095`); chọn ngưỡng trên Validation (`0,230`) nâng `Recall` lên `55,2%` (`F1 = 0,373`).

4. **Tối ưu Round 2 (`171` cấu hình, chốt hoàn toàn trên Validation `2014B`):**
   - **Cấu hình chọn theo Val F1 (`60` cây, depth 4, leaf 10, `mf = 3`):**
     - 5 seed Test: `F1 = 0,3761 ± 0,0052` (dùng ngưỡng OOB: `0,3769 ± 0,0052`), `PR-AUC = 0,3056 ± 0,0048`, `MAE = 8,9465 ± 0,0529`, `RMSE = 11,1076 ± 0,0577`.
     - Bài học: tăng từ 30 lên 60 cây giảm gần một nửa độ lệch chuẩn của `PR-AUC` (`0,0090 -> 0,0048`) và cải thiện đồng loạt các chỉ số trung bình.
   - **Cấu hình chọn theo Val PR-AUC (`100` cây, depth 4, leaf 15, `mf = 3`):**
     - Val `PR-AUC = 0,464` (vượt TV1 `0,452`); Test `RMSE = 11,05`, `R² = 0,052` (hồi quy tốt nhất trên 6 đặc trưng gốc).

5. **Thử nghiệm đặc trưng dẫn xuất & hiệu chỉnh xác suất:**
   - Thêm `clicks_per_active_day` (7 đặc trưng, tách riêng khỏi so sánh công bằng với TV1) đẩy Test `PR-AUC` lên **`0,341`** (cao hơn TV1 `0,329`).
   - Thêm `weekly_std` + `zero_weeks` đẩy Test `R²` lên **`0,063`**.
   - Hiệu chỉnh xác suất bằng Platt scaling trên Validation (`2014B`) làm Test Brier (`0,1397 -> 0,1424`) và Log-loss (`0,4470 -> 0,4528`) xấu hơn nhẹ do lệch tỷ lệ trượt giữa hai đợt (`24,4%` vs `17,6%`), nên giữ nguyên xác suất gốc và ghi chú rõ giới hạn hiệu chỉnh.

---

## 5. Câu chốt gợi ý khi viết báo cáo / thuyết trình

> "Mô hình **Random Forest đa nhiệm** dùng chung một cấu trúc cây cho cả hai nhiệm vụ vượt rõ rệt một cây đơn trên cả phân loại lẫn hồi quy, ổn định qua 5 seed (`F1 = 0,376 ± 0,005`, `MAE = 8,95 ± 0,05`), đạt kết quả hồi quy tốt hơn hai rừng độc lập của TV1 (`MAE`, `RMSE`, `R²`) và giữ chất lượng phân loại tiệm cận chỉ với một mô hình duy nhất."
