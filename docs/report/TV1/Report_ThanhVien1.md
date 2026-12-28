# Learning Radar — Báo cáo thành viên 1

## 1. Mục tiêu và phạm vi công việc

Learning Radar là hệ thống cảnh báo sớm kết quả học tập tại thời điểm kết thúc tuần 4. Hệ thống dự báo hai kết quả cho mỗi học viên:

- **Kết quả cuối học phần**, gồm xác suất trượt ước lượng và nhãn cảnh báo qua hoặc trượt môn.
- **Điểm bài đánh giá mục tiêu** trên thang 0–100, với hạn nộp sau tuần 4.

Thành viên 1 chuẩn bị bộ dữ liệu chung và huấn luyện hai Random Forest độc lập. Một rừng phụ trách phân loại kết quả cuối môn, rừng còn lại dự báo điểm. Hai mô hình là phương án đối chứng để cả nhóm đánh giá mô hình Random Forest đa nhiệm trên cùng tập học viên.

## 2. Lựa chọn học phần và xây dựng bộ dữ liệu

### 2.1. Chọn học phần và bài đánh giá mục tiêu

Thực nghiệm sử dụng bộ Open University Learning Analytics Dataset (OULAD). Học phần **EEE** được chọn vì trong cả ba đợt mở, bài đầu tiên đến hạn sau tuần 4 đều là bài do giảng viên chấm (TMA), có hạn nộp vào **ngày 33** và trọng số **16%**. Các bài được xem là tương ứng dựa trên loại bài, hạn nộp và trọng số. Dữ liệu hiện có chưa cho phép xác nhận mức độ tương đồng về nội dung đề.

| Đợt mở | Mã bài mục tiêu | Hạn nộp | Trọng số | Vai trò |
|---|---:|---:|---:|---|
| 2013J | 30709 | Ngày 33 | 16% | Train · Huấn luyện mô hình |
| 2014B | 30714 | Ngày 33 | 16% | Validation · Chọn cấu hình và ngưỡng cảnh báo |
| 2014J | 30719 | Ngày 33 | 16% | Test · Đánh giá kết quả cuối |

Cách chia theo thời gian mô phỏng tình huống triển khai thực tế, trong đó nhóm dùng dữ liệu các đợt đã kết thúc để xây dựng mô hình rồi kiểm tra khả năng dự báo trên đợt mới hơn.

### 2.2. Ghép bảng và tạo nhãn

Mỗi dòng dữ liệu tương ứng với một học viên trong một đợt mở môn. Nhóm ghép lịch bài từ `assessments.csv` với kết quả cuối môn từ `studentInfo.csv` theo mã học phần và mã đợt. Sau đó, nhóm ghép điểm từ `studentAssessment.csv` theo mã học viên và mã bài mục tiêu. Bước ghép giữ các bản ghi thiếu điểm để thống kê trước khi lọc.

| Nhãn | Nguồn và cách xác định |
|---|---|
| `fail` | Lấy từ kết quả cuối học phần. Gán `1` cho `Fail` và `0` cho `Pass` hoặc `Distinction`. |
| `score` | Lấy điểm thực của bài đánh giá mục tiêu trên thang 0–100. Bản ghi thiếu điểm được giữ dưới dạng giá trị thiếu trong bước thống kê. |

Trong **2.934 lượt đăng ký**, nhóm tách **722 lượt `Withdrawn`**. Trong số còn lại, **165 lượt thiếu điểm bài mục tiêu**. Bộ dữ liệu thực nghiệm còn **2.047 mẫu đủ hai nhãn**.

| Đợt mở | Đăng ký | Withdrawn | Thiếu điểm sau khi tách Withdrawn | Đủ hai nhãn | Trượt trong số mẫu giữ lại |
|---|---:|---:|---:|---:|---:|
| 2013J · Train | 1.052 | 243 | 60 | 749 | 142 (18,96%) |
| 2014B · Validation | 694 | 173 | 49 | 472 | 115 (24,36%) |
| 2014J · Test | 1.188 | 306 | 56 | 826 | 145 (17,55%) |
| **Tổng** | **2.934** | **722** | **165** | **2.047** | **402** |

### 2.3. Tạo đặc trưng đến hết tuần 4

Với ngày khai giảng là ngày 0, nhóm quy ước bốn tuần đầu gồm **ngày 0 đến ngày 27**. Lượt tương tác trong `studentVle.csv` được cộng theo học viên, đợt mở và ngày, rồi tổng hợp thành sáu đặc trưng.

| Đặc trưng | Ý nghĩa |
|---|---|
| `active_days` | Số ngày có bản ghi tương tác trong bốn tuần đầu. |
| `total_clicks` | Tổng lượt tương tác trong bốn tuần đầu. |
| `clicks_w1` đến `clicks_w4` | Lượt tương tác riêng của từng tuần, từ tuần 1 đến tuần 4. |

Học viên đủ hai nhãn nhưng thiếu nhật ký tương tác trong giai đoạn quan sát được điền 0 ở các cột tương tác. Hai mô hình chỉ sử dụng sáu đặc trưng trên. Điểm các bài trước được loại khỏi đầu vào vì dữ liệu thiếu thời điểm công bố điểm. Mã định danh và mã đợt dùng để nối bảng. Kết quả cuối môn và điểm bài mục tiêu dùng làm nhãn.

![Hình 1. Lượt tương tác trung bình theo tuần của học viên đủ hai nhãn](weekly.png)

Hình 1 cho thấy tuần 3 có số lượt tương tác trung bình cao nhất trong cả ba đợt mở của nhóm học viên đủ hai nhãn.

## 3. Huấn luyện và chọn cấu hình đối chứng

Nhóm sử dụng `RandomForestClassifier` để học từ nhãn `fail` và `RandomForestRegressor` để học từ nhãn `score`. Hai rừng nhận cùng sáu đặc trưng, cùng huấn luyện trên **749 mẫu Train** và xây dựng cấu trúc cây riêng cho từng nhiệm vụ.

Thực nghiệm thử bốn cấu hình, kết hợp số cây **30 hoặc 60** với độ sâu tối đa **4 hoặc 8**. Hai rừng trong mỗi cặp dùng chung cấu hình thử nghiệm, với tối thiểu **10 mẫu mỗi lá** và `random_state = 42`.

Trên **472 mẫu Validation**, nhóm tìm ngưỡng cảnh báo cho F1 của lớp trượt cao nhất ở mỗi cấu hình. Các cấu hình được xếp theo F1 giảm dần. Khi F1 bằng nhau, cấu hình có MAE thấp hơn được ưu tiên.

| Số cây mỗi rừng | Độ sâu tối đa | Ngưỡng cảnh báo | F1 lớp trượt | MAE (điểm) |
|---:|---:|---:|---:|---:|
| **60** | **4** | **0,218701** | **0,484** | **9,17** |
| 60 | 8 | 0,206900 | 0,477 | 9,29 |
| 30 | 4 | 0,213043 | 0,469 | 9,21 |
| 30 | 8 | 0,154485 | 0,464 | 9,37 |

Cấu hình được chọn có **60 cây cho mỗi rừng và độ sâu tối đa 4**. Với mô hình phân loại, học viên được gắn cảnh báo khi xác suất trượt ước lượng đạt hoặc vượt ngưỡng đã chọn trên Validation.

## 4. Kết quả trên tập Test

Sau khi chốt cấu hình và ngưỡng cảnh báo, nhóm đánh giá hai mô hình trên **826 mẫu** của đợt 2014J.

| Chỉ số | Kết quả | Cách đọc |
|---|---:|---|
| F1 lớp trượt | 0,388 | Cân bằng giữa tỷ lệ cảnh báo đúng và khả năng phát hiện học viên trượt. |
| Recall lớp trượt | 61,38% | Phát hiện 89 trong 145 trường hợp thực sự trượt. |
| Precision lớp trượt | 28,34% | Trong 314 cảnh báo, có 89 trường hợp thực sự trượt. |
| MAE dự báo điểm | 8,99 điểm | Điểm dự báo lệch trung bình 8,99 điểm so với điểm thực, tính theo độ lệch tuyệt đối. |

**Ma trận nhầm lẫn của mô hình phân loại**

| Kết quả thực tế | Dự báo qua môn | Dự báo trượt môn | Tổng |
|---|---:|---:|---:|
| Qua môn | 456 | 225 | 681 |
| Trượt môn | 56 | 89 | 145 |
| **Tổng** | **512** | **314** | **826** |

Mô hình phát hiện được 89 trường hợp trượt và bỏ sót 56 trường hợp. Trong số học viên thực tế qua môn, 225 người vẫn được gắn cảnh báo. Những con số này cho thấy lượng cảnh báo giảng viên cần rà soát khi dùng mô hình để ưu tiên hỗ trợ học viên.

## 5. Giới hạn của thực nghiệm

- Kết quả phản ánh nhóm học viên EEE có đủ hai nhãn. Khả năng áp dụng cho học viên bỏ học, thiếu điểm hoặc thuộc học phần khác cần được đánh giá riêng.
- Trong 2.047 mẫu giữ lại, **178 bản ghi** có ngày nộp trước ngày 28 và **14 bản ghi** có điểm chuyển từ đợt trước. Hai nhóm có thể trùng nhau. Bài mục tiêu có hạn nộp sau tuần 4, nhưng một số học viên đã nộp bài hoặc có điểm chuyển tại thời điểm dự báo.
- Xác suất trượt ước lượng chưa được kiểm tra hiệu chỉnh. Ngưỡng 0,218701 là ngưỡng cảnh báo được chọn trên Validation.
- Kết quả của hai rừng riêng là mốc đối chứng. Để kết luận về lợi ích của mô hình đa nhiệm, cần so sánh F1, Recall và MAE của hai phương án trên cùng tập Test.

## 6. Chạy lại thí nghiệm và bàn giao

Giải nén `LearningRadar_TV1.zip`, đặt `oulad.zip` cùng thư mục với `Thanh_vien_1.ipynb`, rồi mở notebook trong Jupyter và chọn **Run All**. Môi trường thực nghiệm gồm Python 3.13.12, pandas 3.1.1, NumPy 2.4.6, scikit-learn 1.9.1 và Matplotlib 3.11.2.

| Tệp | Nội dung và mục đích sử dụng |
|---|---|
| `oulad.zip` | Dữ liệu gốc dùng làm đầu vào của notebook. |
| `Thanh_vien_1.ipynb` | Sáu ô code thực hiện toàn bộ quy trình, từ chọn bài mục tiêu đến đánh giá mô hình. |
| `target_assessments.csv` | Danh sách mã bài mục tiêu, hạn nộp, trọng số và tập tương ứng của ba đợt EEE. |
| `sample_counts.csv` | Số lượt đăng ký, bỏ học, thiếu điểm, số mẫu giữ lại và tỷ lệ trượt theo đợt. |
| `features_labels.csv` | Bảng chung gồm 2.047 mẫu, có mã định danh, `split`, sáu đặc trưng và hai nhãn. Thành viên 2 dùng để huấn luyện, thành viên 3 dùng để lấy nhãn thật. |
| `weekly.png` | Biểu đồ tương tác theo tuần dùng trong báo cáo và thuyết trình. |
| `validation.csv` | Bốn cấu hình thử nghiệm, ngưỡng cảnh báo và kết quả Validation. |
| `rf_predictions.csv` | Dự báo Validation và Test, gồm xác suất trượt `p_fail`, nhãn cảnh báo `pred_fail` và điểm dự báo `pred_score`. |
| `Bao_cao.md` | Nội dung báo cáo phần dữ liệu và hai mô hình đối chứng. |
| `LearningRadar_TV1.zip` | Gói bàn giao chứa notebook, dữ liệu, báo cáo và các tệp kết quả. |

Thành viên 2 giữ nguyên cột `split` và dùng đúng sáu đặc trưng tương tác để huấn luyện mô hình đa nhiệm. Thành viên 3 nối `rf_predictions.csv` với `features_labels.csv` theo `code_module`, `code_presentation` và `id_student`, rồi lọc `split = Test` để so sánh kết quả cuối.

## Tài liệu tham khảo

- Kuzilek, J., Hlosta, M., & Zdrahal, Z. (2017). [Open University Learning Analytics dataset](https://doi.org/10.1038/sdata.2017.171). *Scientific Data*, 4, 170171.
- Dữ liệu gốc thuộc The Open University và được phát hành theo giấy phép CC BY 4.0. Các bảng trong thực nghiệm đã được lọc theo học phần EEE và tổng hợp theo học viên và đợt mở. [Dữ liệu OULAD trên Kaggle](https://www.kaggle.com/datasets/mexwell/open-university-learning-analytics) · [Giấy phép CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)


## 7. Bổ sung kiểm tra chất lượng dữ liệu và lưu ý bàn giao

Phần này ghi bổ sung các kiểm tra đối chiếu trên dữ liệu gốc OULAD tại thời điểm bàn giao trong kho dự án, giữ nguyên toàn bộ kết quả thực nghiệm ở các mục 1–6.

### 7.1. Kiểm tra bản ghi giống nhau trong `studentVle.csv`

Trên dữ liệu gốc học phần EEE trong khoảng ngày `0` đến `27`, bảng `studentVle.csv` có **12.298 dòng trùng hoàn toàn** trên tất cả các cột (trong tổng số `176.819` dòng), chủ yếu là dòng có `sum_click = 1` (khoảng `67%`). Toàn bộ bảng EEE có `54.440` dòng giống nhau.

Do OULAD không kèm mã phiên truy cập (session ID), nhóm giữ nguyên cách cộng trực tiếp trong bảng bàn giao hiện tại (`features_labels.csv`) để bảo toàn tính nhất quán với TV2/TV3, đồng thời kiểm tra độ nhạy khi áp dụng `drop_duplicates()` trên `studentVle.csv`:

| Phương án xử lý `studentVle.csv` | Cấu hình tốt nhất (Val) | Test F1 | Test Recall | Test Precision | Test MAE |
|---|---|---:|---:|---:|---:|
| Giữ nguyên (bàn giao hiện tại) | 60 cây, depth 4 | 0,3878 | 61,38% | 28,34% | 8,9922 |
| Áp dụng `drop_duplicates()` | 30 cây, depth 4 | 0,3879 | 62,07% | 28,21% | 8,9864 |

- Số mẫu giữ lại bị thay đổi `total_clicks`: **1.934 / 2.047** mẫu (giảm tổng cộng `18.961 / 730.756` lượt tương tác, tương đương `2,59%`; trung bình `9,26` lượt/mẫu, trung vị `7`, lớn nhất `89`).
- Mức chênh lệch dự báo trên tập Test là không đáng kể (F1 chênh `+0,0001`, MAE chênh `-0,0058` điểm). Nhóm cần ghi rõ quy ước đã chọn (giữ nguyên) khi tổng hợp báo cáo chung.

### 7.2. Ghi chú tương tác trước khai giảng (`date < 0`) và học viên học lại

- **Tương tác trước ngày 0:** Dữ liệu gốc EEE có `49.463` dòng tương tác trong khoảng ngày **`-18` đến `-1`**. Có **1.716 / 2.047** mẫu giữ lại (`83,83%`) có tương tác trước khai giảng (tổng `180.004` lượt, trung bình `104,90` lượt trên nhóm có tương tác). Quy trình hiện tại chỉ lấy `date` trong `[0, 27]` để thống nhất định nghĩa đúng 4 tuần học chính thức, không gây rò rỉ tương lai.
- **Học viên học lại giữa các đợt:** Trong `2.047` mẫu đủ hai nhãn, có **4 học viên** xuất hiện ở cả `2013J` (Train) và `2014J` (Test), gồm `333976`, `554459`, `561208` và `587621`. Điều này phù hợp với định nghĩa đơn vị mẫu *(một học viên trong một đợt mở môn)* và cách chia theo thời gian, không phải lỗi trùng khóa.

### 7.3. Đối chiếu đường dẫn trong kho dự án hiện tại

Trong kho dự án thực tế (thay vì gói nén `LearningRadar_TV1.zip` nêu ở mục 6), các tệp được bố trí như sau:

| Tham chiếu cũ ở mục 6 | Đường dẫn thực tế trong kho dự án |
|---|---|
| `oulad.zip` | `ML_BCCK/data/oulad/` (7 tệp CSV đã giải nén) |
| `Bao_cao.md` | `ML_BCCK/docs/report/TV1/Report_ThanhVien1.md` |
| `weekly.png` | `ML_BCCK/docs/report/TV1/weekly.png` |
| `Thanh_vien_1.ipynb` và các tệp CSV kết quả | `ML_BCCK/src/notebooks/` (notebook) và `ML_BCCK/evidence/TV1/` (kết quả) |

Notebook `Thanh_vien_1.ipynb` đã được bổ sung cơ chế tự nhận diện dữ liệu từ `oulad.zip` (nếu có) hoặc thư mục `../../data/oulad/`, cùng mục kiểm tra bổ sung (mục 7) ở cuối notebook để các thành viên khác chạy kiểm chứng lại mà không cần đóng gói zip.
