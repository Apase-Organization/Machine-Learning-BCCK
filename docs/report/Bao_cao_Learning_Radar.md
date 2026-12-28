---
title: "Learning Radar — Cảnh báo sớm kết quả học tập"
lang: vi-VN
---

**BÁO CÁO CUỐI KỲ**

| Thông tin trang bìa | Nội dung |
|---|---|
| Trường / Khoa | [Điền theo mẫu của môn] |
| Môn học / Mã lớp | [Điền thông tin] |
| Giảng viên hướng dẫn | [Điền thông tin] |
| Nhóm thực hiện | [Điền họ tên và MSSV] |
| Học kỳ / Năm học | [Điền thông tin] |

# TÓM TẮT

Learning Radar sử dụng nhật ký tương tác trong bốn tuần đầu của học phần EEE để dự báo đồng thời nguy cơ trượt cuối môn và điểm bài TMA hạn ngày 33. Dữ liệu OULAD được chia theo đợt mở môn, với **749 mẫu Train, 472 mẫu Validation và 826 mẫu Test**. Mô hình chính là Random Forest đa nhiệm v2 gồm 60 cây, với cấu trúc chia nút dùng chung cho hai nhiệm vụ. Trên Test, mô hình đạt **F1 0,3684** cho lớp trượt và **MAE 8,9423 điểm** cho điểm TMA. Rừng đa nhiệm đáp ứng mục tiêu tạo hai dự báo từ một mô hình, nhưng chưa vượt hai rừng độc lập về F1 hoặc đối chứng trung vị về MAE. Thử nghiệm v3 được trình bày riêng; notebook Colab tái lập cấu hình v2 và xuất các bảng kiểm tra.

# CHƯƠNG 1. GIỚI THIỆU BÀI TOÁN

## 1.1. Bối cảnh và nhu cầu

Khi kết quả cuối học phần được công bố, giảng viên không còn nhiều cơ hội hỗ trợ học viên ngay trong đợt học đó. Tuy nhiên, hệ thống học tập trực tuyến đã ghi nhận tương tác của học viên từ những tuần đầu. Các bản ghi này không trực tiếp đo mức độ hiểu bài, nhưng có thể cung cấp tín hiệu sớm để giảng viên xác định ai cần được theo dõi hoặc trao đổi thêm.

Learning Radar đặt mốc dự báo tại **cuối tuần 4**. Với mỗi học viên trong một đợt mở học phần EEE, hệ thống trả lời hai câu hỏi: học viên có nguy cơ trượt cuối học phần ở mức nào, và điểm dự kiến của bài đánh giá do giảng viên chấm (Tutor Marked Assessment, TMA) là bao nhiêu? Bài TMA mục tiêu có hạn nộp vào **ngày 33** và trọng số **16%** trong cả ba đợt được khảo sát. Hai kết quả trả lời hai nhu cầu khác nhau: cảnh báo rủi ro dài hạn và ước lượng kết quả của một bài đánh giá gần mốc dự báo.

## 1.2. Dữ liệu đầu vào

Dữ liệu lấy từ **Open University Learning Analytics Dataset (OULAD)** (Kuzilek và cộng sự, 2017). Một mẫu tương ứng với một học viên trong một đợt mở học phần EEE. Nhật ký `studentVle.csv` cung cấp các lượt tương tác trên môi trường học trực tuyến. Quy ước khai giảng là ngày 0; mô hình chính chỉ dùng tương tác trong khoảng ngày 0–27.

| Đặc trưng | Ý nghĩa | Khoảng ngày |
|---|---|---|
| `active_days` | Số ngày có bản ghi tương tác | 0–27 |
| `total_clicks` | Tổng lượt tương tác trong bốn tuần | 0–27 |
| `clicks_w1` | Tổng lượt tương tác tuần 1 | 0–6 |
| `clicks_w2` | Tổng lượt tương tác tuần 2 | 7–13 |
| `clicks_w3` | Tổng lượt tương tác tuần 3 | 14–20 |
| `clicks_w4` | Tổng lượt tương tác tuần 4 | 21–27 |

Cả hai nhiệm vụ dùng chung sáu đặc trưng trên. Mã học viên, mã học phần, mã đợt và mã bài dùng để định danh hoặc ghép bảng, không dùng để dự báo. Kết quả cuối môn lấy từ `studentInfo.csv`; bài mục tiêu và điểm thật được xác định qua `assessments.csv` và `studentAssessment.csv`. Đây là nguồn tạo **nhãn**, không phải dữ liệu đầu vào khi dự báo. Điểm đã có ở các bài khác cũng không được đưa vào mô hình chính vì không xác nhận được thời điểm công bố điểm. Nhánh thử nghiệm mở rộng v3 bổ sung `pre_course_clicks` (tổng lượt tương tác trước khai giảng) và được xem xét riêng với mô hình chính.

## 1.3. Kết quả đầu ra

| Nhiệm vụ | Nhãn huấn luyện | Đầu ra dự báo |
|---|---|---|
| Phân loại nhị phân | `fail = 1` nếu `Fail`; `fail = 0` nếu `Pass` hoặc `Distinction` | `p_fail`, xác suất trượt cuối học phần ước lượng trong khoảng [0, 1] |
| Hồi quy | `score`, điểm thực của bài TMA mục tiêu trên thang 0–100 | `pred_score`, điểm TMA dự báo trên cùng thang điểm |

Có thể phát cờ cảnh báo khi `p_fail` đạt hoặc vượt ngưỡng đã chọn. Cờ là kết quả xử lý đầu ra phân loại, không phải nhiệm vụ thứ ba. Nhãn trượt lấy từ kết quả cuối học phần, không suy ra bằng cách đặt ngưỡng lên điểm TMA.

## 1.4. Mục tiêu cần đạt được

- Tại cuối tuần 4, dùng một mô hình để dự báo đồng thời nguy cơ trượt cuối học phần và điểm TMA từ thông tin đã quan sát.
- Kiểm tra liệu việc chia sẻ cấu trúc cây giữa hai nhiệm vụ có đem lại lợi ích so với hai Random Forest huấn luyện riêng; dùng một cây đa nhiệm để đối chiếu với phương án tập hợp nhiều cây.
- Đánh giá riêng từng nhiệm vụ trên đợt mở mới hơn: xem xét khả năng nhận diện lớp trượt bằng Precision, Recall và F1; đo sai số điểm bằng MAE. Hệ thống hỗ trợ ưu tiên theo dõi, không thay thế đánh giá của giảng viên.

## 1.5. Điều kiện và giới hạn

- **Phạm vi dữ liệu:** nghiên cứu giới hạn ở học phần EEE, với 2.047 mẫu đủ hai nhãn. Ba đợt được chia theo thời gian: 2013J để huấn luyện, 2014B để chọn cấu hình và ngưỡng cảnh báo, 2014J để kiểm tra. Kết quả chưa xác nhận khả năng áp dụng sang môn khác hoặc đợt mới ngoài dữ liệu.
- **Phạm vi đối tượng:** bộ thực nghiệm loại `Withdrawn` và các mẫu thiếu điểm TMA. Không gán điểm 0 cho mẫu thiếu điểm và không diễn giải kết quả như mô hình dự báo bỏ học. Những học viên cần hỗ trợ nhưng không nộp bài có thể không được đại diện đầy đủ.
- **Giới hạn quan sát:** lượt nhấp phản ánh hoạt động được ghi nhận, không đo trực tiếp kiến thức hay thời gian học ngoài nền tảng. Hạn nộp TMA là ngày 33, nhưng một số học viên đã nộp sớm hoặc có điểm chuyển từ đợt trước; vì vậy, không khẳng định mọi bài đều được nộp sau mốc dự báo.
- **Giới hạn sử dụng:** xác suất là ước lượng của mô hình, không mặc định đã được hiệu chỉnh tốt. Điểm dự báo và cờ cảnh báo không dùng để chấm điểm, loại học viên hoặc kết luận nguyên nhân học viên gặp khó khăn.

# CHƯƠNG 2. CƠ SỞ LÝ THUYẾT VÀ MÔ HÌNH LIÊN QUAN

## 2.1. Kiến thức nền tảng

**Học có giám sát.** Mỗi mẫu huấn luyện gồm véc-tơ đặc trưng tương tác và hai nhãn đã biết. Phân loại nhị phân học cách ước lượng nguy cơ thuộc lớp trượt; hồi quy học cách dự báo điểm số liên tục. Hai nhãn có thể cùng liên quan đến hành vi học tập, nhưng không thay thế cho nhau: một bài TMA chỉ là một phần của kết quả cuối học phần.

**Cây quyết định.** Mỗi nút trong kiểm tra một điều kiện trên một đặc trưng, chẳng hạn `total_clicks ≤ t`, rồi chuyển mẫu sang nhánh tương ứng. Với phân loại nhị phân, độ bất thuần Gini tại một nút là `2p(1 − p)`, trong đó `p` là tỷ lệ lớp trượt tại nút trong trường hợp không dùng trọng số mẫu. Với hồi quy, độ bất thuần có thể đo bằng sai số bình phương trung bình (MSE) quanh điểm trung bình tại nút. Phép chia tốt làm giảm độ bất thuần của các nút con so với nút cha, có tính đến trọng lượng tương ứng của mỗi nút con.

**Học đa nhiệm.** Thay vì tìm hai cấu trúc cây độc lập, mô hình đa nhiệm tìm một cấu trúc chia mẫu phục vụ cả hai nhãn. Vì mức giảm Gini và mức giảm MSE khác thang đo, dự án chuẩn hóa từng đại lượng bằng độ bất thuần tương ứng tính trên tập Train rồi kết hợp bằng trọng số. Việc chuẩn hóa này áp dụng cho **tiêu chí chia nút**, không phải cho sáu đặc trưng đầu vào. Trọng số nhiệm vụ quyết định mức ưu tiên tương đối của hai mục tiêu khi chọn phép chia.

**Random Forest (Breiman, 2001).** Rừng huấn luyện nhiều cây trên các mẫu bootstrap (lấy mẫu có hoàn lại) và xét ngẫu nhiên một tập con đặc trưng ở mỗi nút. Sự ngẫu nhiên làm các cây bớt giống nhau; tổng hợp dự báo có thể giảm độ nhạy với biến động của dữ liệu so với dùng một cây. Với rừng đa nhiệm, mỗi cây trả một cặp dự báo; rừng lấy trung bình từng thành phần riêng.

**Đánh giá hai đầu ra.** Precision cho biết trong số học viên bị cảnh báo có bao nhiêu người thực sự trượt; Recall cho biết trong số học viên trượt có bao nhiêu người được phát hiện; F1 cân bằng hai chỉ số này. MAE là trung bình sai số tuyệt đối ở đầu ra hồi quy, đo trực tiếp bằng đơn vị điểm. F1 phụ thuộc vào ngưỡng cảnh báo, nên ngưỡng được chọn trên Validation, không dựa vào Test.

## 2.2. Các mô hình/phương pháp liên quan

| Phương pháp | Nguyên lý và kiến trúc tổng quát | Ưu điểm | Hạn chế và vai trò trong đề tài |
|---|---|---|---|
| **Cây quyết định đa nhiệm** | Một cây nhận sáu đặc trưng; mỗi nút chọn phép chia theo tiêu chí kết hợp Gini và MSE; mỗi lá lưu một ước lượng nguy cơ trượt và một điểm TMA dự báo. | Dễ minh họa đường đi của một mẫu và cách một phép chia phục vụ cả hai nhiệm vụ. | Nhạy với thay đổi dữ liệu và có thể quá khớp; dùng làm mốc đối chiếu để xem việc tập hợp nhiều cây đem lại lợi ích gì. |
| **Hai Random Forest độc lập** | Từ cùng sáu đặc trưng, `RandomForestClassifier` học riêng nhãn `fail`, còn `RandomForestRegressor` học riêng nhãn `score`. Mỗi rừng có cấu trúc riêng. | Dễ triển khai bằng scikit-learn; mỗi nhiệm vụ được tối ưu độc lập, không bị ràng buộc bởi tiêu chí chia chung. | Không chia sẻ cấu trúc giữa hai nhiệm vụ; cần duy trì hai rừng. Dùng làm đối chứng để kiểm tra giá trị của việc học chung. |
| **Random Forest đa nhiệm** | Nhiều cây đa nhiệm được huấn luyện với bootstrap và tập con đặc trưng ngẫu nhiên. Mỗi cây trả cả xác suất trượt và điểm; rừng lấy trung bình theo từng đầu ra. | Một cấu trúc dự báo chung cho hai nhiệm vụ; việc tổng hợp nhiều cây có thể ổn định hơn một cây đơn lẻ. | Cần tự triển khai tiêu chí chia kết hợp; khó giải thích hơn một cây. Nếu hai nhiệm vụ ưu tiên các phép chia khác nhau, dùng chung cấu trúc có thể làm giảm chất lượng một đầu ra. Đây là mô hình chính của đề tài. |

## 2.3. Lựa chọn mô hình/phương pháp

**Mối liên hệ với đề tài.** Tại cùng mốc cuối tuần 4, giảng viên cần hai dự báo cho cùng một học viên. Cả hai có thể khai thác tín hiệu từ số ngày hoạt động và mức tương tác theo tuần. Random Forest đa nhiệm phù hợp với câu hỏi nghiên cứu vì cho phép kiểm tra trực tiếp việc chia sẻ các phép chia có hữu ích hay không, thay vì chỉ tạo hai dự báo từ hai mô hình độc lập.

**Lý do lựa chọn và cách đáp ứng yêu cầu.** Dữ liệu đầu vào là bảng có sáu đặc trưng số; cây quyết định có thể tìm các ngưỡng và tổ hợp điều kiện phi tuyến mà không cần giả định quan hệ tuyến tính. Tiêu chí kết hợp bảo đảm cả nhãn phân loại và nhãn hồi quy cùng tham gia vào việc chọn phép chia. Mỗi lá trả hai giá trị, nên một lượt suy luận qua rừng cung cấp đủ hai đầu ra. Tập hợp nhiều cây giúp giảm phụ thuộc vào một cấu trúc cây cụ thể. Để so sánh công bằng, phần đối chiếu chính dùng cùng bộ sáu đặc trưng và cùng cách chia theo đợt; nhánh v3 có thêm đặc trưng được trình bày riêng.

**Hạn chế và hướng cải thiện.** Chia sẻ cấu trúc không bảo đảm cải thiện cả hai nhiệm vụ; một phép chia tốt cho lớp trượt có thể không tốt cho dự báo điểm. Cần báo cáo riêng F1 và MAE, kiểm tra ảnh hưởng của trọng số nhiệm vụ và đối chiếu với hai rừng độc lập. Ngoài ra, cần kiểm tra hiệu chỉnh xác suất trước khi sử dụng `p_fail` như một xác suất rủi ro trong thực tế, và kiểm chứng trên các đợt hoặc học phần khác trước khi mở rộng phạm vi áp dụng.

# CHƯƠNG 3. MÔ HÌNH TRIỂN KHAI / ĐỀ XUẤT

## 3.1. Kiến trúc tổng thể

Learning Radar dự báo hai kết quả cho mỗi học viên trong một đợt mở học phần EEE: nguy cơ trượt cuối môn và điểm bài TMA mục tiêu (hạn nộp ngày 33). Hệ thống dùng dữ liệu tương tác đến hết ngày 27 và một Random Forest đa nhiệm. Mỗi cây dùng **chung cấu trúc chia nút** cho hai nhiệm vụ; mỗi lá trả về một cặp `(p_fail, pred_score)`.

![Hình 3.1a. Luồng dữ liệu và cách chia theo thời gian](TV2/architecture/01_luong_du_lieu.png)

![Hình 3.1b. Kiến trúc huấn luyện và suy luận của Random Forest đa nhiệm](TV2/architecture/02_rung_da_nhiem.png)

Các thành phần của hệ thống:

| Thành phần | Đầu vào → đầu ra |
|---|---|
| Chuẩn bị đặc trưng | `studentVle.csv` → lọc ngày 0–27 → tổng hợp 6 cột tương tác theo học viên và đợt mở |
| Chuẩn bị nhãn | `studentInfo.csv`, `assessments.csv`, `studentAssessment.csv` → nhãn `fail` và điểm `score` của TMA mục tiêu |
| Ghép mẫu và chia theo thời gian | Đặc trưng + nhãn → `features_labels.csv` → Train 2013J, Validation 2014B, Test 2014J |
| Huấn luyện và lựa chọn | Train → cây/rừng ứng viên; Validation → cấu hình và ngưỡng cảnh báo; Test → đánh giá, không dùng để điều chỉnh cấu hình hoặc ngưỡng |
| Suy luận | Sáu đặc trưng đến ngày 27 của một học viên → rừng đã chốt → xác suất trượt ước lượng, cờ cảnh báo và điểm TMA dự báo |

Nhãn chỉ dùng trong huấn luyện, chọn cấu hình/ngưỡng và đánh giá; không đi vào véc-tơ đặc trưng. Mã học viên và mã đợt chỉ để ghép bảng. Xác suất đầu ra là ước lượng từ rừng, không mặc định xem là xác suất đã hiệu chỉnh.

## 3.2. Các bước triển khai

1. **Tạo mẫu.** Cộng lượt tương tác thành `total_clicks`, `clicks_w1`–`clicks_w4` và đếm `active_days`, giữ đúng quy ước ngày 0–27. Điền 0 cho mẫu đủ nhãn nhưng không có nhật ký trong khoảng quan sát. Ghép nhãn `fail` (`Fail` = 1, `Pass`/`Distinction` = 0) và `score` (0–100); loại `Withdrawn` và bản ghi thiếu điểm khỏi bộ thực nghiệm.
2. **Huấn luyện cây đa nhiệm.** Tính chuẩn Gini và MSE từ Train. Tại mỗi nút, duyệt trung điểm giữa các giá trị liên tiếp khác nhau của từng đặc trưng được xét. Chọn phép chia hợp lệ có tổng mức giảm Gini/MSE chuẩn hóa lớn nhất. Khi dừng, lưu tỷ lệ trượt và điểm trung bình tại lá.
3. **Mở rộng thành rừng.** Mỗi cây nhận một mẫu bootstrap lấy từ Train; ở mỗi nút, chỉ xét một tập con đặc trưng chọn ngẫu nhiên. Mọi cây trong rừng dùng chung chuẩn Gini/MSE tính trên Train gốc. Khi suy luận, lấy trung bình riêng cho xác suất và điểm từ các cây.
4. **Chọn cấu hình và ngưỡng.** Với mỗi cấu hình, chọn ngưỡng tối ưu F1 lớp trượt trên Validation. Trong vòng tối ưu v2, xếp cấu hình theo F1 Validation giảm dần, nếu bằng nhau xét AP giảm dần rồi MAE tăng dần. So sánh chính dùng RF đa nhiệm v2 trên sáu đặc trưng gốc (60 cây, độ sâu tối đa 4, tối thiểu 10 mẫu/lá, xét 3 đặc trưng/nút). Chỉ dùng Test để đo kết quả sau khi chốt.

## 3.3. Minh họa chạy tay

Ví dụ giả lập dùng một đặc trưng `total_clicks`, bốn mẫu huấn luyện và một cây có `max_depth = 1`, `min_samples_leaf = 1`, `min_samples_split = 2`. Hai nhiệm vụ có trọng số 0,5; không cân bằng trọng số lớp. Các tham số nhỏ này chỉ để minh họa, không phải cấu hình thực nghiệm.

| Mẫu | `total_clicks` | `fail` | `score` |
|---|---:|---:|---:|
| A | 10 | 1 | 40 |
| B | 20 | 1 | 60 |
| C | 30 | 0 | 80 |
| D | 40 | 0 | 100 |

**Bước 1 — Tính tại nút gốc.** Tỷ lệ trượt là 2/4, nên `Gini = 2 × 0,5 × 0,5 = 0,5`. Điểm trung bình là 70, nên `MSE = [(40−70)² + (60−70)² + (80−70)² + (100−70)²]/4 = 500`. Đây cũng là hai chuẩn của ví dụ.

**Bước 2 — Chấm điểm phép chia.** Với mỗi đại lượng bất thuần, mức giảm bằng giá trị nút cha trừ trung bình có trọng số theo số mẫu ở hai nút con. Điểm chia là `0,5 × ΔGini/0,5 + 0,5 × ΔMSE/500`.

| Ngưỡng `t` (trái: `x ≤ t`) | Số mẫu trái/phải | Gini sau chia | MSE sau chia | ΔGini | ΔMSE | Điểm chia |
|---:|:---:|---:|---:|---:|---:|---:|
| 15 | 1/3 | 1/3 | 200 | 1/6 | 300 | 0,4667 |
| **25** | **2/2** | **0** | **100** | **0,5** | **400** | **0,9000** |
| 35 | 3/1 | 1/3 | 200 | 1/6 | 300 | 0,4667 |

Tại `t = 25`, cả hai nút con thuần về nhãn trượt, nên Gini của mỗi nút là 0. Hai cặp điểm `(40, 60)` và `(80, 100)` có MSE bằng 100 quanh trung bình tương ứng là 50 và 90. Điểm chia 0,9000 là cao nhất nên cây chọn ngưỡng 25.

**Bước 3 — Tạo lá và suy luận.** Cây dừng ở độ sâu 1. Lá trái chứa A, B nên trả `(1, 50)`; lá phải chứa C, D nên trả `(0, 90)`. Học viên mới có 22 lượt tương tác đi vào lá trái vì `22 ≤ 25`: xác suất trượt ước lượng là 1,00 và điểm dự báo là 50. Nếu giả sử ngưỡng cảnh báo là 0,50, hệ thống bật cảnh báo. Giá trị 1,00 chỉ phản ánh cả hai mẫu trong lá đều trượt, không bảo đảm học viên mới chắc chắn trượt.

![Hình 3.2. Đường đi của mẫu 22 lượt tương tác trong cây minh họa](TV2/architecture/03_chay_tay.png)

Trong rừng, thao tác đi từ gốc đến lá được lặp trên từng cây. Ví dụ, nếu ba cây trả `(1,00; 50)`, `(0,50; 60)`, `(0,00; 70)` thì rừng trả `(0,50; 60)` và bật cảnh báo tại ngưỡng minh họa 0,50 vì dùng điều kiện `≥`. Ba cặp này chỉ minh họa phép gộp, không phải kết quả huấn luyện thêm trên bảng bốn mẫu.

## 3.4. Thuật toán huấn luyện và suy luận

**Tiêu chí chia nút.** Với `p` là tỷ lệ lớp trượt và `ȳ` là điểm trung bình trong nút, `Gini = 2p(1−p)` và `MSE = mean((score−ȳ)²)`. Dùng `Sg = max(Gini(Train), ε)` và `Sm = max(MSE(Train), ε)` với `ε = 10⁻¹²`. Không nhầm ngưỡng chia nút `t` (đơn vị của đặc trưng) với ngưỡng cảnh báo `τ` (áp dụng trên xác suất đầu ra). Pseudocode dưới đây mô tả trường hợp không cân bằng trọng số lớp.

```text
HUẤN LUYỆN RỪNG(Train, cấu hình):
    tính Sg và Sm trên Train gốc
    cho b từ 1 đến số cây:
        lấy mẫu bootstrap từ Train, có hoàn lại, cùng kích thước Train
        cây[b] ← TẠO NÚT(mẫu bootstrap, độ sâu = 0)
    trả về các cây

TẠO NÚT(mẫu, độ sâu):
    lá ← (tỷ lệ trượt, điểm trung bình giới hạn trong [0, 100])
    nếu đạt độ sâu tối đa, không đủ mẫu để chia,
       hoặc cả Gini và MSE gần 0: trả về lá
    chọn ngẫu nhiên tập con đặc trưng tại nút
    với mỗi đặc trưng j và trung điểm t giữa hai giá trị khác nhau liên tiếp:
        chia mẫu thành x[j] ≤ t và x[j] > t
        bỏ qua nếu một bên có ít hơn min_samples_leaf mẫu
        tính ΔGini và ΔMSE theo số mẫu hai nút con
        chấm điểm w_clf × ΔGini/Sg + w_reg × ΔMSE/Sm
    nếu không có phép chia cải thiện đủ lớn: trả về lá
    giữ cặp (j, t) tốt nhất và đệ quy tạo hai nút con

SUY LUẬN(x, rừng, τ):
    với mỗi cây, đi trái nếu x[j] ≤ t, ngược lại đi phải, đến khi gặp lá
    p ← trung bình tỷ lệ trượt từ các lá đã đến
    s ← trung bình điểm dự báo từ các lá đã đến
    trả về (xác suất trượt ước lượng p, cảnh báo p ≥ τ, điểm dự báo s)
```

Cây đơn dùng cùng `TẠO NÚT` trên toàn bộ Train, không bootstrap và xét toàn bộ đặc trưng trong cấu hình cây đối chiếu. Với mỗi cấu hình rừng, bước chọn `τ` thực hiện trên dự báo Validation, bên ngoài thuật toán xây cây.

**Đối chiếu triển khai:** [`multitask_tree.py`](../../src/multitask_tree.py) · [`run_tv2.py`](../../src/run_tv2.py) · [`optimize_tv2.py`](../../src/optimize_tv2.py).

# CHƯƠNG 4. THỰC NGHIỆM VÀ ĐÁNH GIÁ

## 4.1. Dữ liệu thực nghiệm

Thực nghiệm sử dụng OULAD, giới hạn ở học phần EEE. Mỗi mẫu là một học viên trong một đợt mở môn. Bài TMA mục tiêu được chọn trước theo đợt, có hạn nộp ngày 33 và trọng số 16%. Nhóm tổng hợp sáu đặc trưng từ nhật ký `studentVle.csv` trong ngày 0–27 và ghép với nhãn cuối môn (`fail`) và điểm TMA (`score`). Với mẫu đủ hai nhãn nhưng không có nhật ký trong cửa sổ quan sát, các đặc trưng tương tác được điền 0; không dùng 0 để thay điểm TMA bị thiếu.

| Đợt | Vai trò | Lượt đăng ký | Withdrawn | Thiếu điểm sau khi loại Withdrawn | Mẫu giữ lại | Số ca trượt |
|---|---|---:|---:|---:|---:|---:|
| 2013J | Train | 1.052 | 243 | 60 | 749 | 142 |
| 2014B | Validation | 694 | 173 | 49 | 472 | 115 |
| 2014J | Test | 1.188 | 306 | 56 | 826 | 145 |
| **Tổng** | | **2.934** | **722** | **165** | **2.047** | **402** |

Chia theo đợt thay vì trộn ngẫu nhiên để đánh giá trên một đợt mới hơn. Tập Train dùng để học; Validation dùng để chọn cấu hình và ngưỡng cảnh báo; Test dùng để đánh giá sau khi đã chốt. Lớp trượt chiếm 17,55% Test, nên Accuracy không đủ để đánh giá một hệ thống cảnh báo. Theo [báo cáo TV1](TV1/Report_ThanhVien1.md), mã TMA lần lượt là `30709`, `30714` và `30719` cho 2013J, 2014B và 2014J. Có bốn học viên xuất hiện ở cả Train và Test; đơn vị mẫu là một học viên trong một đợt mở môn, nên đây là đánh giá theo thời gian, không phải đánh giá trên các tập học viên hoàn toàn tách biệt.

**Kiểm tra chất lượng dữ liệu.** TV1 ghi nhận 12.298 bản ghi giống hoàn toàn trong 176.819 dòng tương tác EEE thuộc ngày 0–27. Không có mã phiên truy cập để kết luận các dòng này là lỗi trùng. Quy trình chính giữ nguyên các dòng; một thử nghiệm độ nhạy riêng của hai RF độc lập khi loại dòng giống nhau cho F1 Test 0,3879 thay vì 0,3878, MAE 8,9864 thay vì 8,9922. Quy ước chính không được đổi để giữ tính nhất quán với bảng đặc trưng đã bàn giao.

![Hình 4.1. Lượt tương tác trung bình theo tuần của các mẫu đủ hai nhãn](TV1/weekly.png)

## 4.2. Cấu hình mô hình và môi trường thực nghiệm

| Cấu hình | Mục đích |
|---|---|
| Dummy | Trả tỷ lệ trượt của Train cho mọi mẫu, dùng ngưỡng 0,5; dự báo điểm bằng trung vị điểm Train. |
| Hai RF độc lập (TV1) | Một rừng phân loại và một rừng hồi quy; cấu hình đối chứng đã lưu dùng 60 cây mỗi rừng, độ sâu tối đa 4 và ít nhất 10 mẫu/lá. |
| Cây quyết định đa nhiệm | Một cây với tiêu chí chia kết hợp hai nhiệm vụ; làm mốc so sánh với rừng. |
| RF đa nhiệm v2 – F1 | 60 cây, độ sâu tối đa 4, ít nhất 10 mẫu/lá, xét 3 đặc trưng/nút; trọng số phân loại và hồi quy đều 0,5; không dùng trọng số lớp. Ngưỡng cảnh báo chọn trên Validation là 0,1899. |

So sánh chính giữ nguyên sáu đặc trưng cho các mô hình học từ dữ liệu. Các cấu hình v3 dùng để khảo sát thêm, trong đó nhánh mở rộng dùng đặc trưng thứ bảy là `pre_course_clicks`. Thực nghiệm dùng Python và Jupyter; NumPy, pandas, scikit-learn và Matplotlib phục vụ xử lý dữ liệu, đối chứng, đánh giá và biểu đồ. Báo cáo TV1 ghi Python 3.13.12. [Metadata lượt chạy TV2 cơ sở](../../evidence/TV2/metadata/run_metadata.json) ghi Python 3.12.14 trên Linux x86_64; phiên bản thư viện được lưu trong [`requirements.txt`](../../requirements.txt). [Metadata tối ưu v2](../../evidence/TV2/metadata/optimization_round2_metadata.json) ghi nhận 171 cấu hình được khảo sát và seed 42 cho cấu hình chính. Chưa có thông tin CPU và RAM của lượt chạy gốc. [Notebook Colab](https://colab.research.google.com/drive/1p_t_-zB5o8U8bb4XixOPT0WZdUKoykbB) chạy trên CPU, tải ZIP OULAD từ [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/349/open+university+learning+analytics+dataset), và tái lập kết quả của **cấu hình đã chọn**, không lặp lại quá trình khảo sát 171 cấu hình. Notebook ghi phiên bản Python và thư viện của lượt chạy vào `rf_training_config.csv`. Random Forest không có epoch; quá trình tích lũy từ 1 đến 60 cây được lưu riêng trên Validation với cùng ngưỡng cảnh báo để phục vụ phân tích, không dùng để chọn lại cấu hình.

## 4.3. Phương pháp đánh giá

- **Phân loại:** Precision đo tỷ lệ cảnh báo đúng; Recall đo tỷ lệ phát hiện trong số ca trượt; F1 là trung bình điều hòa của hai chỉ số. Ba chỉ số này phụ thuộc vào ngưỡng. ROC-AUC đo khả năng xếp hạng hai lớp; cột `PR-AUC` trong kết quả là **Average Precision (AP)** do mã dùng `average_precision_score`, phù hợp để xem khả năng xếp hạng khi lớp trượt ít hơn.
- **Hồi quy:** MAE đo sai số tuyệt đối trung bình theo đơn vị điểm; RMSE phạt mạnh hơn các sai số lớn; R² so sánh tổng sai số bình phương với mốc dự báo bằng trung bình của tập đánh giá. MAE là thước đo chính để so sánh sai số điểm.

## 4.4. Kết quả thực nghiệm

**Bảng 4.1. Kết quả phân loại trên 826 mẫu Test.** Precision của Dummy được quy ước bằng 0 vì không phát cảnh báo.

| Mô hình | Precision | Recall | F1 | AP | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Dummy | 0,000 | 0,000 | 0,000 | 0,176 | 0,500 |
| Hai RF độc lập | **0,283** | 0,614 | **0,388** | **0,329** | **0,675** |
| Cây quyết định đa nhiệm | 0,229 | **0,634** | 0,336 | 0,290 | 0,650 |
| RF đa nhiệm v2 – F1 | 0,261 | 0,628 | 0,368 | 0,309 | 0,668 |

**Bảng 4.2. Kết quả hồi quy trên cùng 826 mẫu Test.** MAE và RMSE tính theo đơn vị điểm.

| Mô hình | MAE | RMSE | R² |
|---|---:|---:|---:|
| Dummy | **8,33** | 11,36 | −0,001 |
| Hai RF độc lập | 8,99 | 11,25 | 0,017 |
| Cây quyết định đa nhiệm | 9,05 | 11,33 | 0,003 |
| RF đa nhiệm v2 – F1 | 8,94 | **11,12** | **0,040** |

Notebook Colab tái lập v2 trên Test với **Precision 0,2607; Recall 0,6276; F1 0,3684; AP 0,3089; ROC-AUC 0,6677; MAE 8,9423; RMSE 11,1178; R² 0,0403**. Ma trận nhầm lẫn có 423 dự báo qua đúng, 258 cảnh báo sai, 54 ca trượt bị bỏ sót và 91 cảnh báo đúng. Ba dòng đối chứng trong notebook lấy từ kết quả đã lưu, không huấn luyện lại.

![Hình 4.2. Ma trận nhầm lẫn, ROC và Precision–Recall trên tập Test](TV2/charts/07_confusion_matrices_and_roc_pr.png)

*Hình 4.2 có thêm RF v3 mở rộng; mô hình này không nằm trong so sánh chính vì dùng thêm một đặc trưng.*

## 4.5. Phân tích và so sánh

**So với Dummy.** Dummy có Accuracy 82,45% nhưng bỏ sót toàn bộ 145 ca trượt. RF đa nhiệm v2 phát hiện khoảng 62,8% số ca trượt và có AP cao hơn Dummy (0,309 so với 0,176). Tuy nhiên, ở đầu ra điểm, dự báo trung vị của Dummy có MAE thấp hơn (8,33 so với 8,94). V2 cải thiện RMSE, nhưng chưa vượt được mốc đơn giản theo thước đo hồi quy chính.

**So với hai RF độc lập và cây đơn.** V2 giảm MAE nhẹ so với hai RF độc lập (8,94 so với 8,99) và có Recall nhỉnh hơn, nhưng F1 và AP thấp hơn. So với cây đa nhiệm đơn, V2 cải thiện F1, AP và MAE, đổi lại Recall giảm nhẹ. Do đó, kết quả ủng hộ việc tập hợp nhiều cây hơn là một cây đơn theo một số chỉ số, nhưng không chứng minh chia sẻ cấu trúc tốt hơn hai rừng độc lập.

**Bảng 4.3. Các cấu hình v3 đã chọn trên Validation, đánh giá trên Test.** Đối chiếu [CSV vòng 3](../../evidence/TV2/metrics/optimization_round3_comparison.csv).

| Cấu hình v3 | Đặc trưng | Tiêu chí chọn | F1 Test | AP Test | MAE Test |
|---|---:|---|---:|---:|---:|
| V3 cơ sở | 6 | F1 | 0,3771 | 0,3074 | 8,9302 |
| V3 mở rộng | 7 | F1 | 0,3762 | 0,3186 | 8,9798 |
| V3 mở rộng | 7 | AP | 0,3818 | 0,3338 | 8,9870 |

Hai bản mở rộng dùng thêm `pre_course_clicks`. Bản chọn theo AP cải thiện AP so với v2 và hai RF độc lập, nhưng F1 vẫn thấp hơn hai RF độc lập (0,3878). Vì đồng thời đổi bộ đầu vào và quá trình chọn cấu hình, không thể quy chênh lệch chỉ cho đặc trưng mới. V2 vẫn là cấu hình tái lập chính trong Colab.

**Diễn biến khi tích lũy cây.** Trên Validation và tại cùng ngưỡng 0,1899, từ 1 đến 60 cây F1 tăng từ 0,4296 lên 0,4896, trong khi MAE tăng từ 8,9177 lên 9,1248 điểm. Các chỉ số không đổi theo một chiều ở mọi mốc. So sánh này dùng các cây đầu tiên của cùng một rừng, không phải các mô hình được tối ưu riêng và không chứng minh rằng thêm cây sẽ cải thiện đồng thời hai nhiệm vụ.

**Độ ổn định theo seed.** Qua năm seed (`0`, `1`, `2`, `42`, `100`), RF v2 với ngưỡng chọn trực tiếp trên Validation đạt F1 Test **0,376 ± 0,005** và MAE **8,95 ± 0,05** (trung bình ± độ lệch chuẩn theo [CSV đã lưu](../../evidence/TV2/diagnostics/multiseed_round2_results.csv)). Đây là độ dao động theo seed trên cùng một đợt Test, không phải khoảng tin cậy hay bằng chứng tổng quát hóa sang đợt khác.

## 4.6. Thảo luận

- **Chất lượng cảnh báo:** trên Test, V2 nhận ra 91/145 ca trượt nhưng bỏ sót 54 ca. F1 thấp hơn hai RF độc lập dù Recall cao hơn, cho thấy việc phát hiện thêm ca trượt đi kèm nhiều cảnh báo sai hơn. Khi triển khai, ngưỡng nên được chọn theo số trường hợp giảng viên có thể theo dõi và chi phí bỏ sót, không chỉ theo F1.
- **Trường hợp dự báo điểm chưa tốt:** phân tích đã lưu của **RF đa nhiệm v1** cho thấy nhóm `total_clicks ≤ 219` có MAE 12,11, so với 7,56 ở nhóm tương tác nhiều hơn; nhóm điểm thật dưới 60 có MAE 25,34 với 27 mẫu. Đây là dấu hiệu điểm thấp có thể bị dự báo quá cao trong cấu hình v1, không phải kết luận đã kiểm chứng cho v2.
- **Khả năng áp dụng:** có thể thử dùng thứ hạng rủi ro để ưu tiên trao đổi với học viên. Chưa nên dùng dự báo điểm để chấm điểm hay dùng xác suất như mức rủi ro đã hiệu chỉnh; cần đánh giá thêm trên đợt mới, kiểm tra sai số trên các nhóm và ghi nhận tác động của cảnh báo trong thực tế.

# CHƯƠNG 5. KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN

## 5.1. Kết quả triển khai và mức độ hoàn thành

Learning Radar đã triển khai quy trình từ nhật ký tương tác đến dự báo đồng thời nguy cơ trượt học phần và điểm TMA từ cuối tuần 4. Dự án đã xây dựng cây và rừng đa nhiệm dùng chung cấu trúc chia nút, thực hiện so sánh với cây đơn, hai rừng độc lập và Dummy trên một đợt mở mới hơn.

Mục tiêu tạo được hai đầu ra từ một mô hình đã đạt. Lợi ích về chất lượng dự báo chưa đồng đều: RF đa nhiệm v2 có MAE thấp hơn hai RF độc lập nhưng không thắng Dummy theo MAE; F1 và AP cũng không vượt hai RF độc lập. Vì vậy, kết quả hiện tại chứng minh tính khả thi của thiết kế đa nhiệm, chưa đủ để khẳng định nó là lựa chọn tốt nhất cho cả hai đầu ra.

## 5.2. Hạn chế và hướng phát triển

1. **Kiểm chứng khả năng tổng quát:** thử trên thêm đợt mở và học phần khác, giữ mốc dự báo cố định; báo cáo độ bất định của chỉ số thay vì diễn giải chênh lệch nhỏ như cải thiện chắc chắn.
2. **Đánh giá theo mục đích sử dụng cảnh báo:** kiểm tra hiệu chỉnh xác suất và thử chọn ngưỡng theo số ca có thể hỗ trợ hoặc mức Recall cần đạt. Kiểm tra riêng các nhóm ít tương tác và có rủi ro bị bỏ sót.
3. **Cải thiện hồi quy và phạm vi đối tượng:** giữ trung vị Train làm mốc MAE; phân tích sai số ở nhóm điểm thấp và thử thêm tín hiệu thực sự sẵn có tại cuối tuần 4. Xem xét riêng nhóm không nộp bài hoặc bỏ học, thay vì gán điểm 0 hay coi họ tương đương với lớp trượt hiện tại.

# TÀI LIỆU THAM KHẢO

- Kuzilek, J., Hlosta, M. & Zdrahal, Z. (2017). *Open University Learning Analytics Dataset*. Scientific Data, 4, 170171. <https://doi.org/10.1038/sdata.2017.171>.
- Breiman, L. (2001). *Random Forests*. Machine Learning, 45, 5–32. <https://doi.org/10.1023/A:1010933404324>.
# PHỤ LỤC

## A. Mã nguồn và hướng dẫn chạy lại

Từ `ML_BCCK/`, cài thư viện bằng `python -m pip install -r requirements.txt`. Nếu cần tạo lại dữ liệu đầu vào, chạy `src/notebooks/Thanh_vien_1.ipynb` với thư mục làm việc `src/notebooks/`. Notebook đọc thư mục `ML_BCCK/data/oulad/` hoặc `oulad.zip` đặt cạnh notebook. Sau đó, từ `ML_BCCK/`, chạy lần lượt:

```bash
python src/run_tv2.py
python src/optimize_tv2.py
python src/optimize_round3.py
python src/generate_charts.py
```

Các script ghi đè kết quả đã lưu. Nếu chỉ cần đối chiếu báo cáo, dùng CSV hiện có, không cần chạy lại.

- **Mã nguồn và README:** [`multitask_tree.py`](../../src/multitask_tree.py), [`run_tv2.py`](../../src/run_tv2.py), [`optimize_tv2.py`](../../src/optimize_tv2.py), [`optimize_round3.py`](../../src/optimize_round3.py) và [README của Learning Radar](../../README.md#chạy-lại). Kho mã: [Apase-Organization/Machine-Learning-BCCK](https://github.com/Apase-Organization/Machine-Learning-BCCK).

**Tái lập trên Colab:** mở [notebook Learning Radar](https://colab.research.google.com/drive/1p_t_-zB5o8U8bb4XixOPT0WZdUKoykbB) và chọn **Chạy tất cả**. Notebook tải OULAD trực tiếp, không clone GitHub. Trong phiên chạy, mục **Tệp** → `/content/learning_radar_minimal/exports/` chứa bốn CSV:

| Tệp | Nội dung |
|---|---|
| `rf_training_config.csv` | Cấu hình v2, đặc trưng, ngưỡng và môi trường của lượt chạy |
| `rf_validation_by_tree_count.csv` | 60 mốc tích lũy cây trên Validation, chỉ số và chênh lệch so với mốc trước |
| `test_metrics.csv` | Chỉ số Test của v2 và ba đối chứng, ghi rõ nguồn từng dòng |
| `test_predictions.csv` | 826 dự báo Test của v2, cùng nhãn thật và ngưỡng; không phải dự báo của các mô hình đối chứng |

## B. Kết quả thực nghiệm bổ sung

- **Bảng kết quả gốc:** [`metrics_summary.csv`](../../evidence/TV2/metrics/metrics_summary.csv), [`optimization_comparison.csv`](../../evidence/TV2/metrics/optimization_comparison.csv), [`optimization_round3_comparison.csv`](../../evidence/TV2/metrics/optimization_round3_comparison.csv), [`error_analysis.csv`](../../evidence/TV2/diagnostics/error_analysis.csv).
- **Ba tài liệu đã hợp nhất:** [TV1 — dữ liệu và hai RF độc lập](TV1/Report_ThanhVien1.md), [TV2 — thực nghiệm và tối ưu](TV2/Report_ThanhVien2.md), [Chương 3 — thiết kế và minh họa chạy tay](TV2/Chuong_3_Mo_hinh_trien_khai.md).
