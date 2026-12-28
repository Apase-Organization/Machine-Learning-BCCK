# LEARNING RADAR — CẢNH BÁO SỚM KẾT QUẢ HỌC TẬP

## CHƯƠNG 1. GIỚI THIỆU BÀI TOÁN

### 1.1. Bối cảnh và nhu cầu

Khi kết quả cuối học phần được công bố, giảng viên không còn nhiều cơ hội hỗ trợ học viên ngay trong đợt học đó. Tuy nhiên, hệ thống học tập trực tuyến đã ghi nhận tương tác của học viên từ những tuần đầu. Các bản ghi này không trực tiếp đo mức độ hiểu bài, nhưng có thể cung cấp tín hiệu sớm để giảng viên xác định ai cần được theo dõi hoặc trao đổi thêm.

Learning Radar đặt mốc dự báo tại **cuối tuần 4**. Với mỗi học viên trong một đợt mở học phần EEE, hệ thống trả lời hai câu hỏi: học viên có nguy cơ trượt cuối học phần ở mức nào, và điểm dự kiến của bài đánh giá do giảng viên chấm (Tutor Marked Assessment, TMA) là bao nhiêu? Bài TMA mục tiêu có hạn nộp vào **ngày 33** và trọng số **16%** trong cả ba đợt được khảo sát. Hai kết quả trả lời hai nhu cầu khác nhau: cảnh báo rủi ro dài hạn và ước lượng kết quả của một bài đánh giá gần mốc dự báo.

### 1.2. Dữ liệu đầu vào

Dữ liệu lấy từ **Open University Learning Analytics Dataset (OULAD)**. Một mẫu tương ứng với một học viên trong một đợt mở học phần EEE. Nhật ký `studentVle.csv` cung cấp các lượt tương tác trên môi trường học trực tuyến. Quy ước khai giảng là ngày 0; mô hình chính chỉ dùng tương tác trong khoảng ngày 0–27.

| Đặc trưng | Ý nghĩa | Khoảng ngày |
|---|---|---|
| `active_days` | Số ngày có bản ghi tương tác | 0–27 |
| `total_clicks` | Tổng lượt tương tác trong bốn tuần | 0–27 |
| `clicks_w1` | Tổng lượt tương tác tuần 1 | 0–6 |
| `clicks_w2` | Tổng lượt tương tác tuần 2 | 7–13 |
| `clicks_w3` | Tổng lượt tương tác tuần 3 | 14–20 |
| `clicks_w4` | Tổng lượt tương tác tuần 4 | 21–27 |

Cả hai nhiệm vụ dùng chung sáu đặc trưng trên. Mã học viên, mã học phần, mã đợt và mã bài dùng để định danh hoặc ghép bảng, không dùng để dự báo. Kết quả cuối môn lấy từ `studentInfo.csv`; bài mục tiêu và điểm thật được xác định qua `assessments.csv` và `studentAssessment.csv`. Đây là nguồn tạo **nhãn**, không phải dữ liệu đầu vào khi dự báo. Điểm đã có ở các bài khác cũng không được đưa vào mô hình chính vì không xác nhận được thời điểm công bố điểm. Nhánh thử nghiệm mở rộng v3 bổ sung `pre_course_clicks` (tổng lượt tương tác trước khai giảng) và được xem xét riêng với mô hình chính.

### 1.3. Kết quả đầu ra

| Nhiệm vụ | Nhãn huấn luyện | Đầu ra dự báo |
|---|---|---|
| Phân loại nhị phân | `fail = 1` nếu `Fail`; `fail = 0` nếu `Pass` hoặc `Distinction` | `p_fail`, xác suất trượt cuối học phần ước lượng trong khoảng [0, 1] |
| Hồi quy | `score`, điểm thực của bài TMA mục tiêu trên thang 0–100 | `pred_score`, điểm TMA dự báo trên cùng thang điểm |

Có thể phát cờ cảnh báo khi `p_fail` đạt hoặc vượt ngưỡng đã chọn. Cờ là kết quả xử lý đầu ra phân loại, không phải nhiệm vụ thứ ba. Nhãn trượt lấy từ kết quả cuối học phần, không suy ra bằng cách đặt ngưỡng lên điểm TMA.

### 1.4. Mục tiêu cần đạt được

- Tại cuối tuần 4, dùng một mô hình để dự báo đồng thời nguy cơ trượt cuối học phần và điểm TMA từ thông tin đã quan sát.
- Kiểm tra liệu việc chia sẻ cấu trúc cây giữa hai nhiệm vụ có đem lại lợi ích so với hai Random Forest huấn luyện riêng; dùng một cây đa nhiệm để đối chiếu với phương án tập hợp nhiều cây.
- Đánh giá riêng từng nhiệm vụ trên đợt mở mới hơn: xem xét khả năng nhận diện lớp trượt bằng Precision, Recall và F1; đo sai số điểm bằng MAE. Hệ thống hỗ trợ ưu tiên theo dõi, không thay thế đánh giá của giảng viên.

### 1.5. Điều kiện và giới hạn

- **Phạm vi dữ liệu:** nghiên cứu giới hạn ở học phần EEE, với 2.047 mẫu đủ hai nhãn. Ba đợt được chia theo thời gian: 2013J để huấn luyện, 2014B để chọn cấu hình và ngưỡng cảnh báo, 2014J để kiểm tra. Kết quả chưa xác nhận khả năng áp dụng sang môn khác hoặc đợt mới ngoài dữ liệu.
- **Phạm vi đối tượng:** bộ thực nghiệm loại `Withdrawn` và các mẫu thiếu điểm TMA. Không gán điểm 0 cho mẫu thiếu điểm và không diễn giải kết quả như mô hình dự báo bỏ học. Những học viên cần hỗ trợ nhưng không nộp bài có thể không được đại diện đầy đủ.
- **Giới hạn quan sát:** lượt nhấp phản ánh hoạt động được ghi nhận, không đo trực tiếp kiến thức hay thời gian học ngoài nền tảng. Hạn nộp TMA là ngày 33, nhưng một số học viên đã nộp sớm hoặc có điểm chuyển từ đợt trước; vì vậy, không khẳng định mọi bài đều được nộp sau mốc dự báo.
- **Giới hạn sử dụng:** xác suất là ước lượng của mô hình, không mặc định đã được hiệu chỉnh tốt. Điểm dự báo và cờ cảnh báo không dùng để chấm điểm, loại học viên hoặc kết luận nguyên nhân học viên gặp khó khăn.

## CHƯƠNG 2. CƠ SỞ LÝ THUYẾT VÀ MÔ HÌNH LIÊN QUAN

### 2.1. Kiến thức nền tảng

**Học có giám sát.** Mỗi mẫu huấn luyện gồm véc-tơ đặc trưng tương tác và hai nhãn đã biết. Phân loại nhị phân học cách ước lượng nguy cơ thuộc lớp trượt; hồi quy học cách dự báo điểm số liên tục. Hai nhãn có thể cùng liên quan đến hành vi học tập, nhưng không thay thế cho nhau: một bài TMA chỉ là một phần của kết quả cuối học phần.

**Cây quyết định.** Mỗi nút trong kiểm tra một điều kiện trên một đặc trưng, chẳng hạn `total_clicks ≤ t`, rồi chuyển mẫu sang nhánh tương ứng. Với phân loại nhị phân, độ bất thuần Gini tại một nút là `2p(1 − p)`, trong đó `p` là tỷ lệ lớp trượt tại nút trong trường hợp không dùng trọng số mẫu. Với hồi quy, độ bất thuần có thể đo bằng sai số bình phương trung bình (MSE) quanh điểm trung bình tại nút. Phép chia tốt làm giảm độ bất thuần của các nút con so với nút cha, có tính đến trọng lượng tương ứng của mỗi nút con.

**Học đa nhiệm.** Thay vì tìm hai cấu trúc cây độc lập, mô hình đa nhiệm tìm một cấu trúc chia mẫu phục vụ cả hai nhãn. Vì mức giảm Gini và mức giảm MSE khác thang đo, dự án chuẩn hóa từng đại lượng bằng độ bất thuần tương ứng tính trên tập Train rồi kết hợp bằng trọng số. Việc chuẩn hóa này áp dụng cho **tiêu chí chia nút**, không phải cho sáu đặc trưng đầu vào. Trọng số nhiệm vụ quyết định mức ưu tiên tương đối của hai mục tiêu khi chọn phép chia.

**Random Forest.** Rừng huấn luyện nhiều cây trên các mẫu bootstrap (lấy mẫu có hoàn lại) và xét ngẫu nhiên một tập con đặc trưng ở mỗi nút. Sự ngẫu nhiên làm các cây bớt giống nhau; tổng hợp dự báo có thể giảm độ nhạy với biến động của dữ liệu so với dùng một cây. Với rừng đa nhiệm, mỗi cây trả một cặp dự báo; rừng lấy trung bình từng thành phần riêng.

**Đánh giá hai đầu ra.** Precision cho biết trong số học viên bị cảnh báo có bao nhiêu người thực sự trượt; Recall cho biết trong số học viên trượt có bao nhiêu người được phát hiện; F1 cân bằng hai chỉ số này. MAE là trung bình sai số tuyệt đối ở đầu ra hồi quy, đo trực tiếp bằng đơn vị điểm. F1 phụ thuộc vào ngưỡng cảnh báo, nên ngưỡng được chọn trên Validation, không dựa vào Test.

### 2.2. Các mô hình/phương pháp liên quan

| Phương pháp | Nguyên lý và kiến trúc tổng quát | Ưu điểm | Hạn chế và vai trò trong đề tài |
|---|---|---|---|
| **Decision Tree đa nhiệm** | Một cây nhận sáu đặc trưng; mỗi nút chọn phép chia theo tiêu chí kết hợp Gini và MSE; mỗi lá lưu một ước lượng nguy cơ trượt và một điểm TMA dự báo. | Dễ minh họa đường đi của một mẫu và cách một phép chia phục vụ cả hai nhiệm vụ. | Nhạy với thay đổi dữ liệu và có thể quá khớp; dùng làm mốc đối chiếu để xem việc tập hợp nhiều cây đem lại lợi ích gì. |
| **Hai Random Forest độc lập** | Từ cùng sáu đặc trưng, `RandomForestClassifier` học riêng nhãn `fail`, còn `RandomForestRegressor` học riêng nhãn `score`. Mỗi rừng có cấu trúc riêng. | Dễ triển khai bằng scikit-learn; mỗi nhiệm vụ được tối ưu độc lập, không bị ràng buộc bởi tiêu chí chia chung. | Không chia sẻ cấu trúc giữa hai nhiệm vụ; cần duy trì hai rừng. Dùng làm đối chứng để kiểm tra giá trị của việc học chung. |
| **Random Forest đa nhiệm** | Nhiều cây đa nhiệm được huấn luyện với bootstrap và tập con đặc trưng ngẫu nhiên. Mỗi cây trả cả xác suất trượt và điểm; rừng lấy trung bình theo từng đầu ra. | Một cấu trúc dự báo chung cho hai nhiệm vụ; việc tổng hợp nhiều cây có thể ổn định hơn một cây đơn lẻ. | Cần tự triển khai tiêu chí chia kết hợp; khó giải thích hơn một cây. Nếu hai nhiệm vụ ưu tiên các phép chia khác nhau, dùng chung cấu trúc có thể làm giảm chất lượng một đầu ra. Đây là mô hình chính của đề tài. |

### 2.3. Lựa chọn mô hình/phương pháp

**Mối liên hệ với đề tài.** Tại cùng mốc cuối tuần 4, giảng viên cần hai dự báo cho cùng một học viên. Cả hai có thể khai thác tín hiệu từ số ngày hoạt động và mức tương tác theo tuần. Random Forest đa nhiệm phù hợp với câu hỏi nghiên cứu vì cho phép kiểm tra trực tiếp việc chia sẻ các phép chia có hữu ích hay không, thay vì chỉ tạo hai dự báo từ hai mô hình độc lập.

**Lý do lựa chọn và cách đáp ứng yêu cầu.** Dữ liệu đầu vào là bảng có sáu đặc trưng số; cây quyết định có thể tìm các ngưỡng và tổ hợp điều kiện phi tuyến mà không cần giả định quan hệ tuyến tính. Tiêu chí kết hợp bảo đảm cả nhãn phân loại và nhãn hồi quy cùng tham gia vào việc chọn phép chia. Mỗi lá trả hai giá trị, nên một lượt suy luận qua rừng cung cấp đủ hai đầu ra. Tập hợp nhiều cây giúp giảm phụ thuộc vào một cấu trúc cây cụ thể. Để so sánh công bằng, phần đối chiếu chính dùng cùng bộ sáu đặc trưng và cùng cách chia theo đợt; nhánh v3 có thêm đặc trưng được trình bày riêng.

**Hạn chế và hướng cải thiện.** Chia sẻ cấu trúc không bảo đảm cải thiện cả hai nhiệm vụ; một phép chia tốt cho lớp trượt có thể không tốt cho dự báo điểm. Cần báo cáo riêng F1 và MAE, kiểm tra ảnh hưởng của trọng số nhiệm vụ và đối chiếu với hai rừng độc lập. Ngoài ra, cần kiểm tra hiệu chỉnh xác suất trước khi sử dụng `p_fail` như một xác suất rủi ro trong thực tế, và kiểm chứng trên các đợt hoặc học phần khác trước khi mở rộng phạm vi áp dụng.

*Nguồn đối chiếu trong dự án: [Mẫu báo cáo cuối kỳ](../docs/TEMPLATE_BCCK.pdf) · [Báo cáo dữ liệu và đối chứng](TV1/Report_ThanhVien1.md) · [Mô tả mô hình triển khai](TV2/Chuong_3_Mo_hinh_trien_khai.md) · [Mã cây và rừng đa nhiệm](../evidence/TV2/multitask_tree.py).*
