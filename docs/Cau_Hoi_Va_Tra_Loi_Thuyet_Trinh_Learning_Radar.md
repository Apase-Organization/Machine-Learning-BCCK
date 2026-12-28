# Learning Radar — 10 câu hỏi và trả lời khi thuyết trình

Các câu trả lời dưới đây dựa trên **Random Forest đa nhiệm v2 theo tiêu chí F1**: dự báo nguy cơ trượt cuối học phần EEE và điểm bài TMA hạn ngày 33, từ sáu đặc trưng tương tác tính đến hết tuần 4.

## 1. Mô hình train bao nhiêu epoch? Đại lượng nào phù hợp hơn để theo dõi?

**Trả lời:** Random Forest không huấn luyện theo epoch như mạng nơ-ron. Cấu hình chính xây dựng **60 cây**, mỗi cây học từ một mẫu bootstrap lấy từ Train. Các cây không cập nhật trọng số của nhau. Để theo dõi chất lượng, nhóm lấy dự báo trung bình của **1, 2, …, 60 cây đầu tiên** trên Validation. Số cây là số thành phần của rừng, không phải số lượt quét dữ liệu hay số epoch.

## 2. Vì sao chọn 60 cây, độ sâu tối đa 4 và ít nhất 10 mẫu mỗi lá? Dùng tập nào để chọn?

**Trả lời:** Đây là cấu hình v2 được chọn trong **171 cấu hình khảo sát**. Các cây học trên Train (749 mẫu); nhóm chọn cấu hình trên Validation (472 mẫu) theo F1 của lớp trượt, dùng AP cao hơn nếu F1 bằng nhau, rồi dùng MAE thấp hơn nếu cả F1 và AP bằng nhau. Giới hạn độ sâu và số mẫu tối thiểu mỗi lá giúp hạn chế các phép chia quá chi tiết. Sau khi chốt cấu hình và ngưỡng, nhóm mới đánh giá trên Test (826 mẫu). Điều này không có nghĩa 60 cây luôn tốt nhất trên học phần khác.

## 3. Khi tăng từ 1 lên 60 cây, F1 và MAE thay đổi thế nào? Có nhất thiết tốt hơn ở mỗi mốc không?

**Trả lời:** Không. Trên Validation, với cùng ngưỡng cảnh báo **0,1899** đã chốt cho rừng 60 cây, các mốc mẫu có kết quả:

| Số cây tích lũy | F1 (cao hơn tốt hơn) | MAE (thấp hơn tốt hơn) |
|---:|---:|---:|
| 1 | 0,4296 | 8,9177 |
| 5 | 0,4821 | 9,1501 |
| 10 | 0,4773 | 9,1174 |
| 20 | 0,4783 | 9,1620 |
| 40 | 0,4713 | 9,0856 |
| 60 | 0,4896 | 9,1248 |

Từ 1 đến 60 cây, F1 tăng khoảng **0,060**, nhưng MAE tăng khoảng **0,21 điểm**, tức là xấu hơn theo chỉ số này. Thêm một cây làm thay đổi dự báo trung bình và có thể dịch một số mẫu qua ngưỡng theo cả hai hướng. Đây là phân tích các mốc của **cùng một rừng**, không phải 60 lượt huấn luyện độc lập hay căn cứ để chọn lại số cây trên Test.

## 4. Một cây dùng chung cấu trúc thế nào để vừa dự báo xác suất trượt vừa dự báo điểm TMA?

**Trả lời:** Mỗi nút chọn **một phép chia** bằng tiêu chí xét cả nhãn trượt và điểm TMA. Khi một mẫu đi đến lá, lá trả hai giá trị: tỷ lệ trượt của mẫu huấn luyện tại lá và điểm TMA trung bình của chúng. Rừng lấy trung bình từng đầu ra qua các cây. Như vậy, hai nhiệm vụ dùng chung đường đi trong cây, nhưng điểm TMA không được suy ra từ xác suất trượt và ngược lại.

## 5. Vì sao chuẩn hóa mức giảm Gini và MSE? Tăng trọng số Classification có thể đánh đổi điều gì?

**Trả lời:** Gini và MSE khác thang đo: Gini đo độ bất thuần của lớp, còn MSE tính theo bình phương đơn vị điểm. Nếu cộng trực tiếp, MSE có thể lấn át chỉ vì có giá trị số lớn hơn. Mô hình chia mỗi mức giảm cho độ bất thuần tương ứng của tập Train rồi mới lấy tổng có trọng số. Tăng trọng số Classification làm tiêu chí ưu tiên những phép chia giúp tách lớp trượt; điều này **có thể** làm sai số điểm tăng, nhưng không bảo đảm F1 sẽ tăng. Cần kiểm tra lại cả hai chỉ số trên Validation.

## 6. Vì sao chọn ngưỡng 0,1899 thay vì 0,5? Ngưỡng ảnh hưởng đầu ra nào?

**Trả lời:** Nhóm chọn ngưỡng tối đa hóa F1 của lớp trượt trên Validation, cho kết quả khoảng **0,1899**. Ngưỡng 0,5 chỉ là một giá trị mặc định, không mặc nhiên tốt cho mục tiêu cảnh báo. Khi `p_fail` đạt ngưỡng thì bật cờ; ngưỡng không thay đổi giá trị `p_fail`, thứ hạng rủi ro hay điểm TMA dự báo. Hạ ngưỡng thường phát hiện thêm ca trượt nhưng cũng có thể làm tăng cảnh báo sai. Ngưỡng tối ưu F1 không nhất thiết phù hợp với số học viên giảng viên có thể hỗ trợ.

## 7. Vì sao Accuracy dễ gây hiểu nhầm? Precision, Recall và AP cho biết gì?

**Trả lời:** Trên Test chỉ có **145/826** ca trượt. Luôn đoán qua môn có Accuracy khoảng **82,45%** nhưng bỏ sót toàn bộ ca trượt. **Precision** là tỷ lệ cảnh báo đúng trong số cảnh báo đã phát; **Recall** là tỷ lệ ca trượt được phát hiện; **AP (Average Precision)** tóm tắt cách mô hình xếp hạng lớp trượt qua nhiều ngưỡng, không chỉ ở ngưỡng đang dùng. Ở ngưỡng đã chốt, v2 phát hiện **91/145** ca trượt (Recall **62,76%**) và phát **349** cảnh báo (Precision **26,07%**); AP đạt **0,3089**.

## 8. Nếu MAE của Random Forest cao hơn Dummy dự báo trung vị thì kết luận gì?

**Trả lời:** Theo **MAE trên Test**, Random Forest đa nhiệm **chưa vượt Dummy**: **8,94** so với **8,33** điểm. Rừng có RMSE thấp hơn (**11,12** so với **11,36**), nhưng đó là thước đo khác, nhạy hơn với sai số lớn. Có thể kết luận mô hình chạy được cả hai nhiệm vụ và có lợi theo một số chỉ số, nhưng không nên khẳng định đầu ra hồi quy tốt hơn baseline trên mọi tiêu chí.

## 9. Vì sao chia Train, Validation và Test theo đợt mở môn thay vì chia ngẫu nhiên?

**Trả lời:** Nhóm dùng **2013J để huấn luyện, 2014B để chọn cấu hình và ngưỡng, 2014J để kiểm tra**. Cách này gần với thực tế: học từ các đợt đã kết thúc rồi áp dụng cho đợt mới. Nó tránh trộn mẫu từ đợt tương lai vào tập dùng để học hoặc chọn mô hình. Tuy vậy, chỉ thử trên một đợt Test của EEE chưa đủ để kết luận mô hình tổng quát sang mọi học phần, và chia theo đợt không đồng nghĩa mọi học viên đều khác nhau giữa các tập.

## 10. Vì sao điền 0 cho tương tác nhưng không điền 0 cho điểm TMA thiếu? Việc loại mẫu giới hạn điều gì?

**Trả lời:** Khi không có lượt tương tác được ghi nhận trong cửa sổ quan sát, số lượt ghi nhận có thể đặt là **0**; điều đó không có nghĩa học viên không học ngoài nền tảng. Điểm TMA thiếu là **chưa có nhãn quan sát được**; gán 0 sẽ biến một giá trị không biết thành điểm thật bằng 0 và làm lệch việc học. Nhóm loại **722** lượt `Withdrawn` và **165** lượt thiếu điểm sau khi đã loại `Withdrawn`, còn **2.047** mẫu đủ hai nhãn. Vì thế kết quả không chứng minh mô hình dự báo được bỏ học hoặc hoạt động tốt cho nhóm không có điểm TMA.

## Nguồn đối chiếu

- [Mẫu báo cáo cuối kỳ](TEMPLATE_BCCK.pdf), mục 4.2–4.6.
- [Báo cáo Learning Radar](report/Bao_cao_Learning_Radar.md), Chương 3–4.
- [Metadata tối ưu v2](../evidence/TV2/metadata/optimization_round2_metadata.json) và [bảng chỉ số đối chứng](../evidence/TV2/metrics/metrics_summary.csv).
- [Notebook Colab](https://colab.research.google.com/drive/1p_t_-zB5o8U8bb4XixOPT0WZdUKoykbB), mục 2.3 xuất `rf_training_config.csv` và `rf_validation_by_tree_count.csv`.
