# Learning Radar — Cảnh báo sớm kết quả học tập

## Kế hoạch đồ án cuối kỳ

- **Bài toán:** Giảng viên cần biết học viên nào có nguy cơ không qua môn trước khi quá muộn để hỗ trợ.
- **Mục tiêu:** Tại thời điểm kết thúc tuần 4, dùng **một Random Forest đa nhiệm** để dự báo đồng thời kết quả cuối môn và điểm bài đánh giá kế tiếp.
- **Đầu vào:** Điểm đã có, số ngày hoạt động, tổng lượt tương tác và lượt tương tác theo tuần trên nền tảng học tập, tính đến hết tuần 4.
- **Đầu ra phân loại:** Qua môn hoặc không qua môn, kèm xác suất ước lượng không qua môn.
- **Đầu ra hồi quy:** Điểm dự báo từ 0 đến 100 của bài đánh giá được chọn sau tuần 4. Nhãn cuối môn lấy từ dữ liệu, không suy ra bằng cách đặt ngưỡng lên điểm bài này.
- **Câu hỏi thực nghiệm:** Dùng chung cấu trúc cây có giúp dự báo tốt hơn hai mô hình học riêng không?
- **Phạm vi:** Bắt đầu với một học phần có đủ đợt mở môn và đủ mẫu. Làm bằng Python/Jupyter; không cần website. Kết quả chỉ hỗ trợ giảng viên, không dùng để quyết định điểm hay loại học viên.

### Khảo sát ba phương án

| Phương án | Cách hoạt động | Vai trò |
|---|---|---|
| Decision Tree đa nhiệm | Một cây chia nút theo cả hai nhiệm vụ; mỗi lá trả xác suất và điểm. | Dễ vẽ và giải thích nhưng dễ quá khớp. Dùng làm mốc đối chiếu cho rừng đa nhiệm. |
| Hai Random Forest độc lập | Một rừng phân loại và một rừng hồi quy, huấn luyện riêng. | Dễ triển khai bằng scikit-learn; dùng để đối chiếu, không phải mô hình chính. |
| Random Forest đa nhiệm | Nhiều cây đa nhiệm học từ các mẫu bootstrap, thử tập con đặc trưng ở mỗi nút rồi lấy trung bình dự báo. | Giải pháp chọn: giữ một cấu trúc dự báo chung và kiểm tra xem tập hợp nhiều cây có ổn định hơn một cây hay không. |

### Dữ liệu và đặc trưng

- **Nguồn:** [OULAD — Kaggle](https://www.kaggle.com/datasets/mexwell/open-university-learning-analytics), định dạng CSV.
- **Bảng dùng:**
  - `studentInfo` lấy kết quả cuối môn
  - `assessments` xác định học phần, đợt mở và bài đánh giá
  - `studentAssessment` lấy điểm
  - `studentVle` lấy tương tác.
- **Đơn vị mẫu:**
  - Một học viên trong một đợt mở môn
  - Chọn trước một bài mục tiêu tương ứng giữa các đợt, có hạn nộp sau tuần 4
  - Không chọn theo bài mà từng học viên thực tế đã nộp
- **Nhãn phân loại:**
  - `Pass`/`Distinction` là qua môn
  - `Fail` là không qua môn
  - Tách `Withdrawn` khỏi phạm vi bản đầu, ghi số mẫu tách
- **Nhãn hồi quy:**
  - Điểm thật của bài mục tiêu
  - Không tự gán 0 cho bài không nộp
  - Bản đầu chỉ dùng mẫu đủ hai nhãn
  - Báo cáo số mẫu bị loại và giới hạn khi áp dụng cho nhóm không nộp hoặc bỏ học
- **Tiền xử lý:**
  - Lọc bản ghi trùng, ghép đúng khóa, gom tương tác đến hết tuần 4
  - Chỉ dùng điểm có thể biết ở mốc dự báo; do dữ liệu không ghi thời điểm công bố điểm, nếu không xác nhận được thì bỏ đặc trưng điểm sớm khỏi thí nghiệm chính
- **Dữ liệu thiếu:**
  - Số lượt tương tác bằng 0 nếu không có lượt nào được ghi nhận
  - Đặc trưng số khác có thể điền trung vị từ Train
  - Không cần PCA hoặc Min-Max cho đặc trưng đầu vào của cây
- **Chia tập:**
  - Chọn học phần có ít nhất ba đợt phù hợp
  - Lấy đợt cũ làm Train, đợt kế tiếp làm Validation, đợt mới nhất làm Test
  - Không dùng dữ liệu sau tuần 4 làm đặc trưng, chỉ dùng nhãn từ các đợt đã kết thúc để huấn luyện
- **Minh họa:**
  - Một bảng số mẫu theo đợt, số mẫu đủ nhãn và tỷ lệ không qua môn
  - Một biểu đồ tương tác theo tuần hoặc phân bố điểm

### Cài đặt mô hình và demo

- **Luồng:** CSV → bảng đặc trưng và nhãn → Decision Tree đa nhiệm → hai dự báo.
- **Cài đặt cây:**
  - Chọn nút chia bằng tổng có trọng số của mức giảm Gini và mức giảm MSE
  - Chuẩn hóa hai thành phần theo thang đo tính từ Train để điểm số không lấn át phân loại, bắt đầu với trọng số bằng nhau
- **Tại lá:** Lưu tỷ lệ không qua môn và điểm trung bình của các mẫu trong lá.
- **Random Forest:**
  - Mở rộng cây đa nhiệm bằng bootstrap và chọn ngẫu nhiên tập con đặc trưng tại mỗi nút
  - Lấy trung bình xác suất và điểm từ các cây, dùng ngưỡng chọn trên Validation để ra nhãn phân loại.
- **Cấu hình gọn:**
  - Thử 30 và 60 cây, độ sâu 4 và 8; giữ `min_samples_leaf = 10` ban đầu. Không có learning rate hay epochs
- **Một cải tiến cần kiểm chứng:**
  - So sánh một cây với rừng đa nhiệm trên cùng dữ liệu và đặc trưng
  - Nếu muốn thử thêm, điều chỉnh trọng số Gini/MSE trên Validation, không cần mở rộng sang mô hình khác
- **Demo:** 
  - Một notebook đọc một dòng đặc trưng hoặc cho nhập vài giá trị, hiển thị cảnh báo, xác suất ước lượng và điểm dự báo
  - Không gọi xác suất là đã hiệu chỉnh nếu chưa kiểm tra hiệu chỉnh

### Quy trình và tiêu chí đánh giá

1. **Train:** Tạo đặc trưng và huấn luyện trên cùng tập cho mọi phương án. Mốc đơn giản: đoán lớp phổ biến và dự báo điểm trung vị của Train.
2. **Validation:** Chọn cấu hình theo F1 lớp không qua môn; dùng MAE để phân xử các cấu hình có F1 tương đương. Chọn ngưỡng cảnh báo trên Validation và ghi lại cấu hình đã chốt.
3. **Test:** Đánh giá các cấu hình đã chốt trên cùng đợt mở môn giữ riêng. Báo cáo **F1, Recall và ma trận nhầm lẫn** cho lớp không qua môn; **MAE theo điểm** cho hồi quy. Không gộp F1 và MAE thành một điểm chung.
4. **Phân tích:** So sánh baseline, cây đơn, rừng riêng và rừng đa nhiệm trong một bảng. Kiểm tra thêm một nhóm đơn giản trên Test, ví dụ nhóm ít tương tác; ghi số mẫu và không kết luận mạnh nếu nhóm nhỏ.

### Báo cáo và sản phẩm nộp

- **Báo cáo:** Giới thiệu → khảo sát ba phương án → dữ liệu và đặc trưng → thuật toán → thực nghiệm → kết luận, giới hạn và tài liệu tham khảo.
- **Minh họa:** Một sơ đồ luồng, một biểu đồ dữ liệu, một bảng kết quả và một ảnh demo. Đặt tên, đơn vị và chú thích cho bảng/biểu đồ.
- **Bàn giao:** Notebook chuẩn bị dữ liệu, mã/Notebook huấn luyện, notebook đánh giá và demo, báo cáo, hướng dẫn chạy ngắn. Ghi nguồn Kaggle, phiên bản thư viện và seed.

### Phân công cho 3 thành viên

| Thành viên | Công việc và sản phẩm bàn giao | Phần báo cáo và thuyết trình |
|---|---|---|
| **1 — Dữ liệu & đối chứng** | Chọn học phần và bài mục tiêu; ghép bảng, tạo nhãn, kiểm tra rò rỉ và chốt cách chia. Bàn giao bảng đặc trưng, biểu đồ dữ liệu và dự báo từ hai Random Forest huấn luyện riêng. | Dữ liệu, tiền xử lý, giới hạn phạm vi và mô hình đối chứng. |
| **2 — Mô hình đa nhiệm** | Khảo sát ba phương án; cài cây đa nhiệm, kiểm tra trên dữ liệu nhỏ rồi mở rộng thành rừng. Bàn giao mã mô hình, cấu hình và dự báo của cây và rừng. | Thuật toán, sơ đồ mô hình và so sánh cây với rừng. |
| **3 — Đánh giá & demo** | Cài baseline đơn giản và hàm đánh giá; tổng hợp bảng Test, ma trận nhầm lẫn và lỗi theo nhóm ít tương tác. Bàn giao notebook đánh giá và demo. | Quy trình đánh giá, phân tích kết quả và trình diễn. |

- **Bàn giao chung:** Thành viên 1 cung cấp danh sách mẫu, `split`, đặc trưng và hai nhãn. Thành viên 1 và 2 xuất dự báo theo cùng ID để thành viên 3 đánh giá bằng cùng một notebook.
- **Trước khi nộp:** Mỗi người viết và trình bày phần mình phụ trách. Cả nhóm kiểm tra lại mốc tuần 4, cách tạo nhãn và chạy lại notebook từ đầu.
