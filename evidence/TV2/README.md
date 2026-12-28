# TV2 — Kết quả thực nghiệm Learning Radar

Thư mục này lưu đầu ra của thực nghiệm, không chứa mã huấn luyện. Xem [mã nguồn](../../src/) hoặc [báo cáo TV2](../../docs/report/TV2/Report_ThanhVien2.md) để biết cách tạo và diễn giải kết quả.

## Bắt đầu từ đâu?

- **Đọc kết quả chính:** mở [`metrics/optimization_comparison.csv`](metrics/optimization_comparison.csv), xem dòng `RF_multitask_v2_F1`. V2 dùng sáu đặc trưng và là cấu hình đa nhiệm chính của báo cáo. Chỉ số của Dummy và cây đa nhiệm nằm trong [`metrics/metrics_summary.csv`](metrics/metrics_summary.csv).
- **Dựng lại bảng so sánh:** lấy [`predictions/rf_mt_v2_predictions.csv`](predictions/rf_mt_v2_predictions.csv) và ghép với [bảng nhãn](../../data/processed/features_labels.csv) theo `code_module`, `code_presentation`, `id_student`, `split`. Lọc `split = Test` để lấy 826 mẫu. `p_fail` là xác suất trượt ước lượng, `pred_fail` là cờ cảnh báo, `pred_score` là điểm TMA dự báo.
- **Xem thử nghiệm mở rộng:** [`metrics/optimization_round3_comparison.csv`](metrics/optimization_round3_comparison.csv) so sánh các bản v3. Tách kết quả `base` (sáu đặc trưng) khỏi `ext` (thêm `pre_course_clicks`) khi diễn giải.

## Cấu trúc

| Thư mục | Nội dung |
|---|---|
| [`metrics/`](metrics/) | Bảng chỉ số tổng hợp của mô hình đối chứng, cây đa nhiệm và các phiên bản rừng |
| [`predictions/`](predictions/) | Dự báo theo từng học viên để ghép và đánh giá lại |
| [`tuning/`](tuning/) | Kết quả tìm siêu tham số của từng vòng thực nghiệm |
| [`diagnostics/`](diagnostics/) | Phân tích lỗi, hiệu chỉnh, độ ổn định theo seed và thử bỏ đặc trưng |
| [`metadata/`](metadata/) | Thông tin lượt chạy, cấu hình và ngưỡng đã chọn |
| [`models/`](models/) | Mô hình `.joblib` đã lưu |

`run_tv2.py` tạo kết quả cơ sở (v1), `optimize_tv2.py` tạo kết quả v2, và `optimize_round3.py` tạo kết quả v3. Xem [hướng dẫn chạy lại](../../README.md#chạy-lại). Metadata được giữ nguyên để đối chiếu với lượt chạy gốc; đường dẫn lịch sử trong metadata có thể khác bố cục hiện tại.

Để kiểm tra nhanh cây và rừng trên dữ liệu giả lập, chạy `python src/multitask_tree.py` từ gốc dự án. Không cần huấn luyện lại OULAD.
