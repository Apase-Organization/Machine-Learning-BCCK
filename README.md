# Learning Radar — Báo cáo cuối kỳ

**Báo cáo đầy đủ:** [Word](report/Bao_cao_Learning_Radar.docx) · [Markdown](report/Bao_cao_Learning_Radar.md)

**Bắt đầu ở đây:** [Mẫu báo cáo](docs/TEMPLATE_BCCK.pdf) · [Phân công](docs/Learning_Radar.md) · [Chương 3 và hình kiến trúc](report/TV2/Chuong_3_Mo_hinh_trien_khai.md)

| Thư mục | Nội dung |
|---|---|
| `docs/` | Mẫu, phân công và ghi chú phương pháp |
| `data/oulad/` | CSV gốc OULAD |
| `evidence/TV1/` | Notebook dữ liệu, bảng nhãn và dự báo RF độc lập |
| `evidence/TV2/` | Mã, notebook, dự báo, log tinh chỉnh và mô hình đa nhiệm |
| `report/TV1/` | [Báo cáo dữ liệu và đối chứng](report/TV1/Report_ThanhVien1.md) |
| `report/TV2/architecture/` | Hình Chương 3: luồng dữ liệu, rừng đa nhiệm, cây chạy tay. Dùng PNG để ghép báo cáo, SVG nếu cần phóng to hoặc chỉnh bố cục. |
| `report/TV2/charts/` | Biểu đồ và hình phân tích thực nghiệm |
| `report/TV3/` | Vị trí dự kiến cho phần tổng hợp đánh giá và demo |

## Bàn giao cho thành viên 3

Lấy nhãn thật từ `evidence/TV1/features_labels.csv`. Nối `evidence/TV1/rf_predictions.csv`, `evidence/TV2/dt_predictions.csv` và `evidence/TV2/rf_mt_v2_predictions.csv` theo `code_module`, `code_presentation`, `id_student`, `split`. So sánh trên 826 mẫu Test; tính Dummy từ Train. Track B dùng bộ đặc trưng mở rộng nên trình bày riêng.

## Chạy lại

Tệp `data/oulad/studentVle.csv` không được lưu trong Git vì vượt giới hạn kích thước của GitHub. Tải [bộ dữ liệu OULAD](https://www.kaggle.com/datasets/mexwell/open-university-learning-analytics) và giải nén `studentVle.csv` vào `data/oulad/` nếu cần chạy lại phần chuẩn bị dữ liệu hoặc tối ưu v3.

Từ `ML_BCCK/`, cài thư viện với `python -m pip install -r evidence/TV2/requirements.txt`. Mở `evidence/TV1/Thanh_vien_1.ipynb` trong Jupyter; chạy với thư mục làm việc `evidence/TV1/` để kết quả CSV ở đúng chỗ. Notebook lưu bản mới của `weekly.png` tại thư mục làm việc; nếu muốn cập nhật bản chèn trong báo cáo, chép nó sang `report/TV1/`.

```bash
python evidence/TV2/multitask_tree.py
python evidence/TV2/run_tv2.py
python evidence/TV2/optimize_tv2.py
python evidence/TV2/optimize_round3.py
python evidence/TV2/generate_charts.py
```

Các script huấn luyện ghi đè kết quả cùng tên. Chỉ cần các CSV đã bàn giao nếu mục đích là tổng hợp báo cáo. Metadata lưu với kết quả gốc; các chỉnh sửa bố cục sau đó không thay đổi kết quả đã lưu.

Tạo lại hình kiến trúc bằng Graphviz (không cần huấn luyện lại):

```bash
for src in report/TV2/architecture/*.dot; do
  dot -Tsvg "$src" -o "${src%.dot}.svg"
  dot -Gdpi=180 -Tpng "$src" -o "${src%.dot}.png"
done
```
# Machine-Learning-BCCK
