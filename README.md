# Learning Radar — Báo cáo cuối kỳ

**Báo cáo đầy đủ:** [Word](docs/report/Bao_cao_Learning_Radar.docx) · [Markdown](docs/report/Bao_cao_Learning_Radar.md)

| Thư mục | Nội dung |
|---|---|
| [`src/`](src/) | Mã Python: [cây và rừng đa nhiệm](src/multitask_tree.py), [huấn luyện cơ sở](src/run_tv2.py), tối ưu v2/v3 và tạo biểu đồ |
| [`src/notebooks/`](src/notebooks/) | Notebook tiền xử lý OULAD (TV1) và thực nghiệm (TV2) |
| [`data/oulad/`](data/oulad/) | CSV gốc OULAD |
| [`data/processed/`](data/processed/) | Bảng đặc trưng và nhãn dùng cho thực nghiệm |
| [`docs/`](docs/) | [Mẫu báo cáo](docs/TEMPLATE_BCCK.pdf), [phân công](docs/Learning_Radar.md), báo cáo và hình minh họa |
| [`evidence/`](evidence/) | Kết quả thực nghiệm đã lưu; xem [hướng dẫn đọc kết quả TV2](evidence/TV2/README.md) |

## Bàn giao đánh giá

Lấy nhãn thật từ `data/processed/features_labels.csv`. Nối `evidence/TV1/rf_predictions.csv`, `evidence/TV2/predictions/dt_predictions.csv` và `evidence/TV2/predictions/rf_mt_v2_predictions.csv` theo `code_module`, `code_presentation`, `id_student`, `split`. So sánh trên 826 mẫu Test; tính Dummy từ Train. Track B dùng bộ đặc trưng mở rộng nên trình bày riêng.

## Chạy lại

Từ thư mục gốc của dự án, cài thư viện bằng `python -m pip install -r requirements.txt`. Để tạo lại dữ liệu đầu vào hoặc chạy v3, tải [OULAD](https://www.kaggle.com/datasets/mexwell/open-university-learning-analytics) và đặt `studentVle.csv` vào `data/oulad/`. Tệp này không được lưu trong Git vì vượt giới hạn GitHub.

Nếu cần tạo lại bảng đặc trưng và kết quả đối chứng, mở `src/notebooks/Thanh_vien_1.ipynb` và chạy toàn bộ notebook. Notebook lưu bảng đặc trưng vào `data/processed/`, kết quả đối chứng vào `evidence/TV1/` và hình tuần vào `docs/report/TV1/`. Sau đó chạy từ thư mục gốc:

```bash
python src/multitask_tree.py
python src/run_tv2.py
python src/optimize_tv2.py
python src/optimize_round3.py
python src/generate_charts.py
```

Các script huấn luyện ghi đè kết quả cùng tên. Nếu chỉ đọc hoặc tổng hợp báo cáo, dùng các CSV đã lưu; không cần huấn luyện lại. Metadata gốc được giữ nguyên kể cả khi có đường dẫn của cấu trúc cũ.

Tạo lại hình kiến trúc bằng Graphviz:

```bash
for src in docs/report/TV2/architecture/*.dot; do
  dot -Tsvg "$src" -o "${src%.dot}.svg"
  dot -Gdpi=180 -Tpng "$src" -o "${src%.dot}.png"
done
```
