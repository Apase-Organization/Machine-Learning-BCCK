# CHƯƠNG 3. MÔ HÌNH TRIỂN KHAI

## 3.1. Kiến trúc tổng thể

Learning Radar dự báo hai kết quả cho mỗi học viên trong một đợt mở học phần EEE: nguy cơ trượt cuối môn và điểm bài TMA mục tiêu (hạn nộp ngày 33). Hệ thống dùng dữ liệu tương tác đến hết ngày 27 và một Random Forest đa nhiệm. Mỗi cây dùng **chung cấu trúc chia nút** cho hai nhiệm vụ; mỗi lá trả về một cặp `(p_fail, pred_score)`.

![Hình 3.1a. Luồng dữ liệu và cách chia theo thời gian](architecture/01_luong_du_lieu.png)

![Hình 3.1b. Kiến trúc huấn luyện và suy luận của Random Forest đa nhiệm](architecture/02_rung_da_nhiem.png)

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
4. **Chọn cấu hình và ngưỡng.** Với mỗi cấu hình, chọn ngưỡng tối ưu F1 lớp trượt trên Validation. Xếp cấu hình theo F1 giảm dần, dùng MAE thấp hơn để phá hòa. So sánh chính dùng RF đa nhiệm v2 trên sáu đặc trưng gốc (60 cây, độ sâu tối đa 4, tối thiểu 10 mẫu/lá, xét 3 đặc trưng/nút). Chỉ dùng Test để đo kết quả sau khi chốt.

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

![Hình 3.2. Đường đi của mẫu 22 lượt tương tác trong cây minh họa](architecture/03_chay_tay.png)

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

**Đối chiếu triển khai:** [`multitask_tree.py`](../../evidence/TV2/multitask_tree.py) · [`run_tv2.py`](../../evidence/TV2/run_tv2.py) · [`optimize_tv2.py`](../../evidence/TV2/optimize_tv2.py).
