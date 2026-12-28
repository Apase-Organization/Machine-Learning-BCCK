# LEARNING RADAR — MÔ HÌNH, THỰC NGHIỆM VÀ KẾT LUẬN

## CHƯƠNG 3. MÔ HÌNH TRIỂN KHAI

### 3.1. Kiến trúc tổng thể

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

### 3.2. Các bước triển khai

1. **Tạo mẫu.** Cộng lượt tương tác thành `total_clicks`, `clicks_w1`–`clicks_w4` và đếm `active_days`, giữ đúng quy ước ngày 0–27. Điền 0 cho mẫu đủ nhãn nhưng không có nhật ký trong khoảng quan sát. Ghép nhãn `fail` (`Fail` = 1, `Pass`/`Distinction` = 0) và `score` (0–100); loại `Withdrawn` và bản ghi thiếu điểm khỏi bộ thực nghiệm.
2. **Huấn luyện cây đa nhiệm.** Tính chuẩn Gini và MSE từ Train. Tại mỗi nút, duyệt trung điểm giữa các giá trị liên tiếp khác nhau của từng đặc trưng được xét. Chọn phép chia hợp lệ có tổng mức giảm Gini/MSE chuẩn hóa lớn nhất. Khi dừng, lưu tỷ lệ trượt và điểm trung bình tại lá.
3. **Mở rộng thành rừng.** Mỗi cây nhận một mẫu bootstrap lấy từ Train; ở mỗi nút, chỉ xét một tập con đặc trưng chọn ngẫu nhiên. Mọi cây trong rừng dùng chung chuẩn Gini/MSE tính trên Train gốc. Khi suy luận, lấy trung bình riêng cho xác suất và điểm từ các cây.
4. **Chọn cấu hình và ngưỡng.** Với mỗi cấu hình, chọn ngưỡng tối ưu F1 lớp trượt trên Validation. Xếp cấu hình theo F1 giảm dần, dùng MAE thấp hơn để phá hòa. So sánh chính dùng RF đa nhiệm v2 trên sáu đặc trưng gốc (60 cây, độ sâu tối đa 4, tối thiểu 10 mẫu/lá, xét 3 đặc trưng/nút). Chỉ dùng Test để đo kết quả sau khi chốt.

### 3.3. Minh họa chạy tay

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

### 3.4. Thuật toán huấn luyện và suy luận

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

**Đối chiếu triển khai:** [`multitask_tree.py`](../evidence/TV2/multitask_tree.py) · [`run_tv2.py`](../evidence/TV2/run_tv2.py) · [`optimize_tv2.py`](../evidence/TV2/optimize_tv2.py).

## CHƯƠNG 4. THỰC NGHIỆM VÀ ĐÁNH GIÁ

### 4.1. Dữ liệu thực nghiệm

Thực nghiệm sử dụng OULAD, giới hạn ở học phần EEE. Mỗi mẫu là một học viên trong một đợt mở môn. Bài TMA mục tiêu được chọn trước theo đợt, có hạn nộp ngày 33 và trọng số 16%. Nhóm tổng hợp sáu đặc trưng từ nhật ký `studentVle.csv` trong ngày 0–27 và ghép với nhãn cuối môn (`fail`) và điểm TMA (`score`). Với mẫu đủ hai nhãn nhưng không có nhật ký trong cửa sổ quan sát, các đặc trưng tương tác được điền 0; không dùng 0 để thay điểm TMA bị thiếu.

| Đợt | Vai trò | Lượt đăng ký | Withdrawn | Thiếu điểm sau khi loại Withdrawn | Mẫu giữ lại | Số ca trượt |
|---|---|---:|---:|---:|---:|---:|
| 2013J | Train | 1.052 | 243 | 60 | 749 | 142 |
| 2014B | Validation | 694 | 173 | 49 | 472 | 115 |
| 2014J | Test | 1.188 | 306 | 56 | 826 | 145 |
| **Tổng** | | **2.934** | **722** | **165** | **2.047** | **402** |

Chia theo đợt thay vì trộn ngẫu nhiên để đánh giá trên một đợt mới hơn. Tập Train dùng để học; Validation dùng để chọn cấu hình và ngưỡng cảnh báo; các số liệu dưới đây là kết quả trên Test với các cấu hình đã lưu. Lớp trượt chiếm 17,55% Test, nên Accuracy không đủ để đánh giá một hệ thống cảnh báo.

### 4.2. Cấu hình mô hình và môi trường thực nghiệm

| Cấu hình | Mục đích |
|---|---|
| Dummy | Trả tỷ lệ trượt của Train cho mọi mẫu, dùng ngưỡng 0,5; dự báo điểm bằng trung vị điểm Train. |
| Hai RF độc lập (TV1) | Một rừng phân loại và một rừng hồi quy; cấu hình đối chứng đã lưu dùng 60 cây mỗi rừng, độ sâu tối đa 4 và ít nhất 10 mẫu/lá. |
| Decision Tree đa nhiệm | Một cây với tiêu chí chia kết hợp hai nhiệm vụ; làm mốc so sánh với rừng. |
| RF đa nhiệm v2 – F1 | 60 cây, độ sâu tối đa 4, ít nhất 10 mẫu/lá, xét 3 đặc trưng/nút; trọng số phân loại và hồi quy đều 0,5; không dùng trọng số lớp. Ngưỡng cảnh báo chọn trên Validation là 0,1899. |

So sánh chính giữ nguyên sáu đặc trưng cho các mô hình học từ dữ liệu. Các cấu hình v3 dùng để khảo sát thêm, trong đó nhánh mở rộng dùng feature thứ bảy là `pre_course_clicks`. Thực nghiệm dùng Python và Jupyter; NumPy, pandas, scikit-learn và Matplotlib phục vụ xử lý dữ liệu, đối chứng, đánh giá và biểu đồ. Notebook TV1 ghi Python 3.13.12; phiên bản thư viện cho TV2 có trong [`requirements.txt`](../evidence/TV2/requirements.txt). Chưa xác minh được cấu hình CPU, RAM và hệ điều hành của lượt chạy đã tạo các CSV, nên không điền thông số giả định.

### 4.3. Phương pháp đánh giá

- **Phân loại:** Precision đo tỷ lệ cảnh báo đúng; Recall đo tỷ lệ phát hiện trong số ca trượt; F1 là trung bình điều hòa của hai chỉ số. Ba chỉ số này phụ thuộc vào ngưỡng. ROC-AUC đo khả năng xếp hạng hai lớp; cột `PR-AUC` trong kết quả là **Average Precision (AP)** do mã dùng `average_precision_score`, phù hợp để xem khả năng xếp hạng khi lớp trượt ít hơn.
- **Hồi quy:** MAE đo sai số tuyệt đối trung bình theo đơn vị điểm; RMSE phạt mạnh hơn các sai số lớn; R² so sánh tổng sai số bình phương với mốc dự báo bằng trung bình của tập đánh giá. MAE là thước đo chính để so sánh sai số điểm.

### 4.4. Kết quả thực nghiệm

**Bảng 4.1. So sánh chính trên 826 mẫu Test.** MAE và RMSE tính theo điểm trên thang 0–100.

| Mô hình | Recall | F1 | AP | ROC-AUC | MAE | RMSE | R² |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Dummy | 0,000 | 0,000 | 0,176 | 0,500 | **8,33** | 11,36 | −0,001 |
| Hai RF độc lập | 0,614 | **0,388** | **0,329** | **0,675** | 8,99 | 11,25 | 0,017 |
| Decision Tree đa nhiệm | **0,634** | 0,336 | 0,290 | 0,650 | 9,05 | 11,33 | 0,003 |
| RF đa nhiệm v2 – F1 | 0,628 | 0,368 | 0,309 | 0,668 | 8,94 | **11,12** | **0,040** |

![Hình 4.1. Ma trận nhầm lẫn, ROC và Precision–Recall trên tập Test](TV2/charts/07_confusion_matrices_and_roc_pr.png)

*Hình 4.1 có thêm RF v3 mở rộng; mô hình này không nằm trong so sánh chính vì dùng thêm một feature.*

### 4.5. Phân tích và so sánh

**So với Dummy.** Dummy có Accuracy 82,45% nhưng bỏ sót toàn bộ 145 ca trượt. RF đa nhiệm v2 phát hiện khoảng 62,8% số ca trượt và có AP cao hơn Dummy (0,309 so với 0,176). Tuy nhiên, ở đầu ra điểm, dự báo trung vị của Dummy có MAE thấp hơn (8,33 so với 8,94). V2 cải thiện RMSE, nhưng chưa vượt được mốc đơn giản theo thước đo hồi quy chính.

**So với hai RF độc lập và cây đơn.** V2 giảm MAE nhẹ so với hai RF độc lập (8,94 so với 8,99) và có Recall nhỉnh hơn, nhưng F1 và AP thấp hơn. So với cây đa nhiệm đơn, V2 cải thiện F1, AP và MAE, đổi lại Recall giảm nhẹ. Do đó, kết quả ủng hộ việc tập hợp nhiều cây hơn là một cây đơn theo một số chỉ số, nhưng không chứng minh chia sẻ cấu trúc tốt hơn hai rừng độc lập.

**So với các cấu hình khác.** RF v3 cơ sở dùng sáu đặc trưng đạt F1 0,377 và MAE 8,93. Bản v3 mở rộng chọn theo AP đạt AP 0,334, F1 0,382 và MAE 8,99. Bản mở rộng vừa đổi bộ đầu vào vừa dùng tiêu chí chọn cấu hình khác, nên không thể quy phần chênh lệch chỉ cho `pre_course_clicks`.

### 4.6. Thảo luận

- **Chất lượng cảnh báo:** trên Test, V2 nhận ra 91/145 ca trượt nhưng bỏ sót 54 ca. F1 thấp hơn hai RF độc lập dù Recall cao hơn, cho thấy việc phát hiện thêm ca trượt đi kèm nhiều cảnh báo sai hơn. Khi triển khai, ngưỡng nên được chọn theo số trường hợp giảng viên có thể theo dõi và chi phí bỏ sót, không chỉ theo F1.
- **Trường hợp dự báo điểm chưa tốt:** phân tích đã lưu của **RF đa nhiệm v1** cho thấy nhóm `total_clicks ≤ 219` có MAE 12,11, so với 7,56 ở nhóm tương tác nhiều hơn; nhóm điểm thật dưới 60 có MAE 25,34 với 27 mẫu. Đây là dấu hiệu điểm thấp có thể bị dự báo quá cao trong cấu hình v1, không phải kết luận đã kiểm chứng cho v2.
- **Khả năng áp dụng:** có thể thử dùng thứ hạng rủi ro để ưu tiên trao đổi với học viên. Chưa nên dùng dự báo điểm để chấm điểm hay dùng xác suất như mức rủi ro đã hiệu chỉnh; cần đánh giá thêm trên đợt mới, kiểm tra sai số trên các nhóm và ghi nhận tác động của cảnh báo trong thực tế.

## CHƯƠNG 5. KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN

### 5.1. Kết quả triển khai và mức độ hoàn thành

Learning Radar đã triển khai quy trình từ nhật ký tương tác đến dự báo đồng thời nguy cơ trượt học phần và điểm TMA từ cuối tuần 4. Dự án đã xây dựng cây và rừng đa nhiệm dùng chung cấu trúc chia nút, thực hiện so sánh với cây đơn, hai rừng độc lập và Dummy trên một đợt mở mới hơn.

Mục tiêu tạo được hai đầu ra từ một mô hình đã đạt. Lợi ích về chất lượng dự báo chưa đồng đều: RF đa nhiệm v2 có MAE thấp hơn hai RF độc lập nhưng không thắng Dummy theo MAE; F1 và AP cũng không vượt hai RF độc lập. Vì vậy, kết quả hiện tại chứng minh tính khả thi của thiết kế đa nhiệm, chưa đủ để khẳng định nó là lựa chọn tốt nhất cho cả hai đầu ra.

### 5.2. Hạn chế và hướng phát triển

1. **Kiểm chứng khả năng tổng quát:** thử trên thêm đợt mở và học phần khác, giữ mốc dự báo cố định; báo cáo độ bất định của chỉ số thay vì diễn giải chênh lệch nhỏ như cải thiện chắc chắn.
2. **Đánh giá theo mục đích sử dụng cảnh báo:** kiểm tra hiệu chỉnh xác suất và thử chọn ngưỡng theo số ca có thể hỗ trợ hoặc mức Recall cần đạt. Kiểm tra riêng các nhóm ít tương tác và có rủi ro bị bỏ sót.
3. **Cải thiện hồi quy và phạm vi đối tượng:** giữ trung vị Train làm mốc MAE; phân tích sai số ở nhóm điểm thấp và thử thêm tín hiệu thực sự sẵn có tại cuối tuần 4. Xem xét riêng nhóm không nộp bài hoặc bỏ học, thay vì gán điểm 0 hay coi họ tương đương với lớp trượt hiện tại.

## TÀI LIỆU THAM KHẢO VÀ PHỤ LỤC

- Kuzilek, J., Hlosta, M. & Zdrahal, Z. (2017). *Open University Learning Analytics Dataset*. Scientific Data, 4, 170171. <https://doi.org/10.1038/sdata.2017.171>.
- Breiman, L. (2001). *Random Forests*. Machine Learning, 45, 5–32. <https://doi.org/10.1023/A:1010933404324>.
- **Mã nguồn và cách chạy:** [`multitask_tree.py`](../evidence/TV2/multitask_tree.py), [`run_tv2.py`](../evidence/TV2/run_tv2.py), [`optimize_tv2.py`](../evidence/TV2/optimize_tv2.py), [`optimize_round3.py`](../evidence/TV2/optimize_round3.py) và [README của Learning Radar](../README.md#chạy-lại). Chưa xác nhận URL GitHub riêng của Learning Radar.
- **Bảng kết quả gốc:** [`metrics_summary.csv`](../evidence/TV2/metrics_summary.csv), [`optimization_comparison.csv`](../evidence/TV2/optimization_comparison.csv), [`optimization_round3_comparison.csv`](../evidence/TV2/optimization_round3_comparison.csv), [`error_analysis.csv`](../evidence/TV2/error_analysis.csv) và [báo cáo TV1](TV1/Report_ThanhVien1.md).
