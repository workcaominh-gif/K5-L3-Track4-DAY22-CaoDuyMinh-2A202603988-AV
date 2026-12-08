# Báo cáo Day 22 · Nhánh AV · Cao Duy Minh · 2A202603988

Môi trường: Python 3.15.2, numpy 2.5.5, máy Apple M1 Pro (Apple Silicon Mac, `sysctl machdep.cpu.brand_string`), chạy một luồng. Lệnh đã chạy: `python run_all.py all`, `python run_all.py select`. Lệnh bổ sung: `python bonus_lshape.py` (Bonus B, tệp mới, không đổi mặc định) và `python verify.py --rerun`. Lưu ý: README nêu Python 3.10–3.13, bài này chạy trên Python 3.15.2 và toàn bộ test vẫn PASS (43 passed, 1 skipped).

Giữ tám tiêu đề đánh số từ 1 đến 8 khi điền mẫu báo cáo.

## 1. Giai đoạn gây nhiều lỗi nhất

Bảng FN theo giai đoạn và FP theo loại, seed 0–4 (từ `results.json["failures"]`):

| Mức | FN ground | FN cluster | FN size_filter | FN box_or_merge | FP near_object | FP clutter |
|---|---|---|---|---|---|---|
| easy | 0 | 2 | 0 | 40 | 105 | 2710 |
| hard | 0 | 4 | 20 | 125 | 215 | 4351 |

Nhận xét (vì sao precision thấp dù recall cao): về FN, giai đoạn gây nhiều lỗi nhất là `box_or_merge` (40 ở easy, 125 ở hard), tức vật có cụm nhưng hộp lệch tâm quá 2 m hoặc bị gộp với vật khác. Tuy nhiên lỗi lớn nhất toàn pipeline là FP `clutter` (2710 ở easy, 4351 ở hard): các cột, tường, cây không có nhãn vẫn cao hơn ngưỡng độ cao 0,25 m và qua bộ lọc kích thước, nên thành hộp thừa. Vì vậy ở dữ liệu mặc định easy recall là 0,833 nhưng precision chỉ 0,069 (TP 210, FP 2815, FN 42, từ `results.json["faults"]` dòng `none`). Pipeline cổ điển không có bước phân loại ngữ nghĩa, nên không phân biệt được "xe" với "cột".

## 2. Ngưỡng mặt đường và khoảng cách gom cụm

Dẫn ít nhất 3 dòng từ `results/sweep.csv` hoặc `results.json["sweep"]["mean_over_seeds"]` (trung bình seed 0–4, easy):

| Thuật toán | Khoảng cách (m) | Ngưỡng mặt đường (m) | P | R | mean IoU |
|---|---|---|---|---|---|
| grid | 0,2 | 0,15 | 0,046 | 0,875 | 0,413 |
| grid | 0,5 | 0,15 | 0,085 | 0,760 | 0,825 |
| dbscan | 0,3 | 0,15 | 0,045 | 0,852 | 0,415 |
| dbscan | 0,8 | 0,15 | 0,087 | 0,791 | 0,823 |
| dbscan | 0,8 | 0,08 | 0,087 | 0,783 | 0,824 |
| dbscan | 0,8 | 0,30 | 0,087 | 0,791 | 0,823 |

Tham số nào quan trọng hơn, và khoảng cách gom cụm nhỏ / lớn gây lỗi gì: khoảng cách gom cụm quan trọng hơn nhiều. Với DBSCAN eps 0,8 m, đổi ngưỡng mặt đường từ 0,08 sang 0,30 m gần như không đổi gì (R 0,783 / 0,791 / 0,791, mean IoU 0,824 / 0,823 / 0,823), còn đổi eps từ 0,3 sang 0,8 m (ngưỡng 0,15) làm precision 0,045 → 0,087, recall 0,852 → 0,791 và mean IoU 0,415 → 0,823. Khoảng cách nhỏ chặt vật thật thành nhiều mảnh nên hộp sai kích thước và vị trí (nhiều FP `near_object`, mean IoU thấp, precision thấp); khoảng cách lớn gộp các vật gần nhau (FN `box_or_merge`, recall giảm). Dữ liệu tổng hợp có mặt đường phẳng nên ngưỡng mặt đường ít ảnh hưởng; trên đường dốc hoặc cong kết luận này có thể khác (chưa kiểm chứng).

## 3. Grid và DBSCAN

Cấu hình gần nhau, easy, ngưỡng mặt đường 0,15 m, trung bình seed 0–4 (`results/sweep.csv`; ms/frame đo trên 6 khung/chuỗi):

| Thuật toán | Khoảng cách (m) | P | R | mean IoU | ms/frame |
|---|---|---|---|---|---|
| grid | 0,5 | 0,085 | 0,760 | 0,825 | 74,11 |
| dbscan | 0,5 | 0,075 | 0,823 | 0,674 | 127,31 |

Nhận xét: ở cùng khoảng cách danh nghĩa 0,5 m, DBSCAN chậm hơn khoảng 1,7 lần (127,31 so với 74,11 ms/frame), recall cao hơn (0,823 so với 0,760) nhưng precision và mean IoU thấp hơn (0,075 so với 0,085; 0,674 so với 0,825). Cần lưu ý hai tham số không cùng nghĩa (ô lưới 0,5 m kèm reach 1 nối ô cách đến khoảng 1 m, còn eps là bán kính thật). Ở cấu hình tốt nhất theo mean IoU, grid 0,5 m (0,825) và DBSCAN 0,8 m (0,823) gần như bằng nhau, nhưng grid vẫn nhanh hơn (74,11 so với 130,39 ms/frame). Số đo độ trễ riêng ở mục 8.

## 4. L-shape và hộp thẳng trục (AABB)

| Mức | mean IoU L-shape | mean IoU AABB |
|---|---|---|
| easy | 0,630 | 0,608 |
| hard | 0,484 | 0,484 |

(Từ `results.json["boxes"]`; easy: 0,629511 so với 0,607528; hard: 0,483848 so với 0,483875.)

Khi nào L-shape không giúp: ở hard, L-shape không hơn AABB (0,484 so với 0,484, chênh dưới 0,0001). Khi nhiễu lớn (0,06 so với 0,02 m) hoặc cụm chỉ có ít điểm/chỉ thấy một mặt, chữ L không còn rõ nên góc tối ưu nhiễu; khi xe gần song song với trục tọa độ thì AABB đã trùng hộp thật. L-shape cũng không sửa được cụm bị tách hoặc gộp, vì lỗi nằm ở bước gom cụm chứ không ở bước khớp hộp.

## 5. Lỗi cảm biến

Recall theo loại lỗi trên dữ liệu tổng hợp (`results.json["faults"]`, easy, seed 0–4): không lỗi 0,833; nhiễu 5 / 10 / 20 cm: 0,821 / 0,798 / 0,623; rơi điểm 25 / 50 / 75%: 0,829 / 0,738 / 0,425; mất cung 90°: 0,607.

Lỗi nào làm recall giảm mạnh nhất, vì sao: rơi 75% số điểm làm recall giảm nhiều nhất, từ 0,833 xuống 0,425 (giảm 0,409). Tiếp theo là mất cung 90° (giảm 0,226) và nhiễu 20 cm (giảm 0,210). Khi mất phần lớn điểm, cụm còn quá ít điểm (dưới `min_pts` của gom cụm hoặc bị bộ lọc kích thước loại), nên vật biến mất; mất cung thì vật trong cung đó không còn điểm nào. Nhiễu nhỏ (5 cm) gần như không ảnh hưởng (giảm 0,012). Không làm phần dữ liệu thật.

Q5b: không làm Bonus C.

## 6. Đề xuất cấu hình và rủi ro còn lại

- Tiêu chí chọn (chỉ dùng seed 0–2): F1 cao nhất trên seed 0–2 (F1 tính từ precision và recall trung bình), bằng `python run_all.py select`. Không dùng seed 3–4 để chọn.
- Cấu hình chọn: easy DBSCAN eps 0,8 m, ngưỡng mặt đường 0,15 m (F1 dev 0,150, R dev 0,774); hard grid ô 0,5 m, ngưỡng mặt đường 0,30 m (F1 dev 0,147, R dev 0,620).
- Số đo held-out seed 3–4 (P / R / F1 / mean IoU): easy 0,094 / 0,815 / 0,169 / 0,822; hard 0,071 / 0,500 / 0,125 / 0,681.
- Một rủi ro còn lại khi đưa lên xe thật: precision rất thấp (khoảng 0,07–0,09) vì hộp thừa trên cột, tường, cây; hệ thống sẽ phát cảnh báo giả liên tục. Ngoài ra bộ tham số chọn trên dữ liệu tổng hợp có mặt đường phẳng, chưa kiểm chứng trên đường thật (dốc, cong, mưa). Chọn theo F1 khiến cấu hình thiên về precision (hard chỉ còn recall 0,500), cần cân nhắc nếu ưu tiên không bỏ sót vật.

## 7. Lệch ngoại tham số camera

Tính độ lệch khi yaw 2° ở khoảng cách 30 m. Đối chiếu hai cấu hình easy (0,1 m, 2°) và (0,2 m, 5°) trong `results/extrinsic.csv`. Với mỗi cấu hình, ghi lệch pixel trung vị, IoU 2D, recall và precision sau hợp nhất.

- Kết quả tính tay (m): 1,047 (tính từ 30 × tan 2° = 30 × 0,03492, khoảng 1,05 m).
- Số đo thực nghiệm: (easy, `results/extrinsic.csv`) (0,1 m, 2°): lệch pixel trung vị 39,87 px, IoU 2D 0,439, recall sau hợp nhất 0,528, precision sau hợp nhất 0,783. (0,2 m, 5°): lệch pixel trung vị 97,08 px, IoU 2D 0,165, recall sau hợp nhất 0,268, precision sau hợp nhất 0,418. Cấu hình không lệch (0 m, 0°) cho 0 px, IoU 1,000, recall 0,780, precision 0,923.

Vì sao tịnh tiến 0,1–0,2 m ít hại hơn quay 2–5°: tịnh tiến làm điểm chiếu lệch một đoạn gần cố định theo mét, nên khi vật xa thì lệch pixel giảm (tương ứng 0,2 m / 0° chỉ lệch 9,68 px, IoU 0,829), còn quay là sai góc nên sai số trên mặt đất tăng tuyến tính theo khoảng cách (1,05 m ở 30 m như tính tay) và lệch pixel gần như hằng theo khoảng cách (chỉ quay 2° với tịnh tiến 0 m đã lệch 34,99 px, IoU 0,479; 5° lệch 87,47 px). Một hộp xe rộng khoảng 2 m nên lệch 1 m đã làm hộp chiếu mất khớp với hộp camera, IoU rơi xuống dưới ngưỡng 0,3 của bước hợp nhất, khiến recall sau hợp nhất giảm.

## 8. Hợp nhất camera và LiDAR

Từ `results/fusion.csv` (phạm vi trong tầm nhìn camera, easy): precision trước/sau 0,087 → 0,923, recall trước/sau 0,846 → 0,780 (hard: precision 0,096 → 0,917, recall 0,743 → 0,609). Camera ở đây là camera giả lập từ nhãn thật (lạc quan): hộp camera sinh từ nhãn thật cộng nhiễu pixel và tỉ lệ bỏ sót, không có phát hiện sai, nên mọi hộp LiDAR trên cột hoặc cây không có camera xác nhận bị loại, và precision tăng mạnh hơn nhiều so với camera thật (vốn cũng có dương tính giả và phụ thuộc điều kiện sáng). Cái giá là recall giảm vì camera bỏ sót vật (bỏ sót 10% trong mô phỏng).

Độ trễ (`results.json["latency"]`, p50 / p95 ms trên máy Apple M1 Pro): easy grid 101,74 / 122,35; easy DBSCAN 141,13 / 156,05; hard grid 151,94 / 171,53; hard DBSCAN 200,72 / 242,37. DBSCAN chậm hơn grid ở cả hai mức. Phần lớn thời gian nằm ở bước khớp L-shape (vòng lặp Python 90 góc cho mỗi cụm, kể cả cụm rác), không phải ở gom cụm.

## Bonus (nếu làm)

Bonus B: cài tiêu chí L-shape `"variance"` và `"area"` trong `fit_lshape` (`src/av/lidarlab/perception.py`), mặc định vẫn là `"closeness"`. So mean IoU trên cùng các cụm bằng tệp mới `src/av/bonus_lshape.py` (cờ `--criteria`, kết quả ở `src/av/results/bonus_lshape.json`; không sửa `run_all.py`, `PIPELINE_DEFAULTS`, lưới sweep). Dữ liệu tổng hợp seed 0–4, cấu hình mặc định: easy closeness 0,6295 (TP 210), variance 0,5971 (TP 209), area 0,5944 (TP 209); hard closeness 0,4838 (TP 361), variance 0,4795 (TP 363), area 0,4604 (TP 362). Closeness cao nhất ở cả hai mức. Tiêu chí "variance" ở đây là phương sai của khoảng cách tới cạnh gần nhất (càng nhỏ càng tốt), một phiên bản đơn giản hoá của Zhang et al. 2017, chưa đối chiếu với bài gốc.

## Ghi nhận hỗ trợ

Mã (TODO 1–8, Bonus B) và báo cáo này được làm với sự trợ giúp của Claude (trợ lý AI của Anthropic); sinh viên đã xem lại và chịu trách nhiệm về nội dung. Số đo lấy từ `results.json` và `results/*.csv` do mã nộp sinh ra. Chưa có thông báo cụ thể của Key Coach về cách ghi nhận AI nên ghi theo cách trên.
