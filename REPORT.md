## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt` (trọng số COCO). Mọi vòng dùng cùng cấu hình: 50 epoch, imgsz 640, batch 8, freeze=23, AdamW, seed 19.
- **Số ảnh test và số box theo từng lớp:** 30 ảnh; car 80 box, truck 11 box, pedestrian 14 box.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do:**  → "Chọn ngẫu nhiên với seed 42 để vòng 0 là mốc không thiên lệch, đối chứng với ảnh do model chọn ở các vòng sau."
- **Quy ước tôi tự thêm khi gán nhãn:**  "Không thêm quy ước riêng, làm đúng GUIDELINE.md"
## 2. Kết quả từng phase

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng IoU 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.464 | 0.745 | 0.695 | 0.719 | 0.815 | 0.169 | 0.409 |
| round0 | 20 | 0.468 | 0.830 | 0.743 | 0.784 | 0.880 | 0.268 | 0.255 |
| round1 | 35 | 0.450 | 0.741 | 0.762 | 0.751 | 0.877 | 0.162 | 0.312 |
| round2 | 50 | 0.522 | 0.727 | 0.762 | 0.744 | 0.879 | 0.293 | 0.396 |

Chi tiết round2 theo `metrics.json`: car TP 71 / FP 18 / FN 9; truck TP 4 / FP 9 / FN 7; pedestrian TP 5 / FP 3 / FN 9. mAP50 tăng từ 0,464 (baseline) lên 0,522 (round2), nhưng không đều: round1 giảm nhẹ xuống 0,450.
## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 61 / 0 / 1 / 6 / 6 | d19_060 (0,968; 10 box), d19_086 (0,939; 9 box), d19_117 (0,933; 10 box) |
| round2 | 15 / 15 | 41 / 1 / 2 / 8 / 3 | d19_051 (0,887; 6 box), d19_288 (0,835; 9 box), d19_207 (0,818; 5 box) |

Độ bất định của ảnh là trung bình của tối đa ba box có độ tin cậy gần 0,5 nhất. Điểm cao nghĩa là các box nổi bật nhất của ảnh đều có độ tin cậy xấp xỉ 0,5, tức model phân vân giữa "có vật" và "không có vật". Các ảnh top đều có nhiều box ứng viên (5–10 box có độ tin cậy ≥ 0,05), phù hợp với cảnh đông hoặc vật che nhau. Ảnh d19_060 có nhiều xe nằm sát nhau, nên model sinh nhiều box chồng lấn với độ tin cậy trung bình.

Mức bất định của ảnh được chọn giảm dần giữa hai vòng: ở round1 là 0,77–0,97, ở round2 là 0,54–0,89. Điều này cho thấy sau khi train, model tự tin hơn nên có ít ảnh thật sự mơ hồ hơn (đây là giả thuyết).

Qua hai vòng, model đề xuất 115 box (68 + 47). Tôi giữ nguyên 102 box (khoảng 89%), chỉnh, đổi lớp hoặc xóa 13 box, và phải thêm 14 box mà model bỏ sót, nhiều hơn số box xóa (9). Lỗi chính của model trên các ảnh khó là bỏ sót vật, ít khi nhận sai lớp.

## 4. Phân tích

- **So sánh với baseline COCO:** sau ba lần train (50 ảnh), mAP50 tăng từ 0,464 lên 0,522 (+0,058) và recall tăng từ 0,695 lên 0,762. Precision giảm nhẹ (0,745 → 0,727), F1 tăng nhẹ (0,719 → 0,744). Theo lớp: car 0,815 → 0,879, truck 0,169 → 0,293, pedestrian 0,409 → 0,396.
- **Lớp cải thiện nhiều nhất và kém nhất:** `truck` tăng nhiều nhất (+0,124), vì baseline COCO yếu ở lớp này. Tuy vậy truck vẫn yếu: TP 4, FP 9, FN 7 (precision 0,31; recall 0,36). Nhãn truck trong train là 10 box (round0), 9 box (round1) và 6 box (round2), tổng khoảng 25 box 【xác nhận mỗi file `labels/roundN.xml` chỉ chứa ảnh của vòng đó】. Số mẫu ít nên model khó học ổn định. `pedestrian` kém nhất: chỉ bắt được 5 trong 14 box (recall 0,36, FN 9), và AP50 chưa vượt baseline. Giả thuyết: người nhỏ, ở xa hoặc bị che bị bỏ sót . `car` giữ ổn định ở 0,88 từ round0 nhưng có 18 FP (precision 0,80).
- **Lỗi theo ID ảnh:**  d19_024. Trong `test_predictions.csv`, model dự đoán vừa `truck` (0,25) vừa `car` (0,56) ở hai box chồng lên nhau, có thể là nhầm lớp giữa truck và car. 
- **Ảnh model chọn khác gì ảnh tôi tự chọn ở vòng 0:** ảnh vòng 0 chọn ngẫu nhiên nên phản ánh phân bố chung của pool. Ảnh model chọn có độ bất định cao (0,77–0,97 ở round1, 0,54–0,89 ở round2) và nhiều box ứng viên, nên thiên về ảnh khó hoặc mơ hồ.

Nhận xét chung: mAP50 có xu hướng tăng, chủ yếu nhờ `truck`, nhưng chưa tăng đồng đều (F1 cao nhất ở round0, `pedestrian` chưa vượt baseline), nên chưa đủ cơ sở kết luận mạnh.

## 5. Giới hạn

- Bộ test 30 ảnh từ ba đoạn ghi, nên ảnh trong cùng đoạn rất giống nhau và số mẫu độc lập thực tế ít hơn 30. Lớp `truck` chỉ có 11 box và `pedestrian` có 14 box, nên 1 box đúng hoặc sai làm recall lệch khoảng 9 điểm phần trăm (truck) hoặc 7 điểm (pedestrian), và AP50 dao động mạnh (truck: 0,169 → 0,268 → 0,162 → 0,293). Mỗi cấu hình chỉ chạy một lần với seed 19, nên chênh lệch nhỏ (ví dụ 0,468 so với 0,464) không đủ kết luận.
- Tôi dừng ở vòng 2 vì đủ yêu cầu tối thiểu. Nếu có thêm hai giờ, tôi sẽ làm vòng 3, chạy lặp với vài seed khác để đo độ dao động, và xem kỹ các ảnh pedestrian bị bỏ sót để hiểu vì sao recall thấp.