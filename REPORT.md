# Đếm squat bằng pose 2D (YOLOv8n-pose fine-tune)

> Mọi số liệu đều có log trong `docs/`. Nhãn test **không được người rà tay** (xem mục 2 và giới hạn ở mục 4).

## 1. Ý tưởng

App đếm số lần squat từ video điện thoại hoặc webcam, dành cho người tự tập ở nhà muốn biết mình đã làm đủ số rep và mỗi rep có xuống đủ sâu hay không. Model pose 2D dò khớp hông, gối, cổ chân; app tính góc gối rồi đếm một rep khi người tập đi từ đứng xuống thấp và đứng lên lại.

Hai con số cho biết app dùng được:

- **Model:** pose mAP50-95 (OKS, COCO-17) trên tập test chưa thấy không thấp hơn yolov8n-pose gốc. Nếu fine-tune làm model kém đi so với bản gốc thì không có lý do dùng nó.
- **App:** sai số đếm |đếm − thật| ≤ 1 rep trên mỗi video 10 rep quay từ ngang hoặc chéo 45°.

## 2. Dữ liệu (data card)

**Nguồn ảnh.** 18.752 ảnh người (18.252 jpg, 426 png, 74 webp) trong thư mục `POSE3D/data/GT/combined`. Theo tên file: khoảng 64% có id ngẫu nhiên, khoảng 35% từ Pinterest, khoảng 1% từ Google, 7 ảnh từ Flickr. Phần lớn là ảnh chân dung một người, đứng hoặc ngồi, chụp toàn thân.
**Tôi tự cào (scrape) bộ ảnh từ Pinterest và Google Images.** Bản quyền ảnh thuộc người đăng hoặc chủ ảnh, không có license cho phép phân phối lại. Vì vậy ảnh chỉ dùng cho mục đích học tập trong lab. Ảnh có mặt người lạ chưa xin phép, nên **không đưa ảnh lên repo**: repo chỉ chứa danh sách id trong `data/splits/`. Demo và hình minh hoạ lỗi trong báo cáo cũng cần làm mờ mặt trước khi công khai.

**Nhãn gốc (có sẵn, không do tôi làm).** Mỗi ảnh có một file JSON do **SAM-3D-Body** sinh ra (`pose3d_source: "sam3d"`, bộ điểm MHR70, 70 điểm). Tôi chỉ dùng trường `pred_keypoints_2d_px`, là 2D được chiếu từ mô hình 3D. Mỗi ảnh chỉ có 1 người, và không có cờ visible/occluded nên điểm bị che vẫn có toạ độ.

**Phần tôi tự làm:**

| Việc | Cách làm | Script / log |
|---|---|---|
| Chuyển MHR70 → COCO-17 | Chọn 17 điểm. Cổ tay lấy từ điểm 62 (trái) và 41 (phải), đã kiểm trên 1.500 mẫu là nằm cạnh khuỷu tương ứng trong 85–88% trường hợp. Điểm nằm ngoài ảnh thì đặt `v=0`. | `src/sam3d_to_coco17.py` |
| Gán nhãn lại bằng teacher | YOLO11x dò người, rồi **CIGPose-x** (CVPR 2026, bản ONNX `cigpose-x_coco-ubody_384x288`) ước lượng 133 điểm, giữ 17 điểm thân. Gán mọi người trong ảnh. Score điểm < 0.5 thì `v=0`. | `src/teacher_cigpose.py`, `docs/teacher-cigpose-stats.json` |
| Chia train/val/test | Gom ảnh gần trùng bằng pHash 64-bit (khoảng cách Hamming ≤ 8), chia theo nhóm. | `src/make_splits.py`, `data/splits/split_report.json` |
| Nhãn test sửa tay | Nhãn nháp CIGPose (det ≥ 0,3) cho 300 ảnh test được xuất sang CVAT (COCO Keypoints). **Lọc trước:** `src/triage_test.py` gắn cờ 125 ảnh (lệch với SAM3D, điểm tin cậy thấp, phát hiện không chắc, nhiều người). Tôi xem 59 ảnh có ≥ 2 cờ và ghi 9 ảnh cần sửa vào `data/review/triage.csv` (ví dụ: chuỗi hông–gối sai, cổ tay giả ở góc ảnh, sót người chính). **Sửa:** không có thời gian rà tay trong CVAT, nên chỉ áp các sửa đã ghi khi xem ảnh: 7 người ở 6 ảnh, bỏ (`v=0`) các điểm sai thay vì kéo lại, và đổi 1 box không phải người chính thành vùng bỏ qua (`src/fix_test_labels.py`). 294 ảnh còn lại **giữ nguyên nhãn CIGPose-x**. **Quy tắc người nhỏ:** người có box cao dưới 12% chiều cao ảnh được coi là vùng bỏ qua (`num_keypoints = 0`), không chấm và không phạt, giống cách COCO xử lý người quá nhỏ. | `src/triage_test.py`, `src/fix_test_labels.py`, `src/review_test.py` |

Teacher chạy trên RTX 3050 Laptop (4 GB) mất khoảng 1 giờ 25 phút cho 18.752 ảnh: dò người 78 ms/ảnh, pose 95 ms/người. Kết quả là 31.034 người; 2.939 ảnh có từ 2 người trở lên (det ≥ 0.5), những người này bị thiếu trong nhãn gốc.

**Hai bộ nhãn khớp nhau đến đâu** (1.500 ảnh val, người chính, OKS giữa nhãn SAM3D và nhãn CIGPose-x):

| OKS trung bình | OKS trung vị | Tỉ lệ ảnh OKS > 0.9 | Tỉ lệ ảnh OKS > 0.99 |
|---|---|---|---|
| 0.938 | 0.960 | 82.8% | 3.7% |

Hai bộ nhãn gần nhau nhưng không trùng, nên đây là hai nguồn nhãn khác nhau thật.

**Chia dữ liệu và chống rò rỉ.** Bộ ảnh không có thông tin video hay buổi chụp. Vì vậy tôi coi các ảnh có pHash gần nhau là cùng nguồn: 989 ảnh nằm trong các nhóm gần trùng, và mỗi nhóm nằm trọn trong một split.

| Split | Số ảnh | id ngẫu nhiên / Pinterest / Google / Flickr |
|---|---|---|
| train | 16.952 | 10.777 / 5.955 / 214 / 6 |
| val | 1.500 | 974 / 513 / 13 / 0 |
| test | 300 | 196 / 100 / 3 / 1 |

Split được tạo **một lần** với seed 0, trước mọi bước train. Tập test không được đưa vào dataset YOLO (`src/build_yolo.py` chỉ ghi train và val).

## 3. Model và train

**Bài toán:** pose 2D, 17 keypoint theo COCO, một lớp `person`.

**Model:** fine-tune `yolov8n-pose.pt` (pretrained COCO, 3,3 triệu tham số, 9,2 GFLOPs) trên **nhãn SAM3D đã chuyển sang COCO-17** (`datasets/sam3d/`). Tôi chọn bản *n* vì app cần chạy theo thời gian thực trên laptop hoặc webcam. Fine-tune từ bản pretrained thay vì train từ đầu, vì nhãn COCO-17 dùng lại được nguyên đầu ra keypoint.

| Tham số | Giá trị | Ghi chú |
|---|---|---|
| epochs | 10 | Giới hạn bởi thời gian lab |
| imgsz, batch | 640, 16 | Vừa 4 GB VRAM |
| optimizer | AdamW, lr 0.002 | Do `optimizer=auto` của Ultralytics tự chọn (khoảng 2.650 vòng < 10k); `lr0` trong args bị bỏ qua |
| lịch learning rate | warmup 3 epoch, giảm tuyến tính về lr × 0.01 | Mặc định |
| precision | **bf16** autocast | Xem phần sự cố bên dưới |
| augmentation | lật ngang 0.5 (đổi trái/phải qua `flip_idx`), HSV, scale ±0.5, translate 0.1 | `close_mosaic=10` bằng đúng số epoch, nên **mosaic bị tắt suốt quá trình train** |
| seed | 0, `deterministic=True` | |
| chọn checkpoint | `best.pt` theo điểm fitness trên val | Là epoch 10 |

**Nơi train:** RTX 3050 Laptop 4 GB, torch 2.6 (cu124), ultralytics 8.4.225. Mất khoảng 4–6 phút/epoch, tổng khoảng 53 phút, có một lần tự resume sau lỗi CUDA OOM ở epoch 10.
**Log:** `docs/train-log-student_sam3d.csv`, `docs/train-args-student_sam3d.yaml`. **Trọng số:** `models/student_sam3d.pt` (6,8 MB).

| Epoch | 1 | 3 | 5 | 7 | 9 | 10 |
|---|---|---|---|---|---|---|
| pose mAP50-95 trên val (nhãn SAM3D) | 0.423 | 0.531 | 0.658 | 0.709 | 0.778 | 0.808 |

**Sự cố khi train** (log trong `runs/logs/failed_amp/`, không đưa lên Git): với fp16 AMP, loss bị NaN ở các batch ngẫu nhiên (batch 637, 305, 379, 882 ở các lần chạy khác nhau, dù batch đầu tiên luôn cho cùng một loss). Thống kê BatchNorm bị nhiễm NaN nên mAP trên val về 0. Stress test nhân ma trận fp16/fp32 trên GPU không phát hiện lỗi tính toán. fp32 thì ổn nhưng chậm khoảng 5 lần. Chuyển sang **bf16** (cùng dải giá trị với fp32, tốc độ gần fp16) thì hết NaN. `src/train.py` có thêm guard: kiểm tra loss và trọng số ở cuối mỗi epoch, nếu có NaN thì dừng trước khi lưu checkpoint, và có thể resume từ `last.pt`.

## 4. Đo trung thực

Kết quả test: pose mAP50-95 = 0.589 (student_sam3d; yolov8n-pose gốc = 0.759)

| Test (300 ảnh, 379 người có điểm) | AP | AP50 | AP75 | APm | APl | AR | ms/ảnh |
|---|---|---|---|---|---|---|---|
| **yolov8n-pose gốc** | **0.759** | 0.948 | 0.849 | 0.434 | 0.772 | 0.806 | 18.9 |
| student_sam3d (model đã chốt) | 0.589 | 0.783 | 0.678 | 0.000 | 0.612 | 0.635 | 18.5 |
| nhãn SAM3D dùng làm dự đoán | 0.706 | 0.792 | 0.781 | 0.000 | 0.733 | 0.722 | – |

Log: `docs/test-metrics.txt` / `.json`; phân tích lỗi: `docs/test-error-analysis.json`. Đo **một lần**, sau khi đã chốt `student_sam3d` và không train thêm.

**Kết luận: fine-tune làm model kém đi 0.17 mAP so với bản gốc, nên không đạt mục tiêu model ở mục 1.** Kết quả cùng chiều với val nhãn CIGPose (0.556 so với 0.667). App vẫn chạy với student vì đếm squat chỉ cần người chính, nhưng nếu làm lại thì nên dùng model gốc.

**Vì sao kém hơn: hai nguyên nhân, nặng nhẹ khác nhau.**

- **Nguyên nhân chính: nhãn train chỉ có 1 người/ảnh.** Có 2.939 ảnh train có từ 2 người trở lên, nhưng nhãn SAM3D chỉ gán người chính. Những người còn lại không có nhãn, nên mỗi lần model phát hiện đúng họ lại bị loss phạt như phát hiện sai. Model học rằng "chỉ có một người". Hệ quả trên test: bỏ sót 76/79 người phụ, APm từ 0.434 xuống 0. Riêng phần người chính, AP chỉ giảm từ 0.772 xuống 0.612 (APl). Ngoài ra nhãn SAM3D chiếu từ 3D nên luôn có đủ toàn thân, kể cả phần bị che hoặc nằm ngoài khung; student học theo thói quen này (lỗi 4).
- **Nguyên nhân phụ: train ít.** Chỉ chạy 10 epoch (khoảng 53 phút), vì fp16 bị NaN làm mất thời gian và không train lại nhiều lần. mAP trên val vẫn đang tăng ở epoch cuối (0.778 → 0.808), nên model chưa hội tụ. Mosaic cũng bị tắt suốt quá trình (`close_mosaic=10` bằng số epoch). Tuy vậy, **train thêm trên cùng nhãn này nhiều khả năng không sửa được lỗi chính**: model sẽ khớp nhãn SAM3D tốt hơn, tức càng chắc chắn bỏ qua người phụ. Train lâu hơn chỉ có thể cải thiện phần độ chính xác khớp của người chính.

Muốn sửa đúng gốc thì phải đổi nhãn (gán đủ mọi người, như nhãn CIGPose ở mục 6), không phải tăng số epoch.

**Cách đo đã chốt trước khi đo test:**

- Tập test gồm 300 ảnh, chưa dùng để train hay chọn cấu hình.
- Thước đo là COCO keypoint mAP (OKS, sigma COCO-17, diện tích = bbox × 0.53) tính bằng pycocotools trong `src/evaluate.py`. Cùng một code chấm cho mọi model. Đã đối chiếu với Ultralytics: 0.726 so với 0.727.
- So sánh yolov8n-pose gốc, `student_sam3d`, và nhãn SAM3D (nguồn nhãn train) làm tham chiếu. Không dùng CIGPose làm dự đoán vì GT test lấy từ chính nó.

**Kết quả trên val** (không phải test; dùng để chọn cấu hình). Log: `docs/val-metrics-sam3dGT.txt`, `docs/val-metrics-cigposeGT.txt`.

| GT val (1.500 ảnh) | Model / nguồn dự đoán | AP | AP50 | APm | APl |
|---|---|---|---|---|---|
| Nhãn SAM3D (1 người/ảnh) | yolov8n-pose gốc | 0.774 | 0.971 | – | 0.774 |
| Nhãn SAM3D | **student_sam3d** | **0.807** | 0.987 | – | 0.807 |
| Nhãn CIGPose (mọi người) | **yolov8n-pose gốc** | **0.667** | 0.832 | 0.076 | 0.789 |
| Nhãn CIGPose | student_sam3d | 0.556 | 0.719 | 0.000 | 0.673 |
| Nhãn CIGPose | nhãn SAM3D (dùng làm dự đoán) | 0.655 | 0.723 | 0.000 | 0.791 |

Đo bằng nhãn SAM3D thì student "thắng" (+0.033), chỉ vì nó học đúng nguồn nhãn đó. Vì vậy không dùng val nhãn SAM3D để chọn model.

**Phân tích lỗi** (`src/error_analysis.py`, ngưỡng conf 0.25). Trong ảnh: trái là model gốc, phải là student; xanh là GT test, đỏ là dự đoán; mặt đã làm mờ.

| Nhóm | Model gốc | Student |
|---|---|---|
| Người chính (300): bỏ sót / OKS < 0.5 / OKS trung bình | 0 / 2 / 0.909 | 3 / 8 / 0.863 |
| Người phụ (79): bỏ sót | 13 | **76** |

1. **Bỏ sót gần hết người phụ** (`docs/test-errors/1_crowd_secondary_missed.jpg`). Trong cảnh phố đông, model gốc tìm được phần lớn người ở hậu cảnh, còn student không tìm ai ngoài người chính. Nguyên nhân: nhãn SAM3D chỉ có 1 người/ảnh, nên mọi người khác bị học thành nền. Đây là lý do chính làm APm = 0 và AP giảm.
2. **Hai người cỡ ngang nhau thì không ra ai** (`docs/test-errors/2_two_people_both_missed.jpg`). Hai người nắm tay, cùng kích thước; student không phát hiện cả hai (OKS người chính = 0, model gốc 0.82). Khi không có một chủ thể rõ ràng, student không chọn được ai. 3/300 người chính bị bỏ sót theo kiểu này.
3. **Người nhỏ trong cảnh tối** (`docs/test-errors/3_small_dark_missed.jpg`). Người đứng trong hành lang tối, cao khoảng 1/4 ảnh: model gốc bắt được (OKS 0.85), student bỏ sót. Ảnh train hầu hết là chân dung lớn, đủ sáng.
4. **Cận cảnh cắt ngang ngực làm khung xương bị gập** (`docs/test-errors/4_closeup_body_collapsed.jpg`). Student đặt hai vai gần trùng nhau ở giữa người và vẽ thêm hông, chân bên trong khung hình (OKS 0.44, model gốc 0.91). Đây là thói quen học từ nhãn SAM3D: luôn có đủ toàn thân chiếu từ 3D, kể cả phần không thấy.

![Lỗi 1: bỏ sót người phụ](docs/test-errors/1_crowd_secondary_missed.jpg)
![Lỗi 2: hai người cỡ ngang nhau](docs/test-errors/2_two_people_both_missed.jpg)
![Lỗi 3: người nhỏ trong cảnh tối](docs/test-errors/3_small_dark_missed.jpg)
![Lỗi 4: cận cảnh, khung xương bị gập](docs/test-errors/4_closeup_body_collapsed.jpg)

Theo từng khớp của người chính, sai số trung vị của student lớn hơn model gốc ở mọi khớp, nhiều nhất ở cổ tay, hông, gối và cổ chân (0.36–0.50 so với 0.19–0.36 đơn vị dung sai OKS). Hông, gối, cổ chân lại chính là các khớp app dùng để tính góc.

**Giới hạn của phép đo:**

- **GT test không phải nhãn người rà tay.** GT là nhãn CIGPose-x; chỉ 6 ảnh được sửa theo nhận xét khi xem nhanh ảnh, chưa rà tay trong CVAT. Sai sót của CIGPose ở các ảnh còn lại nằm luôn trong GT. CIGPose và yolov8n-pose gốc cùng theo quy ước COCO, còn student học quy ước SAM3D, nên GT này **có thể nghiêng về phía model gốc**. Dù vậy, khoảng cách 0.17 lớn hơn nhiều so với độ lệch giữa hai bộ nhãn trên người chính (OKS trung vị 0.96), và lỗi lớn nhất (bỏ sót người phụ) không phụ thuộc quy ước nhãn.
- Điểm bị bỏ khi sửa nhãn (`v=0`) không được chấm, nên vài ảnh khó được chấm dễ hơn thực tế.
- Test chỉ có 300 ảnh, chủ yếu là người cỡ lớn chụp chân dung. Có ít nhất 1 cặp ảnh trùng hệt nhau trong test (`pinterest_698128379732800908` và `pinterest_pinterest_17592254787359490`): pHash đã gom chúng vào cùng nhóm nên không rò rỉ sang train, nhưng cặp này được tính hai lần. Ảnh tập squat (người nghiêng, gập gối sâu, quay ngang) gần như không có trong dữ liệu.

## 5. App

`src/app_squat.py` nhận video hoặc webcam, rồi với mỗi frame:

1. `student_sam3d` dò người. App chọn **người có box lớn nhất**.
2. **Góc gối** là góc hông–gối–cổ chân, chỉ tính từ chân có đủ 3 điểm với confidence ≥ 0.5. Nếu cả hai chân đủ điều kiện thì lấy trung bình. Góc được lọc bằng trung vị 5 frame.
3. **Máy trạng thái có trễ:** chuyển sang DOWN khi góc < 100°, về UP khi góc > 160°. Góc nằm giữa hai ngưỡng thì giữ nguyên trạng thái. Phải có **3 frame liên tiếp** mới đổi trạng thái. Mỗi lần đi DOWN → UP được tính 1 rep, kèm độ sâu (góc gối nhỏ nhất của rep đó).
4. **Đầu ra:** video có vẽ khung xương, bộ đếm, trạng thái và thanh góc gối với hai ngưỡng; `*_frames.csv` (góc gối từng frame); `*_summary.json` (số rep, thời điểm và độ sâu từng rep, sai số so với số thật).

Logic đếm có unit test (`tests/test_squat_counter.py`, 8/8 đạt). Các test kiểm tra: đếm đúng 5 rep sạch; không đếm squat nông (gối chỉ xuống 115°); không đếm thừa khi có nhiễu ±4° và các frame lỗi đơn lẻ; giữ nguyên trạng thái khi mất keypoint; không đếm khi góc dao động giữa hai ngưỡng.

Demo: docs/demo.gif (clip 52106), docs/demo/squat_mixkit_52117.gif

**Video dùng để đo.** 4 clip squat từ **Mixkit** ([52106](https://mixkit.co/free-stock-video/a-young-woman-wearing-a-black-sportswear-outfit-performs-squats-52106/), [52117](https://mixkit.co/free-stock-video/a-young-woman-dressed-in-a-snugly-fitting-black-outfit-doing-52117/), [52116](https://mixkit.co/free-stock-video/a-young-toned-woman-wearing-snugly-sportswear-doing-squats-at-52116/), [52111](https://mixkit.co/free-stock-video/a-young-woman-wearing-a-black-snugly-outfit-is-on-52111/)), phát hành theo *Mixkit Stock Video Free License*, 1280×720, 24 fps. Repo chỉ chứa GIF đã vẽ chú thích và log; **không chứa file video gốc**. Số rep thật được đếm bằng mắt trên lưới frame lấy mỗi 0,25 giây, *chưa có người thứ hai kiểm lại*. Ngưỡng 100°/160°/3 frame được **đặt trước khi xem bất kỳ video nào** và không chỉnh sau đó, nên cả 4 clip đều đóng vai trò tập test của app.

| Clip | Góc quay | Rep thật | App đếm | Sai số | Log |
|---|---|---|---|---|---|
| 52106 | chính diện, toàn thân | 3 | 2 | −1 | `docs/demo/mixkit_52106_summary.json` |
| 52117 | chéo, người nhỏ trong khung | 2 | 2 | 0 | `docs/demo/mixkit_52117_summary.json` |
| 52116 | chính diện, quay từ thấp | 1 | 1 | 0 | `docs/demo/mixkit_52116_summary.json` |
| 52111 | cận cảnh, chân bị cắt | (khoảng 4 thruster) | 0 | không đo được | 377/377 frame không tính được góc gối |

Kết quả: **5 rep thật, đếm đúng 5 − 1 = 4 rep** trên 3 clip có thấy chân, không đếm thừa rep nào. Sai số tối đa 1 rep/clip, đạt mục tiêu ở mục 1, nhưng chỉ đo trên 6 rep nên **chưa đủ để khẳng định**.

- **Rep bị sót** (52106, rep 1 lúc khoảng 2,0 s): góc gối nhỏ nhất chỉ 103,4°, trên ngưỡng 100°. Quay chính diện làm góc 2D bị nén, nên rep này trông nông hơn thực tế.
- **52111**: app không đếm gì thay vì đếm bừa, nhưng cũng không báo cho người dùng biết là đang "không thấy chân".
- Tốc độ xử lý khoảng 60 FPS trên RTX 3050 (chỉ tính bước model), đủ cho webcam thời gian thực.

## 6. Thử nghiệm thêm (tuỳ chọn)

**Distillation từ CIGPose-x (chưa hoàn tất).** Ý tưởng: thay nhãn SAM3D bằng nhãn của teacher CIGPose-x. Nhãn teacher gán đủ mọi người và có cờ occlusion. Sau đó fine-tune một student khác với **cùng cấu hình**, rồi so hai student trên cùng tập test.

- Dataset `datasets/cigpose/`: 23.940 người train (nhãn SAM3D có 16.952), 342.253 điểm visible. 4.186 người bị bỏ vì det < 0.5; 102 người chỉ giữ box.
- `student_cigpose` **bị dừng sau 2/10 epoch** vì hết thời gian (khoảng 7 phút/epoch, chậm hơn do có nhiều người hơn). Ở epoch 1 đạt pose mAP50-95 0.366 trên val nhãn CIGPose, còn thấp hơn model gốc (0.667). Chưa đủ để kết luận nên không đưa vào phần đo test.

Kết quả ở mục 4 (student SAM3D kém model gốc khi đo bằng nhãn CIGPose) cho thấy nguồn nhãn quan trọng. Đây là thí nghiệm nên làm tiếp đầu tiên.

## 7. Hạn chế và bước tiếp

**App sẽ hỏng ở đâu:**

- **Quay chính diện:** góc gối 2D bị nén, nên squat sâu vẫn có thể đo được > 100°, dẫn đến đếm thiếu. Cần quay ngang hoặc chéo 45°.
- **Không thấy chân** (bị cắt khung, mặc váy dài, bị che): không tính được góc. App giữ nguyên trạng thái chứ không đếm sai, nhưng có thể bỏ sót rep.
- **Nhiều người trong khung:** app đi theo người có box lớn nhất, nên có thể nhảy sang người khác. Student SAM3D lại kém ở việc phát hiện người phụ.
- **Dữ liệu train không có tư thế squat:** chủ yếu là ảnh chân dung đứng, nên keypoint lúc gập gối sâu có thể kém chính xác.
- **Ngưỡng 100°/160°** đặt theo kinh nghiệm, chưa chỉnh trên tập val nào. Đã thấy một lỗi thật: rep chỉ xuống đến 103° khi quay chính diện thì bị sót. Người có cổ chân cứng có thể không xuống được dưới 100°.
- **Không báo khi mất chân:** khi không tính được góc gối (như clip 52111), app chỉ giữ nguyên trạng thái mà không cảnh báo người dùng chỉnh lại camera.

**Nếu có thêm một tuần:**

1. Rà tay toàn bộ 300 ảnh test trong CVAT để có GT độc lập, rồi đo lại.
2. Train hết `student_cigpose` với bf16 (nhãn có đủ mọi người, sẽ sửa được lỗi 1–3 ở mục 4) và so trên test.
3. Quay thêm khoảng 30 video squat (nhiều góc, nhiều người, có đồng ý) và gán tay một phần frame, để fine-tune đúng miền dữ liệu và đo sai số đếm trên nhiều video.
4. Dùng tracking (ByteTrack) để khoá vào một người.
5. Thêm cảnh báo tư thế: gối lệch vào trong, lưng gập quá nhiều (góc hông–vai).

## 8. Cách chạy lại

Chạy từ gốc repo, trên Windows dùng PowerShell. Venv đặt ngoài repo theo README:

```powershell
$V = Join-Path $env:TEMP "ai20k-day18"; python -m venv $V; $P = "$V\Scripts\python.exe"
& $P -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
& $P -m pip install ultralytics pycocotools pillow imagehash opencv-python
& $P -m pip install --no-deps onnxruntime-gpu==1.22.0      # bản build cho CUDA 12 (driver 555); 1.32 cần CUDA 13
$env:POSE_DATA_ROOT = "<thư mục combined chứa images/ và labels/>"
```

**Chỉ chạy app** (cần `models/student_sam3d.pt`):

```powershell
& $P src/app_squat.py --source <video>.mp4 --expected <số rep thật> --gif docs/demo.gif
& $P src/app_squat.py --source 0 --show                    # webcam, bấm q để thoát
& $P -m unittest tests.test_squat_counter -v
```

**Toàn bộ quy trình** (cần bộ ảnh `combined`; model teacher lấy từ release v1.0.0 của github.com/namas191297/cigpose-onnx, giải nén `cigpose-x_coco-ubody_384x288.onnx` vào `weights/teacher/`):

```powershell
& $P src/sam3d_to_coco17.py                                 # -> data/pseudo/sam3d.jsonl
& $P src/make_splits.py                                     # -> data/splits/{train,val,test}.txt (seed 0)
& $P src/teacher_cigpose.py                                 # -> data/pseudo/cigpose.jsonl (~1.5 h, GPU)
& $P src/build_yolo.py --labels data/pseudo/sam3d.jsonl --name sam3d --min-det 0
& $P src/train.py --data datasets/sam3d/data.yaml --name student_sam3d --epochs 10 --amp bf16
& $P src/evaluate.py --split val --gt-from data/pseudo/sam3d.jsonl --gt-min-det 0 --yolo yolov8n-pose.pt models/student_sam3d.pt
& $P src/review_test.py export                              # nhãn nháp test cho CVAT
& $P src/triage_test.py                                    # gắn cờ ảnh test cần xem
& $P src/fix_test_labels.py                                # sửa đã ghi -> data/review/test_fixed_coco.json
& $P src/review_test.py import --coco data/review/test_fixed_coco.json   # -> data/test_gt_coco.json
& $P src/evaluate.py --split test --gt data/test_gt_coco.json --yolo yolov8n-pose.pt models/student_sam3d.pt --pred-labels data/pseudo/sam3d.jsonl --out docs/test-metrics.txt --vis-errors 10
& $P src/error_analysis.py                                 # -> docs/test-error-analysis.json
```

**Không có trong Git:** ảnh và nhãn gốc (riêng tư), `data/pseudo/`, `datasets/`, `weights/`, `runs/`. **Có trong Git:** `models/student_sam3d.pt` (6,8 MB), danh sách split, `data/test_gt_coco.json` (chỉ toạ độ điểm, không có ảnh), toàn bộ log trong `docs/`, ảnh lỗi đã làm mờ mặt trong `docs/test-errors/`. Thư mục `docs/errors/` (ảnh lỗi chưa làm mờ) bị gitignore.
