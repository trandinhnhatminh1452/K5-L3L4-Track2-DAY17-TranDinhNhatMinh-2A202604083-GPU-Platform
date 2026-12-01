# S2 · FINDINGS

Máy đo: laptop Windows 11, 20 CPU logic, Python 3.13.5, `n = 8` worker. Dự đoán được commit ở `c8c306e` trước khi chạy matrix.
Nguồn: [predictions.yaml](predictions.yaml), [matrix.json](../../results/s2/matrix.json), [scale_w1_processes.json](../../results/s2/scale_w1_processes.json).

## 1. Dự đoán so với số đo

Speed-up so với chạy tuần tự (W1 1.72 s, W2 1.09 s, W3 7.15 s).

| Việc | Cách | Dự đoán | Đo được | Thời gian đo |
|---|---|---:|---:|---:|
| W1 Python thuần | threads | 0.9 | 1.03 | 1.67 s |
| W1 | processes | 4.0 | **2.45** | 0.70 s |
| W1 | async | 1.0 | 0.99 | 1.75 s |
| W2 sha256 | threads | 5.0 | 5.63 | 0.19 s |
| W2 | processes | 3.5 | **2.29** | 0.48 s |
| W2 | async | 1.0 | 1.02 | 1.07 s |
| W3 gọi server | threads | 7.5 | 7.77 | 0.92 s |
| W3 | processes | 4.5 | 4.75 | 1.51 s |
| W3 | async | 7.8 | 7.45 | 0.96 s |

**Hai ô đoán sai rõ: processes ở W1 và W2, đều đoán cao hơn thực tế.**

- W1: 16 task chia 8 process là 2 lượt, lý tưởng khoảng 1.72 / 8 ≈ 0.22 s, nhưng đo được 0.70 s. Phần dư khoảng 0.48 s.
- W2: lý tưởng khoảng 1.09 / 8 ≈ 0.14 s, đo được 0.48 s. Phần dư khoảng 0.34 s.
- Giải thích: Windows dùng `spawn`, mỗi worker phải khởi động Python mới và import lại module, cộng chi phí pickle task và kết quả. Tổng việc chỉ khoảng 1–2 s nên chi phí cố định này chiếm phần lớn. Mình đã tính đến nó nhưng đánh giá thấp. Phép đo `n=1` của scaling cũng cho thấy: 1 process mất 2.41 s so với 1.72 s tuần tự.

Các ô còn lại khớp xu hướng:

- W1 threads và async không nhanh hơn vì Python thuần giữ GIL, còn async chỉ chạy một luồng.
- W2 threads được 5.63× vì `sha256` nhả GIL khi băm khối lớn, và không phải trả chi phí khởi động process.
- W3 là chờ IO: threads và async gần 8× với 8 yêu cầu đồng thời. Chênh lệch giữa hai cách (7.77 và 7.45) quá nhỏ để kết luận cách nào hơn từ một lần đo.

## 2. Amdahl cho W1 với processes

| n | Thời gian | S(n) | Hiệu suất S/n | s suy ra từ điểm đó | S theo fit |
|---:|---:|---:|---:|---:|---:|
| 1 | 2.41 s | 1.00 | 100% | | |
| 2 | 1.27 s | 1.89 | 95% | 0.056 | 1.74 |
| 4 | 0.84 s | 2.87 | 72% | 0.132 | 2.75 |
| 8 | 0.72 s | 3.37 | 42% | 0.197 | 3.89 |

Fit bình phương tối thiểu trên `1/S − 1/n = s·(1 − 1/n)` cho **s ≈ 0.15**, tức giới hạn lý thuyết 1/s ≈ 6.6× dù thêm bao nhiêu process.

`s` suy từ từng điểm **tăng theo n** (0.056 → 0.197), nên mô hình Amdahl với `s` cố định không khớp hoàn toàn: ở n = 8 fit đoán 3.89 còn đo được 3.37. Nghĩa là có chi phí tăng theo số worker, nhiều khả năng là khởi động và nạp thêm process. Ngoài ra chỉ có 16 task nên tải có thể chia không đều giữa các core. Mình chưa đo riêng để tách hai nguyên nhân này.

Hệ quả: với việc Python thuần ngắn, thêm process quá 4 mang lại rất ít; muốn hiệu quả hơn thì giữ process pool sống lâu thay vì tạo lại cho mỗi đợt.

## 3. Chia dữ liệu (shard)

6000 kiện trên 4 process: 6000 xử lý đúng một lần, 0 trùng, 0 mất, lệch tải 1.03× ([shard.json](../../results/s2/shard.json)). Starter có hai lỗi:

- Khóa chỉ là mã kho, mà `HCM` chiếm khoảng 9/20 số kiện nên một worker gánh quá nhiều. Sửa: dùng cả `parcel_id`.
- `hash()` của Python được thêm salt riêng cho từng process, nên các worker không đồng ý kiện nào thuộc về ai (trùng và mất kiện). Sửa: dùng `blake2b`, ổn định giữa các process.

## 4. Policy A (CPU) và B (hàng đợi)

Mô phỏng với trace seed 1851 (sinh từ MSSV), `T_cold = 0.23 s` lấy từ `results/s1.json`, mỗi worker 8 task/s. Nguồn: [autoscale_cpu_sim.json](../../results/s2/autoscale_cpu_sim.json), [autoscale_queue_sim.json](../../results/s2/autoscale_queue_sim.json).

| | A: `policy_cpu` | B: `policy_queue` |
|---|---:|---:|
| p95 thời gian chờ | 162 s | 0 s |
| Tỉ lệ vi phạm SLO 2 s | 95.5% | 0% |
| Worker-giây | 246 | 525 |
| Task-giây chờ quá SLO | 158,338 | 0 |
| Chi phí (worker-giây + 0.2 × trễ) | 31,914 | 525 |
| Số lần đổi quy mô | 0 | 10 |

**Vì sao A không scale:** việc là IO-bound, worker bận 100% cũng chỉ dùng khoảng 15% CPU, thấp hơn target 60%. HPA theo CPU luôn thấy "còn rảnh" và giữ 1 worker dù hàng đợi dài.

**B làm gì:** ước lượng tốc độ đến = số task phục vụ trong giây gần nhất + mức tăng hàng đợi / 5 s, rồi lấy `ceil((1.5 × tốc độ đến + hàng đợi / 5) / capacity)`. Số này tính cả worker đang khởi động nên không gọi thêm hai lần; chỉ giảm khi khuyến nghị đã thấp hơn suốt 15 s.

**Đánh đổi:** B tốn gấp 2.1 lần worker-giây (525 so với 246) để đổi lấy không còn trễ. A chỉ rẻ hơn nếu 1 task-giây trễ đáng giá dưới khoảng 0.0018 worker-giây ((525 − 246) / 158,338), thấp hơn nhiều so với hệ số 0.2 của lab.

**Khi cold start dài hơn:** replay trên seed công khai 11–13 (chỉ để kiểm sau khi chỉnh; hệ số được chọn trên seed 5000–5039):

| seed / T_cold | Chi phí A | Chi phí B | p95 chờ của B |
|---|---:|---:|---:|
| 11 / 10 s | 33,202 | 580 | 1 s |
| 11 / 40 s | 33,202 | 7,140 | 23 s |
| 12 / 10 s | 36,410 | 590 | 2 s |
| 12 / 40 s | 36,410 | 7,505 | 25 s |
| 13 / 10 s | 19,537 | 657 | 3 s |
| 13 / 40 s | 19,537 | 4,872 | 21 s |

Với `T_cold = 40 s`, B vẫn tốt hơn A nhiều nhưng p95 chờ lên hơn 20 s: policy phản ứng sau khi hàng đợi đã hình thành, còn worker mới đến muộn một cold start. Muốn giữ SLO 2 s phải giữ sẵn worker tối thiểu cao hơn hoặc dự báo tải. `T_cold = 0.23 s` đo ở S1 chỉ là load model và batch đầu trong process đã chạy, nên thấp hơn nhiều so với cold start của một pod thật.

Giới hạn: đây là mô phỏng, chưa chạy `--live`.
