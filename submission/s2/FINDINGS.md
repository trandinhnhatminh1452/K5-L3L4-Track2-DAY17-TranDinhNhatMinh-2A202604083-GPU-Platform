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
