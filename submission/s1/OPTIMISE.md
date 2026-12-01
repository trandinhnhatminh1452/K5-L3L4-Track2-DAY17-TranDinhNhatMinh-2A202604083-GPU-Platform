# S1 · OPTIMISE

## Số đo baseline (Kaggle Tesla T4, batch 16, num_workers 0)

- Train: 708.7 img/s · epoch 14.11 s · loss đuôi 1.923
- Inference: 1666.9 img/s · p50 4.10 ms · p95 4.42 ms · cold 0.181 s · agreement 1.000
- Profile train, trung vị mỗi step: chờ dữ liệu 6.24 ms · chuyển + tính 16.64 ms
- Nguồn: results/s1/bench_baseline.json, results/s1/profile_baseline_summary.json

## Tag: infer-batch

- Nút thắt mình thấy (ghi TRƯỚC khi sửa): mỗi batch 16 ảnh mất khoảng 9.6 ms end-to-end (16 / 1666.9 img/s), trong đó `infer_step` chỉ chiếm 4.10 ms (p50), tức khoảng 3900 img/s. Khoảng 5.5 ms còn lại nằm ngoài model: PIL resize và normalize trên CPU với num_workers 0, cộng chuyển dữ liệu lên GPU. Batch 16 cũng rất nhỏ so với T4: đầu vào fp32 chỉ khoảng 0.75 MiB trên 15360 MiB.
- Mình đổi gì, đoán kết quả ra sao: chỉ đổi `INFER_BATCH` 16 → 256. Đoán throughput tăng vì GPU xử lý song song nhiều ảnh hơn, nhưng không vượt khoảng 2900 img/s nếu phần ngoài model vẫn tốn khoảng 0.34 ms mỗi ảnh. p95 mỗi batch sẽ cao hơn 4.42 ms vì mỗi batch có nhiều ảnh hơn.
- Số trước / sau: inference 1667 → 2276 img/s (1.37×) · p50 4.10 → 24.69 ms · p95 4.42 → 28.86 ms · cold 0.2 → 0.4 s · agreement 1.000. Train 709 → 659 img/s dù code train không đổi (nhiễu đo).
- Vì sao: riêng model xử lý 256 / 24.69 ms ≈ 10,400 img/s (trước ≈ 3900), nhưng cả batch mất 256 / 2276 ≈ 112.5 ms, tức khoảng 87.8 ms (0.34 ms mỗi ảnh) vẫn nằm ngoài model. Đúng với dự đoán là bị chặn dưới 2900 img/s. p95 tăng vì mỗi batch chứa nhiều ảnh hơn.

## Tag: gpu-preprocess

- Nút thắt mình thấy (ghi TRƯỚC khi sửa): sau `infer-batch`, khoảng 87.8 / 112.5 ms mỗi batch (78%) nằm ngoài model: PIL resize và normalize từng ảnh trên CPU. Train cũng chờ dữ liệu 6.24 ms mỗi step ở baseline.
- Mình đổi gì, đoán kết quả ra sao: Dataset trả tensor uint8 32×32; resize bilinear và normalize chạy trên GPU (forward pre-hook của model). Đoán inference vượt 5000 img/s, train tăng lên khoảng 900 img/s, agreement vẫn trên 0.98.
- Số trước / sau (so với `infer-batch`): inference 2276 → 5404 img/s (3.24× baseline) · p50 24.69 → 45.57 ms · p95 28.86 → 47.19 ms · cold 0.4 → 0.2 s · agreement 0.999. Train 659 → 679 img/s (baseline 709): **không giúp train**.
- Vì sao: inference nhanh hơn vì không còn PIL từng ảnh trên CPU; cả batch mất 256 / 5404 ≈ 47.4 ms, gần bằng p50. Train không tăng, trái dự đoán 900 img/s; mức chênh 679 so với 709 nằm trong nhiễu đã thấy (cùng code gốc: 709 và 841). Sau đó mình kiểm tra thấy `permute` NHWC → NCHW để lại tensor ở layout channels_last khi model vẫn fp32; đây là nghi vấn cho p50 tăng, được đo ở tag `nchw`.

## Tag: nchw

- Nút thắt mình thấy (ghi TRƯỚC khi sửa): p50 của `infer_step` tăng 24.69 → 45.57 ms sau `gpu-preprocess`. Tensor sau preprocess là channels_last (đã kiểm bằng `is_contiguous(memory_format=torch.channels_last)`), trong khi trọng số là fp32.
- Mình đổi gì, đoán kết quả ra sao: thêm `.contiguous()` để đưa ảnh về NCHW. Đoán p50 giảm về gần 25–30 ms, inference trên 8000 img/s, train tăng nhẹ.
- Số trước / sau (điền sau khi bench):
- Vì sao:
