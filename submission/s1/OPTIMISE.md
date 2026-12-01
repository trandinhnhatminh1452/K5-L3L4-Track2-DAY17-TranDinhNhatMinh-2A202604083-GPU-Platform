# S1 · OPTIMISE

## Số đo baseline (Kaggle Tesla T4, batch 16, num_workers 0)

- Train: 708.7 img/s · epoch 14.11 s · loss đuôi 1.923
- Inference: 1666.9 img/s · p50 4.10 ms · p95 4.42 ms · cold 0.181 s · agreement 1.000
- Profile train, trung vị mỗi step: chờ dữ liệu 6.24 ms · chuyển + tính 16.64 ms
- Nguồn: results/s1/bench_baseline.json, results/s1/profile_baseline_summary.json

## Tag: infer-batch

- Nút thắt mình thấy (ghi TRƯỚC khi sửa): mỗi batch 16 ảnh mất khoảng 9.6 ms end-to-end (16 / 1666.9 img/s), trong đó `infer_step` chỉ chiếm 4.10 ms (p50), tức khoảng 3900 img/s. Khoảng 5.5 ms còn lại nằm ngoài model: PIL resize và normalize trên CPU với num_workers 0, cộng chuyển dữ liệu lên GPU. Batch 16 cũng rất nhỏ so với T4: đầu vào fp32 chỉ khoảng 0.75 MiB trên 15360 MiB.
- Mình đổi gì, đoán kết quả ra sao: chỉ đổi `INFER_BATCH` 16 → 256. Đoán throughput tăng vì GPU xử lý song song nhiều ảnh hơn, nhưng không vượt khoảng 2900 img/s nếu phần ngoài model vẫn tốn khoảng 0.34 ms mỗi ảnh. p95 mỗi batch sẽ cao hơn 4.42 ms vì mỗi batch có nhiều ảnh hơn.
- Số trước / sau (điền sau khi bench):
- Vì sao:
