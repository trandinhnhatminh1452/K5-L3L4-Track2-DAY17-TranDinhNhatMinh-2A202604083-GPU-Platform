# LogiX-VN · phân loại ảnh kiện hàng (công ty hư cấu)

Số máy kiểm được nằm ở [design.yaml](design.yaml). Ký hiệu: **[đo]** từ lab này, **[giả định]** chưa đo.

## 1. Ứng dụng và tải

Trạm phân loại chụp kiện hàng, server trả lớp để cần gạt chia đúng cửa. Đường đi của một ảnh: camera → `ingest` (giải mã, kiểm tra) → hàng đợi → `classifier` (GPU) → `routing` (gộp 6 góc, hỏi WMS) → trạm.

- Hiện tại: pilot 1 dây chuyền, 30 ảnh/s [giả định].
- 100×: 100 dây chuyền × 5 kiện/s × 6 góc = **λ peak 3000 ảnh/s**; trung bình 1000 ảnh/s (peak/avg = 3) [giả định].
- SLO p95 200 ms: kiện cần quyết định trước khi tới cửa chia [giả định].
- Nếu giả định sai: λ gấp đôi (6000 ảnh/s) thì classifier cần ⌈6000 / (3900 × 0.6)⌉ = 3 pod, ingest cần 40 pod. Nếu chỉ có 1 góc camera (500 ảnh/s) thì 1 GPU đủ tải, pod thứ hai chỉ để dự phòng.

## 2. Nút thắt nằm ở đâu

| Tầng | Loại | Bằng chứng |
|---|---|---|
| ingest | CPU | S2 [đo]: Python thuần (W1) với threads chỉ 1.03×, processes 2.45× ở 8 worker, nên phải thêm process/pod chứ không thêm thread |
| classifier | GPU | S1 [đo]: 19,285 img/s khi batch 256 đầy; tiền xử lý trên CPU từng là nút thắt (inference 2276 → 5404 img/s khi đưa lên GPU) |
| routing | IO | S2 [đo]: gọi server 60 ms, threads 7.77×, async 7.45× với 8 đồng thời |

Với tải này **GPU không phải nút thắt về số lượng**: tầng cần nhiều pod nhất là ingest.

## 3. Sizing

`replicas = ⌈λ·share / (X·ρ)⌉`, `L = λW`.

| Tầng | λ (/s) | X mỗi pod | ρ | Pod peak | W | L |
|---|---:|---:|---:|---:|---:|---:|
| ingest | 3000 | 250 [giả định] | 0.6 | 20 | 8 ms | 24 |
| classifier | 3000 | 3900 [đo, suy ra] | 0.6 | 2 | 40 ms | 120 |
| routing | 500 | 266 [giả định + công thức] | 0.7 | 3 | 60 ms | 30 |

- X của classifier lấy 16 / 4.10 ms ≈ 3900 img/s (baseline fp32, batch 16), **không** lấy 19,285, vì khi chạy online batch không phải lúc nào cũng đầy và chưa tính mạng.
- X của routing = 16 lời gọi đồng thời / 60 ms; mức 16 đồng thời là giả định.
- W = 40 ms của classifier: chờ gom batch tối đa khoảng 20 ms, tính khoảng 11 ms (p50 batch 256 [đo] 10.9 ms), còn lại là hàng đợi [giả định].
- Headroom `λ·T_cold`: với T_cold [đo] 0.23 s là 3000 × 0.23 ≈ 700 ảnh. Pod thật nhiều khả năng mất khoảng 60 s [giả định], tức 180,000 ảnh dồn lại. Vì vậy classifier **không** chờ autoscale: luôn chạy sẵn 2 pod.

## 4. Kiến trúc

```mermaid
flowchart LR
  C[camera tại trạm] --> I[ingest · Deployment CPU · 7-20 pod]
  I --> Q[(hàng đợi)]
  Q --> G[classifier · Deployment GPU · 2 pod T4 · batch động]
  G --> R[routing · Deployment IO · 2-3 pod async]
  R --> W[(WMS)]
  R --> C
  G -. confidence thấp .-> M[làn thủ công]
```

Tín hiệu scale là **queue depth**, không dùng CPU. S2 [mô phỏng]: policy CPU để p95 chờ 162 s, policy hàng đợi 0 s, vì việc chờ IO chỉ dùng khoảng 15% CPU. Với ingest (CPU-bound) thì CPU có phản ánh tải, nhưng queue depth báo sớm hơn khi hàng bắt đầu dồn.

## 5. GPU

- 2 × T4, mỗi pod 1 GPU **dedicated**: SLO chặt, không muốn tenant khác làm p95 dao động.
- Cần 2 vì 3900 × 0.6 = 2340 < 3000, và mất 1 pod thì pod còn lại vẫn chịu được ở 77%.
- ResNet-18 khoảng 11 triệu tham số nên VRAM còn rất dư. Time-slicing hoặc MPS tiết kiệm được GPU nhưng cô lập lỗi kém hơn; T4 không hỗ trợ MIG.
- Việc train lại ban đêm (S1 [đo] 2979 img/s) dùng GPU riêng qua Kueue, quota trong [kueue.yaml](manifests/kueue.yaml), không đụng 2 GPU phục vụ.

## 6. Manifest

- [classifier.yaml](manifests/classifier.yaml): Deployment, Service, PodDisruptionBudget. `/ready` chỉ trả 200 sau khi load model và chạy warm-up.
- [ingest.yaml](manifests/ingest.yaml): Deployment và KEDA ScaledObject theo queue depth.
- [kueue.yaml](manifests/kueue.yaml): quota GPU cho việc train.

Image và địa chỉ trong manifest là tên minh họa, chưa triển khai thật.

## 7. Khi nó hỏng

| Tình huống | Phát hiện | Phản ứng |
|---|---|---|
| Camera bẩn, đổi ánh sáng | confidence và phân bố lớp theo camera lệch | rẽ làn thủ công, báo lau camera |
| Dồn tải đầu ca | tuổi ảnh cũ nhất > 100 ms | scale theo hàng đợi, nâng sàn theo lịch trước ca |
| Mất 1 pod GPU / rollout | pod Ready < 2, p95 tăng | pod còn lại chịu 77%, PDB, maxUnavailable 0 |
| WMS chậm | p95 lời gọi WMS | timeout, cache bảng tuyến, ghi lại theo parcel_id |

## 8. Chi phí

Giá đều là [giả định]: T4 0.35 USD/giờ, CPU 0.04 USD mỗi vCPU-giờ, mỗi pod ingest/routing 1 vCPU.

- GPU: 2 × 24 = 48 GPU-giờ/ngày (mức tối thiểu và peak như nhau) = 16.8 USD.
- CPU: trung bình khoảng 7 ingest + 2 routing = 9 vCPU × 24 × 0.04 = 8.6 USD.
- Ảnh mỗi ngày: 1000 × 86,400 = 86.4 triệu.
- **Chi phí mỗi 1000 ảnh: (16.8 + 8.6) / 86,400 ≈ 0.00029 USD.**

**Phương án rẻ hơn: 1 T4.** Tiết kiệm 8.4 USD/ngày (khoảng 33% tổng chi phí). Một T4 chịu được 3000 ảnh/s ở 77% theo X = 3900, nhưng khi pod chết thì dừng phân loại suốt cold start (khoảng 60 s × 3000 = 180,000 ảnh ở peak). **Hòa vốn:** nếu thiệt hại do sự cố, tính bình quân mỗi ngày, lớn hơn 8.4 USD thì giữ 2 GPU. Dây chuyền phải chia tay khi mất model, nên chọn 2.
