# Báo cáo cá nhân · Lab 17


## 1. Thông tin học viên

- Họ và tên: Trần Đình Nhật Minh
- MSSV: 2A202604083
- Lớp:
- Email:trandinhnhatminh1112@gmail.com
- Link repo bài nộp:https://github.com/trandinhnhatminh1452/K5-L3L4-Track2-DAY17-TranDinhNhatMinh-2A202604083-GPU-Platform
- Ngày học Day17 theo lịch lớp:1/12/2026
- Môi trường S1 và laptop S2: Kaggle, Tesla T4, driver 580.178.04, torch 2.11.0+cu130, Python 3.13.16, Windows 11, Python 3.13.5, 20 CPU
- Nguồn S1: số đo GPU trên Kaggle (Tesla T4), không dùng fixture. Lý do: laptop không có GPU CUDA (PyTorch bản CPU). Bằng chứng: [env.json](../../results/env.json), [bench_baseline.json](../../results/s1/bench_baseline.json).

## 2. Tóm tắt cách làm

Đo baseline và profile pipeline ResNet-18 trên T4, sửa từng nút thắt và đo lại. Sau đó đo ba cách chạy song song trên laptop, sửa lỗi chia dữ liệu, viết policy scale theo hàng đợi, rồi dùng các số đó để thiết kế scale cho ứng dụng phân loại ảnh kiện hàng. Đã làm CP1–CP5 và bonus YOLOX.

Giới hạn bằng chứng: mỗi cấu hình chỉ đo một lần, nhiễu train có thể đến khoảng 19%; autoscale chỉ chạy mô phỏng (không `--live`); tải, giá và tốc độ tầng CPU trong S3 là giả định.

## 3. Kết quả và bằng chứng

### S1 — GPU

[STACK.md](../../submission/s1/STACK.md) · [OPTIMISE.md](../../submission/s1/OPTIMISE.md) · [s1.json](../../results/s1.json) · [profile baseline](../../results/s1/profile_baseline_summary.json)

| Tag | Train img/s | Infer img/s | Raw |
|---|---:|---:|---|
| baseline | 709 | 1667 | [json](../../results/s1/bench_baseline.json) |
| infer-batch | 659 | 2276 | [json](../../results/s1/bench_infer-batch.json) |
| gpu-preprocess | 679 | 5404 | [json](../../results/s1/bench_gpu-preprocess.json) |
| nchw | 1057 | 7551 | [json](../../results/s1/bench_nchw.json) |
| amp | 1006 | 18506 | [json](../../results/s1/bench_amp.json) |
| train-batch (export) | 2979 | 19285 | [json](../../results/s1/bench_train-batch.json) |

`change-me` ([json](../../results/s1/bench_change-me.json)) là lần chạy lại code gốc, không phải lượt tối ưu. Thay đổi không giúp train: AMP (1057 → 1006 img/s) và đưa tiền xử lý lên GPU (709 baseline so với 679).

### S2 — Cụm worker

[predictions.yaml](../../submission/s2/predictions.yaml) (commit `c8c306e`, trước matrix) · [FINDINGS.md](../../submission/s2/FINDINGS.md) · [s2.json](../../results/s2.json) · [matrix](../../results/s2/matrix.json) · [scaling](../../results/s2/scale_w1_processes.json) · [shard](../../results/s2/shard.json) · [autoscale CPU](../../results/s2/autoscale_cpu_sim.json) · [autoscale queue](../../results/s2/autoscale_queue_sim.json)

`s2 spawn` chạy được; matrix 12/12 ô; Amdahl `s ≈ 0.15`; shard 0 trùng, 0 mất, lệch 1.03×; p95 chờ CPU 162 s, queue 0 s.

### S3 — Thiết kế scale

Ứng dụng: phân loại ảnh kiện hàng LogiX-VN. [design.yaml](../../submission/s3/design.yaml) · [DESIGN.md](../../submission/s3/DESIGN.md) (tám câu hỏi theo mục 1–8) · [classifier.yaml](../../submission/s3/manifests/classifier.yaml) · [ingest.yaml](../../submission/s3/manifests/ingest.yaml) · [kueue.yaml](../../submission/s3/manifests/kueue.yaml)

### Bonus — YOLOX-tiny

[SETUP-yolox.md](../../submission/yolox/SETUP-yolox.md) · [run_yolox.py](../../submission/yolox/run_yolox.py) · [yolox_results.json](../../submission/yolox/yolox_results.json). Baseline 58.2 img/s, tốt nhất 110.7 img/s (batch 16, fp16, channels_last); export ONNX Runtime GPU 6.81 ms so với PyTorch 9.98 ms, lệch output tối đa 0.0029.

## 4. Quyết định kỹ thuật

- **Giữ NCHW khi chạy fp32** (`7d97acd`): sau `permute` tensor ở channels_last; thêm `.contiguous()` đưa inference từ 5404 lên 7551 img/s.
- **Tăng batch train 16 → 64** (`4e962a6`): train 1006 → 2979 img/s, loss đuôi 1.855 → 1.676.
- **Scale theo hàng đợi** (`9b03970`): việc IO chỉ dùng khoảng 15% CPU nên policy CPU không scale.
- **Con số bảo vệ trong vấn đáp: X = 3900 img/s mỗi pod classifier.** Tính từ baseline: 16 ảnh / 4.10 ms (p50, [đo] trên T4). Đơn vị ảnh/giây. Dùng nó thay cho 19,285 vì batch online không luôn đầy. Nếu λ tăng từ 3000 lên 6000 ảnh/s với ρ = 0.6 thì số pod đi từ 2 lên 3.

## 5. Khó khăn và cách xử lý

| Dấu hiệu | Xử lý | Kiểm lại |
|---|---|---|
| `files.download` báo `download is not defined` trên Kaggle | Nén `results/` rồi tải ở tab Output | Đủ file trong repo |
| `run.py status` bị `UnicodeEncodeError` (console cp1258) | Đặt `PYTHONUTF8=1` | `status` chạy được |
| p50 inference tăng 24.69 → 45.57 ms sau khi đưa tiền xử lý lên GPU | Kiểm layout tensor, thêm `.contiguous()` | p50 31.13 ms |
| AMP không làm train nhanh hơn | Giữ AMP cho inference, tăng batch train | 2979 img/s |
| `run_processes` lỗi dưới `spawn` | Truyền thẳng hàm picklable thay cho lambda; thêm guard `__main__` | 12/12 ô |

## 6. Tự đánh giá

| Checkpoint | Kết quả tự kiểm |
|---|---|
| CP1 | `env.json`, `local.json`, `student.txt` đủ |
| CP2 | Phần script S1 đạt 25/25 (ước tính) |
| CP3, CP4 | Phần script S2 đạt 30/30 (ước tính) |
| CP5 | `s3 check` 22/22 |

Đây là điểm script ước tính; ngưỡng GPU chưa hiệu chuẩn, điểm TA chưa chấm. Chưa đạt hoặc còn hạn chế: bonus chưa thử TensorRT; CP3–CP5, bonus được commit sau 23:59 ngày 1/12/2026.

**Dùng AI.** Công cụ: Claude Code. Theo mentor, AI được phép viết các tài liệu này, dù `RULES.md` trong repo ghi khác. AI đã: giải thích yêu cầu lab; viết code trong `pipeline.py`, `executors.py`, `demo_spawn.py`, `shard.py`, `policy.py`, `run_yolox.py`; viết `SETUP-yolox.md`, dự đoán, `STACK.md`, `OPTIMISE.md`, `FINDINGS.md`, `DESIGN.md`, `design.yaml`, manifest và mục 2–7 báo cáo này; chạy các lệnh đo (trên Kaggle qua trình duyệt và trên laptop); commit và push một phần. Số đo đều do lệnh của lab sinh ra, không sửa tay.

## 7. Tài liệu tham khảo

Tài liệu trong repo đề bài (`README.md`, `CHECKPOINTS.md`, `docs/`). Không tra nguồn ngoài repo; phần giải thích lỗi CUDA trong `STACK.md` lấy từ trợ lý AI, chưa đối chiếu với tài liệu chính thức.
