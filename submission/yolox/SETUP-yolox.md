# Bonus · YOLOX-tiny

Chạy trên Kaggle, Tesla T4. Code: [run_yolox.py](run_yolox.py). Số đo: [yolox_results.json](yolox_results.json). Ảnh kết quả: [dog_det.jpg](dog_det.jpg).

## 1. Nguồn và phiên bản

- Source: [Megvii-BaseDetection/YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) tag `0.3.0` (Apache-2.0).
- Weights: release `0.1.1rc0`, `yolox_tiny.pth`, SHA-256 `9de513de589ac98bb92d3bca53b5af7b9acfa9b0bacb831f7999d0f7afaee8f0`.
- Ảnh: `assets/dog.jpg` trong source tag `0.3.0`; mọi lượt dùng cùng ảnh, input 416×416.
- Môi trường: Python 3.13.16, PyTorch 2.11.0+cu130, CUDA 13.0, OpenCV 4.14.0, onnx 1.23.2, onnxruntime-gpu 1.32.0.

## 2. Lệnh chạy lại

Trong notebook Kaggle đã bật GPU và Internet, repo bài lab clone ở `/kaggle/working/lab17`:

```bash
cd /kaggle/working
git clone --depth 1 --branch 0.3.0 https://github.com/Megvii-BaseDetection/YOLOX yolox_src
mkdir -p yolox_weights
wget -O yolox_weights/yolox_tiny.pth https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_tiny.pth
pip install loguru thop onnxruntime-gpu
cp lab17/submission/yolox/run_yolox.py .
python run_yolox.py yolox_src yolox_weights/yolox_tiny.pth yolox_src/assets/dog.jpg yolox_out
```

Không cài `requirements.txt` và không `pip install -e .`: script thêm thư mục source vào `sys.path`, đủ cho inference.

## 3. Lỗi gặp thật và cách sửa

| # | Lỗi | Nguyên nhân | Cách sửa |
|---|---|---|---|
| 1 | `ModuleNotFoundError: No module named 'loguru'` (import) | `yolox.utils` import logger | `pip install loguru` |
| 2 | `ModuleNotFoundError: No module named 'thop'` (import) | `yolox.utils.model_utils` import `thop` | `pip install thop` |
| 3 | `ModuleNotFoundError: No module named 'onnxruntime'` (lúc export) | Image Kaggle chưa có ONNX Runtime | `pip install onnxruntime-gpu` |
| 4 | `RuntimeError: Input type (torch.cuda.FloatTensor) and weight type (torch.cuda.HalfTensor) should be the same` (lúc export) | Lỗi trong script: `exp.get_model()` giữ lại model cũ, đã bị `half()` ở lượt trước | Gán `exp.model = None` trước mỗi lần tạo |

Lỗi 4 không làm sai số đo benchmark: các lượt chạy theo thứ tự fp32 → fp16 → fp16 + channels_last, nên không lượt nào bị chuyển kiểu sớm. Số trong file JSON là của lần chạy sau khi sửa.

## 4. Baseline và tối ưu

Cách đo: 10 lượt warm-up, 40 lượt đo, `torch.cuda.synchronize()` trước khi đọc đồng hồ, lấy median từng đoạn. Mỗi lượt thêm một thay đổi. Thời gian tính bằng ms **mỗi batch**.

| Lượt | Batch | Tiền xử lý (CPU) | Truyền | Model | NMS | Tổng | img/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline fp32 | 1 | 5.9 | 0.7 | 9.6 | 0.9 | 17.2 | 58.2 |
| batch16 | 16 | 99.1 | 6.8 | 43.1 | 10.4 | 160.8 | 99.5 |
| batch16-fp16 | 16 | 123.0 | 9.0 | 44.3 | 10.8 | 187.0 | 85.5 |
| batch16-fp16-cl | 16 | 95.2 | 7.2 | 30.3 | 11.0 | 144.6 | 110.7 |

- **Batch 16:** 1.71× nhờ model chạy song song (9.6 ms/ảnh còn 2.7 ms/ảnh).
- **fp16 một mình không giúp:** thời gian model 43.1 → 44.3 ms. Tổng chậm hơn chủ yếu do tiền xử lý CPU dao động (99 → 123 ms), không phải do fp16.
- **channels_last cùng fp16:** model 44.3 → 30.3 ms (nhanh 1.46×). Tốt nhất đạt 110.7 img/s, 1.90× baseline.
- **Nút thắt: tiền xử lý trên CPU**, 95.2 / 144.6 ms (66%) ở lượt tốt nhất: đọc, giải mã và letterbox từng ảnh trong một luồng. Nếu bỏ được hoàn toàn phần này thì trần khoảng 16 / 49.3 ms ≈ 320 img/s (ước lượng, chưa làm).
- **NMS** khoảng 11 ms mỗi batch 16 (8%). Ở đây `postprocess` của YOLOX chạy trên tensor nằm ở GPU, lặp từng ảnh trong Python.
- **Kết quả phát hiện** giữ nguyên 5 đối tượng ở mọi lượt (bicycle 0.89, car 0.70, cat 0.56, dog 0.54, truck 0.51); điểm số lệch tối đa 0.002 khi dùng fp16. `cat` trùng khung với `dog` và `car` trùng khung với `truck` vì NMS chạy riêng từng lớp.

## 5. Export ONNX

| | PyTorch | ONNX Runtime GPU |
|---|---:|---:|
| Thời gian (fp32, batch 1, gồm copy CPU ↔ GPU) | 9.98 ms | 6.81 ms |

- Provider đang dùng: `CUDAExecutionProvider` (dự phòng CPU). File ONNX 20.4 MB, opset 17, đã qua `onnx.checker`.
- Độ lệch output thô so với PyTorch trên cùng input: lớn nhất 0.0029, trung bình 2.3e-6.
- ONNX Runtime nhanh hơn khoảng 1.47× cho riêng model. Chưa đo cả pipeline qua ONNX và chưa thử TensorRT.

Không commit weights, source YOLOX hay file `.onnx`.
