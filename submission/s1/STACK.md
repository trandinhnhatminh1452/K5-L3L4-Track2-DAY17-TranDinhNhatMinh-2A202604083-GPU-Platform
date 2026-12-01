# S1 · STACK

Máy đo S1: notebook Kaggle. Số liệu lấy từ [results/env.json](../../results/env.json).

```text
GPU        Tesla T4, 15360 MiB, compute capability 7.5 (sm_75)
  │
Driver     NVIDIA 580.178.04 (nvidia-smi báo hỗ trợ đến CUDA 13.0)
  │
CUDA       runtime 13.0, đi kèm bản build PyTorch cu130
  │
cuDNN      92700
  │
Framework  PyTorch 2.11.0+cu130, Python 3.13.16, Linux x86_64
  │
Code       lab/s1/pipeline.py (ResNet-18)
```

## 1. Wheel PyTorch build cho CUDA mới hơn mức driver hỗ trợ sẽ báo lỗi gì, lỗi ở tầng nào?

Lỗi nằm giữa tầng **driver** và **CUDA runtime**: driver quá cũ so với runtime trong wheel. CUDA báo `cudaErrorInsufficientDriver` ("CUDA driver version is insufficient for CUDA runtime version"). Trong PyTorch thường thấy `torch.cuda.is_available()` trả về `False` kèm cảnh báo "The NVIDIA driver on your system is too old", và lệnh đưa tensor lên GPU sẽ lỗi. Cách sửa là nâng driver hoặc cài wheel build cho CUDA cũ hơn.

Ngoại lệ: trong cùng một phiên bản CUDA major, runtime mới hơn một chút vẫn có thể chạy nhờ minor version compatibility.

## 2. Image chỉ build cho `sm_90` chạy trên GPU này sẽ ra sao?

T4 là `sm_75`. Mã máy build cho `sm_90` không chạy được trên kiến trúc cũ hơn. GPU vẫn được nhận diện, nhưng khi gọi kernel đầu tiên sẽ lỗi `CUDA error: no kernel image is available for execution on the device`. Lỗi ở tầng **mã kernel đã biên dịch so với phần cứng**, không phải ở driver. PTX cũng không cứu được vì chỉ JIT lên GPU mới hơn, không xuống GPU cũ hơn. Cách sửa là build image có `sm_75`.
