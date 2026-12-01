"""Bonus: YOLOX-tiny inference, tuning and ONNX export.

Usage: python run_yolox.py YOLOX_SRC WEIGHTS IMAGE OUTDIR
"""
import hashlib
import json
import platform
import statistics
import sys
import time
import traceback
from pathlib import Path

src, weights, image, out_dir = sys.argv[1], sys.argv[2], sys.argv[3], Path(sys.argv[4])
sys.path.append(src)  # use the source tree directly; no `pip install -e .`

import cv2
import numpy as np
import torch
from yolox.data.data_augment import preproc
from yolox.data.datasets import COCO_CLASSES
from yolox.exp import get_exp
from yolox.utils import postprocess

DEVICE = torch.device("cuda")
CONF, NMS = 0.25, 0.45
exp = get_exp(f"{src}/exps/default/yolox_tiny.py", None)
SIZE = exp.test_size  # (416, 416)


def build():
    exp.model = None  # get_model() caches the module, so a previous half() would stick
    model = exp.get_model()
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True)["model"])
    return model.to(DEVICE).eval()


def load_batch(n):
    """Decode + letterbox on the CPU, as the YOLOX demo does."""
    return torch.from_numpy(np.stack([preproc(cv2.imread(image), SIZE)[0] for _ in range(n)]))


def now():
    torch.cuda.synchronize()
    return time.perf_counter()


@torch.no_grad()
def bench(batch, half, channels_last, warmup=10, iters=40):
    model = build()
    if half:
        model = model.half()
    if channels_last:
        model = model.to(memory_format=torch.channels_last)
    rows = []
    for i in range(warmup + iters):
        t0 = time.perf_counter()
        x = load_batch(batch)
        t1 = time.perf_counter()
        x = x.to(DEVICE)
        if half:
            x = x.half()
        if channels_last:
            x = x.contiguous(memory_format=torch.channels_last)
        t2 = now()
        y = model(x)
        t3 = now()
        dets = postprocess(y.float(), exp.num_classes, CONF, NMS)
        t4 = now()
        if i >= warmup:
            rows.append((t1 - t0, t2 - t1, t3 - t2, t4 - t3, t4 - t0))
    pre, copy, run, nms, total = (statistics.median(c) * 1000 for c in zip(*rows))
    det = dets[0]
    found = [] if det is None else sorted(
        (COCO_CLASSES[int(d[6])], round(float(d[4] * d[5]), 3)) for d in det)
    return {"batch": batch, "fp16": half, "channels_last": channels_last,
            "preprocess_ms": pre, "transfer_ms": copy, "model_ms": run, "nms_ms": nms,
            "total_ms": total, "img_s": batch / total * 1000, "detections": found}, det


def draw(det):
    img = cv2.imread(image)
    ratio = min(SIZE[0] / img.shape[0], SIZE[1] / img.shape[1])
    for d in det.cpu().numpy():
        x0, y0, x1, y1 = (d[:4] / ratio).astype(int)
        cv2.rectangle(img, (x0, y0), (x1, y1), (0, 255, 0), 2)
        cv2.putText(img, f"{COCO_CLASSES[int(d[6])]} {d[4] * d[5]:.2f}", (x0, max(15, y0 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    cv2.imwrite(str(out_dir / "dog_det.jpg"), img)


@torch.no_grad()
def export_onnx():
    import onnx
    import onnxruntime as ort

    model = build()
    x = load_batch(1)
    path = out_dir / "yolox_tiny.onnx"
    torch.onnx.export(model, x.to(DEVICE), str(path), input_names=["images"], output_names=["output"],
                      opset_version=17, dynamo=False)
    onnx.checker.check_model(str(path))
    if hasattr(ort, "preload_dlls"):
        ort.preload_dlls()
    session = ort.InferenceSession(str(path), providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    feed = {"images": x.numpy()}
    ort_out = session.run(None, feed)[0]
    torch_out = model(x.to(DEVICE)).cpu().numpy()
    diff = np.abs(ort_out - torch_out)

    def median_ms(fn):
        for _ in range(10):
            fn()
        times = []
        for _ in range(40):
            t0 = now()
            fn()
            times.append(now() - t0)
        return statistics.median(times) * 1000

    return {"onnx": onnx.__version__, "onnxruntime": ort.__version__, "providers": session.get_providers(),
            "size_mb": path.stat().st_size / 1e6, "max_abs_diff": float(diff.max()),
            "mean_abs_diff": float(diff.mean()),
            # both include host <-> device copies, fp32, batch 1, model only
            "ort_ms": median_ms(lambda: session.run(None, feed)),
            "torch_ms": median_ms(lambda: model(x.to(DEVICE)).cpu())}


out_dir.mkdir(parents=True, exist_ok=True)
result = {"yolox_tag": "0.3.0", "weights_release": "0.1.1rc0",
          "weights_sha256": hashlib.sha256(Path(weights).read_bytes()).hexdigest(),
          "python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
          "opencv": cv2.__version__, "gpu": torch.cuda.get_device_name(0), "test_size": list(SIZE),
          "time": time.time(), "runs": {}}
# one change per step
for tag, args in [("baseline", (1, False, False)), ("batch16", (16, False, False)),
                  ("batch16-fp16", (16, True, False)), ("batch16-fp16-cl", (16, True, True))]:
    result["runs"][tag], det = bench(*args)
    r = result["runs"][tag]
    print(f"{tag:16s} {r['img_s']:7.1f} img/s | pre {r['preprocess_ms']:.1f} copy {r['transfer_ms']:.1f} "
          f"model {r['model_ms']:.1f} nms {r['nms_ms']:.1f} total {r['total_ms']:.1f} ms | {r['detections']}")
    if tag == "baseline" and det is not None:
        draw(det)
try:
    result["onnx_export"] = export_onnx()
except Exception:
    result["onnx_export"] = {"error": traceback.format_exc(limit=3)}
print("onnx:", json.dumps(result["onnx_export"], indent=1))
(out_dir / "yolox_results.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
print("saved", out_dir / "yolox_results.json")
