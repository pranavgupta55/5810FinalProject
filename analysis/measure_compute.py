"""Measure inference cost of every midterm model on THIS machine, one image at 960x960, model forward pass only
(no image decoding, no box post-processing), so the numbers are comparable across models.

  .venv/bin/python analysis/measure_compute.py custom      # our models + DEIMv2 / D-FINE   -> compute_custom.json
  <ultralytics venv>/python analysis/measure_compute.py yolo   # YOLO11n / YOLO12n          -> compute_yolo.json
Records: parameters, GFLOPs (torch's FlopCounterMode: counts convolutions, linear layers and matrix products; fused
attention kernels may be under-counted), and median latency in ms on the CPU and on the Apple GPU (MPS).
"""
import json, sys, time, argparse
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "5810FinalProject"))


def latency(fn, x, device, n):
    def sync():
        if device == "mps":
            torch.mps.synchronize()
    with torch.no_grad():
        for _ in range(3):
            fn(x)
        sync()
        ts = []
        for _ in range(n):
            t = time.perf_counter(); fn(x); sync(); ts.append(time.perf_counter() - t)
    ts.sort()
    return ts[len(ts) // 2] * 1000


def measure(name, model, fn_of):
    model.eval()
    row = {"name": name, "params_M": sum(p.numel() for p in model.parameters()) / 1e6}
    x = torch.randn(1, 3, 960, 960)
    try:
        from torch.utils.flop_counter import FlopCounterMode
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            fn_of(model)(x)
        row["gflops"] = fc.get_total_flops() / 1e9
    except Exception as e:
        row["gflops"] = None; row["gflops_error"] = str(e)[:120]
    row["cpu_ms"] = latency(fn_of(model), x, "cpu", 12)
    try:
        m = model.to("mps"); xm = x.to("mps")
        row["mps_ms"] = latency(fn_of(m), xm, "mps", 25)
    except Exception as e:
        row["mps_ms"] = None; row["mps_error"] = str(e)[:120]
    model.to("cpu")
    print(json.dumps(row), flush=True)
    return row


def custom():
    import train_det as T
    from transformers import AutoModelForObjectDetection
    rows = []
    for name, model, head in [("Grid CNN, original head", "gridcnn", "yolov1"), ("Grid CNN, dense head", "gridcnn", "dense"),
                              ("Plain ViT-tiny", "vit", "dense"), ("TinyViT-5M", "tinyvit", "dense"), ("PVTv2-b0", "pvt", "dense")]:
        a = argparse.Namespace(model=model, head=head, weights="", imgsz=960, drop_path=0.0)
        rows.append(measure(name, T.build_model(a), lambda m: m))
    for name, d in [("DEIMv2 Pico", "deimv2-pico-coco"), ("D-FINE-N", "dfine-nano-coco")]:
        m = AutoModelForObjectDetection.from_pretrained(str(ROOT / "ospool/weights" / d))
        rows.append(measure(name, m, lambda mm: (lambda x: mm(pixel_values=x))))
    return rows


def yolo():
    from ultralytics import YOLO
    rows = []
    for name, w in [("YOLO11n", ROOT / "external/OSPoolTesting/jobs/distill-init-v1/results/outputs_ie-coco-stock-n-960-e100-c1/teacher-n-960/weights/best.pt"),
                    ("YOLO12n", ROOT / "results/weights/yolo12n-c2-best.pt")]:
        rows.append(measure(name, YOLO(str(w)).model.float(), lambda m: m))
    return rows


if __name__ == "__main__":
    which = sys.argv[1]
    torch.set_num_threads(4)
    rows = custom() if which == "custom" else yolo()
    info = {"device": "Apple M4, 16 GB", "torch": torch.__version__, "cpu_threads": 4, "input": "1x3x960x960", "rows": rows}
    (Path(__file__).resolve().parent / f"compute_{which}.json").write_text(json.dumps(info, indent=2))
