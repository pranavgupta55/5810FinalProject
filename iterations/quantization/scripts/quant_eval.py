"""How much accuracy do the 5810 ViT detectors lose when quantized, and how much faster do they get?

For each checkpoint in weights/<tag>/best.pt (TinyViT-5M, ViT-tiny, PVTv2-b0, dense head, trained at 960 px on wide2):

  torch stage (simulated, M4 GPU / MPS; accuracy only):
    fp32       reference
    fp16       whole model in half precision
    w8         int8 weights (symmetric, per output channel), fp32 compute
    w4         int4 weights (symmetric, per output channel), fp32 compute
    w8a8       w8 + uint8 activations (asymmetric, per tensor, min/max calibrated) at every Conv / Linear input
  onnx stage (real kernels, ONNX Runtime on the CPU; accuracy + batch-1 latency + file size):
    ort-fp32       exported model
    ort-int8-dyn   dynamic quantization of MatMul weights (activations quantized on the fly; convs stay fp32)
    ort-int8-st    static QDQ quantization of every quantizable op, per-channel weights, min/max calibration

Calibration uses the first --calib train images (never val). Accuracy = vendor/train_det.detection_metrics on all
300 val images, the same metric code as the 5810 results. Results go to results/<tag>.json (variants already in the
file are skipped, so a rerun resumes).

  .venv/bin/python -u scripts/quant_eval.py --tags tinyvit-e60-c1 pvt-e60-c1 --stages torch onnx
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vendor"))
import train_det as td  # noqa: E402  (verbatim copy of 5810FinalProject/train_det.py)

DATA = Path.home() / "Desktop/PennAiR/IARCtesting/distillation/data/wide2-960-v1"  # read only
IMGSZ = 960
T0 = time.time()


def log(msg):
    m, s = divmod(int(time.time() - T0), 60)
    print(f"[{m}m{s:02d}s] {msg}", flush=True)


# ------------------------------------------------------------------------------------------------------- loading
def load_model(tag):
    arch = tag.split("-")[0]
    if arch == "vit":  # augreg ViT was fine-tuned with mean = std = 0.5 (train_det sets this only with --weights)
        td.MEAN = td.STD = (0.5, 0.5, 0.5)
    else:
        td.MEAN, td.STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    model = td.build_model(SimpleNamespace(model=arch, head="dense", weights="", imgsz=IMGSZ, drop_path=0.0))
    model.load_state_dict(torch.load(ROOT / "weights" / tag / "best.pt", map_location="cpu"))
    return model.eval()


def load_split(split, n=None):
    ds = td.YoloDataset(DATA, split, IMGSZ, "none")  # own loader: writes nothing next to the dataset
    idx = range(len(ds) if n is None else min(n, len(ds)))
    items = [ds[i] for i in idx]
    return torch.stack([im for im, _ in items]), [b for _, b in items]


# ------------------------------------------------------------------------------------------------ evaluation
@torch.no_grad()
def eval_torch(model, imgs, gts, device, dtype=torch.float32, batch=4):
    model = model.to(device=device, dtype=dtype)
    preds = []
    for i in range(0, len(imgs), batch):
        x = td.normalize(imgs[i:i + batch].to(device)).to(dtype)
        preds += td.dense_decode(model(x).float().cpu(), model.stride)
    return td.detection_metrics(preds, gts)


def eval_ort(sess, imgs, gts, stride=8, every=60):
    name = sess.get_inputs()[0].name
    preds = []
    for i in range(len(imgs)):
        x = td.normalize(imgs[i:i + 1]).numpy()
        preds += td.dense_decode(torch.from_numpy(sess.run(None, {name: x})[0]), stride)
        if (i + 1) % every == 0:
            log(f"    {i + 1}/{len(imgs)} images")
    return td.detection_metrics(preds, gts)


def ort_latency(path, threads, n=20):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    x = np.random.randn(1, 3, IMGSZ, IMGSZ).astype(np.float32)
    name = sess.get_inputs()[0].name
    for _ in range(3):
        sess.run(None, {name: x})
    t = time.time()
    for _ in range(n):
        sess.run(None, {name: x})
    return (time.time() - t) / n * 1000


# ---------------------------------------------------------------------------------------- simulated quantization
QUANT_TYPES = (nn.Conv2d, nn.Linear, nn.ConvTranspose2d)


@torch.no_grad()
def quantize_weights_(model, bits):
    qmax = 2 ** (bits - 1) - 1
    for m in model.modules():
        if isinstance(m, QUANT_TYPES):
            w = m.weight.data
            ch = 1 if isinstance(m, nn.ConvTranspose2d) else 0  # output-channel axis
            wt = w.transpose(0, ch)
            s = wt.abs().flatten(1).amax(1).clamp(min=1e-12) / qmax
            s = s.view(-1, *[1] * (w.dim() - 1))
            m.weight.data = ((wt / s).round().clamp(-qmax - 1, qmax) * s).transpose(0, ch).contiguous()
    return model


class ActQuant:
    """Forward pre-hooks on every Conv / Linear: record input min/max during calibration, then fake-quantize the
    input to uint8 (asymmetric, per tensor) - what a static int8 runtime does at each quantized op."""

    def __init__(self, model):
        self.ranges, self.calibrating = {}, True
        self.handles = [m.register_forward_pre_hook(self.hook(n)) for n, m in model.named_modules()
                        if isinstance(m, QUANT_TYPES)]

    def hook(self, name):
        def fn(_, args):
            x = args[0]
            if self.calibrating:
                lo, hi = x.min().item(), x.max().item()
                old = self.ranges.get(name, (lo, hi))
                self.ranges[name] = (min(lo, old[0]), max(hi, old[1]))
                return None
            lo, hi = self.ranges[name]
            lo, hi = min(lo, 0.0), max(hi, 0.0)
            s = max(hi - lo, 1e-12) / 255
            zp = round(-lo / s)
            return ((x / s).round() + zp).clamp(0, 255).sub(zp).mul(s), *args[1:]
        return fn


# ------------------------------------------------------------------------------------------------------- stages
def run_torch(tag, res, val, calib, device):
    imgs, gts = val
    for variant in ("fp32", "fp16", "w8", "w4", "w8a8"):
        if variant in res:
            continue
        t = time.time()
        model = load_model(tag)
        if variant == "fp16":
            m = eval_torch(model, imgs, gts, device, torch.float16)
        elif variant in ("w8", "w4"):
            m = eval_torch(quantize_weights_(model, int(variant[1])), imgs, gts, device)
        elif variant == "w8a8":
            model = quantize_weights_(model, 8).to(device)
            aq = ActQuant(model)
            with torch.no_grad():
                for i in range(0, len(calib), 4):
                    model(td.normalize(calib[i:i + 4].to(device)))
            aq.calibrating = False
            m = eval_torch(model, imgs, gts, device)
        else:
            m = eval_torch(model, imgs, gts, device)
        res[variant] = {**m, "device": str(device), "eval_s": time.time() - t}
        save(tag, res)
        log(f"  {tag} {variant}: mAP50 {m['mAP50']:.4f} mAP50-95 {m['mAP50_95']:.4f} ({time.time() - t:.0f}s)")


class CalibReader:
    def __init__(self, imgs):
        self.it = iter([{"input": td.normalize(imgs[i:i + 1]).numpy()} for i in range(len(imgs))])

    def get_next(self):
        return next(self.it, None)


def build_onnx(tag, calib):
    from onnxruntime.quantization import (CalibrationMethod, QuantFormat, QuantType, quantize_dynamic,
                                          quantize_static)
    from onnxruntime.quantization.shape_inference import quant_pre_process

    out = ROOT / "onnx" / tag
    out.mkdir(parents=True, exist_ok=True)
    paths = {k: out / f"{k}.onnx" for k in ("ort-fp32", "ort-int8-dyn", "ort-int8-st")}
    if not paths["ort-fp32"].exists():
        model = load_model(tag)
        x = torch.randn(1, 3, IMGSZ, IMGSZ)
        torch.onnx.export(model, (x,), str(paths["ort-fp32"]), input_names=["input"], output_names=["out"],
                          opset_version=18, dynamo=True, external_data=False)
        log(f"  exported {paths['ort-fp32'].name}")
    pre = out / "pre.onnx"
    if not pre.exists():
        quant_pre_process(str(paths["ort-fp32"]), str(pre), skip_symbolic_shape=True)
    if not paths["ort-int8-dyn"].exists():
        quantize_dynamic(str(pre), str(paths["ort-int8-dyn"]), weight_type=QuantType.QInt8,
                         op_types_to_quantize=["MatMul", "Gemm"])
        log("  built int8 dynamic")
    if not paths["ort-int8-st"].exists():
        quantize_static(str(pre), str(paths["ort-int8-st"]), CalibReader(calib), quant_format=QuantFormat.QDQ,
                        per_channel=True, activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                        calibrate_method=CalibrationMethod.MinMax)
        log("  built int8 static (QDQ)")
    return paths


def run_onnx(tag, res, val, calib, threads):
    import onnxruntime as ort

    paths = build_onnx(tag, calib)
    imgs, gts = val
    for variant, path in paths.items():
        if variant in res:
            continue
        t = time.time()
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        log(f"  {tag} {variant}: evaluating")
        m = eval_ort(sess, imgs, gts)
        del sess
        lat = ort_latency(path, threads)
        res[variant] = {**m, "latency_ms": lat, "latency_threads": threads,
                        "size_mb": path.stat().st_size / 1e6, "eval_s": time.time() - t}
        save(tag, res)
        log(f"  {tag} {variant}: mAP50 {m['mAP50']:.4f} mAP50-95 {m['mAP50_95']:.4f} "
            f"{lat:.0f} ms/img ({threads} threads) {res[variant]['size_mb']:.1f} MB ({time.time() - t:.0f}s)")


def save(tag, res):
    (ROOT / "results" / f"{tag}.json").write_text(json.dumps(res, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", default=[f"{a}-e60-{c}" for a in ("tinyvit", "vit", "pvt")
                                                  for c in ("c1", "c2")])
    ap.add_argument("--stages", nargs="+", choices=["torch", "onnx"], default=["torch", "onnx"])
    ap.add_argument("--n-val", type=int, default=None, help="limit val images (debug only)")
    ap.add_argument("--calib", type=int, default=32, help="train images used to calibrate activation ranges")
    ap.add_argument("--threads", type=int, default=4, help="ORT threads for the latency measurement")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = ap.parse_args()

    (ROOT / "results").mkdir(exist_ok=True)
    val = load_split("val", args.n_val)
    calib, _ = load_split("train", args.calib)
    log(f"loaded {len(val[0])} val + {len(calib)} calibration images")
    jobs = [(t, s) for s in args.stages for t in args.tags]  # all torch runs first: quick answers early
    for k, (tag, stage) in enumerate(jobs, 1):
        log(f"[{k}/{len(jobs)}] {tag} {stage}")
        f = ROOT / "results" / f"{tag}.json"
        res = json.loads(f.read_text()) if f.exists() else {}
        res["trained_best"] = json.loads((ROOT / "weights" / tag / "summary.json").read_text())["best"]
        if stage == "torch":
            run_torch(tag, res, val, calib, torch.device(args.device))
        else:
            run_onnx(tag, res, val, calib, args.threads)
    log("done")


if __name__ == "__main__":
    main()
