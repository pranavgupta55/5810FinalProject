"""Fine-tune a Hugging Face `transformers` detection transformer (D-FINE, DEIMv2) on the single-class YOLO-format
dataset and evaluate it with the same metrics as train_det.py.

  python3 train_hf.py --data DIR --checkpoint dfine-nano-coco  --out runs/dfine-n
  python3 train_hf.py --data DIR --checkpoint deimv2-pico-coco --out runs/deimv2-pico

--checkpoint is a LOCAL directory (config.json, model.safetensors, preprocessor_config.json): jobs run offline.
Data loading, augmentation, metrics, EMA and the summary.json layout come from train_det.py, which must sit in the
same directory. Outputs in --out: results.csv (per epoch), summary.json, best.pt (state dict, best mAP50).
Overfit check: --fraction 0.006 --val-split train --val-fraction 0.006 --aug none --no-ema
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import platform
import random
import resource
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # never reach for the network: checkpoints are local directories
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_det import EMA, YoloDataset, autocast, collate, detection_metrics, latency_ms, pick_device  # noqa: E402

CLASS_NAME = "pfm1"
SCORE_THRESHOLD = 0.01
BACKBONE_PREFIXES = ("model.backbone.", "model.conv_encoder.")  # D-FINE, DEIMv2


# ---------------------------------------------------------------------------------------------------------- model
def load_model(checkpoint):
    """Model with a fresh 1-class head, plus the checkpoint's image processor (used for its config and for
    post-processing only; pixel normalisation is done on the device, see `preprocess`)."""
    import transformers
    from transformers import AutoConfig, AutoImageProcessor, AutoModelForObjectDetection

    assert Path(checkpoint).is_dir(), f"--checkpoint must be a local directory, got {checkpoint}"
    config = AutoConfig.from_pretrained(checkpoint, local_files_only=True)
    kw = dict(num_labels=1, id2label={0: CLASS_NAME}, label2id={CLASS_NAME: 0}, ignore_mismatched_sizes=True,
              local_files_only=True)
    # Position embeddings and anchors cached for one fixed evaluation size (DEIMv2 Pico ships eval_size 640x640)
    # would be wrong at any other --imgsz: compute them from the actual feature map instead.
    if getattr(config, "eval_size", None) is not None:
        kw["eval_size"] = None
    if getattr(config, "anchor_image_size", None) is not None:
        kw["anchor_image_size"] = None
    try:
        model = AutoModelForObjectDetection.from_pretrained(checkpoint, **kw)
    except (ValueError, KeyError):  # model type not registered with the Auto class: use the class named in config
        model = getattr(transformers, config.architectures[0]).from_pretrained(checkpoint, **kw)
    restore_shared_bbox_head(model, checkpoint)
    # The re-initialised class heads come back with bias 0 (every query scores 0.5); start them at ~1 % instead,
    # the usual focal-loss prior, as the original D-FINE / DEIM code does.
    for head in [model.model.enc_score_head, *model.model.decoder.class_embed]:
        nn.init.constant_(head.bias, -math.log(99))
    processor = AutoImageProcessor.from_pretrained(checkpoint, local_files_only=True)
    return model, processor


def restore_shared_bbox_head(model, checkpoint):
    """Work around a checkpoint / transformers mismatch (seen with DEIMv2 Pico on transformers 5.12): with
    config.share_bbox_head the decoder's box-refinement heads are one shared module, which transformers fills from
    the key `model.decoder.bbox_embed.0.*`, but the checkpoint stores the trained weights only under
    `model.decoder.bbox_embed.2.*`. from_pretrained then silently leaves the shared head at its zero
    initialisation (no missing-key warning), which wrecks the pretrained boxes. Copy the weights across by hand."""
    path = Path(checkpoint) / "model.safetensors"
    if not getattr(model.config, "share_bbox_head", False) or not path.exists():
        return
    from safetensors.torch import load_file

    prefix = "model.decoder.bbox_embed."
    stored = {k[len(prefix):]: v for k, v in load_file(str(path)).items() if k.startswith(prefix)}
    indices = sorted({int(k.split(".")[0]) for k in stored})
    if not indices or 0 in indices:
        return
    src = f"{indices[-1]}."
    head = model.model.decoder.bbox_embed[0]
    head.load_state_dict({k[len(src):]: v for k, v in stored.items() if k.startswith(src)}, strict=True)
    print(f"restored shared bbox head from checkpoint key {prefix}{indices[-1]}", flush=True)


def make_preprocess(processor, device):
    """uint8 (B, 3, H, W) -> float pixel_values exactly as the checkpoint's image processor would produce
    (rescale, then mean/std only if its config says so). Images are already resized by the dataset."""
    scale = float(processor.rescale_factor) if getattr(processor, "do_rescale", True) else 1.0
    do_norm = bool(getattr(processor, "do_normalize", False))
    mean = torch.tensor(processor.image_mean or [0, 0, 0], device=device).view(1, 3, 1, 1) if do_norm else None
    std = torch.tensor(processor.image_std or [1, 1, 1], device=device).view(1, 3, 1, 1) if do_norm else None

    def preprocess(imgs):
        x = imgs.float() * scale
        return (x - mean) / std if do_norm else x

    return preprocess


def to_labels(boxes_list, imgsz, device):
    """xyxy pixel boxes -> what the DETR-family losses expect: per image {"class_labels": long (n,),
    "boxes": float (n, 4) as centre-x, centre-y, width, height, normalised to 0..1}. Images without objects get
    empty tensors and stay in the batch."""
    labels = []
    for b in boxes_list:
        b = b.to(device).clamp(0, imgsz)
        wh = b[:, 2:] - b[:, :2]
        keep = (wh > 1e-3).all(1)
        b, wh = b[keep], wh[keep]
        cxcywh = torch.cat([(b[:, :2] + b[:, 2:]) / 2, wh], 1) / imgsz
        labels.append({"class_labels": torch.zeros(len(b), dtype=torch.long, device=device), "boxes": cxcywh})
    return labels


# ------------------------------------------------------------------------------------------------------- training
class NonFiniteLoss(RuntimeError):
    pass


@torch.no_grad()
def evaluate(model, processor, preprocess, loader, device, imgsz, amp):
    model.eval()
    preds, gts, loss_sum, n = [], [], 0.0, 0
    for imgs, boxes in loader:
        imgs = imgs.to(device, non_blocking=True)
        with autocast(device, amp):
            out = model(pixel_values=preprocess(imgs), labels=to_labels(boxes, imgsz, device))
        loss_sum += out.loss.item() * len(imgs)
        n += len(imgs)
        out.logits, out.pred_boxes = out.logits.float(), out.pred_boxes.float()
        res = processor.post_process_object_detection(out, threshold=SCORE_THRESHOLD,
                                                      target_sizes=[(imgsz, imgsz)] * len(imgs))
        preds += [(r["boxes"].cpu(), r["scores"].cpu()) for r in res]  # xyxy pixels at imgsz, like the targets
        gts += boxes
    return {"loss": loss_sum / n, **detection_metrics(preds, gts)}


def make_loaders(args, batch):
    train = YoloDataset(args.data, "train", args.imgsz, args.aug, args.fraction)
    val = YoloDataset(args.data, args.val_split, args.imgsz, "none", args.val_fraction)
    kw = dict(collate_fn=collate, num_workers=args.workers, pin_memory=torch.cuda.is_available())
    if args.workers:
        kw.update(persistent_workers=True, multiprocessing_context="spawn")
    return (torch.utils.data.DataLoader(train, batch_size=batch, shuffle=True, drop_last=True, **kw),
            torch.utils.data.DataLoader(val, batch_size=batch, shuffle=False, **kw))


def make_optimizer(args, model):
    groups = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        lr = args.backbone_lr if name.startswith(BACKBONE_PREFIXES) else args.lr
        wd = 0.0 if p.ndim <= 1 else args.weight_decay  # no decay on biases and norm weights
        groups.setdefault((lr, wd), []).append(p)
    return torch.optim.AdamW([{"params": ps, "lr": lr, "weight_decay": wd, "base_lr": lr}
                              for (lr, wd), ps in groups.items()])


def peak_mem_mb(device):
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated() / 2**20
    if device.type == "mps":
        return torch.mps.driver_allocated_memory() / 2**20
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / 2**20 if sys.platform == "darwin" else rss / 2**10


def train(args, batch):
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    device = pick_device(args.device)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    model, processor = load_model(args.checkpoint)
    model.to(device)
    preprocess = make_preprocess(processor, device)
    n_params = sum(p.numel() for p in model.parameters())
    train_loader, val_loader = make_loaders(args, batch)
    opt = make_optimizer(args, model)
    assert any(g["base_lr"] == args.backbone_lr for g in opt.param_groups), "no backbone parameters recognised"
    ema = EMA(model) if args.ema else None
    steps_per_epoch = len(train_loader)
    assert steps_per_epoch, "no training batches: fewer training images than --batch"
    total, warm = args.epochs * steps_per_epoch, args.warmup_epochs * steps_per_epoch
    short = Path(args.checkpoint).resolve().name
    print(f"model={short} class={type(model).__name__} params={n_params:,} device={device} batch={batch} "
          f"amp={args.amp} train={len(train_loader.dataset)} val={len(val_loader.dataset)} "
          f"steps/epoch={steps_per_epoch}", flush=True)

    rows, best, step, t_start = [], {"mAP50": -1.0}, 0, time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, loss_sum, seen = time.time(), 0.0, 0
        for imgs, boxes in train_loader:
            f = (step + 1) / warm if step < warm else 0.01 + 0.99 * 0.5 * (
                1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))
            for g in opt.param_groups:
                g["lr"] = g["base_lr"] * f
            imgs = imgs.to(device, non_blocking=True)
            with autocast(device, args.amp):
                loss = model(pixel_values=preprocess(imgs), labels=to_labels(boxes, args.imgsz, device)).loss
            if not torch.isfinite(loss):
                raise NonFiniteLoss(f"non-finite loss at epoch {epoch} step {step}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if args.clip:
                nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            opt.step()
            if ema:
                ema.update(model)
            loss_sum += loss.item() * len(imgs)
            seen += len(imgs)
            step += 1
        train_s = time.time() - t0
        t1 = time.time()
        val = evaluate(ema.ema if ema else model, processor, preprocess, val_loader, device, args.imgsz, args.amp)
        row = {"epoch": epoch, "train_loss": loss_sum / seen, "val_loss": val["loss"], "mAP50": val["mAP50"],
               "mAP50_95": val["mAP50_95"], "P": val["P"], "R": val["R"], "F1": val["F1"], "conf": val["conf"],
               "train_s": train_s, "val_s": time.time() - t1}
        rows.append(row)
        print(" ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)
        with open(out_dir / "results.csv", "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(row))
            wr.writeheader()
            wr.writerows(rows)
        if val["mAP50"] > best["mAP50"]:
            best = dict(row)
            torch.save((ema.ema if ema else model).state_dict(), out_dir / "best.pt")
        if args.time_limit_min and (time.time() - t_start) / 60 > args.time_limit_min:
            print(f"time limit of {args.time_limit_min} min reached after epoch {epoch}", flush=True)
            break

    final = ema.ema if ema else model
    print(f"peak_mem_mb={peak_mem_mb(device):.0f} s_per_train_image="
          f"{float(np.median([r['train_s'] for r in rows])) / (steps_per_epoch * batch):.4f}", flush=True)
    summary = {
        "name": args.name or out_dir.name, "model": short, "head": "detr", "params": n_params,
        "pretrained": True, "aug": args.aug, "imgsz": args.imgsz, "batch": batch,
        "epochs_run": len(rows), "best": best, "last": rows[-1], "total_min": (time.time() - t_start) / 60,
        "median_train_s_per_epoch": float(np.median([r["train_s"] for r in rows])),
        "latency_ms_batch1": latency_ms(final, device, args.imgsz, args.amp),
        "device": str(device), "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else platform.processor(),
        "torch": torch.__version__, "host": platform.node(), "args": vars(args),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print("best:", json.dumps(best), flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--checkpoint", required=True, help="local directory holding the pretrained model")
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4, help="lr of everything except the backbone")
    ap.add_argument("--backbone-lr", type=float, default=2e-5)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--warmup-epochs", type=float, default=2)
    ap.add_argument("--clip", type=float, default=0.1, help="gradient norm clip (0 = off)")
    ap.add_argument("--aug", choices=["none", "geo"], default="geo")
    ap.add_argument("--no-ema", dest="ema", action="store_false")
    ap.add_argument("--amp", dest="amp", action="store_true", help="mixed precision on CUDA (off by default)")
    ap.add_argument("--no-amp", dest="amp", action="store_false")
    ap.set_defaults(amp=False)
    ap.add_argument("--fraction", type=float, default=1.0, help="use the first fraction of the train split")
    ap.add_argument("--val-fraction", type=float, default=1.0)
    ap.add_argument("--val-split", default="val", help="split to evaluate on ('train' for an overfit check)")
    ap.add_argument("--workers", type=int, default=max(0, int(os.environ.get("OMP_NUM_THREADS", "4")) - 1))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--time-limit-min", type=float, default=0)
    args = ap.parse_args()
    torch.set_num_threads(1 if args.workers else max(1, int(os.environ.get("OMP_NUM_THREADS", "4"))))

    batch = args.batch
    while True:
        retry = ""
        try:
            train(args, batch)
            break
        except torch.OutOfMemoryError:
            if batch <= 1:
                raise
            batch //= 2
            retry = f"out of memory: restarting with batch {batch}"
        except NonFiniteLoss as e:
            if not args.amp:
                raise
            args.amp = False
            retry = f"{e} under mixed precision: restarting with AMP off"
        print(retry, flush=True)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
