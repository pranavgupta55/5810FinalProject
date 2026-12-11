"""Train and evaluate one custom single-class detector on a YOLO-format dataset (images/{train,val}, labels/{train,val}).

  python3 train_det.py --data DIR --model gridcnn --head yolov1 --epochs 30 --out runs/gridcnn-yolov1   # baseline
  python3 train_det.py --data DIR --model gridcnn --head dense  --epochs 60 --out runs/gridcnn-dense
  python3 train_det.py --data DIR --model tinyvit --weights tiny_vit_5m.safetensors --epochs 60 --out runs/tinyvit

Models (--model): gridcnn (5-conv CNN, random init), tinyvit (TinyViT-5M, conv + windowed attention),
vit (plain ViT-tiny/16 with windowed attention and a few global blocks, ViTDet style), pvt (PVTv2-b0).
Heads (--head):
  yolov1  the original baseline: one objectness + one box per stride-16 cell, only the cell holding the box centre
          is positive, squared-error box loss.
  dense   anchor-free head on a stride-8 map: every cell near a box centre (up to 3x3) is positive and predicts the
          distances to the four box edges; focal loss on objectness, GIoU + L1 on boxes.
Outputs in --out: results.csv (per epoch), summary.json (best metrics, params, timings), best.pt.
Single file on purpose: OSPool jobs receive inputs flattened into one directory.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
TIMM_NAMES = {"tinyvit": "tiny_vit_5m_224", "vit": "vit_tiny_patch16_224", "pvt": "pvt_v2_b0"}


# ----------------------------------------------------------------------------------------------------------- data
class YoloDataset(torch.utils.data.Dataset):
    """Returns (uint8 image CHW, boxes (n, 4) as x1, y1, x2, y2 in pixels of the resized image)."""

    def __init__(self, root, split, imgsz, aug="none", fraction=1.0):
        self.img_dir = Path(root) / "images" / split
        self.lbl_dir = Path(root) / "labels" / split
        names = sorted(p.name for p in self.img_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        assert names, f"no images in {self.img_dir}"
        if fraction < 1.0:
            names = names[: max(1, int(len(names) * fraction))]
        self.names, self.imgsz, self.aug = names, imgsz, aug

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        name = self.names[i]
        img = Image.open(self.img_dir / name).convert("RGB")
        if img.size != (self.imgsz, self.imgsz):
            img = img.resize((self.imgsz, self.imgsz), Image.BILINEAR)
        img = torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1)
        rows = []
        lbl = self.lbl_dir / (Path(name).stem + ".txt")
        if lbl.exists():
            rows = [[float(v) for v in line.split()[1:5]] for line in lbl.read_text().splitlines() if line.strip()]
        b = torch.tensor(rows, dtype=torch.float32).view(-1, 4) * self.imgsz  # cx, cy, w, h in pixels
        boxes = torch.cat([b[:, :2] - b[:, 2:] / 2, b[:, :2] + b[:, 2:] / 2], 1)
        if self.aug == "geo":
            img, boxes = geo_aug(img, boxes, self.imgsz)
        return img, boxes


def geo_aug(img, boxes, s):
    """Random horizontal / vertical flip and 0-3 quarter turns (top-down images have no preferred orientation)."""
    x1, y1, x2, y2 = boxes.unbind(1)
    if random.random() < 0.5:
        img, x1, x2 = img.flip(2), s - x2, s - x1
    if random.random() < 0.5:
        img, y1, y2 = img.flip(1), s - y2, s - y1
    for _ in range(random.randrange(4)):  # 90 degrees counter-clockwise: (x, y) -> (y, s - x)
        img = torch.rot90(img, 1, (1, 2))
        x1, y1, x2, y2 = y1, s - x2, y2, s - x1
    return img.contiguous(), torch.stack([x1, y1, x2, y2], 1)


def collate(batch):
    return torch.stack([b[0] for b in batch]), [b[1] for b in batch]


def normalize(imgs_uint8):
    x = imgs_uint8.float() / 255.0
    mean = torch.tensor(MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


# --------------------------------------------------------------------------------------------------------- models
def conv_block(c_in, c_out, pool=True):
    layers = [nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True)]
    if pool:
        layers.append(nn.MaxPool2d(2))
    return nn.Sequential(*layers)


class GridCNNBackbone(nn.Module):
    """The baseline's 5 conv blocks. Features at stride 8 (128 ch) and stride 16 (256 ch)."""

    channels, strides = (128, 256), (8, 16)

    def __init__(self):
        super().__init__()
        self.b1, self.b2, self.b3 = conv_block(3, 32), conv_block(32, 64), conv_block(64, 128)
        self.b4, self.b5 = conv_block(128, 256), conv_block(256, 256, pool=False)

    def forward(self, x):
        c8 = self.b3(self.b2(self.b1(x)))
        return [c8, self.b5(self.b4(c8))]


class TimmPyramidBackbone(nn.Module):
    """TinyViT-5M or PVTv2-b0 through timm's features_only interface: stride-8 and stride-16 maps."""

    strides = (8, 16)

    def __init__(self, name, weights, drop_path):
        super().__init__()
        import timm

        kw = dict(features_only=True, out_indices=(1, 2), drop_path_rate=drop_path)
        if weights:
            kw.update(pretrained=True, pretrained_cfg_overlay=dict(file=weights))
        self.net = timm.create_model(name, **kw)
        self.channels = tuple(self.net.feature_info.channels())
        assert tuple(self.net.feature_info.reduction()) == self.strides, self.net.feature_info.reduction()

    def forward(self, x):
        return list(self.net(x))


class WindowedViTBackbone(nn.Module):
    """Plain ViT-tiny/16. Blocks attend inside window x window token tiles, except every third block, which attends
    globally (ViTDet's recipe for making a plain ViT affordable at high resolution). One stride-16 map."""

    strides = (16,)

    def __init__(self, name, weights, imgsz, drop_path, window=15, global_blocks=(2, 5, 8, 11)):
        super().__init__()
        import timm

        kw = dict(img_size=imgsz, num_classes=0, drop_path_rate=drop_path)
        if weights:
            kw.update(pretrained=True, pretrained_cfg_overlay=dict(file=weights))  # resamples pos_embed to imgsz
        self.net = timm.create_model(name, **kw)
        self.grid = imgsz // 16
        assert self.grid % window == 0, f"token grid {self.grid} must be a multiple of the window {window}"
        self.window, self.global_blocks = window, set(global_blocks)
        self.channels = (self.net.embed_dim,)

    def forward(self, x):
        n = self.net
        x = n.patch_embed(x)
        if x.dim() == 4:  # some timm versions return (B, H, W, C)
            x = x.flatten(1, 2)
        x = x + n.pos_embed[:, n.num_prefix_tokens:]  # class token dropped: detection only needs the patch tokens
        x = n.norm_pre(n.pos_drop(x))
        B, _, C = x.shape
        g, w = self.grid, self.window
        k = g // w
        for i, blk in enumerate(n.blocks):
            if i in self.global_blocks:
                x = blk(x)
            else:
                t = x.view(B, k, w, k, w, C).permute(0, 1, 3, 2, 4, 5).reshape(B * k * k, w * w, C)
                t = blk(t)
                x = t.view(B, k, k, w, w, C).permute(0, 1, 3, 2, 4, 5).reshape(B, g * g, C)
        x = n.norm(x)
        return [x.transpose(1, 2).reshape(B, C, g, g)]


def gn(c):
    return nn.GroupNorm(8, c)


class DenseDetector(nn.Module):
    """backbone -> one stride-8 map (width `w`) -> 2 conv tower -> per cell: objectness logit + (l, t, r, b)."""

    stride = 8

    def __init__(self, backbone, w=96):
        super().__init__()
        self.backbone = backbone
        ch = backbone.channels
        if backbone.strides == (16,):  # plain ViT: make the stride-8 map with a learned 2x upsampling
            self.up = nn.Sequential(nn.ConvTranspose2d(ch[0], w, 2, stride=2), gn(w), nn.SiLU())
            self.lat8 = self.lat16 = None
        else:
            self.up = None
            self.lat8, self.lat16 = nn.Conv2d(ch[0], w, 1), nn.Conv2d(ch[1], w, 1)
        self.tower = nn.Sequential(nn.Conv2d(w, w, 3, padding=1), gn(w), nn.SiLU(),
                                   nn.Conv2d(w, w, 3, padding=1), gn(w), nn.SiLU())
        self.out = nn.Conv2d(w, 5, 1)
        nn.init.constant_(self.out.bias[:1], -4.6)  # objectness starts at ~1 %: focal loss is unstable otherwise
        nn.init.constant_(self.out.bias[1:], 1.0)

    def forward(self, x):
        feats = self.backbone(x)
        if self.up is not None:
            p = self.up(feats[0])
        else:
            p = self.lat8(feats[0]) + F.interpolate(self.lat16(feats[1]), size=feats[0].shape[-2:], mode="nearest")
        return self.out(self.tower(p))

    def head_parameters(self):
        return [p for n, p in self.named_parameters() if not n.startswith("backbone.")]


class YoloV1Detector(nn.Module):
    """The original Grid CNN: stride-16 map -> per cell: objectness logit, x, y offsets, w, h (all raw)."""

    stride = 16

    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        self.out = nn.Conv2d(backbone.channels[-1], 5, 1)

    def forward(self, x):
        return self.out(self.backbone(x)[-1])

    def head_parameters(self):
        return list(self.out.parameters())


def build_model(args):
    global MEAN, STD
    if args.model == "vit" and args.weights:  # the augreg ViT checkpoints were trained with mean = std = 0.5
        MEAN = STD = (0.5, 0.5, 0.5)
    if args.model == "gridcnn":
        bb = GridCNNBackbone()
    elif args.model == "vit":
        bb = WindowedViTBackbone(TIMM_NAMES["vit"], args.weights, args.imgsz, args.drop_path)
    else:
        bb = TimmPyramidBackbone(TIMM_NAMES[args.model], args.weights, args.drop_path)
    return DenseDetector(bb) if args.head == "dense" else YoloV1Detector(bb)


# ------------------------------------------------------------------------------------------------- box utilities
def box_iou(a, b):
    """(N, 4) x (M, 4) xyxy -> (N, M) IoU."""
    lt = torch.max(a[:, None, :2], b[None, :, :2])
    rb = torch.min(a[:, None, 2:], b[None, :, 2:])
    inter = (rb - lt).clamp(min=0).prod(2)
    area_a = (a[:, 2:] - a[:, :2]).clamp(min=0).prod(1)
    area_b = (b[:, 2:] - b[:, :2]).clamp(min=0).prod(1)
    return inter / (area_a[:, None] + area_b[None] - inter).clamp(min=1e-9)


def giou_loss(p, t):
    """Paired (N, 4) xyxy boxes -> (N,) 1 - GIoU."""
    lt, rb = torch.max(p[:, :2], t[:, :2]), torch.min(p[:, 2:], t[:, 2:])
    inter = (rb - lt).clamp(min=0).prod(1)
    area_p, area_t = (p[:, 2:] - p[:, :2]).clamp(min=0).prod(1), (t[:, 2:] - t[:, :2]).prod(1)
    union = area_p + area_t - inter
    iou = inter / union.clamp(min=1e-9)
    hull = (torch.max(p[:, 2:], t[:, 2:]) - torch.min(p[:, :2], t[:, :2])).clamp(min=0).prod(1)
    return 1 - (iou - (hull - union) / hull.clamp(min=1e-9))


def nms(boxes, scores, thr):
    order, keep = scores.argsort(descending=True), []
    while order.numel():
        i = order[0]
        keep.append(i.item())
        if order.numel() == 1:
            break
        order = order[1:][box_iou(boxes[i:i + 1], boxes[order[1:]])[0] <= thr]
    return torch.tensor(keep, dtype=torch.long)


# ---------------------------------------------------------------------------------------- dense head: loss, decode
def cell_centres(h, w, stride, device):
    ys, xs = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij")
    return (xs.float() + 0.5) * stride, (ys.float() + 0.5) * stride


def dense_targets(boxes_list, h, w, stride, device, radius=1.5):
    """Positive cells: centre inside the box and within radius*stride of the box centre (the cell holding the box
    centre is always positive). If two boxes claim a cell, the smaller box wins.
    Returns pos (B, h, w) bool and tgt (B, 4, h, w): target box x1, y1, x2, y2 in pixels."""
    B = len(boxes_list)
    cx, cy = cell_centres(h, w, stride, device)
    pos = torch.zeros(B, h, w, dtype=torch.bool, device=device)
    tgt = torch.zeros(B, 4, h, w, device=device)
    best_area = torch.full((B, h, w), float("inf"), device=device)
    for b, boxes in enumerate(boxes_list):
        for x1, y1, x2, y2 in boxes.tolist():
            gx, gy = (x1 + x2) / 2, (y1 + y2) / 2
            m = (cx > x1) & (cx < x2) & (cy > y1) & (cy < y2)
            m &= ((cx - gx).abs() <= radius * stride) & ((cy - gy).abs() <= radius * stride)
            m[min(int(gy / stride), h - 1), min(int(gx / stride), w - 1)] = True
            area = (x2 - x1) * (y2 - y1)
            m &= area < best_area[b]
            best_area[b][m] = area
            pos[b] |= m
            tgt[b][:, m] = torch.tensor([x1, y1, x2, y2], device=device).view(4, 1)
    return pos, tgt


def dense_boxes(out, stride):
    """Raw head output (B, 5, h, w) -> boxes (B, 4, h, w) xyxy in pixels and distances in cells (B, 4, h, w)."""
    dist = F.softplus(out[:, 1:].float())
    cx, cy = cell_centres(out.shape[2], out.shape[3], stride, out.device)
    d = dist * stride
    return torch.stack([cx - d[:, 0], cy - d[:, 1], cx + d[:, 2], cy + d[:, 3]], 1), dist


def dense_loss(out, boxes_list, stride, alpha=0.25, gamma=2.0):
    B, _, h, w = out.shape
    pos, tgt = dense_targets(boxes_list, h, w, stride, out.device)
    n_pos = pos.sum().clamp(min=1)
    logit = out[:, 0].float()
    t = pos.float()
    p = torch.sigmoid(logit)
    ce = F.binary_cross_entropy_with_logits(logit, t, reduction="none")
    focal = ce * (1 - (p * t + (1 - p) * (1 - t))) ** gamma * (alpha * t + (1 - alpha) * (1 - t))
    obj_loss = focal.sum() / n_pos
    if pos.any():
        pred, dist = dense_boxes(out, stride)
        pb, tb = pred.permute(0, 2, 3, 1)[pos], tgt.permute(0, 2, 3, 1)[pos]
        cx, cy = cell_centres(h, w, stride, out.device)
        cxp, cyp = cx.expand(B, h, w)[pos], cy.expand(B, h, w)[pos]
        tdist = torch.stack([cxp - tb[:, 0], cyp - tb[:, 1], tb[:, 2] - cxp, tb[:, 3] - cyp], 1) / stride
        box_loss = 2.0 * giou_loss(pb, tb).mean() + F.l1_loss(dist.permute(0, 2, 3, 1)[pos], tdist)
    else:
        box_loss = out.sum() * 0
    return obj_loss + box_loss


def dense_decode(out, stride, conf=0.01, topk=300, nms_iou=0.5):
    boxes, _ = dense_boxes(out, stride)
    scores = torch.sigmoid(out[:, 0].float()).flatten(1).cpu()
    boxes = boxes.flatten(2).permute(0, 2, 1).cpu()
    res = []
    for b in range(len(scores)):
        s, idx = scores[b].topk(min(topk, scores.shape[1]))
        keep = s > conf
        s, bx = s[keep], boxes[b][idx[keep]]
        k = nms(bx, s, nms_iou)
        res.append((bx[k], s[k]))
    return res


# --------------------------------------------------------------------------------------- yolov1 head: loss, decode
def yolov1_loss(out, boxes_list, imgsz, box_weight=5.0, noobj_weight=0.5):
    B, _, g, _ = out.shape
    t = torch.zeros(B, 5, g, g, device=out.device)
    for b, boxes in enumerate(boxes_list):
        for x1, y1, x2, y2 in (boxes / imgsz).tolist():
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            gx, gy = min(int(cx * g), g - 1), min(int(cy * g), g - 1)
            t[b, :, gy, gx] = torch.tensor([1.0, cx * g - gx, cy * g - gy, x2 - x1, y2 - y1], device=out.device)
    out = out.float()
    mask = t[:, 0]
    bce = F.binary_cross_entropy_with_logits(out[:, 0], mask, reduction="none")
    n_pos = mask.sum().clamp(min=1)
    obj_loss = ((bce * mask).sum() + noobj_weight * (bce * (1 - mask)).sum()) / n_pos
    xy, wh = torch.sigmoid(out[:, 1:3]), torch.sigmoid(out[:, 3:5])
    err = ((xy - t[:, 1:3]) ** 2).sum(1) + ((wh.sqrt() - t[:, 3:5].sqrt()) ** 2).sum(1)
    return obj_loss + box_weight * (err * mask).sum() / n_pos


def yolov1_decode(out, imgsz, conf=0.01, topk=300, nms_iou=0.4):
    out = out.float().cpu()
    g = out.shape[2]
    gy, gx = torch.meshgrid(torch.arange(g), torch.arange(g), indexing="ij")
    s = torch.sigmoid(out[:, 1:])
    cx, cy = (gx + s[:, 0]) / g * imgsz, (gy + s[:, 1]) / g * imgsz
    w, h = s[:, 2] * imgsz, s[:, 3] * imgsz
    boxes = torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], -1).flatten(1, 2)
    scores = torch.sigmoid(out[:, 0]).flatten(1)
    res = []
    for b in range(len(scores)):
        sc, idx = scores[b].topk(min(topk, scores.shape[1]))
        keep = sc > conf
        sc, bx = sc[keep], boxes[b][idx[keep]]
        k = nms(bx, sc, nms_iou)
        res.append((bx[k], sc[k]))
    return res


# -------------------------------------------------------------------------------------------------------- metrics
def average_precision(preds, gts, iou_thr):
    """All-point-interpolated AP at one IoU threshold, plus the (score, is_true_positive) records behind it."""
    records, n_gt = [], sum(len(g) for g in gts)
    for (boxes, scores), gt in zip(preds, gts):
        matched = torch.zeros(len(gt), dtype=torch.bool)
        ious = box_iou(boxes, gt) if len(boxes) and len(gt) else None
        for j in scores.argsort(descending=True).tolist():
            tp = False
            if ious is not None:
                iou, k = ious[j].masked_fill(matched, -1).max(0)
                if iou >= iou_thr:
                    matched[k], tp = True, True
            records.append((scores[j].item(), tp))
    if not records or n_gt == 0:
        return 0.0, [], n_gt
    records.sort(key=lambda r: -r[0])
    tp = torch.tensor([r[1] for r in records], dtype=torch.float32)
    cum = tp.cumsum(0)
    recall, precision = cum / n_gt, cum / torch.arange(1, len(tp) + 1)
    envelope = precision.flip(0).cummax(0).values.flip(0)
    ap = ((recall - torch.cat([torch.zeros(1), recall[:-1]])) * envelope).sum().item()
    return ap, records, n_gt


def detection_metrics(preds, gts):
    """mAP50, mAP50-95, and precision / recall / F1 at the confidence threshold that maximises F1 (IoU 0.5)."""
    ap50, records, n_gt = average_precision(preds, gts, 0.5)
    aps = [ap50] + [average_precision(preds, gts, t)[0] for t in np.arange(0.55, 0.96, 0.05)]
    m = {"mAP50": ap50, "mAP50_95": float(np.mean(aps)), "P": 0.0, "R": 0.0, "F1": 0.0, "conf": 0.0}
    if records:
        tp = torch.tensor([r[1] for r in records], dtype=torch.float32).cumsum(0)
        p, r = tp / torch.arange(1, len(tp) + 1), tp / n_gt
        f1 = 2 * p * r / (p + r).clamp(min=1e-9)
        i = int(f1.argmax())
        m.update(P=p[i].item(), R=r[i].item(), F1=f1[i].item(), conf=records[i][0])
    return m


# ------------------------------------------------------------------------------------------------------ training
class EMA:
    """Exponential moving average of the weights; the averaged copy is what gets evaluated and saved."""

    def __init__(self, model, decay=0.9998, tau=2000):
        import copy

        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay, self.tau, self.n = decay, tau, 0

    @torch.no_grad()
    def update(self, model):
        self.n += 1
        d = self.decay * (1 - math.exp(-self.n / self.tau))
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1 - d)
            else:
                v.copy_(msd[k])


def pick_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def autocast(device, enabled):
    if enabled and device.type == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.autocast("cuda", dtype=dtype)
    return torch.autocast("cpu", enabled=False)


def loss_and_decode(args, model):
    if args.head == "dense":
        return (lambda out, boxes: dense_loss(out, boxes, model.stride)), (lambda out: dense_decode(out, model.stride))
    return (lambda out, boxes: yolov1_loss(out, boxes, args.imgsz)), (lambda out: yolov1_decode(out, args.imgsz))


@torch.no_grad()
def evaluate(model, loader, device, loss_fn, decode, amp):
    model.eval()
    preds, gts, loss_sum, n = [], [], 0.0, 0
    for imgs, boxes in loader:
        imgs = imgs.to(device, non_blocking=True)
        boxes_d = [b.to(device) for b in boxes]
        with autocast(device, amp):
            out = model(normalize(imgs))
        loss_sum += loss_fn(out, boxes_d).item() * len(imgs)
        n += len(imgs)
        preds += decode(out)
        gts += boxes
    return {"loss": loss_sum / n, **detection_metrics(preds, gts)}


@torch.no_grad()
def latency_ms(model, device, imgsz, amp, n=30):
    model.eval()
    x = torch.randn(1, 3, imgsz, imgsz, device=device)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize()
        elif device.type == "mps":
            torch.mps.synchronize()

    for _ in range(5):
        with autocast(device, amp):
            model(x)
    sync()
    t0 = time.time()
    for _ in range(n):
        with autocast(device, amp):
            model(x)
    sync()
    return (time.time() - t0) / n * 1000


def make_loaders(args, batch):
    train = YoloDataset(args.data, "train", args.imgsz, args.aug, args.fraction)
    val = YoloDataset(args.data, "val", args.imgsz, "none", args.val_fraction)
    kw = dict(collate_fn=collate, num_workers=args.workers, pin_memory=torch.cuda.is_available())
    if args.workers:
        kw.update(persistent_workers=True, multiprocessing_context="spawn")  # spawn: see OSPool memory lesson 15
    return (torch.utils.data.DataLoader(train, batch_size=batch, shuffle=True, drop_last=True, **kw),
            torch.utils.data.DataLoader(val, batch_size=batch, shuffle=False, **kw))


def make_optimizer(args, model):
    head = {id(p) for p in model.head_parameters()}
    pretrained = bool(args.weights)
    groups = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        lr = args.lr if (id(p) in head or not pretrained) else args.backbone_lr
        wd = 0.0 if (p.ndim <= 1 or "pos_embed" in name) else args.weight_decay
        groups.setdefault((lr, wd), []).append(p)
    params = [{"params": ps, "lr": lr, "weight_decay": wd, "base_lr": lr} for (lr, wd), ps in groups.items()]
    return torch.optim.AdamW(params) if args.optimizer == "adamw" else torch.optim.Adam(params)


def train(args, batch):
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = pick_device(args.device)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = build_model(args).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    loss_fn, decode = loss_and_decode(args, model)
    train_loader, val_loader = make_loaders(args, batch)
    opt = make_optimizer(args, model)
    ema = EMA(model) if args.ema else None
    steps_per_epoch = len(train_loader)
    total, warm = args.epochs * steps_per_epoch, args.warmup_epochs * steps_per_epoch
    print(f"model={args.model} head={args.head} params={n_params:,} device={device} batch={batch} "
          f"train={len(train_loader.dataset)} val={len(val_loader.dataset)} steps/epoch={steps_per_epoch}", flush=True)

    rows, best, step, t_start = [], {"mAP50": -1.0}, 0, time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, loss_sum, seen = time.time(), 0.0, 0
        for imgs, boxes in train_loader:
            if args.schedule == "cosine":
                f = (step + 1) / warm if step < warm else 0.01 + 0.99 * 0.5 * (
                    1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))
                for g in opt.param_groups:
                    g["lr"] = g["base_lr"] * f
            t_step = time.time()
            imgs = imgs.to(device, non_blocking=True)
            boxes = [b.to(device) for b in boxes]
            with autocast(device, args.amp):
                out = model(normalize(imgs))
            loss = loss_fn(out, boxes)
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at epoch {epoch} step {step}")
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
            if args.throttle:  # idle the GPU for throttle x the step's duration (laptop runs: less heat, slower)
                time.sleep(args.throttle * (time.time() - t_step))
        train_s = time.time() - t0
        t1 = time.time()
        val = evaluate(ema.ema if ema else model, val_loader, device, loss_fn, decode, args.amp)
        row = {"epoch": epoch, "train_loss": loss_sum / seen, "val_loss": val["loss"], "mAP50": val["mAP50"],
               "mAP50_95": val["mAP50_95"], "P": val["P"], "R": val["R"], "F1": val["F1"], "conf": val["conf"],
               "train_s": train_s, "val_s": time.time() - t1}
        rows.append(row)
        print(" ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)
        with open(out_dir / "results.csv", "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(row))
            wr.writeheader()
            wr.writerows(rows)
        if val["mAP50"] > best["mAP50"]:
            best = dict(row)
            torch.save((ema.ema if ema else model).state_dict(), out_dir / "best.pt")
        if args.time_limit_min and (time.time() - t_start) / 60 > args.time_limit_min:
            print(f"time limit of {args.time_limit_min} min reached after epoch {epoch}", flush=True)
            break

    final = ema.ema if ema else model
    summary = {
        "name": args.name or out_dir.name, "model": args.model, "head": args.head, "params": n_params,
        "pretrained": bool(args.weights), "aug": args.aug, "imgsz": args.imgsz, "batch": batch,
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
    ap.add_argument("--model", choices=["gridcnn", "tinyvit", "vit", "pvt"], required=True)
    ap.add_argument("--head", choices=["dense", "yolov1"], default="dense")
    ap.add_argument("--weights", default="", help="pretrained backbone file (timm format); empty = random init")
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3, help="head lr (and backbone lr when training from scratch)")
    ap.add_argument("--backbone-lr", type=float, default=1e-4, help="lr of a pretrained backbone")
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--optimizer", choices=["adamw", "adam"], default="adamw")
    ap.add_argument("--schedule", choices=["cosine", "constant"], default="cosine")
    ap.add_argument("--warmup-epochs", type=float, default=3)
    ap.add_argument("--drop-path", type=float, default=0.1)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--aug", choices=["none", "geo"], default="geo")
    ap.add_argument("--no-ema", dest="ema", action="store_false")
    ap.add_argument("--no-amp", dest="amp", action="store_false")
    ap.add_argument("--fraction", type=float, default=1.0, help="use the first fraction of the train split")
    ap.add_argument("--val-fraction", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=max(0, int(os.environ.get("OMP_NUM_THREADS", "4")) - 1))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--time-limit-min", type=float, default=0)
    ap.add_argument("--throttle", type=float, default=0, help="sleep this multiple of each step's time (0 = off)")
    args = ap.parse_args()
    torch.set_num_threads(1 if args.workers else max(1, int(os.environ.get("OMP_NUM_THREADS", "4"))))

    batch = args.batch
    while True:
        try:
            train(args, batch)
            break
        except torch.OutOfMemoryError:
            if batch <= 1:
                raise
            batch //= 2
            print(f"out of memory: restarting with batch {batch}", flush=True)
            torch.cuda.empty_cache()
        except RuntimeError as e:  # mixed precision occasionally overflows: retry once in full precision
            if "non-finite loss" not in str(e) or not args.amp:
                raise
            args.amp = False
            print(f"{e}: restarting with mixed precision off", flush=True)


if __name__ == "__main__":
    main()
