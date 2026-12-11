"""Overfit 16 images with constant lr; print loss parts and gradient norm to find what limits learning."""
import sys, argparse, torch, torch.nn as nn
sys.path.insert(0, "5810FinalProject")
import train_det as T
clip = float(sys.argv[1]); model_name = sys.argv[2]; steps = int(sys.argv[3])
dev = torch.device("mps"); torch.manual_seed(0)
W = {"tinyvit": "ospool/weights/tiny_vit_5m_224.safetensors", "gridcnn": ""}
a = argparse.Namespace(model=model_name, head="dense", weights=W[model_name], imgsz=960, drop_path=0.0, lr=1e-3, backbone_lr=1e-4,
                       weight_decay=0.05, optimizer="adamw")
m = T.build_model(a).to(dev); opt = T.make_optimizer(a, m)
ds = T.YoloDataset("ospool/smoke/tiny", "train", 960)
data = [T.collate([ds[i], ds[i + 1]]) for i in range(0, 16, 2)]
for step in range(steps):
    imgs, boxes = data[step % 8]; imgs = imgs.to(dev); boxes = [b.to(dev) for b in boxes]
    m.train(); out = m(T.normalize(imgs))
    pos, tgt = T.dense_targets(boxes, 120, 120, 8, dev)
    p = torch.sigmoid(out[:, 0])
    loss = T.dense_loss(out, boxes, 8)
    opt.zero_grad(); loss.backward()
    gnorm = nn.utils.clip_grad_norm_(m.parameters(), clip if clip > 0 else 1e9)
    opt.step()
    if step % 50 == 0 or step == steps - 1:
        pred, dist = T.dense_boxes(out.detach(), 8)
        iou = 1 - T.giou_loss(pred.permute(0, 2, 3, 1)[pos], tgt.permute(0, 2, 3, 1)[pos])
        print(f"step {step} loss {loss.item():.3f} grad {gnorm.item():.2f} pos_score {p[pos].mean().item():.3f} neg_score {p[~pos].mean().item():.4f} "
              f"neg_max {p[~pos].max().item():.3f} giou {iou.mean().item():.3f}", flush=True)
m.eval(); preds, gts = [], []
with torch.no_grad():
    for imgs, boxes in data:
        preds += T.dense_decode(m(T.normalize(imgs.to(dev))), 8); gts += boxes
print({k: round(v, 3) for k, v in T.detection_metrics(preds, gts).items()})
