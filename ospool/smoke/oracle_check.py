"""Feed the dense head a perfect output built from its own targets: loss should be ~0 and mAP50 1.0."""
import sys, torch
sys.path.insert(0, "5810FinalProject")
import train_det as T
ds = T.YoloDataset("ospool/smoke/tiny", "train", 960)
imgs, boxes = T.collate([ds[i] for i in range(8)])
s, h = 8, 120
pos, tgt = T.dense_targets(boxes, h, h, s, torch.device("cpu"))
print("positives per object:", pos.sum().item() / sum(len(b) for b in boxes), "objects", sum(len(b) for b in boxes))
cx, cy = T.cell_centres(h, h, s, "cpu")
dist = torch.stack([cx - tgt[:, 0], cy - tgt[:, 1], tgt[:, 2] - cx, tgt[:, 3] - cy], 1) / s
dist = torch.where(pos[:, None], dist, torch.ones_like(dist))
print("target dist range (cells) on positives:", dist.permute(0,2,3,1)[pos].min().item(), dist.permute(0,2,3,1)[pos].max().item())
raw = torch.log(torch.expm1(dist.clamp(min=1e-3)))  # inverse softplus
out = torch.cat([torch.where(pos, 12.0, -12.0)[:, None], raw], 1)
print("oracle loss:", T.dense_loss(out, boxes, s).item())
print("oracle metrics:", T.detection_metrics(T.dense_decode(out, s), boxes))
# geo aug consistency: after aug, box must still sit on the same pixels (compare mean colour inside box before/after)
import random; random.seed(1)
img, b = ds[0]
for _ in range(5):
    ia, ba = T.geo_aug(img, b.clone(), 960)
    x1, y1, x2, y2 = [int(v) for v in b[0]]; X1, Y1, X2, Y2 = [int(v) for v in ba[0]]
    print("aug box mean", round(img[:, y1:y2, x1:x2].float().mean().item(), 2), round(ia[:, Y1:Y2, X1:X2].float().mean().item(), 2))
