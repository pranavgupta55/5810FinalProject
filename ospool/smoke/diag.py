import os, sys
os.environ["HF_HUB_OFFLINE"] = "1"
R = "/Users/pranavgupta/Desktop/Sem3/5810/FinalProject/"
sys.path.insert(0, R + "5810FinalProject")
import torch
from transformers import AutoModelForObjectDetection
from train_hf import load_model, make_preprocess, to_labels
from train_det import YoloDataset, collate
ck = R + "ospool/weights/deimv2-pico-coco"
ds = YoloDataset(R + "external/IARCtesting/distillation/data/wide2-960-v1", "train", 640, "none", 0.006)
imgs, boxes = collate([ds[0], ds[1]])
x = imgs.float() / 255
a = AutoModelForObjectDetection.from_pretrained(ck).eval()
b = AutoModelForObjectDetection.from_pretrained(ck, eval_size=None).eval()
with torch.no_grad():
    oa, ob = a(x), b(x)
print("eval_size None vs 640: logits diff", (oa.logits - ob.logits).abs().max().item(), "boxes diff", (oa.pred_boxes - ob.pred_boxes).abs().max().item())
m, p = load_model(ck)
sd = torch.load(R + "ospool/smoke/deimv2-overfit/best.pt", map_location="cpu")
print(m.load_state_dict(sd))
m.eval()
with torch.no_grad():
    o = m(pixel_values=x, labels=to_labels(boxes, 640, "cpu"))
print({k: round(v.item(), 3) for k, v in o.loss_dict.items()})
r = p.post_process_object_detection(o, threshold=0.01, target_sizes=[(640, 640)] * 2)
for i in range(2):
    print("GT", boxes[i][:4].round()); k = r[i]["scores"].argsort(descending=True)[:6]
    print("PR", r[i]["boxes"][k].round(), r[i]["scores"][k])
