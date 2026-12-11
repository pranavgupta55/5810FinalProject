import os, sys
os.environ["HF_HUB_OFFLINE"] = "1"
R = "/Users/pranavgupta/Desktop/Sem3/5810/FinalProject/"
import torch, numpy as np
from PIL import Image
from transformers import AutoModelForObjectDetection, AutoImageProcessor
from safetensors import safe_open
raw = Image.open(R + "ospool/smoke/coco_img/cats.jpg").convert("RGB")
ck = R + "ospool/weights/deimv2-pico-coco"
m, info = AutoModelForObjectDetection.from_pretrained(ck, output_loading_info=True)
m.eval()
print({k: (len(v), list(v)[:8]) for k, v in info.items()})
f = safe_open(ck + "/model.safetensors", "pt")
keys = set(f.keys()); mk = set(m.state_dict().keys())
print("ckpt keys", len(keys), "model keys", len(mk), "only ckpt", sorted(keys - mk)[:10], "only model", sorted(mk - keys)[:10])
p = AutoImageProcessor.from_pretrained(ck)
mean = torch.tensor(p.image_mean).view(1, 3, 1, 1); std = torch.tensor(p.image_std).view(1, 3, 1, 1)
def show(tag, x):
    with torch.no_grad():
        o = m(x)
    s = o.logits.sigmoid().flatten()
    top = s.topk(5)
    print(tag, [(m.config.id2label[i.item() % 80], round(v.item(), 3)) for v, i in zip(top.values, top.indices)], "logit range", o.logits.min().item(), o.logits.max().item())
show("processor", p(images=raw, return_tensors="pt")["pixel_values"])
for s in (640, 320, 960):
    x = torch.from_numpy(np.asarray(raw.resize((s, s))).copy()).permute(2, 0, 1)[None].float() / 255
    show(f"rescale-only {s}", x)
    show(f"mean/std {s}", (x - mean) / std)
show("0..255 640", torch.from_numpy(np.asarray(raw.resize((640, 640))).copy()).permute(2, 0, 1)[None].float())
x = torch.from_numpy(np.asarray(raw.resize((640, 640))).copy()).permute(2, 0, 1)[None].float() / 255
show("BGR 640", x.flip(1))
