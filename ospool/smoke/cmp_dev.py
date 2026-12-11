import os, sys
os.environ["HF_HUB_OFFLINE"] = "1"
import torch, numpy as np
from PIL import Image
from transformers import AutoModelForObjectDetection
R = "/Users/pranavgupta/Desktop/Sem3/5810/FinalProject/"
img = Image.open(R + "external/IARCtesting/distillation/data/wide2-960-v1/images/train/v2r_00000.jpg").convert("RGB").resize((640, 640))
x = torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1)[None].float() / 255
m = AutoModelForObjectDetection.from_pretrained(R + "ospool/weights/deimv2-pico-coco").eval()
with torch.no_grad():
    a = m(x)
    m.to("mps")
    b = m(x.to("mps"))
print("eval logits maxdiff", (a.logits - b.logits.cpu()).abs().max().item(), "boxes", (a.pred_boxes - b.pred_boxes.cpu()).abs().max().item(), "max score", a.logits.sigmoid().max().item())
