import os, sys
os.environ["HF_HUB_OFFLINE"] = "1"
R = "/Users/pranavgupta/Desktop/Sem3/5810/FinalProject/"
import torch, numpy as np
from PIL import Image
from transformers import AutoModelForObjectDetection, AutoImageProcessor
img = Image.open(R + "ospool/smoke/coco_img/cats.jpg").convert("RGB").resize((640, 640))
x = torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1)[None].float() / 255
for d in ["dfine-nano-coco", "deimv2-pico-coco"]:
    ck = R + "ospool/weights/" + d
    m = AutoModelForObjectDetection.from_pretrained(ck).eval()
    p = AutoImageProcessor.from_pretrained(ck)
    with torch.no_grad():
        o = m(x)
    r = p.post_process_object_detection(o, threshold=0.4, target_sizes=[(640, 640)])[0]
    print(d, [(m.config.id2label[l.item()], round(s.item(), 2)) for l, s in zip(r["labels"], r["scores"])])
    b = r["boxes"] / 640
    lab = [{"class_labels": r["labels"], "boxes": torch.cat([(b[:, :2] + b[:, 2:]) / 2, b[:, 2:] - b[:, :2]], 1)}]
    with torch.no_grad():
        oe = m(x, labels=lab)
        m.train()
        torch.manual_seed(0)
        ot = m(x, labels=lab)
    print("  eval loss", round(oe.loss.item(), 3), {k: round(v.item(), 3) for k, v in oe.loss_dict.items()})
    print("  train loss", round(ot.loss.item(), 3), {k: round(v.item(), 3) for k, v in ot.loss_dict.items()})
    print("  train-mode vs eval-mode: logits", ot.logits.shape, (ot.logits - oe.logits).abs().max().item() if ot.logits.shape == oe.logits.shape else "shape differs")
    rt = p.post_process_object_detection(ot, threshold=0.4, target_sizes=[(640, 640)])[0]
    print("  train-mode dets", [(m.config.id2label[l.item()], round(s.item(), 2)) for l, s in zip(rt["labels"], rt["scores"])])
