import os, sys
os.environ["HF_HUB_OFFLINE"] = "1"
R = "/Users/pranavgupta/Desktop/Sem3/5810/FinalProject/"
sys.path.insert(0, R + "5810FinalProject")
import torch
from transformers import AutoModelForObjectDetection
from train_hf import load_model, to_labels
from train_det import YoloDataset, collate
ds = YoloDataset(R + "external/IARCtesting/distillation/data/wide2-960-v1", "train", 640, "none", 0.006)
imgs, boxes = collate([ds[0], ds[1]])
x = imgs.float() / 255
ck = R + "ospool/weights/deimv2-pico-coco"
for tag, m in [("coco80", AutoModelForObjectDetection.from_pretrained(ck)), ("1class", load_model(ck)[0])]:
    for mode in ("eval", "train"):
        m.train(mode == "train")
        torch.manual_seed(0)
        with torch.no_grad():
            o = m(pixel_values=x)
        r = o.intermediate_reference_points  # (B, L, Q, 4)
        c = o.intermediate_predicted_corners
        print(tag, mode, "ref pts", tuple(r.shape), "layer-to-layer max diff", [(r[:, i] - r[:, i + 1]).abs().max().item() for i in range(r.shape[1] - 1)],
              "corners absmax", [c[:, i].abs().max().item() for i in range(c.shape[1])])
    dec = m.model.decoder
    print("  bbox_embed same object:", [dec.bbox_embed[i] is dec.bbox_embed[0] for i in range(len(dec.bbox_embed))],
          "last-layer weight absmean", [dec.bbox_embed[i].layers[-1].weight.abs().mean().item() for i in range(len(dec.bbox_embed))],
          "top-level tied:", m.bbox_embed[0].layers[-1].weight is dec.bbox_embed[0].layers[-1].weight if hasattr(m, "bbox_embed") else None)
