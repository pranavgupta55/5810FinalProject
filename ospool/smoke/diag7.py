import os, sys
os.environ["HF_HUB_OFFLINE"] = "1"
R = "/Users/pranavgupta/Desktop/Sem3/5810/FinalProject/"
sys.path.insert(0, R + "5810FinalProject")
import torch, numpy as np
from PIL import Image
from safetensors.torch import load_file
from transformers import AutoModelForObjectDetection, AutoImageProcessor
from train_hf import restore_shared_bbox_head, load_model
img = Image.open(R + "ospool/smoke/coco_img/cats.jpg").convert("RGB").resize((640, 640))
x = torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1)[None].float() / 255
for d in ["dfine-nano-coco", "deimv2-pico-coco"]:
    ck = R + "ospool/weights/" + d
    m = AutoModelForObjectDetection.from_pretrained(ck).eval()
    p = AutoImageProcessor.from_pretrained(ck)
    def dets():
        with torch.no_grad():
            o = m(x)
        r = p.post_process_object_detection(o, threshold=0.4, target_sizes=[(640, 640)])[0]
        return [(m.config.id2label[l.item()], round(s.item(), 2)) for l, s in zip(r["labels"], r["scores"])]
    print(d, "before fix:", dets())
    restore_shared_bbox_head(m, ck)
    print(d, "after fix:", dets())
    sd, msd = load_file(ck + "/model.safetensors"), m.state_dict()
    bad = [k for k, v in sd.items() if k in msd and not torch.equal(v, msd[k])]
    print("  ckpt tensors that differ from the loaded model:", bad, "| ckpt keys absent from model:", [k for k in sd if k not in msd])
    m1 = load_model(ck)[0]
    msd1 = m1.state_dict()
    bad1 = [k for k, v in sd.items() if k in msd1 and (v.shape != msd1[k].shape or not torch.equal(v, msd1[k]))]
    print("  1-class load_model: differing tensors:", bad1)
