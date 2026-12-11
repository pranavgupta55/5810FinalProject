import os, sys
os.environ["HF_HUB_OFFLINE"] = "1"
R = "/Users/pranavgupta/Desktop/Sem3/5810/FinalProject/"
sys.path.insert(0, R + "5810FinalProject")
import torch, collections
from train_hf import load_model, to_labels
from train_det import YoloDataset, collate
ds = YoloDataset(R + "external/IARCtesting/distillation/data/wide2-960-v1", "train", 640, "none", 0.006)
imgs, boxes = collate([ds[0], ds[1]])
x = imgs.float() / 255
for d in ["dfine-nano-coco", "deimv2-pico-coco"]:
    torch.manual_seed(0)
    m, p = load_model(R + "ospool/weights/" + d)
    m.train()
    o = m(pixel_values=x, labels=to_labels(boxes, 640, "cpu"))
    print(d, "loss", o.loss.item())
    print({k: round(v.item(), 3) for k, v in o.loss_dict.items()})
    o.loss.backward()
    g = collections.Counter(); nograd = 0
    for k, q in m.named_parameters():
        if q.grad is None:
            nograd += q.numel(); continue
        g[".".join(k.split(".")[:3])] += q.grad.pow(2).sum().item()
    print("total grad norm", sum(g.values()) ** 0.5, "params without grad", nograd)
    print({k: round(v ** 0.5, 2) for k, v in g.most_common(8)})
    print("enc_topk_logits range", o.enc_topk_logits.min().item(), o.enc_topk_logits.max().item(), "logits range", o.logits.min().item(), o.logits.max().item())
