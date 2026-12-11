import os, sys
os.environ["HF_HUB_OFFLINE"] = "1"
sys.path.insert(0, "/Users/pranavgupta/Desktop/Sem3/5810/FinalProject/5810FinalProject")
import torch
from train_hf import load_model, make_optimizer
import argparse
W = "/Users/pranavgupta/Desktop/Sem3/5810/FinalProject/ospool/weights/"
for d in ["dfine-nano-coco", "deimv2-pico-coco"]:
    m, p = load_model(W + d)
    n = sum(x.numel() for x in m.parameters())
    bb = sum(x.numel() for k, x in m.named_parameters() if ".backbone." in "." + k)
    tr = sum(x.numel() for x in m.parameters() if x.requires_grad)
    print(d, type(m).__name__, type(p).__name__, "params", n, "trainable", tr, "backbone", bb,
          "num_labels", m.config.num_labels, "eval_size", m.config.eval_size, m.config.anchor_image_size,
          "rescale", p.rescale_factor, "do_norm", p.do_normalize)
    m.eval()
    with torch.no_grad():
        for s in (640, 960):
            o = m(torch.rand(1, 3, s, s))
            print("  ", s, o.logits.shape, o.pred_boxes.shape)
