import os, sys, collections
os.environ["HF_HUB_OFFLINE"] = "1"
sys.path.insert(0, "/Users/pranavgupta/Desktop/Sem3/5810/FinalProject/5810FinalProject")
from train_hf import load_model
W = "/Users/pranavgupta/Desktop/Sem3/5810/FinalProject/ospool/weights/"
for d in ["dfine-nano-coco", "deimv2-pico-coco"]:
    m, p = load_model(W + d)
    c = collections.Counter()
    for k, x in m.named_parameters():
        c[".".join(k.split(".")[:3])] += x.numel()
    print(d, dict(c))
    print(m.model.enc_score_head.bias.data, m.model.decoder.class_embed[0].bias.data, m.model.enc_score_head.weight.std().item())
