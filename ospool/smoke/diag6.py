from safetensors.torch import load_file
R = "/Users/pranavgupta/Desktop/Sem3/5810/FinalProject/ospool/weights/"
for d in ["dfine-nano-coco", "deimv2-pico-coco"]:
    sd = load_file(R + d + "/model.safetensors")
    z = [(k, tuple(v.shape)) for k, v in sd.items() if v.is_floating_point() and v.numel() > 1 and v.abs().max() == 0]
    print(d, len(sd), "all-zero tensors:", z)
    for k in sd:
        if "bbox_embed" in k or "pre_bbox_head" in k or "enc_bbox_head" in k:
            print("   ", k, tuple(sd[k].shape), "absmean %.4g" % sd[k].abs().mean())
