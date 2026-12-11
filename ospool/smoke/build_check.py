import sys, time, argparse, torch
sys.path.insert(0, "5810FinalProject")
import train_det as T
dev = torch.device("mps")
W = {"tinyvit": "ospool/weights/tiny_vit_5m_224.safetensors", "vit": "ospool/weights/vit_tiny_patch16_224.safetensors",
     "pvt": "ospool/weights/pvt_v2_b0.safetensors", "gridcnn": ""}
for model, head in [("gridcnn", "yolov1"), ("gridcnn", "dense"), ("tinyvit", "dense"), ("vit", "dense"), ("pvt", "dense")]:
    a = argparse.Namespace(model=model, head=head, weights=W[model], imgsz=960, drop_path=0.1)
    try:
        m = T.build_model(a).to(dev)
        x = torch.randn(2, 3, 960, 960, device=dev)
        boxes = [torch.tensor([[100., 120., 160., 190.], [500., 500., 530., 540.]], device=dev), torch.zeros(0, 4, device=dev)]
        loss_fn, dec = T.loss_and_decode(a, m)
        t = time.time(); out = m(x); loss = loss_fn(out, boxes); loss.backward(); torch.mps.synchronize()
        print(model, head, "params", sum(p.numel() for p in m.parameters()), "out", tuple(out.shape), "loss", round(loss.item(), 3),
              "s/2img", round(time.time() - t, 2), "dec", len(dec(out.detach())[0][0]), flush=True)
    except Exception as e:
        import traceback; traceback.print_exc()
    del m; torch.mps.empty_cache()
