"""Score ultralytics YOLO checkpoints with train_det.detection_metrics, so YOLO and custom rows share one metric.
Uses predict (not val), so nothing is written next to the dataset."""
import sys, glob, torch
sys.path.insert(0, "5810FinalProject")
import train_det as T
from ultralytics import YOLO
ds = T.YoloDataset("external/IARCtesting/distillation/data/wide2-960-v1", "val", 960)
paths = [str(ds.img_dir / n) for n in ds.names]
gts = [ds[i][1] for i in range(len(ds))]
for name, w in [a.split("=") for a in sys.argv[1:]]:
    m = YOLO(w); preds = []
    for i in range(0, len(paths), 16):
        for r in m.predict(paths[i:i + 16], imgsz=960, conf=0.01, iou=0.5, max_det=300, verbose=False, device="mps"):
            preds.append((r.boxes.xyxy.cpu().float(), r.boxes.conf.cpu().float()))
    print(name, {k: round(v, 4) for k, v in T.detection_metrics(preds, gts).items()}, flush=True)
