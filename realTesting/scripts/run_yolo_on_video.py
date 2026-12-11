"""Run the newest kernelBashing YOLO11n mine detector on a video file and write an annotated MP4.

  .venv/bin/python scripts/run_yolo_on_video.py inputVideosNov10-12/clip.mp4 --out outputVideos/clip_yolo.mp4
Weights default to the most recently modified best.pt under ../../kernelBashing (relative to scripts/)/baselines/yolo11n/runs.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
from ultralytics import YOLO

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RUNS = ROOT.parent / "kernelBashing" / "baselines" / "yolo11n" / "runs"


def newest_weights() -> Path:
    candidates = sorted(RUNS.glob("*/ultra/weights/best.pt"), key=lambda p: p.stat().st_mtime)
    if not candidates:
        raise FileNotFoundError(f"no best.pt under {RUNS}")
    return candidates[-1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("src", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--weights", type=Path, default=None)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--conf", type=float, default=0.25)
    args = ap.parse_args()

    weights = args.weights or newest_weights()
    print(f"weights: {weights}")
    model = YOLO(str(weights))
    cap = cv2.VideoCapture(str(args.src))
    fps = cap.get(cv2.CAP_PROP_FPS)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"{n_frames} frames {w}x{h} @ {fps:.2f} fps")
    writer = cv2.VideoWriter(str(args.out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    total = with_dets = i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        res = model.predict(frame, imgsz=args.imgsz, conf=args.conf, verbose=False)[0]
        n = len(res.boxes)
        total += n
        with_dets += n > 0
        vis = res.plot()
        cv2.putText(vis, f"frame {i}  dets {n}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        writer.write(vis)
        if i % 200 == 0:
            print(f"  frame {i}/{n_frames}", flush=True)
        i += 1
    cap.release()
    writer.release()
    print(f"wrote {args.out}: {total} detections, {with_dets}/{i} frames with >=1")


if __name__ == "__main__":
    main()
