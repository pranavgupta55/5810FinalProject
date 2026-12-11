"""Run the newest trained YOLO11n mine detector on the images in an MCAP file and write an annotated MP4.

Reads sensor_msgs/msg/Image messages (ROS 2, CDR-encoded) straight from the MCAP without a ROS install.
Weights default to the most recently modified best.pt under kernelBashing/baselines/yolo11n/runs
(models trained on IARCdatasetGenerationV2 data). Nothing outside this folder is written.
"""
from __future__ import annotations

import argparse
import struct
import time
from pathlib import Path

import cv2
import numpy as np  # noqa: F401  (decode_image)
from mcap.reader import make_reader
from ultralytics import YOLO

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RUNS = ROOT.parent / "kernelBashing" / "baselines" / "yolo11n" / "runs"

# ROS image encoding -> OpenCV conversion to BGR (None = already BGR)
CONVERSIONS = {
    "yuv422_yuy2": (2, cv2.COLOR_YUV2BGR_YUY2),
    "yuyv": (2, cv2.COLOR_YUV2BGR_YUY2),
    "uyvy": (2, cv2.COLOR_YUV2BGR_UYVY),
    "yuv422": (2, cv2.COLOR_YUV2BGR_UYVY),
    "rgb8": (3, cv2.COLOR_RGB2BGR),
    "bgr8": (3, None),
    "mono8": (1, cv2.COLOR_GRAY2BGR),
}


def newest_weights() -> Path:
    candidates = sorted(RUNS.glob("*/ultra/weights/best.pt"), key=lambda p: p.stat().st_mtime)
    if not candidates:
        raise FileNotFoundError(f"no best.pt under {RUNS}")
    return candidates[-1]


def _string(d: bytes, o: int) -> tuple[str, int]:
    n = struct.unpack_from("<I", d, o)[0]
    return d[o + 4 : o + 4 + n - 1].decode(), o + 4 + n


IMAGE_SCHEMAS = ("sensor_msgs/msg/Image", "sensor_msgs/msg/CompressedImage")


def decode_compressed(d: bytes) -> np.ndarray:
    """Decode a CDR little-endian sensor_msgs/msg/CompressedImage (jpeg/png bytes) into BGR."""
    o = 4 + 8
    _, o = _string(d, o)  # frame_id
    _, o = _string(d, (o + 3) & ~3)  # format, e.g. "jpg"
    o = (o + 3) & ~3
    n = struct.unpack_from("<I", d, o)[0]
    img = cv2.imdecode(np.frombuffer(d, np.uint8, n, o + 4), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("could not decode compressed image")
    return img


def pick_topic(path: Path, wanted: str | None) -> tuple[str, str]:
    """Return (topic, schema name): the requested topic, else the first image topic in the file."""
    with open(path, "rb") as f:
        s = make_reader(f).get_summary()
    topics = {c.topic: s.schemas[c.schema_id].name for c in s.channels.values()}
    if wanted:
        if wanted not in topics:
            raise SystemExit(f"{wanted} not in {path.name}; topics: {topics}")
        return wanted, topics[wanted]
    for t, name in topics.items():
        if name in IMAGE_SCHEMAS:
            return t, name
    raise SystemExit(f"no image topic in {path.name}; topics: {topics}")


def decode_image(d: bytes) -> np.ndarray:
    """Decode a CDR little-endian sensor_msgs/msg/Image into a BGR uint8 array."""
    if d[1] != 1:
        raise ValueError("only little-endian CDR supported")
    o = 4 + 8  # encapsulation header + stamp (sec, nanosec)
    _, o = _string(d, o)  # frame_id
    o = (o + 3) & ~3
    h, w = struct.unpack_from("<II", d, o)
    enc, o = _string(d, o + 8)
    o = (o + 1 + 3) & ~3  # is_bigendian (uint8) then align
    step, n = struct.unpack_from("<II", d, o)
    raw = np.frombuffer(d, np.uint8, n, o + 8).reshape(h, step)
    ch, code = CONVERSIONS[enc]
    img = raw[:, : w * ch].reshape(h, w, ch) if ch > 1 else raw[:, :w]
    return img.copy() if code is None else cv2.cvtColor(img, code)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mcap", type=Path, default=ROOT / "inputVideosNov10-12" / "raw_30sec_0.mcap")
    ap.add_argument("--topic", default=None, help="default: first Image/CompressedImage topic")
    ap.add_argument("--weights", type=Path, default=None, help="default: newest best.pt")
    ap.add_argument("--imgsz", type=int, default=960, help="inference size (newest model trained at 960)")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    args.topic, schema = pick_topic(args.mcap, args.topic)
    decode = decode_compressed if schema.endswith("CompressedImage") else decode_image
    print(f"topic: {args.topic} ({schema})")
    weights = args.weights or newest_weights()
    out = args.out or ROOT / "outputVideos" / f"{args.mcap.stem}_yolo.mp4"
    print(f"weights: {weights}")
    model = YOLO(str(weights))

    # Stream frame by frame (long recordings don't fit in memory). fps comes from the first pass over
    # log times only, which is cheap compared with decoding + inference.
    with open(args.mcap, "rb") as f:
        stamps = [m.log_time for _, _, m in make_reader(f).iter_messages(topics=[args.topic])]
    if not stamps:
        raise SystemExit(f"no messages on {args.topic}")
    span = (stamps[-1] - stamps[0]) / 1e9
    fps = (len(stamps) - 1) / span if span > 0 else 10.0
    print(f"{len(stamps)} frames, {span:.2f}s -> {fps:.2f} fps")

    writer = None
    t0 = time.time()
    resized = 0
    total_dets = frames_with_dets = 0
    with open(args.mcap, "rb") as f:
        for i, (_, _, msg) in enumerate(make_reader(f).iter_messages(topics=[args.topic])):
            frame = decode(msg.data)
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                print(f"resolution {w}x{h}")
            elif frame.shape[:2] != (h, w):  # VideoWriter silently drops frames of another size
                frame = cv2.resize(frame, (w, h))
                resized += 1
            res = model.predict(frame, imgsz=args.imgsz, conf=args.conf, verbose=False)[0]
            n = len(res.boxes)
            total_dets += n
            frames_with_dets += n > 0
            vis = res.plot()
            cv2.putText(vis, f"frame {i}  dets {n}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            writer.write(vis)
            if i % 200 == 0:
                print(f"  frame {i}/{len(stamps)} | {time.time() - t0:.0f}s elapsed", flush=True)
    writer.release()
    print(f"wrote {out}: {total_dets} detections, {frames_with_dets}/{len(stamps)} frames with >=1"
          + (f", {resized} frames resized to {w}x{h}" if resized else ""))


if __name__ == "__main__":
    main()
