"""Convert the camera stream in an MCAP file to a plain (un-annotated) compressed MP4.

  .venv/bin/python scripts/mcap_to_mp4.py inputVideosDec5/7m_straight_*.mcap      # -> next to the .mcap
  .venv/bin/python scripts/mcap_to_mp4.py inputVideosDec5/*.mcap --crf 26 --fps 0  # fps 0 = keep the native rate

Frames are decoded with the same code as run_yolo_on_mcap.py and piped as raw BGR into ffmpeg, encoded with the
same settings as compress_video.py (default H.265, CRF 30, capped at 15 fps). Output name:
<stem>_<codec>_crf<crf>[_<fps>fps].mp4. Files whose output already exists are skipped.
"""
from __future__ import annotations

import argparse
import subprocess
import time
from pathlib import Path

import cv2
from mcap.reader import make_reader

from compress_video import CODECS
from run_yolo_on_mcap import decode_compressed, decode_image, pick_topic


def convert(mcap: Path, topic: str | None, codec: str, crf: int, fps_cap: float, out_dir: Path | None) -> None:
    topic, schema = pick_topic(mcap, topic)
    decode = decode_compressed if schema.endswith("CompressedImage") else decode_image
    with open(mcap, "rb") as f:
        stamps = [m.log_time for _, _, m in make_reader(f).iter_messages(topics=[topic])]
    span = (stamps[-1] - stamps[0]) / 1e9
    fps = (len(stamps) - 1) / span if span > 0 else 10.0
    cap = fps_cap if 0 < fps_cap < fps else None
    out = (out_dir or mcap.parent) / (f"{mcap.stem}_{codec}_crf{crf}" + (f"_{cap:g}fps" if cap else "") + ".mp4")
    if out.exists():
        print(f"skip {out.name} (exists)")
        return
    print(f"{mcap.name}: {topic}, {len(stamps)} frames, {span:.1f}s, {fps:.2f} fps -> {out.name}", flush=True)
    t0, proc, size, resized = time.time(), None, None, 0
    with open(mcap, "rb") as f:
        for i, (_, _, msg) in enumerate(make_reader(f).iter_messages(topics=[topic])):
            frame = decode(msg.data)
            if proc is None:
                h, w = frame.shape[:2]
                size = (w, h)
                cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                       "-s", f"{w}x{h}", "-framerate", f"{fps:.4f}", "-i", "-", *CODECS[codec], "-crf", str(crf),
                       "-pix_fmt", "yuv420p", "-an", "-movflags", "+faststart"]
                if codec == "x265":
                    cmd += ["-x265-params", "log-level=error"]
                if cap:
                    cmd += ["-vf", f"fps={cap}"]
                proc = subprocess.Popen([*cmd, str(out)], stdin=subprocess.PIPE)
            elif frame.shape[1::-1] != size:
                frame = cv2.resize(frame, size)
                resized += 1
            proc.stdin.write(frame.tobytes())
            if i % 250 == 0:
                print(f"  frame {i}/{len(stamps)} | {time.time() - t0:.0f}s elapsed", flush=True)
    proc.stdin.close()
    if proc.wait() != 0:
        raise SystemExit(f"ffmpeg failed on {mcap.name}")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB, {time.time() - t0:.0f}s"
          + (f", {resized} frames resized to {size[0]}x{size[1]}" if resized else "") + ")", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mcaps", type=Path, nargs="+")
    ap.add_argument("--topic", default=None, help="default: first Image/CompressedImage topic")
    ap.add_argument("--codec", choices=CODECS, default="x265")
    ap.add_argument("--crf", type=int, default=30)
    ap.add_argument("--fps", type=float, default=15, help="max output fps (0 = keep native)")
    ap.add_argument("--out-dir", type=Path, default=None, help="default: next to each .mcap")
    a = ap.parse_args()
    for k, m in enumerate(a.mcaps, 1):
        print(f"=== {k}/{len(a.mcaps)}", flush=True)
        convert(m, a.topic, a.codec, a.crf, a.fps, a.out_dir)


if __name__ == "__main__":
    main()
