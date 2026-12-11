"""Lossy-compress an annotated video with ffmpeg, optionally downscaling and/or dropping frames.

  python3 scripts/compress_video.py raw_30fps_60sec_0_yolo.mp4 --codec x265 --crf 28            # -> *_x265_crf28.mp4
  python3 scripts/compress_video.py raw_30fps_60sec_0_yolo.mp4 --codec x264 --crf 28 --scale 480 --fps 15
  python3 scripts/compress_video.py raw_30fps_60sec_0_yolo.mp4 --ladder                         # sample grid + SSIM table

CRF (constant rate factor) is the quality knob: higher = smaller file, lower quality; ~+6 roughly halves the size.
SSIM (structural similarity) compares each encode with the input frame by frame: 1.0 = identical, >0.95 is
usually hard to tell apart by eye. Needs ffmpeg on PATH (brew install ffmpeg).
"""
from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path

CODECS = {"x264": ["-c:v", "libx264", "-preset", "slow"], "x265": ["-c:v", "libx265", "-preset", "slow", "-tag:v", "hvc1"]}
LADDER = [  # (codec, crf, scale, fps)
    ("x264", 23, None, None),
    ("x264", 28, None, None),
    ("x264", 33, None, None),
    ("x265", 28, None, None),
    ("x265", 32, None, None),
    ("x265", 36, None, None),
    ("x265", 30, 480, None),
    ("x265", 30, None, 15),
    ("x265", 32, 480, 15),
]


def out_name(src: Path, codec: str, crf: int, scale: int | None, fps: float | None, out_dir: Path) -> Path:
    tag = f"{codec}_crf{crf}" + (f"_{scale}p" if scale else "") + (f"_{fps:g}fps" if fps else "")
    return out_dir / f"{src.stem}_{tag}.mp4"


def src_fps(src: Path) -> float:
    rate = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=r_frame_rate",
                           "-of", "csv=p=0", str(src)], capture_output=True, text=True, check=True).stdout.strip()
    num, den = rate.split("/")
    return float(num) / float(den)


def encode(src: Path, dst: Path, codec: str, crf: int, scale: int | None, fps: float | None) -> None:
    vf = []
    if fps and fps >= src_fps(src):
        fps = None  # never raise the frame rate (would just duplicate frames)
    if fps:
        vf.append(f"fps={fps}")
    if scale:
        vf.append(f"scale=-2:{scale}:flags=area")  # keep aspect, even width
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), *CODECS[codec], "-crf", str(crf),
           "-pix_fmt", "yuv420p", "-an", "-movflags", "+faststart"]
    if codec == "x265":
        cmd += ["-x265-params", "log-level=error"]
    if vf:
        cmd += ["-vf", ",".join(vf)]
    subprocess.run([*cmd, str(dst)], check=True)


def ssim(src: Path, enc: Path) -> float:
    """Mean SSIM of the encode vs the source, both brought to the source size and the encode's frame rate."""
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                            "-of", "csv=p=0", str(src)], capture_output=True, text=True, check=True).stdout
    w, h = probe.strip().split(",")[:2]
    rate = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=r_frame_rate",
                           "-of", "csv=p=0", str(enc)], capture_output=True, text=True, check=True).stdout.strip()
    graph = f"[0:v]scale={w}:{h}:flags=bicubic,setpts=PTS-STARTPTS[a];[1:v]fps={rate},setpts=PTS-STARTPTS[b];[a][b]ssim"
    err = subprocess.run(["ffmpeg", "-i", str(enc), "-i", str(src), "-lavfi", graph, "-f", "null", "-"],
                         capture_output=True, text=True).stderr
    m = re.findall(r"All:([0-9.]+)", err)
    return float(m[-1]) if m else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path)
    ap.add_argument("--codec", choices=CODECS, default="x265")
    ap.add_argument("--crf", type=int, default=28)
    ap.add_argument("--scale", type=int, default=None, help="output height in px (default: keep)")
    ap.add_argument("--fps", type=float, default=None, help="max output frame rate (default: keep)")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--ladder", action="store_true", help="encode the sample grid and print size + SSIM")
    args = ap.parse_args()

    src = args.src.resolve()
    out_dir = args.out_dir or (src.parent / "compression_samples" if args.ladder else src.parent)
    out_dir.mkdir(exist_ok=True)
    jobs = LADDER if args.ladder else [(args.codec, args.crf, args.scale, args.fps)]
    base = src.stat().st_size
    print(f"{'file':<52} {'MB':>7} {'ratio':>6} {'SSIM':>6}")
    print(f"{src.name:<52} {base / 1e6:7.1f} {'1.0x':>6} {'1':>6}")
    for codec, crf, scale, fps in jobs:
        dst = out_name(src, codec, crf, scale, fps, out_dir)
        encode(src, dst, codec, crf, scale, fps)
        size = dst.stat().st_size
        print(f"{dst.name:<52} {size / 1e6:7.1f} {base / size:5.1f}x {ssim(src, dst):6.4f}", flush=True)


if __name__ == "__main__":
    main()
