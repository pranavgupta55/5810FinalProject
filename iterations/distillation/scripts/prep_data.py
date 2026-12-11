"""Make per-resolution copies of the v2_3000_wide2 dataset under data/, plus a tarball of each for OSDF.

The source (IARCdatasetGenerationV2) is read only: images are read, never written, and training always points at
these copies so Ultralytics writes its labels.cache files here instead of next to the original labels.

  python3 scripts/prep_data.py                       # all of 160 320 480 640 960, + tarballs
  python3 scripts/prep_data.py --res 160 --no-tar

Images are 960x960 in the source; each copy is resized with INTER_AREA (good for downscaling) to res x res and saved
as JPEG quality 95 (images already at res are copied byte for byte). YOLO labels are normalised (0..1), so they're copied unchanged.
"""
from __future__ import annotations

import argparse
import shutil
import tarfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT.parent / "IARCdatasetGenerationV2" / "output_dataset" / "v2_3000_wide2"
DATA_VERSION = "v1"  # bump when the copy recipe changes (OSDF caches by filename)


def _resize(job: tuple[str, str, int]) -> None:
    src, dst, res = job
    im = cv2.imread(src)
    if im.shape[:2] == (res, res):  # already the right size: copy the bytes, don't re-encode (that grows them)
        shutil.copyfile(src, dst)
        return
    im = cv2.resize(im, (res, res), interpolation=cv2.INTER_AREA)
    cv2.imwrite(dst, im, [cv2.IMWRITE_JPEG_QUALITY, 95])


def name_for(res: int) -> str:
    return f"wide2-{res}-{DATA_VERSION}"


def make(res: int, tar: bool) -> Path:
    out = ROOT / "data" / name_for(res)
    jobs = []
    for split in ("train", "val"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        for img in sorted((SRC / "images" / split).glob("*.jpg")):
            dst = out / "images" / split / img.name
            if not dst.exists():
                jobs.append((str(img), str(dst), res))
            lab = SRC / "labels" / split / (img.stem + ".txt")
            if lab.exists():
                shutil.copyfile(lab, out / "labels" / split / lab.name)
    with ProcessPoolExecutor(8) as ex:
        list(ex.map(_resize, jobs, chunksize=64))
    # no "path:" key: Ultralytics then uses the yaml's own folder ("path: ." would resolve against the cwd)
    (out / "data.yaml").write_text("train: images/train\nval: images/val\nnames:\n  0: pfm1\n")
    n = sum(1 for _ in (out / "images" / "train").glob("*.jpg"))
    print(f"{out.name}: {n} train images ({len(jobs)} written)")
    if tar:
        t = ROOT / "data" / f"{out.name}.tar"
        with tarfile.open(t, "w") as tf:  # jpgs don't compress further; plain tar is faster to unpack
            for sub in ("images", "labels", "data.yaml"):
                tf.add(out / sub, arcname=f"{out.name}/{sub}")
        print(f"  {t.name}: {t.stat().st_size / 1e6:.0f} MB")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--res", type=int, nargs="+", default=[160, 320, 480, 640, 960])
    ap.add_argument("--no-tar", action="store_true")
    a = ap.parse_args()
    for r in a.res:
        make(r, not a.no_tar)


if __name__ == "__main__":
    main()
