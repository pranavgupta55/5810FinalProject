"""Evaluate the per-resolution teachers exactly like the students, so the plots can show them as a reference.

  .venv/bin/python3 scripts/eval_teachers.py --out reports/sweep        # writes teachers.csv

Teachers: weights/teacher-n-<res>.pt (YOLO11n; 960 = the original, others fine-tuned from it at that resolution in
distill-probe-v2). Same val set, metrics and latency method as eval_students.py.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from eval_students import ROOT, latency_ms

RES = (160, 320, 480, 640, 960)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    import torch
    from ultralytics import YOLO
    from ultralytics.utils.torch_utils import get_flops

    torch.set_num_threads(4)
    rows = []
    for res in RES:
        model = YOLO(str(ROOT / "weights" / f"teacher-n-{res}.pt"))
        r = model.val(data=str(ROOT / "data" / f"wide2-{res}-v1" / "data.yaml"), imgsz=res, batch=16, device="cpu",
                      plots=False, verbose=False)
        row = {"run": f"teacher-n-{res}", "arch": "teacher (YOLO11n)", "mode": "teacher", "res": res,
               "params": sum(p.numel() for p in model.model.parameters()),
               "gflops": round(get_flops(model.model, res), 3),
               "map50": round(float(r.box.map50), 4), "map50_95": round(float(r.box.map), 4),
               "cpu_ms": round(latency_ms(model, res, "cpu"), 2)}
        if torch.backends.mps.is_available():
            row["mps_ms"] = round(latency_ms(model, res, "mps"), 2)
        rows.append(row)
        print(row, flush=True)
    with open(a.out / "teachers.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {a.out / 'teachers.csv'}")


if __name__ == "__main__":
    main()
