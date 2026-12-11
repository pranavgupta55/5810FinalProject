"""Plan the sweep from the distill-probe-v2 timings: route each run to CPU or GPU and pack GPU runs into jobs.

  python3 scripts/plan_sweep.py --epochs 25            # writes configs/routing.json and prints the plan

Every (arch, res) has a KD run and a GT twin (100 runs). Rules (OSPoolTesting/runFindings/2026-11-14_distill-probe-v2.md):
  - KD always on GPU (on CPU the teacher forward made KD ~8x slower than GT, distill-smoke-v1).
  - GT on CPU when the estimated EPYC time (s/epoch x epochs) fits --cpu-budget; otherwise on GPU.
  - GPU slots are scarce (one site, 9-18 min waits), so GPU runs of the same resolution (same dataset tar) are packed
    first-fit-decreasing into jobs of at most --gpu-budget estimated seconds, run one after another.
The estimates are rough fits to 13 CPU and 8 GPU probe runs; constants below say where each came from.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = (160, 320, 480, 640, 960)
ARCHS = ["stock-n"] + [f"{t}-{s}" for t in ("2p6M", "260k", "26k") for s in ("default", "deep", "p2")]

# CPU GT s/epoch on 8-CPU AMD EPYC 9654P/9554P: s = c0 + c1 * (res/160)^2, fitted per tier on the default shape.
CPU_FIT = {"26k": (7.5, 2.5), "260k": (8.2, 3.7), "2p6M": (10.9, 11.2)}
SHAPE = {"default": 1.0, "deep": 1.2, "p2": 1.4}  # p2: 77.1 vs 56.5 s at 2p6M@320; deep: guess (not probed)
STOCK = 0.8  # stock-n@320 45.0 s vs 2p6M-default@320 56.5 s
# GPU s/epoch on a Quadro RTX 6000 with 7 workers: floor for small work, then linear in GFLOPs at the run's resolution.
# Anchors: teacher-ft 2.6M@640 (6.5 GFLOPs) 12.9 s; GT 2p6M-default@960 34.9 s; KD 2p6M-p2@960 56.1 s; small KD 15 s.
GPU_BASE, GPU_W0, GPU_SLOPE, GPU_FLOOR_GT, GPU_FLOOR_KD = 12.9, 6.5, 2.6, 13.0, 15.0
TEACHER_GF640 = 6.5
RUN_OVERHEAD_S = 45  # per run: model build, dataset scan, final val, best.pt save


def cpu_epoch_s(arch: str, res: int) -> float:
    if arch == "stock-n":
        c0, c1 = CPU_FIT["2p6M"]
        return STOCK * (c0 + c1 * (res / 160) ** 2)
    tier, shape = arch.split("-")
    c0, c1 = CPU_FIT[tier]
    return SHAPE[shape] * (c0 + c1 * (res / 160) ** 2)


def gpu_epoch_s(arch: str, res: int, mode: str, gf640: dict) -> float:
    scale = (res / 640) ** 2
    # student GFLOPs at this res, plus the teacher's forward-only pass (~1/3 of a training step) for KD
    w = gf640[arch] * scale + (TEACHER_GF640 * scale / 3 if mode == "kd" else 0)
    est = GPU_BASE + GPU_SLOPE * (w - GPU_W0)
    return max(GPU_FLOOR_KD if mode == "kd" else GPU_FLOOR_GT, est)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--epochs", type=int, required=True)
    ap.add_argument("--cpu-budget", type=float, default=20 * 60, help="max est. seconds for a GT run on CPU")
    ap.add_argument("--gpu-budget", type=float, default=25 * 60, help="max est. seconds of runs packed in a GPU job")
    ap.add_argument("--out", type=Path, default=ROOT / "configs" / "routing.json")
    a = ap.parse_args()

    gf640 = {k: v["gflops_640"] for k, v in json.loads((ROOT / "configs" / "archs.json").read_text()).items()}
    cpu_runs, gpu_runs = [], []
    for arch in ARCHS:
        for res in RES:
            gpu_runs.append({"mode": "kd", "arch": arch, "res": res,
                             "est_s": round(a.epochs * gpu_epoch_s(arch, res, "kd", gf640) + RUN_OVERHEAD_S)})
            c = a.epochs * cpu_epoch_s(arch, res) + RUN_OVERHEAD_S
            if c <= a.cpu_budget:
                cpu_runs.append({"mode": "gt", "arch": arch, "res": res, "est_s": round(c)})
            else:
                gpu_runs.append({"mode": "gt", "arch": arch, "res": res,
                                 "est_s": round(a.epochs * gpu_epoch_s(arch, res, "gt", gf640) + RUN_OVERHEAD_S)})
    jobs = []
    for res in RES:
        bins: list[dict] = []
        for r in sorted((r for r in gpu_runs if r["res"] == res), key=lambda r: -r["est_s"]):
            for b in bins:
                if b["est_s"] + r["est_s"] <= a.gpu_budget:
                    b["runs"].append(r)
                    b["est_s"] += r["est_s"]
                    break
            else:
                bins.append({"res": res, "runs": [r], "est_s": r["est_s"]})
        jobs += bins
    plan = {"epochs": a.epochs, "cpu_budget_s": a.cpu_budget, "gpu_budget_s": a.gpu_budget,
            "source": "OSPoolTesting/runFindings/2026-11-14_distill-probe-v2.md (fits in scripts/plan_sweep.py)",
            "cpu_gt": cpu_runs, "gpu_jobs": jobs}
    a.out.write_text(json.dumps(plan, indent=1) + "\n")
    print(f"epochs {a.epochs}: {len(cpu_runs)} GT runs on CPU (longest est {max(r['est_s'] for r in cpu_runs) / 60:.0f}"
          f" min), {len(gpu_runs)} runs on GPU packed into {len(jobs)} GPU jobs "
          f"(longest est {max(j['est_s'] for j in jobs) / 60:.0f} min)")
    for j in jobs:
        print(f"  gpu @{j['res']:>3}: {j['est_s'] / 60:4.1f} min  " +
              " + ".join(f"{r['mode']}:{r['arch']}" for r in j["runs"]))
    print("  cpu gt: " + ", ".join(f"{r['arch']}@{r['res']}" for r in cpu_runs))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
