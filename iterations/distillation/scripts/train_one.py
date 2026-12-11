"""Train one student (KD or ground-truth only) or fine-tune the teacher, and write a small, self-describing output dir.

  python3 scripts/train_one.py --mode kd --arch 260k-default --res 160 --data data/wide2-160-v1/data.yaml \
      --teacher weights/teacher-n-160.pt --epochs 20 --out runs/local
  python3 scripts/train_one.py --mode gt --arch 260k-default --res 160 --data ... --epochs 20 --out runs/local
  python3 scripts/train_one.py --mode teacher-ft --res 320 --data data/wide2-320-v1/data.yaml \
      --teacher weights/teacher-n-960.pt --epochs 10 --out runs/local

Modes:
  kd          student from scratch + Ultralytics' built-in distillation (`distill_model=`): score-weighted L2 between
              the student's and teacher's neck features (P-levels feeding the Detect head), through a learned 1x1
              projector per level, weighted by the teacher's class confidence. Loss = detection loss + dis * that.
  gt          the same student, same seed and settings, no teacher (the ground-truth-only twin).
  teacher-ft  fine-tune the teacher checkpoint at --res (starts from its weights).

Patches applied here (all local to this process, nothing in site-packages is edited):
  * channel divisor for the shrunk archs (see archs.py);
  * P2 students: their feature levels are at strides 4/8/16 vs the teacher's 8/16/32, so the student map is average-
    pooled to the teacher's grid before the L2 (Ultralytics would otherwise crash on the size mismatch);
  * CPU threads: Ultralytics sets torch threads (and its own thread pools) to min(8, os.cpu_count()-1), ignoring
    OMP_NUM_THREADS. On the OSPool os.cpu_count() is the whole machine, so we pin everything to --threads
    (default: OMP_NUM_THREADS, which HTCondor sets to request_cpus);
  * dataloader workers on CPU: Ultralytics forces workers=0 for device=cpu; --workers N keeps N worker processes;
  * dataloader start method (--mp-start): Linux forks workers by default, after this process has loaded CUDA and
    the teacher, so each worker's RSS counts the parent's ~6 GB again. HTCondor enforces request_memory on that summed
    RSS (distill-sweep-v2 pack 0: 47 GB counted for 8 processes), so GPU jobs use spawn: fresh worker processes, as
    on macOS, where spawn is already the default;
  * AMP check skipped (assumed OK): on CUDA, Ultralytics downloads yolo26n.pt to test mixed precision. Jobs may be
    offline (YOLO_OFFLINE=1 is set by the job wrapper); only ConnectionError is caught there, so anything else
    would crash the run. A40 / RTX 6000-class GPUs (compute capability >= 7.5) support AMP.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import socket
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def pin_threads(n: int) -> None:
    """Make torch and every Ultralytics thread pool use n threads (call before importing ultralytics' trainer)."""
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS"):
        os.environ[k] = str(n)
    import torch
    import ultralytics.data.base as dbase
    import ultralytics.data.dataset as dds
    import ultralytics.utils as uu
    import ultralytics.utils.torch_utils as tu

    for mod in (uu, tu, dbase, dds):
        if hasattr(mod, "NUM_THREADS"):
            mod.NUM_THREADS = n
    torch.set_num_threads(n)
    torch.set_num_interop_threads(1)


def patch_kd_spatial() -> None:
    """Pool student features to the teacher's grid when they differ (P2 students)."""
    import torch.nn.functional as F
    from ultralytics.nn import distill_model as dm

    orig = dm.DistillationModel.loss_sl2

    def loss_sl2(self, student_feat, teacher_feat, feat_idx, teacher_scores):
        if student_feat.shape[-2:] != teacher_feat.shape[-2:]:
            student_feat = F.adaptive_avg_pool2d(student_feat, teacher_feat.shape[-2:])
        return orig(self, student_feat, teacher_feat, feat_idx, teacher_scores)

    dm.DistillationModel.loss_sl2 = loss_sl2


def device_info(device: str) -> dict:
    import torch

    info = {"host": socket.gethostname(), "python": platform.python_version(), "torch": torch.__version__,
            "device": device, "torch_threads": torch.get_num_threads(),
            "omp_env": os.environ.get("OMP_NUM_THREADS"), "os_cpu_count": os.cpu_count()}
    try:
        info["cpu_model"] = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if "model name" in l)
    except Exception:
        info["cpu_model"] = platform.processor()
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info.update(gpu=p.name, gpu_mem_gb=round(p.total_memory / 1e9, 1), gpu_cap=f"{p.major}.{p.minor}")
    return info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("kd", "gt", "teacher-ft"), required=True)
    ap.add_argument("--arch", help="name in configs/archs (or a yaml path); not used for teacher-ft")
    ap.add_argument("--res", type=int, required=True)
    ap.add_argument("--data", required=True, help="data.yaml")
    ap.add_argument("--teacher", help="teacher .pt (kd: distill_model; teacher-ft: starting weights)")
    ap.add_argument("--epochs", type=int, required=True)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default=None, help="cpu | mps | 0 (default: 0 if CUDA else cpu)")
    ap.add_argument("--threads", type=int, default=int(os.environ.get("OMP_NUM_THREADS", "4")))
    ap.add_argument("--workers", type=int, default=0, help="dataloader worker processes")
    ap.add_argument("--fraction", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dis", type=float, default=6.0, help="distillation loss weight (Ultralytics default 6.0)")
    ap.add_argument("--time-cap", type=float, default=None, help="hours; safety cap only (overrides epochs)")
    ap.add_argument("--cache", default="ram", choices=("ram", "disk", "false"))
    ap.add_argument("--out", default="runs/local")
    ap.add_argument("--name", default=None)
    ap.add_argument("--val-workers", type=int, default=None,
                    help="validation loader workers, rounded up to even (default: Ultralytics' 2 x --workers)")
    ap.add_argument("--mp-start", choices=("fork", "spawn", "forkserver"), default=None,
                    help="dataloader worker start method (default: the platform's)")
    a = ap.parse_args()

    pin_threads(a.threads)
    import torch

    if a.mp_start:
        torch.multiprocessing.set_start_method(a.mp_start, force=True)
    import yaml

    device = a.device or ("0" if torch.cuda.is_available() else "cpu")
    name = a.name or (f"teacher-n-{a.res}" if a.mode == "teacher-ft" else f"{a.arch}-{a.res}-{a.mode}")
    out_root = Path(a.out).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    from ultralytics import YOLO
    from ultralytics.models.yolo.detect import DetectionTrainer

    import archs

    import ultralytics.engine.trainer as utrainer

    utrainer.check_amp = lambda model: True  # see module docstring

    if a.mode == "teacher-ft":
        model = YOLO(a.teacher)
        arch_info = {"arch": "teacher-n", "params": sum(p.numel() for p in model.model.parameters())}
    else:
        ypath = Path(a.arch) if a.arch.endswith(".yaml") else HERE.parent / "configs" / "archs" / f"{a.arch}.yaml"
        cfg = yaml.safe_load(ypath.read_text())
        archs.patch_channel_divisor(cfg.get("channel_divisor", 8))  # stays on: the trainer rebuilds from yaml
        model = YOLO(str(ypath))
        arch_info = {"arch": ypath.stem, "params": sum(p.numel() for p in model.model.parameters()),
                     "width": cfg["width_multiple"], "depth": cfg["depth_multiple"], "reg_max": cfg.get("reg_max", 16)}
        if a.mode == "kd":
            patch_kd_spatial()

    workers, val_workers = a.workers, a.val_workers

    class Trainer(DetectionTrainer):
        """Keeps --workers on cpu/mps (Ultralytics forces 0 there); --val-workers for the val loader, which Ultralytics
        gives 2 x workers (each one more process counted against request_memory)."""

        def __init__(self, *args, **kw):
            super().__init__(*args, **kw)
            self.args.workers = workers

        def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode="train"):
            if mode == "train" or val_workers is None:
                return super().get_dataloader(dataset_path, batch_size, rank, mode)
            self.args.workers = (val_workers + 1) // 2  # Ultralytics doubles it for val
            try:
                return super().get_dataloader(dataset_path, batch_size, rank, mode)
            finally:
                self.args.workers = workers

    timing = {"epochs": []}
    t0 = time.time()
    state = {"t": t0}

    def on_train_epoch_end(trainer):  # before validation
        state["train_end"] = time.time()

    def on_epoch_end(trainer):  # after validation
        now = time.time()
        timing["epochs"].append({"epoch": trainer.epoch + 1, "seconds": round(now - state["t"], 2),
                                 "train_seconds": round(state.get("train_end", now) - state["t"], 2)})
        state["t"] = now

    model.add_callback("on_train_epoch_end", on_train_epoch_end)
    model.add_callback("on_fit_epoch_end", on_epoch_end)
    train_kw = dict(data=str(Path(a.data).resolve()), imgsz=a.res, epochs=a.epochs, batch=a.batch, device=device,
                    workers=workers, fraction=a.fraction, seed=a.seed, deterministic=True, patience=1000,
                    close_mosaic=max(1, a.epochs // 5), cache=False if a.cache == "false" else a.cache,
                    project=str(out_root), name=name, exist_ok=True, plots=False, verbose=False, val=True)
    if a.time_cap:
        train_kw["time"] = a.time_cap
    if a.mode == "kd":
        train_kw.update(distill_model=str(Path(a.teacher).resolve()), dis=a.dis)
    if a.mode == "teacher-ft":
        train_kw["pretrained"] = True

    info = {"mode": a.mode, "res": a.res, "seed": a.seed, "epochs_requested": a.epochs, "batch": a.batch,
            "fraction": a.fraction, "teacher": Path(a.teacher).name if a.teacher else None, **arch_info,
            "env": device_info(device), "start_unix": t0}
    rc = 0
    try:
        model.train(trainer=Trainer, **train_kw)
    except Exception as e:  # keep partial outputs + the error in summary.json
        import traceback

        traceback.print_exc()
        info["error"] = repr(e)
        rc = 1
    run_dir = out_root / name
    info["wall_seconds"] = round(time.time() - t0, 1)
    info["timing"] = timing
    if timing["epochs"]:
        med = lambda k: sorted(e[k] for e in timing["epochs"])[len(timing["epochs"]) // 2]
        info["median_epoch_seconds"] = med("seconds")  # train + val
        info["median_train_seconds"] = med("train_seconds")
        info["train_images_per_s"] = round(2700 * a.fraction / info["median_train_seconds"], 2)
    res_csv = run_dir / "results.csv"
    if res_csv.exists():
        rows = res_csv.read_text().strip().splitlines()
        hdr, last = rows[0].split(","), rows[-1].split(",")
        info["final"] = {h.strip(): float(v) for h, v in zip(hdr, last) if h.strip().startswith("metrics/")}
        info["epochs_done"] = len(rows) - 1
    (run_dir / "weights" / "last.pt").unlink(missing_ok=True)  # keep only best.pt (outputs return to /home)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "summary.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps({k: info.get(k) for k in ("mode", "arch", "res", "epochs_done", "median_epoch_seconds", "median_train_seconds",
                                                "train_images_per_s", "final", "error")}))
    sys.exit(rc)


if __name__ == "__main__":
    main()
