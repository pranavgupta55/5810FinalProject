"""Write the quant-v5 DAGMan files: ospool/quant.dag (the 15 jobs quant-v3/v4 didn't finish) and ospool/smoke.dag.

Each torch node (quant-torch.sub, GPU) is the PARENT of its ONNX Runtime nodes (quant-ort.sub, CPU); a child receives
the parent's results/outputs_<tag>.tar.gz. Groups per tag (job_quant.ORT_GROUPS):
  ptq-*          base mm / pct / ent, sq mm / pct        (5 children)
  qat-* (960 px) qat mm / pct                            (2: their base recipes equal the ptq tag's)
  lr640/lr480-*  base mm / pct, qat mm / pct             (4)

MEMORY REQUESTS ARE PLACEHOLDERS until the smoke DAG has measured real peaks (results.json "_memory" per phase and the
HTCondor MemoryUsage of each node): torch ptq 8 GB, torch train 10 GB, ort 8 GB. Edit MEM below and rerun.

  python3 scripts/make_dag.py
"""
from __future__ import annotations

from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "ospool"
MEM = {"ptq": "8GB", "train": "10GB", "ort": "8GB"}  # placeholders: set from the smoke DAG's measured peaks
# The smoke exists to measure peaks, so it gets headroom: a node over its request is removed and measures nothing.
SMOKE_MEM = {"ptq": "12GB", "train": "12GB", "ort": "10GB"}
CPUS = {"ptq": 4, "train": 6}
# GPU-memory floor (gpus_minimum_memory) from measured GpusMemory (quant-v1/v3 usage tables): ptq 2.0-3.7 GB,
# QAT / low-res training 2.9-8.9 GB, except qat-tinyvit at 960 px 14.9 GB. GPUs come as 8 / 10.8 / 11-12 / 16 / 24 GB,
# so a floor just above a size drops that whole class (runFindings lesson 26).
GPUMEM = {"ptq": "8GB", "train": "10GB"}
GPUMEM_TAG = {"qat-tinyvit-c1": "16GB", "qat-tinyvit-c2": "16GB"}
WEIGHTS = {"tinyvit": "tiny_vit_5m_224.safetensors", "pvt": "pvt_v2_b0.safetensors"}
PREFIX = {"base": "", "sq": "sq-", "qat": "qat-"}


def torch_node(tag, kind, files, args):
    return {"tag": tag, "kind": kind, "files": files, "args": args}


def ort_nodes(parent, arch, imgsz, groups, extra=""):
    out = []
    for prefix, group in groups:
        onnx = f"parent/{parent}/onnx/{PREFIX[prefix]}ort-fp32.onnx"
        out.append({"tag": f"{parent}__{prefix}-{group}", "parent": parent,
                    "args": f"--mode ort --arch {arch} --imgsz {imgsz} --onnx {onnx} --prefix {prefix} --group {group}"
                            + (f" {extra}" if extra else "")})
    return out


PTQ_GROUPS = [("base", "mm"), ("base", "pct"), ("base", "ent"), ("sq", "mm"), ("sq", "pct")]
QAT_GROUPS = [("qat", "mm"), ("qat", "pct")]
LR_GROUPS = [("base", "mm"), ("base", "pct"), ("qat", "mm"), ("qat", "pct")]


def full_plan():
    plan = []
    for c in ("c1", "c2"):
        for a in ("tinyvit", "vit", "pvt"):
            ck = f"ckpt-{a}-e60-{c}.pt"
            t = f"ptq-{a}-{c}"
            plan.append((torch_node(t, "ptq", ck, f"--mode ptq --stage torch --arch {a} --ckpt {ck}"),
                         ort_nodes(t, a, 960, PTQ_GROUPS)))
    for a, c in (("tinyvit", "c1"), ("vit", "c1"), ("tinyvit", "c2"), ("vit", "c2"), ("pvt", "c2")):
        ck = f"ckpt-{a}-e60-{c}.pt"
        t = f"qat-{a}-{c}"
        plan.append((torch_node(t, "train", ck, f"--mode train --stage torch --arch {a} --ckpt {ck} --qat-epochs 10"),
                     ort_nodes(t, a, 960, QAT_GROUPS)))
    for r in (640, 480):
        for a in ("pvt", "tinyvit"):
            t = f"lr{r}-{a}-c2"
            w = WEIGHTS[a]
            plan.append((torch_node(t, "train", w, f"--mode train --stage torch --arch {a} --weights {w} --imgsz {r} "
                                                   f"--train-epochs 60 --qat-epochs 10"),
                         ort_nodes(t, a, r, LR_GROUPS)))
    return plan


def smoke_plan():
    """Full 300 val images (memory realistic) but few calibration images / epochs (the calibration peak is per image,
    so --n-calib 8 measures the same peak as 128)."""
    plan = []
    t = "smoke-ptq-pvt"
    plan.append((torch_node(t, "ptq", "ckpt-pvt-e60-c1.pt",
                            "--mode ptq --stage torch --arch pvt --ckpt ckpt-pvt-e60-c1.pt --n-calib 8 --n-sens 8"),
                 ort_nodes(t, "pvt", 960, PTQ_GROUPS, "--n-calib 8")))
    t = "smoke-qat-vit"
    plan.append((torch_node(t, "train", "ckpt-vit-e60-c1.pt",
                            "--mode train --stage torch --arch vit --ckpt ckpt-vit-e60-c1.pt --qat-epochs 1 "
                            "--fraction 0.05 --n-calib 8"),
                 ort_nodes(t, "vit", 960, QAT_GROUPS, "--n-calib 8")))
    t = "smoke-lr480-tinyvit"
    plan.append((torch_node(t, "train", WEIGHTS["tinyvit"],
                            f"--mode train --stage torch --arch tinyvit --weights {WEIGHTS['tinyvit']} --imgsz 480 "
                            "--train-epochs 1 --qat-epochs 1 --fraction 0.05 --n-calib 8"),
                 ort_nodes(t, "tinyvit", 480, LR_GROUPS, "--n-calib 8")))
    return plan


def write(plan, path, title, mem=MEM):
    lines = [f"# {title}", "# Written by IARCtesting/quantization/scripts/make_dag.py; submit from the job folder with",
             f"#   condor_submit_dag {path.name}",
             f"# Memory requests: torch ptq {mem['ptq']}, torch train {mem['train']}, ort {mem['ort']}.", ""]
    n_t = n_o = 0
    for t, children in plan:
        node = f"T_{t['tag']}"
        lines += [f"JOB {node} quant-torch.sub",
                  f'VARS {node} tag="{t["tag"]}" mem="{mem[t["kind"]]}" '
                  f'gpumem="{GPUMEM_TAG.get(t["tag"], GPUMEM[t["kind"]])}" cpus="{CPUS[t["kind"]]}" '
                  f'files="{t["files"]}" args="{t["args"]}"',
                  f"RETRY {node} 1"]
        n_t += 1
        kids = []
        for o in children:
            on = f"O_{o['tag']}"
            kids.append(on)
            lines += [f"JOB {on} quant-ort.sub",
                      f'VARS {on} tag="{o["tag"]}" parent="{o["parent"]}" mem="{mem["ort"]}" args="{o["args"]}"',
                      f"RETRY {on} 1"]
            n_o += 1
        lines += [f"PARENT {node} CHILD {' '.join(kids)}", ""]
    path.write_text("\n".join(lines))
    print(f"wrote {path}: {n_t} torch + {n_o} ort nodes")


if __name__ == "__main__":
    write(full_plan(), OUT / "quant.dag", "quant-v5: the 15 unfinished quant jobs, torch (GPU) nodes + ONNX Runtime (CPU) children")
    write(smoke_plan(), OUT / "smoke.dag", "quant-v5 smoke: full val set, 8 calibration images, 1 epoch", SMOKE_MEM)
