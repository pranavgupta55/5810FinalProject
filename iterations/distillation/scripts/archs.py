"""Student architectures for the distillation sweep: 3 parameter targets x 3 shapes, plus stock YOLO11n.

  python3 scripts/archs.py            # solve widths, write configs/archs/*.yaml + configs/archs.json, print table

Shapes (all YOLO11 blocks, 1 class):
  default  stock YOLO11 layout, detect on P3/P4/P5 (strides 8/16/32), depth multiple 0.50
  deep     same layout, depth multiple 1.00 (twice the C3k2 repeats), narrower to match params
  p2       detect on P2/P3/P4 (strides 4/8/16) for small objects; the backbone still reaches P5 for context

"Shrunk" archs use reg_max 4 (4 DFL bins per box side instead of 16, which lowers the box branch's hard minimum
from 64 to 16 channels) and channel counts rounded to multiples of 2 instead of 8. Ultralytics hard-codes the
multiple of 8 in parse_model, so every process that BUILDS one of these models from YAML must call
`patch_channel_divisor()` first (loading a saved .pt does not rebuild from YAML, so it needs no patch).
The YAML carries `channel_divisor: 2` so the patch knows what to apply.
"""
from __future__ import annotations

import copy
import importlib.resources as ir
import json
import logging
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
TARGETS = {"2p6M": 2.6e6, "260k": 2.6e5, "26k": 2.6e4}
SHAPES = ("default", "deep", "p2")

_P2_HEAD = [  # YOLO11 neck/head rewired to output P2/P3/P4 (layer indices refer to the stock backbone 0..10)
    [-1, 1, "nn.Upsample", [None, 2, "nearest"]],  # 11
    [[-1, 6], 1, "Concat", [1]],  # 12 cat backbone P4
    [-1, 2, "C3k2", [512, False]],  # 13
    [-1, 1, "nn.Upsample", [None, 2, "nearest"]],  # 14
    [[-1, 4], 1, "Concat", [1]],  # 15 cat backbone P3
    [-1, 2, "C3k2", [256, False]],  # 16
    [-1, 1, "nn.Upsample", [None, 2, "nearest"]],  # 17
    [[-1, 2], 1, "Concat", [1]],  # 18 cat backbone P2
    [-1, 2, "C3k2", [128, False]],  # 19 (P2/4 out)
    [-1, 1, "Conv", [128, 3, 2]],  # 20
    [[-1, 16], 1, "Concat", [1]],  # 21
    [-1, 2, "C3k2", [256, False]],  # 22 (P3/8 out)
    [-1, 1, "Conv", [256, 3, 2]],  # 23
    [[-1, 13], 1, "Concat", [1]],  # 24
    [-1, 2, "C3k2", [512, False]],  # 25 (P4/16 out)
    [[19, 22, 25], 1, "Detect", ["nc"]],  # 26
]


def patch_channel_divisor(divisor: int = 2) -> None:
    """Make Ultralytics round scaled channel counts to `divisor` instead of 8 (affects YAML builds only)."""
    import ultralytics.nn.tasks as tasks

    orig = getattr(tasks, "_orig_make_divisible", tasks.make_divisible)
    tasks._orig_make_divisible = orig
    tasks.make_divisible = lambda x, _d: orig(x, divisor)


def unpatch_channel_divisor() -> None:
    import ultralytics.nn.tasks as tasks

    if hasattr(tasks, "_orig_make_divisible"):
        tasks.make_divisible = tasks._orig_make_divisible


def base_yaml() -> dict:
    import ultralytics

    return yaml.safe_load((ir.files(ultralytics) / "cfg/models/11/yolo11.yaml").read_text())


def make_cfg(shape: str, width: float, shrunk: bool = True) -> dict:
    cfg = base_yaml()
    cfg.pop("scales", None)
    depth = 1.0 if shape == "deep" else 0.5
    cfg.update(nc=1, depth_multiple=depth, width_multiple=width, max_channels=1024)
    if shape == "p2":
        cfg["head"] = copy.deepcopy(_P2_HEAD)
    if shrunk:
        cfg.update(reg_max=4, channel_divisor=2)
    return cfg


def build(cfg: dict):
    """Build a DetectionModel from a cfg dict (applies the channel-divisor patch the cfg asks for)."""
    from ultralytics.nn.tasks import DetectionModel

    patch_channel_divisor(cfg.get("channel_divisor", 8))
    try:
        return DetectionModel(copy.deepcopy(cfg), ch=3, nc=1, verbose=False)
    finally:
        unpatch_channel_divisor()


def n_params(cfg: dict) -> int | None:
    try:
        return sum(p.numel() for p in build(cfg).parameters())
    except Exception:  # width so small that some layer gets 0 channels
        return None


def width_table(shape: str, lo: float = 0.01, hi: float = 0.4, step: float = 0.001) -> list[tuple[float, int]]:
    """(width, params) for every width on the grid that builds. Many widths don't: with channels in multiples of 2,
    the C2PSA attention block can get a channel count its head count doesn't divide, so a failed build is skipped,
    not treated as "too small"."""
    out = []
    for i in range(round((hi - lo) / step) + 1):
        w = round(lo + i * step, 3)
        if (n := n_params(make_cfg(shape, w))) is not None:
            out.append((w, n))
    return out


def solve_width(table: list[tuple[float, int]], target: float) -> tuple[float, int]:
    """Valid width whose param count is closest to target (relative error)."""
    return min(table, key=lambda t: abs(t[1] - target) / target)


def flops(cfg: dict, imgsz: int = 640) -> float:
    from ultralytics.utils.torch_utils import get_flops

    return get_flops(build(cfg), imgsz)


def main() -> None:
    logging.getLogger("ultralytics").setLevel(logging.ERROR)
    out_dir = ROOT / "configs" / "archs"
    out_dir.mkdir(parents=True, exist_ok=True)
    table = {}
    stock = make_cfg("default", 0.25, shrunk=False)
    entries = [("stock-n", stock)]
    for shape in SHAPES:
        tab = width_table(shape)
        for tname, target in TARGETS.items():
            w, _ = solve_width(tab, target)
            entries.append((f"{tname}-{shape}", make_cfg(shape, w)))
    entries = [entries[0]] + sorted(entries[1:], key=lambda e: (-TARGETS[e[0].split("-")[0]], SHAPES.index(e[0].split("-")[1])))
    print(f"{'arch':<14} {'width':>6} {'depth':>5} {'reg_max':>7} {'params':>9} {'GFLOPs@640':>10}")
    for name, cfg in entries:
        m = build(cfg)
        n = sum(p.numel() for p in m.parameters())
        g = flops(cfg)
        (out_dir / f"{name}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        table[name] = dict(width=cfg["width_multiple"], depth=cfg["depth_multiple"], reg_max=cfg.get("reg_max", 16),
                           params=n, gflops_640=round(g, 3), yaml=f"configs/archs/{name}.yaml")
        print(f"{name:<14} {cfg['width_multiple']:6.3f} {cfg['depth_multiple']:5.2f} {cfg.get('reg_max', 16):7d} "
              f"{n / 1e6:8.3f}M {g:10.2f}")
    (ROOT / "configs" / "archs.json").write_text(json.dumps(table, indent=2) + "\n")


if __name__ == "__main__":
    main()
