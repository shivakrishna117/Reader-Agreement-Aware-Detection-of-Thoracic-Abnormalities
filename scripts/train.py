"""Train a detector from a config file.

Usage:
  python scripts/train.py --config configs/baseline.yaml --seed 42
  python scripts/train.py --config configs/baseline.yaml --seed 42 --set epochs=1 fraction=0.1 --name smoke
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml
from ultralytics import YOLO

from src.data import ROOT, load_config, resolve, seed_everything


def parse_value(v: str):
    return yaml.safe_load(v)


def cap_val_workers(n: int) -> None:
    """Ultralytics gives validation 2x the training workers. On Windows each worker is a full
    process (~650 MB), which exhausted system memory; validation only reads cached arrays, so cap it."""
    import ultralytics.models.yolo.detect.train as dt
    import ultralytics.models.yolo.detect.val as dv
    for mod in (dt, dv):
        orig = mod.build_dataloader

        def wrapped(dataset, batch, workers, shuffle=True, *a, _orig=orig, **k):
            return _orig(dataset, batch, workers if shuffle else min(workers, n), shuffle, *a, **k)
        mod.build_dataloader = wrapped


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--name", default=None)
    ap.add_argument("--set", nargs="*", default=[], help="override train args, e.g. epochs=1")
    ap.add_argument("--resume", action="store_true", help="continue runs/<name>/weights/last.pt")
    args = ap.parse_args()

    base = load_config()
    seed = args.seed if args.seed is not None else base["seed"]
    seed_everything(seed)
    with open(resolve(args.config), encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    train_args = dict(cfg["train_args"])
    for kv in args.set:
        k, v = kv.split("=", 1)
        train_args[k] = parse_value(v)

    name = args.name or f"{Path(args.config).stem}_s{seed}"
    data_yaml = resolve(base["yolo"]["root"]) / cfg["variant"] / "data.yaml"
    cap_val_workers(cfg.get("val_workers", 2))
    run_dir = ROOT / "runs" / name
    extra = {}
    if cfg.get("soft_labels") or cfg.get("rfs") or cfg.get("quality_aug"):  # extensions (src/extensions.py)
        from src.extensions import make_trainer
        extra["trainer"] = make_trainer(cfg.get("soft_labels"), cfg.get("rfs"), seed=seed,
                                        quality_aug=cfg.get("quality_aug"))
    if args.resume:
        # Restores model, optimizer, LR schedule and epoch counter from the last completed epoch
        YOLO(str(run_dir / "weights" / "last.pt")).train(resume=True, **extra)
    else:
        if cfg.get("model_yaml"):  # custom architecture (e.g. P2 head) with partial COCO transfer
            from src.extensions import build_partial_pretrained
            model = build_partial_pretrained(str(resolve(cfg["model_yaml"])), cfg["model"],
                                             cfg["transfer_max_layer"])
        else:
            model = YOLO(cfg["model"])
        model.train(data=str(data_yaml), seed=seed, project=str(ROOT / "runs"),
                    name=name, exist_ok=True, **train_args, **extra)

    (run_dir / "run_config.json").write_text(json.dumps(
        {"config": args.config, "seed": seed, "variant": cfg["variant"], "model": cfg["model"],
         "soft_labels": cfg.get("soft_labels"), "rfs": cfg.get("rfs"), "model_yaml": cfg.get("model_yaml"),
         "quality_aug": cfg.get("quality_aug"),
         "train_args": train_args}, indent=2), encoding="utf-8")
    print(f"Done: {run_dir}")


if __name__ == "__main__":
    main()
