"""Command line for NNA-GATE1-01.

    python -m nna.cli --config configs/gate1.json folds        # image-level folds + data manifest (hashes)
    python -m nna.cli --config configs/gate1.json calibrate    # gate G2: audit the gamma regimes, panels
    python -m nna.cli --config configs/gate1.json assign       # balanced assignments + all condition schedules
    python -m nna.cli --config configs/gate1.json preprocess   # cache every (image, regime) once
    python -m nna.cli --config configs/gate1.json train --conditions raw common_G0 ... --folds 0 1 2 3 4
    python -m nna.cli --config configs/gate1.json verify       # gate G3: crop streams + marginals across arms
    python -m nna.cli --config configs/gate1.json report       # contrasts, decision label, markdown
    python -m nna.cli --config configs/gate1.json status
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .assign import build_conditions, load_conditions, materialise, save_conditions, verify_schedule
from .config import Config, condition_names
from .data import data_manifest, discover, load_folds, make_folds, save_folds


def _cfg(args) -> Config:
    return Config.load(args.config)


def _paths(cfg: Config) -> dict[str, Path]:
    w = cfg.work
    return {"folds": w / "folds.json", "manifest": w / "data_manifest.json", "conditions": w / "conditions.json",
            "reports": w / "reports"}


def _samples(cfg: Config):
    return [s for s in discover(cfg.data, "train") if s.labelled]


def cmd_folds(args):
    cfg = _cfg(args)
    p = _paths(cfg)
    samples = _samples(cfg)
    folds = make_folds([s.image_id for s in samples], cfg.n_folds, cfg.fold_seed)
    p["folds"].parent.mkdir(parents=True, exist_ok=True)
    save_folds(p["folds"], folds, {"n_folds": cfg.n_folds, "fold_seed": cfg.fold_seed, "n_images": len(samples)})
    p["manifest"].write_text(json.dumps(data_manifest(samples), indent=2) + "\n")
    cfg.dump(cfg.work / "config.frozen.json")
    counts = {k: sum(1 for v in folds.values() if v == k) for k in range(cfg.n_folds)}
    print(f"{len(samples)} labelled images; fold sizes {counts}; wrote {p['folds']} and {p['manifest']}")


def cmd_calibrate(args):
    from .calibrate import calibrate

    cfg = _cfg(args)
    result = calibrate(cfg, _samples(cfg), panel_id=args.panel)
    cfg.work.mkdir(parents=True, exist_ok=True)
    (cfg.work / "gate_G2.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))


def cmd_assign(args):
    cfg = _cfg(args)
    p = _paths(cfg)
    folds = load_folds(p["folds"])
    conditions = build_conditions([s.image_id for s in _samples(cfg)], folds, cfg)
    save_conditions(p["conditions"], conditions)
    print(json.dumps(conditions["meta"], indent=2))
    for name, c in conditions["conditions"].items():
        if c["kind"] == "fixed":
            print(f"{name}: global {c['meta']['global_counts']} per-fold {c['meta']['fold_counts']}")
    print("conditions:", list(conditions["conditions"]))


def cmd_preprocess(args):
    cfg = _cfg(args)
    manifest = materialise(_samples(cfg), cfg)
    print(f"{len(manifest)} (image, transform) pairs cached under {cfg.work / 'transform_cache'}")


def cmd_train(args):
    import torch
    from .train import pick_device, train_one

    cfg = _cfg(args)
    p = _paths(cfg)
    samples = _samples(cfg)
    folds = load_folds(p["folds"])
    conditions = load_conditions(p["conditions"])["conditions"]
    device = pick_device(cfg.device if args.device is None else args.device)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    fold_list = args.folds if args.folds is not None else list(range(cfg.n_folds))
    seeds = args.seeds if args.seeds is not None else list(cfg.seeds)
    names = args.conditions if args.conditions != ["all"] else condition_names(cfg)
    for condition in names:
        if condition not in conditions:
            raise SystemExit(f"unknown condition {condition!r}; available: {list(conditions)}")
        for seed in seeds:
            for fold in fold_list:
                train_one(cfg, condition, conditions[condition], fold, seed, samples, folds, device, max_steps=args.max_steps)


def cmd_verify(args):
    import numpy as np

    cfg = _cfg(args)
    runs = sorted((cfg.work / "runs").glob("*/fold*/seed*/banner.json"))
    by_key: dict[tuple[int, int], dict[str, str]] = {}
    for b in runs:
        d = json.loads(b.read_text())
        by_key.setdefault((d["fold"], d["seed"]), {})[d["condition"]] = d["crop_stream_sha256"]
    stream_ok = all(len(set(v.values())) == 1 for v in by_key.values())
    sched = {}
    for (fold, seed), conds in by_key.items():
        for s in cfg.assignment_seeds:
            fx, cr = f"fixed_s{s}", f"crossed_s{s}"
            if fx in conds and cr in conds:
                A = np.load(cfg.work / "runs" / fx / f"fold{fold}" / f"seed{seed}" / "schedule_matrix.npy")
                B = np.load(cfg.work / "runs" / cr / f"fold{fold}" / f"seed{seed}" / "schedule_matrix.npy")
                sched[f"fold{fold}/seed{seed}/s{s}"] = verify_schedule(A, B, cfg.K, cfg.rotate_every_epochs)
    result = {"crop_streams_identical_across_arms": stream_ok,
              "streams": {f"fold{k[0]}/seed{k[1]}": v for k, v in by_key.items()},
              "schedules": sched, "G3": "PASS" if stream_ok and sched and all(v["ok"] for v in sched.values()) else "FAIL"}
    (cfg.work / "gate_G3.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "streams"}, indent=2))


def cmd_report(args):
    from .report import build_report

    cfg = _cfg(args)
    p = _paths(cfg)
    out = Path(args.out) if args.out else p["reports"]
    build_report(cfg, load_conditions(p["conditions"]), out)
    print((out / "summary.md").read_text())
    print(f"wrote {out / 'summary.md'}, {out / 'summary.json'}, {out / 'per_image.csv'}")


def cmd_status(args):
    cfg = _cfg(args)
    p = _paths(cfg)
    print(f"work: {cfg.work.resolve()}")
    for k in ("folds", "conditions"):
        print(f"{k}: {'yes' if p[k].exists() else 'no'}")
    for g in ("G1", "G2", "G3"):
        f = cfg.work / f"gate_{g}.json"
        print(f"gate {g}: {json.loads(f.read_text())[g] if f.exists() else 'not run'}")
    runs = sorted((cfg.work / "runs").glob("*/fold*/seed*/summary.json"))
    expected = len(condition_names(cfg)) * cfg.n_folds * len(cfg.seeds)
    print(f"completed runs: {len(runs)} / {expected}")
    for r in runs:
        s = json.loads(r.read_text())
        print(f"  {s['condition']:11s} fold{s['fold']} seed{s['seed']}: dice {s['mean_dice']:.4f} aupr {s['mean_aupr']:.4f} "
              f"cldice {s['mean_cldice']:.4f} ({s['total_seconds']}s)")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="nna", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="JSON config (default: built-in defaults)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("folds").set_defaults(fn=cmd_folds)
    c = sub.add_parser("calibrate")
    c.add_argument("--panel", default="IDRiD_01")
    c.set_defaults(fn=cmd_calibrate)
    sub.add_parser("assign").set_defaults(fn=cmd_assign)
    sub.add_parser("preprocess").set_defaults(fn=cmd_preprocess)
    t = sub.add_parser("train")
    t.add_argument("--conditions", nargs="+", required=True, help="condition names, or `all`")
    t.add_argument("--folds", nargs="*", type=int, default=None)
    t.add_argument("--seeds", nargs="*", type=int, default=None)
    t.add_argument("--device", default=None)
    t.add_argument("--max-steps", type=int, default=None, help="override only for smoke tests")
    t.set_defaults(fn=cmd_train)
    sub.add_parser("verify").set_defaults(fn=cmd_verify)
    r = sub.add_parser("report")
    r.add_argument("--out", default=None)
    r.set_defaults(fn=cmd_report)
    sub.add_parser("status").set_defaults(fn=cmd_status)
    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
