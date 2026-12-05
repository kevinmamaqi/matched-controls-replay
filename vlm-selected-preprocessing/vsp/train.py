"""Train one U-Net for one (condition, fold, seed) and score the held-out fold.

Design rules that make the four arms comparable:
- identical architecture, loss, optimiser, schedule, step budget, and batch size;
- identical folds;
- identical crop/augmentation random stream for a given (fold, seed), independent of condition
  (common random numbers), so the arms see the same crop coordinates in the same order;
- the final checkpoint is scored; no checkpoint selection on the held-out fold;
- fixed threshold 0.5 for Dice/clDice; AUPR is threshold-free.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .assign import cache_path
from .config import Config
from .data import Sample, read_binary, read_rgb
from .metrics import evaluate_image
from .model import UNet, count_params


def pick_device(pref: str) -> torch.device:
    if pref != "auto":
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def run_dir(work: Path, condition: str, fold: int, seed: int) -> Path:
    return work / "runs" / condition / f"fold{fold}" / f"seed{seed}"


def _load_arrays(samples: list[Sample], assignment: dict[str, str], work: Path):
    imgs, gts, fovs, ids = [], [], [], []
    for s in samples:
        p = cache_path(work, s.image_id, assignment[s.image_id])
        if not p.exists():
            raise FileNotFoundError(f"processed image missing: {p} (run `preprocess` first)")
        imgs.append(read_rgb(p))
        gts.append(read_binary(s.vessel_path))
        fovs.append(read_binary(s.fov_path))
        ids.append(s.image_id)
    return ids, imgs, gts, fovs


def _to_tensor_img(rgb: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(rgb.astype(np.float32) / 255.0).permute(2, 0, 1)


def _augment(img: np.ndarray, gt: np.ndarray, fov: np.ndarray, code: int):
    """8 dihedral transforms: code in [0, 8). Geometry only; no photometric change."""
    k, flip = code % 4, code // 4
    out = []
    for a in (img, gt, fov):
        a = np.rot90(a, k, axes=(0, 1))
        if flip:
            a = a[:, ::-1]
        out.append(np.ascontiguousarray(a))
    return out


def _sample_batch(rng: np.random.RandomState, imgs, gts, fovs, crop: int, bs: int):
    xs, ys, ms = [], [], []
    n = len(imgs)
    for _ in range(bs):
        i = int(rng.randint(n))
        H, W = gts[i].shape
        y0 = int(rng.randint(0, H - crop + 1))
        x0 = int(rng.randint(0, W - crop + 1))
        code = int(rng.randint(8))
        img, gt, fov = _augment(
            imgs[i][y0:y0 + crop, x0:x0 + crop], gts[i][y0:y0 + crop, x0:x0 + crop],
            fovs[i][y0:y0 + crop, x0:x0 + crop], code,
        )
        xs.append(_to_tensor_img(img))
        ys.append(torch.from_numpy(gt.astype(np.float32))[None])
        ms.append(torch.from_numpy(fov.astype(np.float32))[None])
    return torch.stack(xs), torch.stack(ys), torch.stack(ms)


def masked_bce_dice(logits: torch.Tensor, target: torch.Tensor, fov: torch.Tensor) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    bce = (bce * fov).sum() / fov.sum().clamp_min(1.0)
    prob = torch.sigmoid(logits) * fov
    tgt = target * fov
    inter = (prob * tgt).sum(dim=(1, 2, 3))
    denom = prob.sum(dim=(1, 2, 3)) + tgt.sum(dim=(1, 2, 3))
    dice = 1.0 - (2.0 * inter + 1.0) / (denom + 1.0)
    return bce + dice.mean()


@torch.no_grad()
def predict_full(model: torch.nn.Module, rgb: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    x = _to_tensor_img(rgb)[None].to(device)
    prob = torch.sigmoid(model(x))[0, 0].float().cpu().numpy()
    model.train()
    return prob


def evaluate_split(model, ids, imgs, gts, fovs, device, threshold, out_probs: Path | None = None) -> dict:
    per_image = {}
    for image_id, img, gt, fov in zip(ids, imgs, gts, fovs):
        prob = predict_full(model, img, device)
        per_image[image_id] = evaluate_image(prob, gt, fov, threshold)
        if out_probs is not None:
            out_probs.mkdir(parents=True, exist_ok=True)
            np.save(out_probs / f"{image_id}.npy", prob.astype(np.float16))
    return per_image


def train_one(cfg: Config, condition: str, fold: int, seed: int, samples: list[Sample],
              folds: dict[str, int], assignment: dict[str, str], device: torch.device,
              max_steps: int | None = None, log=print) -> dict:
    work = cfg.work
    rd = run_dir(work, condition, fold, seed)
    if (rd / "summary.json").exists():
        log(f"[train] {condition} fold{fold} seed{seed}: already complete, skipping")
        return json.loads((rd / "summary.json").read_text())
    rd.mkdir(parents=True, exist_ok=True)
    steps = max_steps or cfg.max_steps

    train_s = [s for s in samples if folds[s.image_id] != fold]
    val_s = [s for s in samples if folds[s.image_id] == fold]
    tr_ids, tr_imgs, tr_gts, tr_fovs = _load_arrays(train_s, assignment, work)
    va_ids, va_imgs, va_gts, va_fovs = _load_arrays(val_s, assignment, work)

    # Common random numbers: the crop stream depends on (fold, seed) only.
    crop_rng = np.random.RandomState((seed * 1_000_003 + fold * 7919) % (2**31 - 1))
    torch.manual_seed(seed * 1000 + fold)
    np.random.seed(seed * 1000 + fold)

    model = UNet(base=cfg.base_channels).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=steps, pct_start=0.1)

    banner = {
        "condition": condition, "fold": fold, "seed": seed, "device": str(device),
        "n_train": len(tr_ids), "n_val": len(va_ids), "val_ids": va_ids,
        "params": count_params(model), "steps": steps, "batch": cfg.batch_size, "crop": cfg.crop,
        "lr": cfg.lr, "weight_decay": cfg.weight_decay, "base_channels": cfg.base_channels,
        "threshold": cfg.threshold, "recipes_train": sorted({assignment[i] for i in tr_ids}),
        "torch": torch.__version__,
    }
    (rd / "banner.json").write_text(json.dumps(banner, indent=2, sort_keys=True) + "\n")
    log(f"[train] {condition} fold{fold} seed{seed}: {banner['params']} params, {steps} steps on {device}")

    t0 = time.time()
    log_rows = []
    model.train()
    for step in range(1, steps + 1):
        x, y, m = _sample_batch(crop_rng, tr_imgs, tr_gts, tr_fovs, cfg.crop, cfg.batch_size)
        x, y, m = x.to(device), y.to(device), m.to(device)
        loss = masked_bce_dice(model(x), y, m)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % 50 == 0 or step == 1:
            row = {"step": step, "loss": float(loss.item()), "elapsed_s": round(time.time() - t0, 1)}
            log_rows.append(row)
        if step % cfg.eval_every == 0 and step < steps:
            # Diagnostic trajectory only; never used to select a checkpoint.
            diag = evaluate_split(model, va_ids, va_imgs, va_gts, va_fovs, device, cfg.threshold)
            mean_dice = float(np.mean([v["dice"] for v in diag.values()]))
            log_rows.append({"step": step, "diag_val_dice": mean_dice, "elapsed_s": round(time.time() - t0, 1)})
            log(f"[train] {condition} fold{fold} step {step}/{steps} loss {loss.item():.4f} diag-dice {mean_dice:.4f}")
    train_s_elapsed = time.time() - t0

    per_image = evaluate_split(model, va_ids, va_imgs, va_gts, va_fovs, device, cfg.threshold, rd / "probs")
    (rd / "metrics.json").write_text(json.dumps(per_image, indent=2, sort_keys=True) + "\n")
    (rd / "train_log.jsonl").write_text("\n".join(json.dumps(r) for r in log_rows) + "\n")
    torch.save(model.state_dict(), rd / "model_final.pt")
    summary = {
        **banner,
        "train_seconds": round(train_s_elapsed, 1),
        "total_seconds": round(time.time() - t0, 1),
        "mean_dice": float(np.mean([v["dice"] for v in per_image.values()])),
        "mean_aupr": float(np.nanmean([v["aupr"] for v in per_image.values()])),
        "mean_cldice": float(np.nanmean([v["cldice"] for v in per_image.values()])),
    }
    (rd / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    log(f"[train] {condition} fold{fold} seed{seed}: dice {summary['mean_dice']:.4f} aupr {summary['mean_aupr']:.4f} "
        f"cldice {summary['mean_cldice']:.4f} in {summary['total_seconds']}s")
    return summary
