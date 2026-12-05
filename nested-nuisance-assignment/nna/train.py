"""Train one U-Net for one (condition, fold, seed) and score the held-out fold.

What makes the arms comparable (the whole experiment rests on this):
- identical architecture, loss, optimiser, schedule, step budget, batch size, folds, masks;
- an epoch-based presentation stream: every epoch is a seeded permutation of the training identities,
  each identity contributing exactly one crop with one dihedral code. The stream depends on
  (fold, seed) only, never on the condition, so all arms see identical crop coordinates in identical
  order (common random numbers); its SHA-256 is written to the run banner;
- the only thing a condition changes is WHICH cached appearance of identity i is read at epoch e,
  given by `train_transform`; the full schedule matrix is saved with every run;
- the held-out image is scored under its condition's test transform (fixed_s and crossed_s share it),
  and additionally under every regime for the secondary robustness analysis;
- final checkpoint, fixed threshold 0.5; no checkpoint selection on the held-out fold.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .assign import cache_path, schedule_matrix, test_transform, train_transform
from .config import IDENTITY_ID, Config
from .data import Sample, read_binary, read_rgb
from .metrics import evaluate_image
from .model import UNet, count_params
from .transforms import cache_id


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


def n_steps(cfg: Config, n_train: int) -> int:
    total = n_train * cfg.presentations_per_identity
    if total % cfg.batch_size:
        raise ValueError(f"{n_train} identities x {cfg.presentations_per_identity} presentations is not a "
                         f"multiple of batch size {cfg.batch_size}")
    return total // cfg.batch_size


def presentation_stream(rng: np.random.RandomState, shapes: list[tuple[int, int]], n_epochs: int, crop: int) -> np.ndarray:
    """Rows of (epoch, idx, y0, x0, dihedral_code). Condition-independent."""
    n = len(shapes)
    rows = np.empty((n_epochs * n, 5), dtype=np.int64)
    r = 0
    for e in range(n_epochs):
        for idx in rng.permutation(n):
            H, W = shapes[idx]
            rows[r] = (e, idx, rng.randint(0, H - crop + 1), rng.randint(0, W - crop + 1), rng.randint(8))
            r += 1
    return rows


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


class ImageStore:
    """Lazy cache of processed images keyed by (image_id, cache_id)."""

    def __init__(self, cfg: Config, samples: list[Sample]):
        self.cfg = cfg
        self.by_id = {s.image_id: s for s in samples}
        self._imgs: dict[tuple[str, str], np.ndarray] = {}
        self.gts = {s.image_id: read_binary(s.vessel_path) for s in samples}
        self.fovs = {s.image_id: read_binary(s.fov_path) for s in samples}

    def image(self, image_id: str, transform_id: str) -> np.ndarray:
        key = (image_id, cache_id(self.cfg, transform_id))
        if key not in self._imgs:
            p = cache_path(self.cfg, image_id, transform_id)
            if not p.exists():
                raise FileNotFoundError(f"processed image missing: {p} (run `preprocess` first)")
            self._imgs[key] = read_rgb(p)
        return self._imgs[key]


def evaluate_ids(model, store: ImageStore, ids: list[str], transform_of, device, threshold,
                 out_probs: Path | None = None) -> dict:
    per_image = {}
    for image_id in ids:
        t = transform_of(image_id)
        prob = predict_full(model, store.image(image_id, t), device)
        per_image[image_id] = {**evaluate_image(prob, store.gts[image_id], store.fovs[image_id], threshold),
                               "test_transform": t}
        if out_probs is not None:
            out_probs.mkdir(parents=True, exist_ok=True)
            np.save(out_probs / f"{image_id}.npy", prob.astype(np.float16))
    return per_image


def train_one(cfg: Config, condition: str, cond: dict, fold: int, seed: int, samples: list[Sample],
              folds: dict[str, int], device: torch.device, max_steps: int | None = None, log=print) -> dict:
    work = cfg.work
    rd = run_dir(work, condition, fold, seed)
    if (rd / "summary.json").exists():
        log(f"[train] {condition} fold{fold} seed{seed}: already complete, skipping")
        return json.loads((rd / "summary.json").read_text())
    rd.mkdir(parents=True, exist_ok=True)

    train_ids = [s.image_id for s in samples if folds[s.image_id] != fold]
    val_ids = [s.image_id for s in samples if folds[s.image_id] == fold]
    store = ImageStore(cfg, samples)
    n_train = len(train_ids)
    n_epochs = cfg.presentations_per_identity
    steps = n_steps(cfg, n_train)
    if max_steps is not None:  # smoke tests only: truncate the stream, keep everything else identical
        steps = min(steps, max_steps)

    # Common random numbers: the presentation stream depends on (fold, seed) only.
    crop_rng = np.random.RandomState((seed * 1_000_003 + fold * 7919) % (2**31 - 1))
    shapes = [store.gts[i].shape for i in train_ids]
    stream = presentation_stream(crop_rng, shapes, n_epochs, cfg.crop)
    stream_sha = hashlib.sha256(stream.tobytes()).hexdigest()
    torch.manual_seed(seed * 1000 + fold)
    np.random.seed(seed * 1000 + fold)

    # The condition's schedule, saved in full (A[i, e]) plus per-epoch regime counts.
    A = schedule_matrix(cond, train_ids, n_epochs, cfg.K)
    epoch_counts = [{str(k): int(v) for k, v in sorted(Counter(A[:, e].tolist()).items())} for e in range(n_epochs)]
    np.save(rd / "schedule_matrix.npy", A)
    (rd / "schedule.json").write_text(json.dumps({
        "condition": condition, "kind": cond["kind"], "train_ids": train_ids, "n_epochs": n_epochs,
        "regime_ids": list(cfg.regime_ids), "identity_code": -1, "epoch_counts": epoch_counts,
        "total_counts": {str(k): int(v) for k, v in sorted(Counter(A.ravel().tolist()).items())},
        "test_transform": {i: test_transform(cond, i) for i in val_ids},
    }, indent=2) + "\n")

    model = UNet(base=cfg.base_channels).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=steps, pct_start=0.1)

    banner = {
        "condition": condition, "kind": cond["kind"], "assignment_seed": cond.get("assignment_seed"),
        "fold": fold, "seed": seed, "device": str(device),
        "n_train": n_train, "n_val": len(val_ids), "val_ids": val_ids,
        "params": count_params(model), "steps": steps, "presentations_per_identity": n_epochs,
        "batch": cfg.batch_size, "crop": cfg.crop, "lr": cfg.lr, "weight_decay": cfg.weight_decay,
        "base_channels": cfg.base_channels, "threshold": cfg.threshold, "gammas": list(cfg.gammas),
        "crop_stream_sha256": stream_sha, "torch": torch.__version__,
    }
    (rd / "banner.json").write_text(json.dumps(banner, indent=2, sort_keys=True) + "\n")
    log(f"[train] {condition} fold{fold} seed{seed}: {banner['params']} params, {steps} steps "
        f"({n_epochs} presentations/identity) on {device}")

    t0 = time.time()
    log_rows = []
    model.train()
    bs = cfg.batch_size
    for step in range(1, steps + 1):
        rows = stream[(step - 1) * bs: step * bs]
        xs, ys, ms = [], [], []
        for e, idx, y0, x0, code in rows:
            image_id = train_ids[idx]
            t = train_transform(cond, image_id, int(e), cfg.K)
            img = store.image(image_id, t)
            gt, fov = store.gts[image_id], store.fovs[image_id]
            c = cfg.crop
            a_img, a_gt, a_fov = _augment(img[y0:y0 + c, x0:x0 + c], gt[y0:y0 + c, x0:x0 + c],
                                          fov[y0:y0 + c, x0:x0 + c], int(code))
            xs.append(_to_tensor_img(a_img))
            ys.append(torch.from_numpy(a_gt.astype(np.float32))[None])
            ms.append(torch.from_numpy(a_fov.astype(np.float32))[None])
        x, y, m = torch.stack(xs).to(device), torch.stack(ys).to(device), torch.stack(ms).to(device)
        loss = masked_bce_dice(model(x), y, m)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % 50 == 0 or step == 1:
            log_rows.append({"step": step, "loss": float(loss.item()), "elapsed_s": round(time.time() - t0, 1)})
        if step % cfg.eval_every == 0 and step < steps:
            diag = evaluate_ids(model, store, val_ids, lambda i: test_transform(cond, i), device, cfg.threshold)
            mean_dice = float(np.mean([v["dice"] for v in diag.values()]))
            log_rows.append({"step": step, "diag_val_dice": mean_dice, "elapsed_s": round(time.time() - t0, 1)})
            log(f"[train] {condition} fold{fold} step {step}/{steps} loss {loss.item():.4f} diag-dice {mean_dice:.4f}")
    train_elapsed = time.time() - t0

    per_image = evaluate_ids(model, store, val_ids, lambda i: test_transform(cond, i), device, cfg.threshold, rd / "probs")
    (rd / "metrics.json").write_text(json.dumps(per_image, indent=2, sort_keys=True) + "\n")
    by_regime = {t: evaluate_ids(model, store, val_ids, lambda i, t=t: t, device, cfg.threshold)
                 for t in (IDENTITY_ID, *cfg.regime_ids)}
    (rd / "metrics_by_regime.json").write_text(json.dumps(by_regime, indent=2, sort_keys=True) + "\n")
    (rd / "train_log.jsonl").write_text("\n".join(json.dumps(r) for r in log_rows) + "\n")
    torch.save(model.state_dict(), rd / "model_final.pt")
    summary = {
        **banner,
        "train_seconds": round(train_elapsed, 1),
        "total_seconds": round(time.time() - t0, 1),
        "mean_dice": float(np.mean([v["dice"] for v in per_image.values()])),
        "mean_aupr": float(np.nanmean([v["aupr"] for v in per_image.values()])),
        "mean_cldice": float(np.nanmean([v["cldice"] for v in per_image.values()])),
        "mean_dice_by_regime": {t: float(np.mean([v["dice"] for v in m.values()])) for t, m in by_regime.items()},
    }
    (rd / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    log(f"[train] {condition} fold{fold} seed{seed}: dice {summary['mean_dice']:.4f} aupr {summary['mean_aupr']:.4f} "
        f"cldice {summary['mean_cldice']:.4f} in {summary['total_seconds']}s")
    return summary
