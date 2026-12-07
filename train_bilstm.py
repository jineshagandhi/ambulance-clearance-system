"""
train_bilstm.py — Train and evaluate the Attention-BiLSTM
==========================================================
Data: ``data/trajectories.csv`` from ``generate_trajectories.py``.
Videos in ``cfg.NON_STATIC_VIDEOS`` (hand-held / moving camera, scene cuts)
are excluded: image-space trajectories are only meaningful for a fixed camera.

1. Leave-one-video-out cross-validation (generalisation estimate)
   For every fixed-camera video: train on the other videos, test on it.
   Results are pooled over all held-out windows and compared with a
   constant-velocity baseline on exactly the same windows.

2. Final model
   Trained on all fixed-camera videos; ``VAL_FRACTION`` of the *tracks*
   (never individual windows, which overlap) is used for early stopping.
   Its validation score is therefore a model-selection score (optimistic),
   not a test result: the cross-validation above is the honest estimate.

Results -> ``models/bilstm_metrics.json``, weights -> ``models/bilstm.pt``.

Usage:
    python train_bilstm.py
    python train_bilstm.py --no-cv            # final model only
    python train_bilstm.py --synthetic        # smoke test without real data
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

import config as cfg
import metrics as M
from bilstm_model import AttentionBiLSTM, TrajectoryDataset, make_windows
from trajectory import split_and_fill

Tracks = dict  # {video: [track, ...]}, track = [segment (N, 2), ...]


# ── data ──────────────────────────────────────────────────────────
def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_tracks(path: Path) -> Tracks:
    """{video: [track, ...]}; each track is a list of gap-free, evenly sampled segments."""
    df = pd.read_csv(path)
    out: Tracks = {}
    for (video, _), g in df.groupby(["video", "track_id"], sort=True):
        out.setdefault(video, []).append(
            split_and_fill(g[["x", "y", "frame_id"]].to_numpy(), fps=float(g["fps"].iloc[0])))
    return out


def synthetic_tracks(n: int = 600, seed: int = cfg.SEED) -> Tracks:
    rng = np.random.default_rng(seed)
    out: Tracks = {}
    for i in range(n):
        L = int(rng.integers(60, 150))
        p0 = rng.uniform([100, 100], [1100, 600])
        v = rng.uniform([-4, -6], [4, -0.5])
        a = rng.uniform([-0.02, -0.01], [0.02, 0.01])
        t = np.arange(L)[:, None]
        seg = (p0 + v * t + 0.5 * a * t ** 2 + rng.normal(0, 0.8, (L, 2))).astype(np.float32)
        out.setdefault(f"synthetic_{i % 3}.mp4", []).append([seg])
    return out


def usable(track, min_len: int) -> bool:
    return any(len(s) >= min_len for s in track)


def flat(tracks) -> list[np.ndarray]:
    return [seg for t in tracks for seg in t]


def split_tracks(tracks: list, val_fraction: float, seed: int):
    """Track-level random split -> (train_tracks, val_tracks)."""
    idx = np.random.default_rng(seed).permutation(len(tracks))
    n_val = max(1, int(round(val_fraction * len(tracks))))
    return [tracks[i] for i in idx[n_val:]], [tracks[i] for i in idx[:n_val]]


# ── training ──────────────────────────────────────────────────────
def fit(tr: TrajectoryDataset, va: TrajectoryDataset, args, device: str,
        save: Path, verbose: bool = True):
    """Train with early stopping on val loss; best weights are saved to `save`."""
    seed_everything(args.seed)
    g = torch.Generator().manual_seed(args.seed)
    tr_dl = DataLoader(tr, batch_size=args.batch, shuffle=True, generator=g)
    va_dl = DataLoader(va, batch_size=args.batch)

    model = AttentionBiLSTM(hidden_size=args.hidden, num_layers=args.layers,
                            pred_len=args.pred_len, dropout=args.dropout,
                            residual=args.residual).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=5)
    crit = torch.nn.MSELoss()
    hp = dict(seq_len=args.seq_len, pred_len=args.pred_len, hidden=args.hidden,
              layers=args.layers, residual=args.residual, augment=args.augment,
              ref_size=cfg.REF_SIZE, fps=cfg.FPS)

    hist = {"train": [], "val": [], "ade": [], "fde": []}
    best_val, best_ep, bad, ep = float("inf"), 0, 0, 0
    for ep in range(1, args.epochs + 1):
        model.train()
        tloss = 0.0
        for bx, by in tr_dl:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            loss = crit(model(bx)[0], by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tloss += loss.item() * len(bx)
        tloss /= len(tr)

        model.eval()
        vloss, preds = 0.0, []
        with torch.no_grad():
            for bx, by in va_dl:
                p = model(bx.to(device))[0]
                vloss += crit(p, by.to(device)).item() * len(bx)
                preds.append(p.cpu().numpy())
        vloss /= len(va)
        pred = np.concatenate(preds)
        for k, v in zip(hist, (tloss, vloss, M.ade(pred, va.fut), M.fde(pred, va.fut))):
            hist[k].append(v)
        sched.step(vloss)

        if verbose and (ep == 1 or ep % 10 == 0):
            print(f"  ep {ep:>3}  train={tloss:9.3f}  val={vloss:9.3f}  "
                  f"ADE={hist['ade'][-1]:6.2f}  FDE={hist['fde'][-1]:6.2f}")
        if vloss < best_val:
            best_val, best_ep, bad = vloss, ep, 0
            torch.save({"model_state_dict": model.state_dict(), "config": hp,
                        "epoch": ep, "val_loss": vloss}, save)
        else:
            bad += 1
            if bad >= args.patience:
                break

    model.load_state_dict(torch.load(save, map_location=device,
                                     weights_only=True)["model_state_dict"])
    model.eval()
    return model, hist, best_ep, ep


@torch.no_grad()
def predict_all(model, obs: np.ndarray, device: str, batch: int = 1024) -> np.ndarray:
    out = [model(torch.from_numpy(obs[i:i + batch]).to(device))[0].cpu().numpy()
           for i in range(0, len(obs), batch)]
    return np.concatenate(out)


def evaluate(model, ds: TrajectoryDataset, device: str) -> dict:
    if len(ds) == 0:
        return {"windows": 0}
    pred = predict_all(model, ds.obs, device)
    base = M.constant_velocity(ds.obs, ds.fut.shape[1])
    return {"windows": int(len(ds)),
            "bilstm": M.compute_all(pred, ds.fut),
            "constant_velocity": M.compute_all(base, ds.fut)}


def per_window_errors(model, tracks: list, args, device: str):
    """(ADE per window for BiLSTM, ADE per window for const-vel, FDE…, track index per window)."""
    obs, fut, grp = [], [], []
    for ti, track in enumerate(tracks):
        for seg in track:
            o, f = make_windows([seg], args.seq_len, args.pred_len)
            obs.append(o)
            fut.append(f)
            grp += [ti] * len(o)
    obs, fut = np.concatenate(obs), np.concatenate(fut)
    pred = predict_all(model, obs, device)
    base = M.constant_velocity(obs, fut.shape[1])
    err = lambda p: np.linalg.norm(p - fut, axis=-1)  # noqa: E731
    eb, ec = err(pred), err(base)
    return (eb.mean(1), ec.mean(1), eb[:, -1], ec[:, -1], np.asarray(grp))


def bootstrap_ci(groups: np.ndarray, values: dict, n_boot: int = 2000, seed: int = cfg.SEED) -> dict:
    """
    95% percentile CIs of window-weighted means, resampling whole *tracks*
    (windows of one track are strongly correlated).
    """
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(groups, return_inverse=True)
    n_tr = len(uniq)
    cnt = np.bincount(inv, minlength=n_tr).astype(float)
    sums = {k: np.bincount(inv, weights=v, minlength=n_tr) for k, v in values.items()}
    out = {}
    draws = rng.integers(0, n_tr, size=(n_boot, n_tr))
    w = np.stack([np.bincount(d, minlength=n_tr) for d in draws]).astype(float)
    for k in values:
        stats = (w @ sums[k]) / (w @ cnt)
        out[k] = [round(float(np.percentile(stats, 2.5)), 3), round(float(np.percentile(stats, 97.5)), 3)]
    return out


def pooled(results: dict) -> dict:
    """Window-weighted average of per-video results."""
    rs = [r for r in results.values() if r.get("windows")]
    n = sum(r["windows"] for r in rs)
    avg = lambda m, k: round(sum(r[m][k] * r["windows"] for r in rs) / n, 4)  # noqa: E731
    return {"windows": n,
            "bilstm": {"ade": avg("bilstm", "ade"), "fde": avg("bilstm", "fde")},
            "constant_velocity": {"ade": avg("constant_velocity", "ade"),
                                  "fde": avg("constant_velocity", "fde")}}


# ── main ──────────────────────────────────────────────────────────
def main(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    min_len = args.seq_len + args.pred_len

    if args.synthetic:
        data = synthetic_tracks()
    else:
        csv = Path(args.csv)
        if not csv.exists():
            raise SystemExit(f"{csv} not found - run generate_trajectories.py first "
                             "(or pass --synthetic for a smoke test)")
        data = load_tracks(csv)
    data = {v: [t for t in ts if usable(t, min_len)]
            for v, ts in data.items() if v not in args.exclude_videos}
    data = {v: ts for v, ts in data.items() if ts}
    print(f"[data] usable tracks per video (>= {min_len} samples): "
          + ", ".join(f"{v}={len(ts)}" for v, ts in data.items()))

    save = Path(args.save)
    save.parent.mkdir(parents=True, exist_ok=True)

    def mk(tracks, aug=False):
        return TrajectoryDataset(flat(tracks), args.seq_len, args.pred_len,
                                 augment=args.augment if aug and args.augment != "none" else False)

    report = {"units": f"reference pixels (longest image side = {cfg.REF_SIZE} px)",
              "observed_s": round(args.seq_len / cfg.FPS, 2),
              "horizon_s": round(args.pred_len / cfg.FPS, 2),
              "excluded_videos": list(args.exclude_videos)}

    # 1 - leave-one-video-out cross-validation
    if args.cv and len(data) >= 2:
        print(f"\n[cv] leave-one-video-out over {len(data)} videos")
        per_video, errs = {}, []
        tmp = save.with_name("_cv_tmp.pt")
        for vi, held in enumerate(data):
            rest = [t for v, ts in data.items() if v != held for t in ts]
            tr_t, va_t = split_tracks(rest, args.val_fraction, args.seed)
            model, *_ = fit(mk(tr_t, True), mk(va_t), args, device, tmp, verbose=False)
            r = per_video[held] = evaluate(model, mk(data[held]), device)
            r["tracks"] = len(data[held])
            ab, ac, fb, fc, g = per_window_errors(model, data[held], args, device)
            errs.append((ab, ac, fb, fc, g + 100_000 * vi))
            if r["windows"]:
                print(f"  test={held:<20} windows={r['windows']:>5}  "
                      f"BiLSTM {r['bilstm']['ade']:6.2f}/{r['bilstm']['fde']:6.2f}   "
                      f"const-vel {r['constant_velocity']['ade']:6.2f}/"
                      f"{r['constant_velocity']['fde']:6.2f}  (ADE/FDE)")
        tmp.unlink(missing_ok=True)
        ab, ac, fb, fc, g = (np.concatenate(x) for x in zip(*errs))
        pool = pooled(per_video)
        pool["tracks"] = int(len(np.unique(g)))
        pool["ci95_track_bootstrap"] = bootstrap_ci(g, {
            "bilstm_ade": ab, "constant_velocity_ade": ac, "ade_difference": ab - ac,
            "bilstm_fde": fb, "constant_velocity_fde": fc, "fde_difference": fb - fc})
        report["cross_validation"] = {"per_video": per_video, "pooled": pool}

    # 2 - final model on all videos
    all_tracks = [t for ts in data.values() for t in ts]
    tr_t, va_t = split_tracks(all_tracks, args.val_fraction, args.seed)
    tr, va = mk(tr_t, True), mk(va_t)
    print(f"\n[final] tracks train/val = {len(tr_t)}/{len(va_t)}  windows = {len(tr)}/{len(va)}")
    if len(tr) < 10 or len(va) == 0:
        raise SystemExit("too few windows - collect more video or lower PRED_LEN")
    model, hist, best_ep, ep = fit(tr, va, args, device, save)
    report["final_model"] = {"best_epoch": best_ep, "epochs_run": ep,
                             "tracks": {"train": len(tr_t), "val": len(va_t)},
                             "val": evaluate(model, va, device)}
    Path(args.metrics).write_text(json.dumps(report, indent=2))
    _plot(hist, save.parent / "training_curves.png", best_ep,
          report["final_model"]["val"]["constant_velocity"])

    print("\n" + "=" * 66)
    if "cross_validation" in report:
        p = report["cross_validation"]["pooled"]
        print(f"  CV pooled ({p['windows']} windows)  BiLSTM ADE/FDE = "
              f"{p['bilstm']['ade']:.2f}/{p['bilstm']['fde']:.2f}   const-vel = "
              f"{p['constant_velocity']['ade']:.2f}/{p['constant_velocity']['fde']:.2f}")
        ci = p["ci95_track_bootstrap"]
        print(f"  ADE difference (BiLSTM - const-vel) 95% CI: {ci['ade_difference']}")
    v = report["final_model"]["val"]
    print(f"  final val ({v['windows']} windows)  BiLSTM ADE/FDE = "
          f"{v['bilstm']['ade']:.2f}/{v['bilstm']['fde']:.2f}   const-vel = "
          f"{v['constant_velocity']['ade']:.2f}/{v['constant_velocity']['fde']:.2f}")
    print(f"  weights -> {save}\n  metrics -> {args.metrics}")
    print("=" * 66)


def _plot(h, path: Path, best_ep: int, baseline: dict):
    fig, ax = plt.subplots(1, 3, figsize=(16, 4))
    ax[0].plot(h["train"], label="train")
    ax[0].plot(h["val"], label="val")
    ax[0].set_title("MSE loss")
    ax[0].set_yscale("log")
    ax[0].legend()
    for i, (k, title) in enumerate((("ade", "Val ADE (ref px)"), ("fde", "Val FDE (ref px)")), 1):
        ax[i].plot(h[k], color="tab:orange" if k == "ade" else "tab:red", label="BiLSTM")
        ax[i].axhline(baseline[k], ls="--", color="gray", label="constant velocity")
        ax[i].set_title(title)
        ax[i].legend()
    for a in ax:
        a.grid(alpha=0.3)
        a.set_xlabel("epoch")
        a.axvline(best_ep - 1, color="k", alpha=0.2)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Train the Attention-BiLSTM trajectory predictor")
    p.add_argument("--csv", default=str(cfg.TRAJECTORIES_CSV))
    p.add_argument("--save", default=str(cfg.BILSTM_WEIGHTS))
    p.add_argument("--metrics", default=str(cfg.BILSTM_METRICS))
    p.add_argument("--exclude-videos", nargs="*", default=list(cfg.NON_STATIC_VIDEOS))
    p.add_argument("--no-cv", dest="cv", action="store_false", help="skip cross-validation")
    p.add_argument("--epochs", type=int, default=cfg.BILSTM_EPOCHS)
    p.add_argument("--batch", type=int, default=cfg.BILSTM_BATCH)
    p.add_argument("--lr", type=float, default=cfg.BILSTM_LR)
    p.add_argument("--hidden", type=int, default=cfg.BILSTM_HIDDEN)
    p.add_argument("--layers", type=int, default=cfg.BILSTM_LAYERS)
    p.add_argument("--dropout", type=float, default=cfg.BILSTM_DROPOUT)
    p.add_argument("--seq-len", type=int, default=cfg.SEQ_LEN)
    p.add_argument("--pred-len", type=int, default=cfg.PRED_LEN)
    p.add_argument("--val-fraction", type=float, default=cfg.VAL_FRACTION)
    p.add_argument("--patience", type=int, default=cfg.BILSTM_PATIENCE)
    p.add_argument("--seed", type=int, default=cfg.SEED)
    p.add_argument("--no-residual", dest="residual", action="store_false",
                   help="predict positions directly instead of a constant-velocity correction")
    p.add_argument("--augment", choices=["rotate", "mirror", "none"], default="rotate")
    p.add_argument("--synthetic", action="store_true", help="train on synthetic tracks (smoke test)")
    main(p.parse_args())
