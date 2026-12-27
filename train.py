"""Train and test one model under the unified protocol, and save everything needed for analysis.

Examples:
  # faithful reproduction of the released setting: predict 1 step (5 min) ahead
  python train.py --data data/metrla --model greto --out_len 1 --seed 0

  # standard METR-LA protocol: predict the next 12 steps, report 15/30/60 min
  python train.py --data data/metrla --model greto --out_len 12 --seed 0

  # non-learned baselines (no training)
  python train.py --data data/metrla --model persistence --out_len 12
  python train.py --data data/metrla --model ha --out_len 12

Rules this script enforces: chronological 70/10/20 split, scaler fitted on
training data, missing targets (0) ignored in loss and metrics, checkpoint
chosen on validation MAE only, test evaluated once at the end.
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from common import Data, ha_fit, ha_predict, horizon_report, masked_metrics, persistence_predict
from models import build_model


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/metrla")
    ap.add_argument("--model", default="greto",
                    choices=["greto", "gcn", "sage", "none", "mlp", "lstm", "persistence", "ha"])
    ap.add_argument("--out_len", type=int, default=12, help="1 = released GReTo setting; 12 = standard")
    ap.add_argument("--target_step", type=int, default=1, help="with --out_len 1, which step ahead")
    ap.add_argument("--m_mode", default="window", choices=["window", "oracle"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-3)
    ap.add_argument("--k", type=int, default=3, help="GReTo positive hops")
    ap.add_argument("--no_neg", action="store_true", help="ablation: drop the negative branch")
    ap.add_argument("--no_psi", action="store_true", help="ablation: equal hop weights instead of psi(ND)")
    ap.add_argument("--edge_weighting", default="plus_one", choices=["plus_one", "mask", "distance"])
    ap.add_argument("--dist_weights", action="store_true", help="use road-distance kernel as base edge weight")
    ap.add_argument("--tod", action="store_true", help="add time-of-day as a second input channel")
    ap.add_argument("--residual", action="store_true", help="extension: skip connection around the spatial layer")
    ap.add_argument("--unmasked_loss", action="store_true", help="released code: plain L1 incl. missing targets")
    ap.add_argument("--train_frac", type=float, default=1.0, help="use only the LAST share of training samples")
    ap.add_argument("--max_batches", type=int, default=0, help="cap batches per epoch (smoke tests)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="results")
    ap.add_argument("--tag", default="")
    ap.add_argument("--no_preds", action="store_true", help="do not save test predictions")
    return ap.parse_args()


def run_name(a):
    parts = [a.model, f"H{a.out_len}" if a.out_len > 1 else f"step{a.target_step}", a.m_mode, f"s{a.seed}"]
    if a.model == "greto":
        if a.no_neg:
            parts.append("noneg")
        if a.no_psi:
            parts.append("nopsi")
        if a.k != 3:
            parts.append(f"k{a.k}")
        if a.edge_weighting != "plus_one":
            parts.append(a.edge_weighting)
    if a.residual:
        parts.append("res")
    if a.tod:
        parts.append("tod")
    if a.train_frac < 1:
        parts.append(f"frac{a.train_frac}")
    if a.unmasked_loss:
        parts.append("unmasked")
    if a.tag:
        parts.append(a.tag)
    return "_".join(parts)


def predict(model, data, starts, steps, bs, perturb=None, seed=0):
    model.eval()
    preds = []
    gen = torch.Generator(device=data.device).manual_seed(seed) if perturb else None
    with torch.no_grad():
        for i in range(0, len(starts), bs):
            st = torch.as_tensor(starts[i:i + bs], device=data.device)
            x, g, _ = data.batch(st, steps, perturb=perturb, rng=gen)
            out = model(x, g) * data.std + data.mean
            preds.append(out.reshape(st.numel(), data.N, len(steps)).cpu().numpy())
    return np.concatenate(preds)


def targets(data, starts, steps):
    t = np.asarray(starts)[:, None] + data.in_len + np.asarray(steps)[None, :] - 1
    return data.raw_np[t].transpose(0, 2, 1)


def main():
    a = parse()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    data = Data(a.data, m_mode=a.m_mode, device=dev, tod=a.tod, dist_weights=a.dist_weights)
    steps = list(range(1, a.out_len + 1)) if a.out_len > 1 else [a.target_step]
    report_steps = [s for s in (3, 6, 12) if s in steps] or steps
    name = run_name(a)
    os.makedirs(os.path.join(a.out, "preds"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "ckpt"), exist_ok=True)
    test_starts = data.split["test"]
    y_test = targets(data, test_starts, steps)
    info = {"run": name, "args": vars(a), "device": dev, "steps": steps}

    if a.model in ("persistence", "ha"):
        if a.model == "persistence":
            pred = persistence_predict(data, test_starts, steps)
        else:
            pred = ha_predict(data, test_starts, steps, ha_fit(data))
        info.update({"params": 0, "best_epoch": 0, "sec_per_epoch": 0.0})
    else:
        model = build_model(a.model, data.in_ch, len(steps), k=a.k, use_neg=not a.no_neg,
                            use_psi=not a.no_psi, edge_weighting=a.edge_weighting,
                            residual=a.residual).to(dev)
        opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=a.wd)
        sched = torch.optim.lr_scheduler.StepLR(opt, step_size=10, gamma=0.9)
        tr = data.split["train"]
        if a.train_frac < 1:
            tr = tr[-max(1, int(len(tr) * a.train_frac)):]
        val_starts = data.split["val"]
        y_val = targets(data, val_starts, steps)
        ckpt = os.path.join(a.out, "ckpt", name + ".pt")
        best, best_ep, bad, times, history = float("inf"), -1, 0, [], []
        for ep in range(1, a.epochs + 1):
            model.train()
            t0 = time.time()
            perm = np.random.permutation(tr)
            nb, tot = 0, 0.0
            for i in range(0, len(perm), a.batch):
                st = torch.as_tensor(perm[i:i + a.batch], device=dev)
                x, g, y = data.batch(st, steps)
                out = (model(x, g) * data.std + data.mean).reshape(y.shape)
                if a.unmasked_loss:
                    loss = (out - y).abs().mean()
                else:
                    mask = (y != 0).float()
                    loss = ((out - y).abs() * mask).sum() / mask.sum().clamp(min=1)
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += loss.item()
                nb += 1
                if a.max_batches and nb >= a.max_batches:
                    break
            sched.step()
            times.append(time.time() - t0)
            vpred = predict(model, data, val_starts, steps, 256)
            vmae = masked_metrics(vpred, y_val)["mae"]
            history.append({"epoch": ep, "train_loss": tot / nb, "val_mae": vmae, "sec": times[-1]})
            print(f"[{name}] epoch {ep:3d} train {tot / nb:.4f} val MAE {vmae:.4f} ({times[-1]:.1f}s)", flush=True)
            if vmae < best:
                best, best_ep, bad = vmae, ep, 0
                torch.save({"state": model.state_dict(), "args": vars(a)}, ckpt)
            else:
                bad += 1
                if bad >= a.patience:
                    print(f"[{name}] early stop at epoch {ep}")
                    break
        model.load_state_dict(torch.load(ckpt, map_location=dev)["state"])
        pred = predict(model, data, test_starts, steps, 256)
        info.update({"params": sum(p.numel() for p in model.parameters()), "best_epoch": best_ep,
                     "best_val_mae": best, "sec_per_epoch": float(np.mean(times)), "history": history,
                     "checkpoint": ckpt})
        if dev == "cuda":
            info["peak_gpu_mb"] = torch.cuda.max_memory_allocated() / 2 ** 20

    info["test"] = horizon_report(pred, y_test, steps)
    info["test_reported"] = {f"h{h}": info["test"][f"h{h}"] for h in report_steps}
    if not a.no_preds:
        np.savez_compressed(os.path.join(a.out, "preds", name + ".npz"), pred=pred.astype(np.float16),
                            steps=np.array(steps), starts=test_starts)
    with open(os.path.join(a.out, name + ".json"), "w") as f:
        json.dump(info, f, indent=1)
    print(json.dumps({"run": name, "test": info["test_reported"], "avg": info["test"]["avg"]}, indent=1))


if __name__ == "__main__":
    main()
