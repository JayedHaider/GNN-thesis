"""Stress tests: re-evaluate trained checkpoints on the test set under perturbations.

Example:
  python evaluate.py --data data/metrla --runs results/greto_H12_window_s0.json results/gcn_H12_window_s0.json

Perturbations (all at test time, the model is not retrained):
  sensor_drop  share of sensors whose whole input window is missing
  noise        Gaussian noise on inputs, in mph
  edge_drop    share of road edges removed
  edge_add     random wrong edges added, as a share of the real edge count
  m_flip       share of edges whose +/- homophily label is swapped (GReTo only)
Writes results/stress/<run>.json and prints MAE at each level.
"""
import argparse
import json
import os

import numpy as np
import torch

from common import Data, horizon_report
from models import build_model
from train import predict, targets

LEVELS = {
    "sensor_drop": [0.0, 0.1, 0.2, 0.4],
    "noise": [0.0, 2.0, 5.0, 10.0],
    "edge_drop": [0.0, 0.2, 0.4, 0.8],
    "edge_add": [0.0, 0.2, 0.5, 1.0],
    "m_flip": [0.0, 0.1, 0.3, 0.5],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/metrla")
    ap.add_argument("--runs", nargs="+", required=True, help="run json files written by train.py")
    ap.add_argument("--kinds", nargs="+", default=list(LEVELS))
    ap.add_argument("--repeats", type=int, default=3, help="random draws per level")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="results/stress")
    a = ap.parse_args()
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    os.makedirs(a.out, exist_ok=True)

    for run_file in a.runs:
        info = json.load(open(run_file))
        ra = info["args"]
        if ra["model"] in ("persistence", "ha"):
            print(f"skip {info['run']}: not a trained model")
            continue
        data = Data(a.data, m_mode=ra["m_mode"], device=dev, tod=ra["tod"], dist_weights=ra["dist_weights"])
        steps = info["steps"]
        model = build_model(ra["model"], data.in_ch, len(steps), k=ra["k"], use_neg=not ra["no_neg"],
                            use_psi=not ra["no_psi"], edge_weighting=ra["edge_weighting"],
                            residual=ra.get("residual", False)).to(dev)
        model.load_state_dict(torch.load(info["checkpoint"], map_location=dev)["state"])
        starts = data.split["test"]
        y = targets(data, starts, steps)
        res = {"run": info["run"], "model": ra["model"], "steps": steps, "results": {}}
        for kind in a.kinds:
            if kind == "m_flip" and ra["model"] != "greto":
                continue
            res["results"][kind] = []
            for lvl in LEVELS[kind]:
                maes = []
                for r in range(a.repeats if lvl > 0 else 1):
                    p = None if lvl == 0 else (kind, lvl)
                    pred = predict(model, data, starts, steps, 256, perturb=p, seed=1000 + r)
                    maes.append(horizon_report(pred, y, steps)["avg"]["mae"])
                res["results"][kind].append({"level": lvl, "mae_mean": float(np.mean(maes)),
                                             "mae_std": float(np.std(maes))})
                print(f"{info['run']:40s} {kind:12s} {lvl:5.2f}  MAE {np.mean(maes):.4f}", flush=True)
        with open(os.path.join(a.out, info["run"] + ".json"), "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
