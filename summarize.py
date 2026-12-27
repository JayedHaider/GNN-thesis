"""Collect all runs into one table: mean +/- std over seeds, gain vs GReTo, paired tests.

  python summarize.py --results results

Writes results/summary.csv and results/summary.md.
Paired test: for each model vs GReTo (same setting), per-sensor test MAE averaged
over the seeds both have, then a Wilcoxon signed-rank test across sensors.
"""
import argparse
import glob
import json
import os
import re
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


def setting_of(run):
    m = re.search(r"_(H\d+|step\d+)_(window|oracle)_", run + "_")
    return f"{m.group(1)}_{m.group(2)}" if m else "unknown"


def variant_of(run):
    return re.sub(r"_s\d+", "", run)


def per_sensor_mae(pred_file, data_raw, in_len):
    z = np.load(pred_file)
    pred, steps, starts = z["pred"].astype(np.float32), z["steps"], z["starts"]
    t = starts[:, None] + in_len + steps[None, :] - 1
    true = data_raw[t].transpose(0, 2, 1)
    mask = true != 0
    err = np.where(mask, np.abs(pred - true), 0.0)
    return err.sum(axis=(0, 2)) / np.maximum(mask.sum(axis=(0, 2)), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--data", default="data/metrla")
    a = ap.parse_args()
    rows = []
    for f in sorted(glob.glob(os.path.join(a.results, "*.json"))):
        info = json.load(open(f))
        if "test" not in info:
            continue
        r = {"run": info["run"], "variant": variant_of(info["run"]), "setting": setting_of(info["run"]),
             "model": info["args"]["model"], "seed": info["args"]["seed"], "params": info.get("params", 0),
             "sec_per_epoch": info.get("sec_per_epoch", 0), "best_epoch": info.get("best_epoch", 0)}
        for h, m in {**info["test_reported"], "avg": info["test"]["avg"]}.items():
            for k, v in m.items():
                r[f"{h}_{k}"] = v
        rows.append(r)
    if not rows:
        print("no runs found")
        return
    df = pd.DataFrame(rows)
    metric_cols = [c for c in df.columns if re.match(r"(h\d+|avg)_(mae|rmse|mape)", c)]
    g = df.groupby(["setting", "variant"])
    mean, std, n = g[metric_cols].mean(), g[metric_cols].std().fillna(0), g.size()
    out = mean.copy()
    for c in metric_cols:
        out[c] = [f"{m:.3f} ± {s:.3f}" for m, s in zip(mean[c], std[c])]
    out["seeds"] = n
    out["params"] = g["params"].first()
    out["sec_per_epoch"] = g["sec_per_epoch"].mean().round(1)

    # paired Wilcoxon vs GReTo on per-sensor MAE
    raw = np.load(os.path.join(a.data, "data.npz"))["raw"]
    in_len = int(np.load(os.path.join(a.data, "data.npz"))["in_len"])
    pvals, gains = {}, {}
    for setting in df["setting"].unique():
        sub = df[df.setting == setting]
        ref = sub[sub.variant == f"greto_{setting}"]
        if ref.empty:
            continue
        def sensor_mae(runs):
            return np.mean([per_sensor_mae(os.path.join(a.results, "preds", r + ".npz"), raw, in_len)
                            for r in runs], axis=0)
        for variant in sub.variant.unique():
            if variant == f"greto_{setting}":
                continue
            other = sub[sub.variant == variant]
            try:
                a_mae = sensor_mae(ref.run)  # GReTo, averaged over its seeds
                b_mae = sensor_mae(other.run)
                pvals[(setting, variant)] = float(wilcoxon(a_mae, b_mae).pvalue)
                gains[(setting, variant)] = float((b_mae.mean() - a_mae.mean()) / b_mae.mean() * 100)
            except FileNotFoundError:
                pass
    out["greto_gain_%"] = [round(gains.get(i, np.nan), 2) for i in out.index]
    out["wilcoxon_p_vs_greto"] = [pvals.get(i, np.nan) for i in out.index]
    out = out.reset_index()
    out.to_csv(os.path.join(a.results, "summary.csv"), index=False)
    with open(os.path.join(a.results, "summary.md"), "w") as f:
        f.write("# Benchmark summary\n\n")
        f.write("Mean ± std over seeds. greto_gain_% = how much lower GReTo's MAE is than this row "
                "(positive = GReTo better). Wilcoxon p compares per-sensor MAE with GReTo.\n\n")
        for setting, part in out.groupby("setting"):
            f.write(f"## {setting}\n\n")
            f.write(part.drop(columns=["setting"]).to_markdown(index=False))
            f.write("\n\n")
    print(open(os.path.join(a.results, "summary.md")).read())


if __name__ == "__main__":
    main()
