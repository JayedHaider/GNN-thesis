"""Where and why do models win or fail? Stratified analysis of saved test predictions.

  python analyze.py --data data/metrla --results results --setting H12_window --step 12

For every model variant in the setting (averaged over its seeds) it reports MAE by:
  1. local temporal homophily of the (sample, sensor) pair   <- the core GReTo question
  2. sensor-level average homophily (quintiles)
  3. hour of day (rush hours vs night)
  4. abrupt changes: |future - last observed| > --jump mph (congestion onset/clearance)
  5. sensor in-degree
  6. missing values in the input window
and describes homophily drift over time (train vs val vs test, KS test).
Writes CSVs, PNG plots and report.md into results/analysis_<setting>_step<k>/.
"""
import argparse
import glob
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import ks_2samp  # noqa: E402

from homophily import node_homophily, sample_homophily  # noqa: E402


def load_preds(results, setting):
    runs = defaultdict_list()
    for f in sorted(glob.glob(os.path.join(results, "preds", f"*_{setting}_s*.npz"))):
        run = os.path.basename(f)[:-4]
        runs[re.sub(r"_s\d+", "", run)].append(f)
    return runs


def defaultdict_list():
    from collections import defaultdict
    return defaultdict(list)


def bucket_mae(err, mask, keys, edges, labels):
    """Mean absolute error per bucket of keys (same shape as err)."""
    out = []
    idx = np.digitize(keys, edges[1:-1], right=False)
    for b, lab in enumerate(labels):
        sel = mask & (idx == b) & ~np.isnan(keys)
        out.append((lab, float(err[sel].mean()) if sel.any() else np.nan, int(sel.sum())))
    sel = mask & np.isnan(keys)
    if sel.any():
        out.append(("no signed edges", float(err[sel].mean()), int(sel.sum())))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/metrla")
    ap.add_argument("--results", default="results")
    ap.add_argument("--setting", default="H12_window")
    ap.add_argument("--step", type=int, default=0, help="horizon step to analyse (0 = last)")
    ap.add_argument("--jump", type=float, default=10.0)
    a = ap.parse_args()

    z = np.load(os.path.join(a.data, "data.npz"))
    raw, minutes, in_len = z["raw"], z["minutes"], int(z["in_len"])
    dst, N = z["dst"], raw.shape[1]
    m_mode = a.setting.split("_")[1]
    M = np.load(os.path.join(a.data, f"M_{m_mode}.npy"), mmap_mode="r")
    ND = np.load(os.path.join(a.data, f"ND_{m_mode}.npy"))
    splits = {k: z[k] for k in ("train", "val", "test")}
    runs = load_preds(a.results, a.setting)
    if not runs:
        raise SystemExit(f"no predictions for setting {a.setting}")
    first = np.load(next(iter(runs.values()))[0])
    steps, starts = first["steps"], first["starts"]
    step = a.step or int(steps[-1])
    j = int(np.where(steps == step)[0][0])
    out_dir = os.path.join(a.results, f"analysis_{a.setting}_step{step}")
    os.makedirs(out_dir, exist_ok=True)

    t_target = starts + in_len + step - 1
    true = raw[t_target]  # (S, N)
    mask = true != 0
    last_obs = np.zeros_like(true)
    for t in range(in_len):
        w = raw[starts + t]
        last_obs = np.where(w != 0, w, last_obs)
    errs = {}
    for variant, files in runs.items():
        e = np.mean([np.abs(np.load(f)["pred"][:, :, j].astype(np.float32) - true) for f in files], axis=0)
        errs[variant] = e
    names = sorted(errs, key=lambda v: np.nanmean(np.where(mask, errs[v], np.nan)))

    report = [f"# Stratified analysis: {a.setting}, horizon step {step} ({step * 5} min)\n",
              f"Variants (mean over seeds): {', '.join(names)}\n"]

    # 0. overall
    overall = pd.DataFrame({"variant": names, "MAE": [float(errs[v][mask].mean()) for v in names],
                            "seeds": [len(runs[v]) for v in names]})
    overall.to_csv(os.path.join(out_dir, "overall.csv"), index=False)
    report += ["## Overall MAE\n", overall.to_markdown(index=False), "\n"]

    # 1. local homophily per (sample, sensor)
    hom = node_homophily(ND[starts])  # (S, N)
    edges = [0, 0.2, 0.4, 0.6, 0.8, 1.0001]
    labels = ["0-0.2", "0.2-0.4", "0.4-0.6", "0.6-0.8", "0.8-1"]
    tab = {}
    for v in names:
        res = bucket_mae(errs[v], mask, hom, edges, labels)
        tab[v] = {lab: m for lab, m, _ in res}
        counts = {lab: c for lab, _, c in res}
    df1 = pd.DataFrame(tab).T
    df1.loc["share of cells"] = pd.Series(counts) / sum(counts.values())
    df1.to_csv(os.path.join(out_dir, "mae_by_local_homophily.csv"))
    report += ["## MAE by local temporal homophily (share of signed neighbours that are positive)\n",
               "Low values = heterophilic neighbourhood at that moment. This is where GReTo should help.\n",
               df1.round(3).to_markdown(), "\n"]

    # 2. sensor-level homophily quintiles
    sens_h = np.nanmean(hom, axis=0)
    q = np.nanquantile(sens_h, [0, 0.2, 0.4, 0.6, 0.8, 1.0])
    q[-1] += 1e-9
    qlab = [f"Q{i + 1}" for i in range(5)]
    tab2 = {}
    for v in names:
        per_sensor = np.array([errs[v][mask[:, n], n].mean() if mask[:, n].any() else np.nan for n in range(N)])
        tab2[v] = {qlab[b]: float(np.nanmean(per_sensor[(sens_h >= q[b]) & (sens_h < q[b + 1])])) for b in range(5)}
    df2 = pd.DataFrame(tab2).T
    df2.to_csv(os.path.join(out_dir, "mae_by_sensor_homophily_quintile.csv"))
    report += ["## MAE by sensor homophily quintile (Q1 = most heterophilic sensors)\n",
               df2.round(3).to_markdown(), "\n"]

    # 3. hour of day
    hours = minutes[t_target] // 60
    df3 = pd.DataFrame({v: [errs[v][(hours == h)[:, None] & mask].mean() for h in range(24)] for v in names},
                       index=range(24))
    df3.to_csv(os.path.join(out_dir, "mae_by_hour.csv"))
    fig, ax = plt.subplots(figsize=(10, 4))
    for v in names:
        ax.plot(df3.index, df3[v], label=v)
    ax.set_xlabel("hour of day")
    ax.set_ylabel("MAE (mph)")
    ax.set_title(f"MAE by hour, step {step}")
    ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1.01, 0.5))
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "mae_by_hour.png"), dpi=150)
    plt.close(fig)
    rush = np.isin(hours, [7, 8, 9, 16, 17, 18, 19])[:, None] & mask
    report += ["## Rush hours (7-9 h, 16-19 h) vs rest\n",
               pd.DataFrame({v: {"rush": errs[v][rush].mean(), "other": errs[v][mask & ~rush].mean()}
                             for v in names}).T.round(3).to_markdown(), "\n"]

    # 4. abrupt changes
    jump = (np.abs(true - last_obs) > a.jump) & (last_obs != 0) & mask
    df4 = pd.DataFrame({v: {"abrupt": errs[v][jump].mean(), "normal": errs[v][mask & ~jump].mean()}
                        for v in names}).T
    df4["share_abrupt"] = jump.sum() / mask.sum()
    df4.to_csv(os.path.join(out_dir, "mae_abrupt_vs_normal.csv"))
    report += [f"## Abrupt changes (|future - last observed| > {a.jump} mph)\n",
               df4.round(3).to_markdown(), "\n"]

    # 5. in-degree
    deg = np.bincount(dst, minlength=N)
    dq = np.unique(np.quantile(deg, [0, 1 / 3, 2 / 3, 1.0]))
    dlab = [f"deg {int(dq[i])}-{int(dq[i + 1])}" for i in range(len(dq) - 1)]
    tab5 = {}
    for v in names:
        per_sensor = np.array([errs[v][mask[:, n], n].mean() if mask[:, n].any() else np.nan for n in range(N)])
        b = np.clip(np.digitize(deg, dq[1:-1]), 0, len(dlab) - 1)
        tab5[v] = {dlab[i]: float(np.nanmean(per_sensor[b == i])) for i in range(len(dlab))}
    df5 = pd.DataFrame(tab5).T
    df5.to_csv(os.path.join(out_dir, "mae_by_degree.csv"))
    report += ["## MAE by sensor in-degree\n", df5.round(3).to_markdown(), "\n"]

    # 6. missing inputs
    miss = np.zeros_like(mask)
    for t in range(in_len):
        miss |= raw[starts + t] == 0
    df6 = pd.DataFrame({v: {"input has missing": errs[v][mask & miss].mean(),
                            "input complete": errs[v][mask & ~miss].mean()} for v in names}).T
    report += ["## Missing values in the input window\n", df6.round(3).to_markdown(), "\n"]

    # 7. homophily drift over time
    h_all = sample_homophily(M)
    drift = {k: h_all[v] for k, v in splits.items()}
    ks = ks_2samp(drift["train"][~np.isnan(drift["train"])], drift["test"][~np.isnan(drift["test"])])
    report += ["## Homophily drift\n",
               pd.DataFrame({k: {"mean": np.nanmean(v), "std": np.nanstd(v)} for k, v in drift.items()}).T
               .round(4).to_markdown(),
               f"\nKS test train vs test: statistic {ks.statistic:.4f}, p = {ks.pvalue:.2e}. "
               "A large statistic means the share of positive edges is distributed differently at test time.\n"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
    axes[0].plot(pd.Series(h_all).rolling(288, min_periods=1).mean().values, lw=0.8)
    for k, c in zip(("val", "test"), ("tab:orange", "tab:red")):
        axes[0].axvspan(splits[k][0], splits[k][-1], color=c, alpha=0.1, label=k)
    axes[0].set_title("Global homophily over time (1-day rolling mean)")
    axes[0].set_xlabel("sample index (5-min steps)")
    axes[0].legend(fontsize=7)
    prof = pd.Series(h_all).groupby(minutes[np.arange(len(h_all)) + in_len - 1] // 60).mean()
    axes[1].plot(prof.index, prof.values, marker="o", ms=3)
    axes[1].set_title("Global homophily by hour of day")
    axes[1].set_xlabel("hour")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "homophily_over_time.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9.5, 4))
    for v in names:
        ax.plot(labels, [df1.loc[v, l] for l in labels], marker="o", label=v)
    ax.set_xlabel("local homophily bucket (low = heterophilic)")
    ax.set_ylabel("MAE (mph)")
    ax.set_title(f"MAE by local temporal homophily, step {step}")
    ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1.01, 0.5))
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "mae_by_local_homophily.png"), dpi=150)
    plt.close(fig)

    with open(os.path.join(out_dir, "report.md"), "w") as f:
        f.write("\n".join(report))
    print("\n".join(report))
    print(f"\nWritten to {out_dir}")


if __name__ == "__main__":
    main()
