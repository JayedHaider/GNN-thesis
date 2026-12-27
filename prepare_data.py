"""Turn metr-la.csv into everything GReTo and the baselines need.

Usage:
  python prepare_data.py --csv data/metr-la.csv \
      --distances data/distances_la_2012.csv --out data/metrla

Outputs in --out:
  data.npz          speeds, time features, graph, chronological splits, scaler
  M_window.npy      per-sample edge labels from the input window (honest)
  ND_window.npy     per-sample neighbourhood distribution (honest)
  M_oracle.npy / ND_oracle.npy   only with --oracle (leaks one future step)
  stats.json        missing rate, graph size, homophily per split

Graph: with --distances (DCRNN's distances_la_2012.csv) the adjacency is the
standard thresholded Gaussian kernel of road distance used by DCRNN, Graph
WaveNet and most METR-LA papers. Without it, a k-nearest-neighbour graph on
Pearson correlation of TRAINING data only is built (no test leakage).
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from homophily import edge_labels, node_distribution, sample_homophily


def load_csv(path):
    df = pd.read_csv(path, index_col=0)
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()
    full = pd.date_range(df.index[0], df.index[-1], freq="5min")
    if len(full) != len(df):
        print(f"[prepare] {len(full) - len(df)} missing timestamps filled with 0 (missing)")
        df = df.reindex(full, fill_value=0.0)
    df = df.fillna(0.0)
    df.columns = [str(c) for c in df.columns]
    return df


def adjacency_from_distances(sensor_ids, dist_csv, normalized_k=0.1):
    """DCRNN's gen_adj_mx.py: exp(-(d/std)^2), entries below normalized_k set to 0."""
    d = pd.read_csv(dist_csv, dtype={"from": str, "to": str})
    idx = {s: i for i, s in enumerate(sensor_ids)}
    n = len(sensor_ids)
    dist = np.full((n, n), np.inf, dtype=np.float64)
    for f, t, c in d[["from", "to", "cost"]].itertuples(index=False):
        if f in idx and t in idx:
            dist[idx[f], idx[t]] = c
    finite = dist[~np.isinf(dist)]
    std = finite.std()
    adj = np.exp(-np.square(dist / std))
    adj[adj < normalized_k] = 0.0
    missing = [s for s in sensor_ids if s not in set(d["from"])]
    if missing:
        print(f"[prepare] warning: {len(missing)} sensors not found in the distance file")
    return adj


def adjacency_from_correlation(train_raw, k=8):
    x = train_raw.astype(np.float64).copy()
    x[x == 0] = np.nan
    corr = pd.DataFrame(x).corr(min_periods=100).values
    corr = np.nan_to_num(corr, nan=-1.0)
    np.fill_diagonal(corr, -np.inf)
    n = corr.shape[0]
    adj = np.zeros((n, n))
    nn_idx = np.argsort(-corr, axis=1)[:, :k]
    adj[np.repeat(np.arange(n), k), nn_idx.ravel()] = 1.0
    return np.maximum(adj, adj.T)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--distances", default=None)
    ap.add_argument("--out", default="data/metrla")
    ap.add_argument("--in_len", type=int, default=12)
    ap.add_argument("--max_h", type=int, default=12, help="largest horizon; fixes the sample set")
    ap.add_argument("--train", type=float, default=0.7)
    ap.add_argument("--test", type=float, default=0.2)
    ap.add_argument("--tau", type=float, default=0.3, help="correlation threshold for +/- edges")
    ap.add_argument("--knn", type=int, default=8)
    ap.add_argument("--oracle", action="store_true", help="also build leaky oracle labels (diagnostic)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    df = load_csv(args.csv)
    raw = df.values.astype(np.float32)
    T, N = raw.shape
    S = T - args.in_len - args.max_h + 1
    n_train = round(S * args.train)
    n_test = round(S * args.test)
    n_val = S - n_train - n_test
    starts = np.arange(S)
    split = {"train": starts[:n_train], "val": starts[n_train:n_train + n_val], "test": starts[-n_test:]}
    train_time_end = n_train + args.in_len - 1  # last input step used by training samples

    if args.distances:
        adj = adjacency_from_distances(list(df.columns), args.distances)
        graph_source = "road distance (DCRNN kernel)"
    else:
        adj = adjacency_from_correlation(raw[:train_time_end], k=args.knn)
        graph_source = f"kNN correlation on training data (k={args.knn})"
    np.fill_diagonal(adj, 0.0)  # self-loops are added inside the GCN layer
    src, dst = np.nonzero(adj)  # message from row (source) to column (target), as in the GReTo code
    w = adj[src, dst].astype(np.float32)

    nz = raw[:train_time_end][raw[:train_time_end] != 0]
    mean, std = float(nz.mean()), float(nz.std())

    ts = df.index
    minutes = (ts.hour * 60 + ts.minute).values.astype(np.int16)
    dow = ts.dayofweek.values.astype(np.int8)

    np.savez(os.path.join(args.out, "data.npz"), raw=raw, minutes=minutes, dow=dow,
             src=src.astype(np.int64), dst=dst.astype(np.int64), w=w,
             train=split["train"], val=split["val"], test=split["test"],
             mean=mean, std=std, in_len=args.in_len, max_h=args.max_h,
             sensors=np.array(df.columns), timestamps=ts.values.astype("datetime64[m]").astype(np.int64))

    stats = {"T": T, "N": N, "samples": S, "train": n_train, "val": n_val, "test": n_test,
             "missing_rate": float((raw == 0).mean()), "edges": int(len(src)),
             "graph": graph_source, "scaler_mean": mean, "scaler_std": std, "tau": args.tau,
             "start": str(ts[0]), "end": str(ts[-1])}

    modes = ["window"] + (["oracle"] if args.oracle else [])
    for mode in modes:
        print(f"[prepare] edge labels ({mode}) for {S} samples x {len(src)} edges ...")
        M = edge_labels(raw, src, dst, S, in_len=args.in_len, tau=args.tau, mode=mode)
        ND = node_distribution(M, dst, N)
        np.save(os.path.join(args.out, f"M_{mode}.npy"), M)
        np.save(os.path.join(args.out, f"ND_{mode}.npy"), ND)
        h = sample_homophily(M)
        stats[f"homophily_{mode}"] = {k: float(np.nanmean(h[v])) for k, v in split.items()}
        stats[f"pos_edge_share_{mode}"] = float(M[:, :, 0].mean())
        stats[f"neg_edge_share_{mode}"] = float(M[:, :, 1].mean())

    with open(os.path.join(args.out, "stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
