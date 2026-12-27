"""Make a METR-LA-shaped CSV with CONTROLLED temporal heterophily.

  python tools/make_synthetic.py --header data/metr-la.csv \
      --distances data/distances_la_2012.csv --hetero 0.15 --days 14 --out data/syn_h015.csv

Two uses:
  1. Smoke test: check the whole pipeline runs in minutes before the full METR-LA run.
  2. Stress test: vary --hetero (share of sensors whose congestion moves OPPOSITE to
     their road neighbours) and --switch (chance per day that a sensor flips sign,
     i.e. homophily drift), then see which models break. This is the
     "one factor at a time" design from the benchmark plan.

Speeds = sensor base level - weekday rush-hour dip - sign_i(t) * congestion_i(t) + noise,
where congestion is an AR(1) process diffused over the road graph, so road
neighbours congest together unless their sign differs. Missing values are zeros,
including whole-row outages, as in METR-LA.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from prepare_data import adjacency_from_distances  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--header", required=True, help="real metr-la.csv (only the header is read)")
    ap.add_argument("--distances", default=None, help="distances_la_2012.csv; without it groups are random")
    ap.add_argument("--days", type=int, default=14)
    ap.add_argument("--hetero", type=float, default=0.15, help="share of sensors moving opposite to neighbours")
    ap.add_argument("--switch", type=float, default=0.0, help="per-day chance a sensor flips sign (drift)")
    ap.add_argument("--noise", type=float, default=1.5)
    ap.add_argument("--out", default="data/synthetic.csv")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    sensors = list(pd.read_csv(a.header, index_col=0, nrows=1).columns)
    n, t = len(sensors), a.days * 288
    idx = pd.date_range("2012-03-01", periods=t, freq="5min")
    hour = (idx.hour + idx.minute / 60).values
    weekday = (idx.dayofweek < 5).astype(float)

    if a.distances:
        adj = adjacency_from_distances(sensors, a.distances)
        adj = np.maximum(adj, adj.T)
        np.fill_diagonal(adj, 1.0)
    else:
        adj = np.eye(n)
    p = adj / adj.sum(1, keepdims=True)
    mix = np.linalg.matrix_power(p, 4)  # congestion spreads about 4 road hops

    e = rng.normal(0, 1, (t, n))
    ar = np.zeros((t, n))
    for i in range(1, t):
        ar[i] = 0.97 * ar[i - 1] + e[i]
    congestion = ar @ mix.T
    congestion /= congestion.std()

    sign = np.where(rng.random(n) < a.hetero, -1.0, 1.0)
    signs = np.tile(sign, (t, 1))
    if a.switch > 0:
        for d in range(1, a.days):
            flip = rng.random(n) < a.switch
            sign = np.where(flip, -sign, sign)
            signs[d * 288:] = sign

    base = rng.uniform(58, 66, n)
    depth = rng.uniform(5, 20, n)
    rush = np.exp(-((hour - 8) ** 2) / 1.5) + np.exp(-((hour - 17.5) ** 2) / 2.0)
    speed = (base[None, :] - depth[None, :] * (rush * weekday)[:, None]
             - 6.0 * signs * congestion + rng.normal(0, a.noise, (t, n)))
    speed = np.clip(speed, 3, 70)
    speed[rng.random((t, n)) < 0.05] = 0.0
    speed[rng.random(t) < 0.01] = 0.0
    pd.DataFrame(speed, index=idx, columns=sensors).to_csv(a.out)
    print(f"wrote {a.out}: {t} steps x {n} sensors, hetero={a.hetero}, switch={a.switch}")


if __name__ == "__main__":
    main()
