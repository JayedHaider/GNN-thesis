"""Temporal homophily measures for sensor (regression) graphs.

GReTo needs, for every sample and every edge, whether the neighbour is
"positively" or "negatively" related to the target node. The released GReTo
code loads these as pre-computed files (M_pos.pt, M_neg.pt, ND_t.pt) but does
not include the script that makes them. This module rebuilds them from the
paper's idea:

* For a sample whose input window covers steps s .. s+11, take the 11 changes
  dx(t) = x(t+1) - x(t) of each sensor inside the window.
* For an edge j -> i, compute the Pearson correlation of the two change series.
  corr >  tau  -> positive edge (M_pos = 1)
  corr < -tau  -> negative edge (M_neg = 1)
  otherwise    -> neutral
* ND (neighbourhood distribution) of node i = share of its incoming edges that
  are positive, negative and neutral. It has 3 numbers, matching GReTo's
  Linear(3, 64) psi-MLP.

mode="window" uses the input window only (no leakage, the honest setting).
mode="oracle" adds the first future step to the window. It leaks the target and
exists ONLY to measure how much GReTo depends on knowing the true future
homophily. Never report oracle numbers as results.
"""
import numpy as np
from scipy import sparse

MISSING = 0.0  # METR-LA marks missing readings with 0


def valid_diffs(raw):
    """Changes between consecutive steps; NaN where either reading is missing."""
    x = raw.astype(np.float64)
    x[raw == MISSING] = np.nan
    return np.diff(x, axis=0)  # (T-1, N)


def _rolling_sum(a, L):
    cs = np.concatenate([np.zeros((1,) + a.shape[1:]), np.cumsum(a, axis=0)], axis=0)
    return cs[L:] - cs[:-L]


def edge_labels(raw, src, dst, num_samples, in_len=12, tau=0.3, mode="window",
                min_pairs=4, chunk=256):
    """Return M of shape (num_samples, E, 2) as int8: [:, :, 0]=positive, [:, :, 1]=negative.

    Sample s uses changes s .. s+in_len-2 (window) or s .. s+in_len-1 (oracle).
    """
    d = valid_diffs(raw)
    L = in_len - 1 if mode == "window" else in_len
    E = len(src)
    M = np.zeros((num_samples, E, 2), dtype=np.int8)
    for e0 in range(0, E, chunk):
        e1 = min(E, e0 + chunk)
        a = d[:, src[e0:e1]]
        b = d[:, dst[e0:e1]]
        v = (~np.isnan(a)) & (~np.isnan(b))
        a = np.where(v, a, 0.0)
        b = np.where(v, b, 0.0)
        n = _rolling_sum(v.astype(np.float64), L)[:num_samples]
        sa = _rolling_sum(a, L)[:num_samples]
        sb = _rolling_sum(b, L)[:num_samples]
        saa = _rolling_sum(a * a, L)[:num_samples]
        sbb = _rolling_sum(b * b, L)[:num_samples]
        sab = _rolling_sum(a * b, L)[:num_samples]
        with np.errstate(invalid="ignore", divide="ignore"):
            cov = sab - sa * sb / n
            va = saa - sa * sa / n
            vb = sbb - sb * sb / n
            corr = cov / np.sqrt(va * vb)
        ok = (n >= min_pairs) & np.isfinite(corr)
        M[:, e0:e1, 0] = (ok & (corr > tau)).astype(np.int8)
        M[:, e0:e1, 1] = (ok & (corr < -tau)).astype(np.int8)
    return M


def node_distribution(M, dst, num_nodes):
    """ND of shape (S, N, 3): share of incoming edges that are positive, negative, neutral."""
    S, E, _ = M.shape
    inc = sparse.csr_matrix((np.ones(E), (np.arange(E), dst)), shape=(E, num_nodes))
    deg = np.asarray(inc.sum(axis=0)).ravel()
    pos = np.asarray((sparse.csr_matrix(M[:, :, 0].astype(np.float32)) @ inc).todense())
    neg = np.asarray((sparse.csr_matrix(M[:, :, 1].astype(np.float32)) @ inc).todense())
    safe = np.maximum(deg, 1)[None, :]
    p, q = pos / safe, neg / safe
    neutral = np.where(deg[None, :] > 0, 1 - p - q, 1.0)
    return np.stack([p, q, neutral], axis=-1).astype(np.float16)


def sample_homophily(M):
    """Per-sample global homophily: positive edges / (positive + negative). NaN if none."""
    pos = M[:, :, 0].sum(1).astype(np.float64)
    neg = M[:, :, 1].sum(1).astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        return pos / (pos + neg)


def node_homophily(ND):
    """Per-sample, per-node homophily among signed edges: pos / (pos + neg)."""
    p = ND[..., 0].astype(np.float64)
    q = ND[..., 1].astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        return p / (p + q)
