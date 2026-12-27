"""Data loading, batching, perturbations, metrics and non-learned baselines."""
import os

import numpy as np
import torch

from models import batch_graph


class Data:
    """Holds one prepared dataset on a device and builds batches on the fly."""

    def __init__(self, data_dir, m_mode="window", device="cpu", tod=False, dist_weights=False):
        z = np.load(os.path.join(data_dir, "data.npz"))
        self.raw_np = z["raw"]
        self.T, self.N = self.raw_np.shape
        self.in_len, self.max_h = int(z["in_len"]), int(z["max_h"])
        self.mean, self.std = float(z["mean"]), float(z["std"])
        self.split = {k: z[k] for k in ("train", "val", "test")}
        self.minutes, self.dow = z["minutes"], z["dow"]
        self.device = device
        self.tod = tod
        self.raw = torch.tensor(self.raw_np, device=device)
        scaled = (self.raw - self.mean) / self.std
        self.scaled = torch.where(self.raw == 0, torch.zeros_like(scaled), scaled)  # missing -> mean
        self.tod_feat = torch.tensor(self.minutes / 1440.0, dtype=torch.float32, device=device)
        self.src = torch.tensor(z["src"], device=device)
        self.dst = torch.tensor(z["dst"], device=device)
        self.E = self.src.numel()
        self.w_dist = torch.tensor(z["w"], device=device)
        self.w_base = self.w_dist if dist_weights else torch.ones_like(self.w_dist)
        self.M = torch.tensor(np.load(os.path.join(data_dir, f"M_{m_mode}.npy")), device=device)
        self.ND = torch.tensor(np.load(os.path.join(data_dir, f"ND_{m_mode}.npy")), device=device)
        self._graph_cache = {}

    @property
    def in_ch(self):
        return 2 if self.tod else 1

    def graph(self, b):
        if b not in self._graph_cache:
            self._graph_cache[b] = batch_graph(self.src, self.dst, self.N, b)
        return self._graph_cache[b]

    def batch(self, starts, steps, perturb=None, rng=None):
        """starts: LongTensor of sample starts. steps: 1-based horizons to predict, e.g. [1] or 1..12.

        Returns x (B*N, in_ch, in_len), graph dict, y (B, N, H) in original units.
        """
        b = starts.numel()
        ar = torch.arange(self.in_len, device=self.device)
        t_in = starts[:, None] + ar  # (B, L)
        x = self.scaled[t_in]  # (B, L, N)
        raw_in = self.raw[t_in]
        steps_t = torch.as_tensor(steps, device=self.device) - 1
        y = self.raw[starts[:, None] + self.in_len + steps_t].permute(0, 2, 1)  # (B, N, H)
        m = self.M[starts].float()  # (B, E, 2)
        nd = self.ND[starts].float()  # (B, N, 3)
        src, dst = self.graph(b)
        w = self.w_base.repeat(b)
        if perturb:
            x, m, src, dst, w = apply_perturbation(perturb, x, raw_in, m, src, dst, w, self, rng)
        x = x.permute(0, 2, 1).reshape(b * self.N, 1, self.in_len)
        if self.tod:
            tf = self.tod_feat[t_in][:, None, :].expand(b, self.N, self.in_len).reshape(b * self.N, 1, self.in_len)
            x = torch.cat([x, tf], dim=1)
        g = {"src": src, "dst": dst, "w": w, "m_pos": m[:, :, 0].reshape(-1),
             "m_neg": m[:, :, 1].reshape(-1), "nd": nd.reshape(b * self.N, 3)}
        return x, g, y


def apply_perturbation(p, x, raw_in, m, src, dst, w, data, rng):
    """Test-time stress tests. p = (kind, level)."""
    kind, level = p
    gen = rng
    if kind == "sensor_drop":  # whole sensors go silent for the whole input window
        drop = torch.rand(x.shape[0], 1, x.shape[2], generator=gen, device=x.device) < level
        x = torch.where(drop, torch.zeros_like(x), x)
    elif kind == "noise":  # Gaussian noise, level in mph
        x = x + torch.randn(x.shape, generator=gen, device=x.device) * (level / data.std)
    elif kind == "edge_drop":
        keep = torch.rand(src.numel(), generator=gen, device=src.device) >= level
        src, dst, w = src[keep], dst[keep], w[keep]
        mf = m.reshape(-1, 2)[keep]
        return x, mf.reshape(1, -1, 2), src, dst, w
    elif kind == "edge_add":  # random wrong edges, share = level of the real edge count
        b = x.shape[0]
        n_new = int(level * data.E)
        s_new = torch.randint(0, data.N, (b, n_new), generator=gen, device=src.device)
        d_new = torch.randint(0, data.N, (b, n_new), generator=gen, device=src.device)
        off = (torch.arange(b, device=src.device) * data.N)[:, None]
        src = torch.cat([src, (s_new + off).reshape(-1)])
        dst = torch.cat([dst, (d_new + off).reshape(-1)])
        w = torch.cat([w, torch.ones(b * n_new, device=w.device)])
        mf = torch.cat([m.reshape(-1, 2), torch.zeros(b * n_new, 2, device=m.device)])
        return x, mf.reshape(1, -1, 2), src, dst, w
    elif kind == "m_flip":  # homophily labels estimated wrongly: swap + and - on a share of edges
        flip = (torch.rand(m.shape[:2], generator=gen, device=m.device) < level).unsqueeze(-1)
        m = torch.where(flip, m.flip(-1), m)
    else:
        raise ValueError(kind)
    return x, m, src, dst, w


def masked_metrics(pred, true):
    """MAE, RMSE, MAPE(%) ignoring zero (missing) targets. Arrays of any equal shape."""
    mask = true != 0
    if mask.sum() == 0:
        return {"mae": float("nan"), "rmse": float("nan"), "mape": float("nan")}
    e = pred[mask] - true[mask]
    return {"mae": float(np.abs(e).mean()), "rmse": float(np.sqrt((e ** 2).mean())),
            "mape": float((np.abs(e) / true[mask]).mean() * 100)}


def horizon_report(pred, true, steps):
    """pred/true: (S, N, H). Per reported horizon plus the average over all horizons."""
    out = {"avg": masked_metrics(pred, true)}
    for j, h in enumerate(steps):
        out[f"h{h}"] = masked_metrics(pred[:, :, j], true[:, :, j])
    return out


def persistence_predict(data, starts, steps):
    """Last non-missing value in the input window, repeated for every horizon."""
    raw = data.raw_np
    out = np.zeros((len(starts), data.N, len(steps)), dtype=np.float32)
    for i, s in enumerate(starts):
        win = raw[s:s + data.in_len]
        last = np.zeros(data.N, dtype=np.float32)
        for t in range(data.in_len):
            last = np.where(win[t] != 0, win[t], last)
        out[i] = last[:, None]
    return out


def ha_fit(data):
    """Historical average per (day of week, 5-minute slot, sensor) from training time only."""
    end = int(data.split["train"][-1]) + data.in_len
    slot = data.dow.astype(np.int64) * 288 + data.minutes.astype(np.int64) // 5
    raw = data.raw_np
    s = np.zeros((7 * 288, data.N))
    c = np.zeros((7 * 288, data.N))
    np.add.at(s, slot[:end], raw[:end])
    np.add.at(c, slot[:end], (raw[:end] != 0).astype(np.float64))
    table = s / np.maximum(c, 1)
    overall = raw[:end][raw[:end] != 0].mean()
    table[c == 0] = overall
    return table, slot


def ha_predict(data, starts, steps, table_slot):
    table, slot = table_slot
    t = np.asarray(starts)[:, None] + data.in_len + np.asarray(steps)[None, :] - 1
    return table[slot[t]].transpose(0, 2, 1).astype(np.float32)  # (S, N, H)
