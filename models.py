"""GReTo (faithful port of the released code) plus baselines on the same backbone.

Backbone (from GReTo.py): causal conv 12->10, two spatio-temporal blocks
(gated temporal conv -> spatial layer -> gated temporal conv; 10->8->6, 6->4->2),
then conv 2->1 and a linear head. The spatial layer is what changes:

  greto : k-hop GCN on positive-weighted edges, mixed by psi = MLP(ND), plus a
          one-hop GCN on negative-weighted edges, then a linear mix (as released)
  gcn   : one plain GCN layer (the authors' own baseline inside GReTo.py)
  sage  : GraphSAGE mean aggregation
  none  : no spatial layer (temporal convolutions only)
Graph-free baselines: mlp, lstm. Non-learned baselines live in train.py.

Edge weights follow the released code: positive branch uses 1 + M_pos and the
negative branch uses 1 + M_neg, so every edge is kept and labelled edges get
weight 2. ("Signed" message passing in the paper; the code has no negative
weights. Use --edge_weighting mask to keep only labelled edges instead.)

GCN and SAGE are written in plain PyTorch, so torch_geometric is not needed.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def batch_graph(src, dst, num_nodes, batch_size):
    """Repeat one graph batch_size times with node-index offsets."""
    off = (torch.arange(batch_size, device=src.device) * num_nodes).repeat_interleave(src.numel())
    return src.repeat(batch_size) + off, dst.repeat(batch_size) + off


def gcn_propagate(x, src, dst, w):
    """Symmetric-normalised propagation with self-loops, like torch_geometric GCNConv."""
    n = x.size(0)
    loop = torch.arange(n, device=x.device)
    s = torch.cat([src, loop])
    d = torch.cat([dst, loop])
    ew = torch.cat([w, torch.ones(n, device=x.device, dtype=x.dtype)])
    deg = torch.zeros(n, device=x.device, dtype=x.dtype).index_add_(0, d, ew)
    dinv = deg.pow(-0.5)
    dinv[torch.isinf(dinv)] = 0
    norm = dinv[s] * ew * dinv[d]
    return torch.zeros_like(x).index_add_(0, d, x[s] * norm.unsqueeze(-1))


class GCNLayer(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.lin = nn.Linear(cin, cout, bias=False)
        self.bias = nn.Parameter(torch.zeros(cout))

    def forward(self, x, src, dst, w):
        return gcn_propagate(self.lin(x), src, dst, w) + self.bias


class SAGELayer(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.self_lin = nn.Linear(cin, cout)
        self.nb_lin = nn.Linear(cin, cout, bias=False)

    def forward(self, x, src, dst, w):
        n = x.size(0)
        agg = torch.zeros_like(x).index_add_(0, dst, x[src])
        cnt = torch.zeros(n, device=x.device, dtype=x.dtype).index_add_(0, dst, torch.ones_like(w))
        return self.self_lin(x) + self.nb_lin(agg / cnt.clamp(min=1).unsqueeze(-1))


class GTU(nn.Module):
    """Gated temporal unit: tanh(conv(x)) * sigmoid(conv(x)), kernel 3, no padding (T -> T-2)."""

    def __init__(self, cin, cout, k=3):
        super().__init__()
        self.a = nn.Conv1d(cin, cout, k)
        self.b = nn.Conv1d(cin, cout, k)

    def forward(self, x):
        return torch.tanh(self.a(x)) * torch.sigmoid(self.b(x))


class STBlock(nn.Module):
    def __init__(self, t_in, cin, hid, cout, spatial="greto", k=3, nd_dim=3,
                 use_neg=True, use_psi=True, edge_weighting="plus_one", residual=False):
        super().__init__()
        self.spatial, self.k, self.use_neg, self.use_psi = spatial, k, use_neg, use_psi
        self.residual = residual  # extension, not in the released code: keep the node's own features
        self.edge_weighting = edge_weighting
        self.t1 = GTU(cin, hid)
        feat = hid * (t_in - 2)  # the released code flattens channels x time before the GCN
        if spatial == "greto":
            self.pos = GCNLayer(feat, feat)
            if use_neg:
                self.neg = GCNLayer(feat, feat)
            self.mix = nn.Linear(hid * (2 if use_neg else 1), hid)
            self.psi = nn.Sequential(nn.Linear(nd_dim, 64), nn.ReLU(), nn.Linear(64, k))
        elif spatial == "gcn":
            self.sp = GCNLayer(feat, feat)
        elif spatial == "sage":
            self.sp = SAGELayer(feat, feat)
        elif spatial != "none":
            raise ValueError(spatial)
        self.t2 = GTU(hid, cout)

    def _w(self, m, base_w):
        if self.edge_weighting == "plus_one":
            return 1.0 + m
        if self.edge_weighting == "mask":
            return m
        return base_w  # "distance": ignore labels, use the road-distance kernel

    def forward(self, x, g):
        h = self.t1(x)
        bn, c, t = h.shape
        flat = h.reshape(bn, c * t)
        if self.spatial == "greto":
            psi = self.psi(g["nd"]) if self.use_psi else torch.full((bn, self.k), 1.0 / self.k, device=x.device)
            cur, acc = flat, 0.0
            w_pos = self._w(g["m_pos"], g["w"])
            for i in range(self.k):
                cur = F.relu(self.pos(cur, g["src"], g["dst"], w_pos))
                acc = acc + psi[:, i:i + 1] * cur
            z = acc.reshape(bn, c, t)
            if self.use_neg:
                neg = F.relu(self.neg(flat, g["src"], g["dst"], self._w(g["m_neg"], g["w"])))
                z = torch.cat([z, neg.reshape(bn, c, t)], dim=1)
            z = F.relu(self.mix(z.transpose(1, 2)).transpose(1, 2))
        elif self.spatial in ("gcn", "sage"):
            z = F.relu(self.sp(flat, g["src"], g["dst"], g["w"])).reshape(bn, c, t)
        else:
            z = h
        if self.residual and self.spatial != "none":
            z = z + h
        return self.t2(z)


class STNet(nn.Module):
    """GReTo backbone. Input x: (B*N, in_ch, 12). Output: (B*N, out_len)."""

    def __init__(self, spatial="greto", in_ch=1, ch=64, hid=64, out_len=1, in_len=12, **kw):
        super().__init__()
        assert in_len == 12, "the released architecture is fixed to 12 input steps"
        self.first = nn.Conv1d(in_ch, ch, 3)  # 12 -> 10 (no activation, as released)
        self.b1 = STBlock(10, ch, hid, ch, spatial=spatial, **kw)  # 10 -> 6
        self.b2 = STBlock(6, ch, hid, ch, spatial=spatial, **kw)   # 6 -> 2
        self.out_conv = nn.Conv1d(ch, 2 * ch, 2)                   # 2 -> 1
        self.out_lin = nn.Linear(2 * ch, out_len)

    def forward(self, x, g):
        h = self.first(x)
        h = self.b1(h, g)
        h = self.b2(h, g)
        h = F.relu(self.out_conv(h).squeeze(-1))
        return self.out_lin(h)


class MLP(nn.Module):
    def __init__(self, in_ch=1, in_len=12, out_len=1, hid=128, **kw):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_ch * in_len, hid), nn.ReLU(),
                                 nn.Linear(hid, hid), nn.ReLU(), nn.Linear(hid, out_len))

    def forward(self, x, g):
        return self.net(x.reshape(x.size(0), -1))


class LSTM(nn.Module):
    def __init__(self, in_ch=1, out_len=1, hid=64, **kw):
        super().__init__()
        self.rnn = nn.LSTM(in_ch, hid, num_layers=2, batch_first=True)
        self.head = nn.Linear(hid, out_len)

    def forward(self, x, g):
        out, _ = self.rnn(x.transpose(1, 2))
        return self.head(out[:, -1])


def build_model(name, in_ch, out_len, k=3, use_neg=True, use_psi=True, edge_weighting="plus_one",
                residual=False):
    if name in ("greto", "gcn", "sage", "none"):
        return STNet(spatial=name, in_ch=in_ch, out_len=out_len, k=k, use_neg=use_neg,
                     use_psi=use_psi, edge_weighting=edge_weighting, residual=residual)
    if name == "mlp":
        return MLP(in_ch=in_ch, out_len=out_len)
    if name == "lstm":
        return LSTM(in_ch=in_ch, out_len=out_len)
    raise ValueError(name)
