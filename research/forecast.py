"""Base forecasters: next-hour 5% / 50% / 95% demand quantiles for every zone.

Features for hour t use only hours < t. Models are fitted on the training block
only; the last 14 training days are held out for early stopping.
"""
import numpy as np

QUANTILES = (0.05, 0.5, 0.95)
WARMUP = 168


def _lag(Y, k):
    out = np.full(Y.shape, np.nan, np.float32)
    out[k:] = Y[:-k]
    return out


def _rolling_mean(Y, w):
    """Mean of the w hours strictly before t."""
    c = np.vstack([np.zeros((1, Y.shape[1])), np.cumsum(Y, 0)])
    out = np.full(Y.shape, np.nan, np.float32)
    out[w:] = (c[w:-1] - c[:-w - 1]) / w
    return out


def features(Y, idx, A, train_end):
    Y = Y.astype(np.float64)
    T, N = Y.shape
    P = A / A.sum(1, keepdims=True)
    nb, city = Y @ P.T, np.repeat(Y.sum(1, keepdims=True), N, 1)
    per_hour = lambda v: np.repeat(np.asarray(v, np.float32)[:, None], N, 1)
    cols = [_lag(Y, k) for k in (1, 2, 3, 24, 25, 48, 168)]
    cols += [_rolling_mean(Y, w) for w in (6, 24, 168)]
    cols += [_lag(nb, 1), _lag(nb, 24), _rolling_mean(nb, 24), _lag(city, 1), _lag(city, 168)]
    cols += [per_hour(idx.hour), per_hour(idx.day_of_week)]
    cols += [np.repeat(Y[:train_end].mean(0, keepdims=True).astype(np.float32), T, 0)]
    return np.stack(cols, -1).astype(np.float32)


def lightgbm_quantiles(Y, idx, A, train_end, seed=0):
    import lightgbm as lgb

    X = features(Y, idx, A, train_end)
    cut, k = train_end - 14 * 24, X.shape[-1]
    flat = lambda a, b: (X[a:b].reshape(-1, k), Y[a:b].reshape(-1))
    out = np.full((*Y.shape, 3), np.nan)
    for j, q in enumerate(QUANTILES):
        dtr = lgb.Dataset(*flat(WARMUP, cut))
        dva = lgb.Dataset(*flat(cut, train_end), reference=dtr)
        m = lgb.train(
            dict(objective="quantile", alpha=q, learning_rate=0.05, num_leaves=63,
                 min_data_in_leaf=200, feature_fraction=0.8, bagging_fraction=0.8,
                 bagging_freq=1, seed=seed, verbose=-1, deterministic=True, force_row_wise=True),
            dtr, 800, valid_sets=[dva], callbacks=[lgb.early_stopping(40, verbose=False)])
        out[WARMUP:, :, j] = m.predict(X[WARMUP:].reshape(-1, k)).reshape(-1, Y.shape[1])
    return np.sort(np.clip(out, 0, None), -1)


def graph_net_quantiles(Y, idx, A, train_end, seed=0, epochs=25, lookback=24):
    """Compact graph network: gated temporal filters over the last 24 hours of a zone and
    its neighbours, two graph-mixing layers, three quantile heads."""
    import torch
    from torch import nn

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    T, N = Y.shape
    sd = np.sqrt(Y[:train_end].mean(0) + 0.1)
    Z = torch.tensor(Y / sd, dtype=torch.float32)
    sdt = torch.tensor(sd, dtype=torch.float32)
    P = torch.tensor(A / A.sum(1, keepdims=True), dtype=torch.float32)
    h, d = 2 * np.pi * idx.hour / 24, 2 * np.pi * idx.day_of_week / 7
    cal = torch.tensor(np.stack([np.sin(h), np.cos(h), np.sin(2 * h), np.cos(2 * h),
                                 np.sin(d), np.cos(d), idx.day_of_week >= 5], 1), dtype=torch.float32)
    H = 32

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.val = nn.Linear(2 * lookback, H)
            self.gate = nn.Linear(2 * lookback, H)
            self.mix1 = nn.Linear(2 * H, H)
            self.mix2 = nn.Linear(2 * H, H)
            self.emb = nn.Parameter(0.01 * torch.randn(N, 8))
            self.head = nn.Sequential(nn.Linear(2 * H + 8 + 7 + 2, 64), nn.ReLU(), nn.Linear(64, 3))

        def forward(self, t):
            win = t[:, None] + torch.arange(-lookback, 0)
            x = Z[win].transpose(1, 2)                                  # batch, zone, hour
            x = torch.cat([x, P @ x], -1)
            B = len(t)
            g = torch.relu(self.val(x)) * torch.sigmoid(self.gate(x))
            m = torch.relu(self.mix1(torch.cat([g, P @ g], -1)))
            m = m + torch.relu(self.mix2(torch.cat([m, P @ m], -1)))
            seasonal = torch.stack([Z[t - 24], Z[t - 168]], -1)
            f = [g, m, self.emb.expand(B, -1, -1), cal[t][:, None].expand(-1, N, -1), seasonal]
            return self.head(torch.cat(f, -1)) + seasonal.mean(-1, keepdim=True)

    net, taus = Net(), torch.tensor(QUANTILES)
    opt = torch.optim.Adam(net.parameters(), 2e-3)

    def loss_fn(t):
        e = Z[t][..., None] - net(t)
        return torch.maximum(taus * e, (taus - 1) * e).mean()

    cut = train_end - 14 * 24
    tr, va = np.arange(WARMUP, cut), torch.arange(cut, train_end)
    best, state, bad = np.inf, None, 0
    for _ in range(epochs):
        net.train()
        for b in np.array_split(rng.permutation(tr), len(tr) // 32):
            opt.zero_grad()
            loss_fn(torch.tensor(b)).backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        net.eval()
        with torch.no_grad():
            v = float(np.mean([loss_fn(b).item() for b in va.split(64)]))
        if v < best - 1e-5:
            best, state, bad = v, {k: p.clone() for k, p in net.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= 5:
                break
    net.load_state_dict(state)
    out = np.full((T, N, 3), np.nan)
    with torch.no_grad():
        for b in torch.arange(WARMUP, T).split(64):
            out[b.numpy()] = (net(b) * sdt[:, None]).numpy()
    return np.sort(np.clip(out, 0, None), -1)


def seasonal_naive(Y):
    """Same hour last week: the floor any trained model has to beat."""
    return _lag(Y.astype(float), 168)
