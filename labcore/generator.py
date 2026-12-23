import numpy as np
import pandas as pd


def generate(c, *, validation=False):
    train = pd.read_csv(c.path / ("val.csv" if validation else "train.csv"))
    rng = np.random.default_rng(c.seed)
    x = train.iloc[:, :-1]
    y = rng.binomial(1, train.y.mean() if c.prior is None else c.prior, c.size)
    if c.mode == "similar":
        rows = np.empty((c.size, 30))
        for k in [0, 1]:
            idx = y == k
            rows[idx] = x[train.y == k].values[
                rng.integers(0, (train.y == k).sum(), idx.sum())
            ]
    else:
        rows = rng.uniform(x.min(), x.max(), (c.size, 30))
    rows += c.shift * x.std().values
    return pd.DataFrame(rows, columns=x.columns).assign(
        y=y ^ (rng.random(c.size) < c.flip)
    )


def psi(a, b, binary=False):
    edges = (
        [-np.inf, 0.5, np.inf]
        if binary
        else np.unique([-np.inf, *np.quantile(a, np.arange(0.1, 1, 0.1)), np.inf])
    )

    def share(z):
        h = np.histogram(z, edges)[0] + 0.5
        return h / h.sum()

    p, q = share(a), share(b)
    return float(((p - q) * np.log(p / q)).sum())
