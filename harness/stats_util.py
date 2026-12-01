"""Statistics helpers. Every function is deterministic given its seed."""
import math
import numpy as np
from scipy import stats


def wilson(x, n, alpha=0.05):
    if n == 0:
        return (math.nan, math.nan)
    z = stats.norm.ppf(1 - alpha / 2)
    p = x / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))      # clamp floating-point spill outside [0, 1]


def newcombe_diff(x1, n1, x2, n2, alpha=0.05):
    """Newcombe (1998) hybrid-score CI (method 10) for p1 - p2, independent samples."""
    p1, p2 = x1 / n1, x2 / n2
    l1, u1 = wilson(x1, n1, alpha); l2, u2 = wilson(x2, n2, alpha)
    d = p1 - p2
    lo = d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)
    hi = d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)
    return d, lo, hi


def mcnemar_exact(b, c):
    """Exact two-sided McNemar test on discordant counts b (A only) and c (B only)."""
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * stats.binom.cdf(min(b, c), n, 0.5))


def cochran_armitage(successes, totals, scores=None):
    """Cochran-Armitage trend test. Returns (z, two-sided p, one-sided p for an increasing trend)."""
    x = np.asarray(successes, float); n = np.asarray(totals, float)
    s = np.arange(len(x), dtype=float) if scores is None else np.asarray(scores, float)
    N = n.sum(); pbar = x.sum() / N
    T = np.sum(s * (x - n * pbar))
    var = pbar * (1 - pbar) * (np.sum(n * s * s) - np.sum(n * s) ** 2 / N)
    if var <= 0:
        return 0.0, 1.0, 0.5
    z = T / math.sqrt(var)
    return z, 2 * stats.norm.sf(abs(z)), stats.norm.sf(z)


def holm(pvals):
    """Holm step-down adjustment. pvals: dict name -> p. Returns dict name -> adjusted p.
    Tests whose p is missing or NaN (test not estimable) are excluded from the family and returned as NaN."""
    out = {k: math.nan for k, p in pvals.items() if p is None or p != p}
    items = sorted([(k, p) for k, p in pvals.items() if p is not None and p == p], key=lambda kv: kv[1])
    m, run = len(items), 0.0
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        out[k] = run
    return out


def pass_at_k(n, c, k):
    """Unbiased pass@k (Chen et al., 2021) for n samples with c passes."""
    if k > n:
        return math.nan
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def cohen_kappa(a, b):
    a = np.asarray(a, bool); b = np.asarray(b, bool)
    if len(a) == 0:
        return math.nan
    po = np.mean(a == b)
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return math.nan if pe >= 1 else (po - pe) / (1 - pe)


def cluster_bootstrap(df, cluster, stat, B=2000, seed=0, alpha=0.05, return_dist=False):
    """Percentile CI for stat(df) resampling whole clusters with replacement.

    cluster: column name or list of column names; stat: callable(DataFrame) -> float.
    Returns (est, lo, hi) or, with return_dist=True, (est, lo, hi, bootstrap values)."""
    rng = np.random.default_rng(seed)
    keys = df[cluster].astype(str).agg("|".join, axis=1) if isinstance(cluster, (list, tuple)) else df[cluster].astype(str)
    groups = {k: idx for k, idx in df.groupby(keys.values).indices.items()}
    labels = list(groups)
    est = stat(df)
    vals = []
    for _ in range(B):
        pick = rng.integers(0, len(labels), len(labels))
        idx = np.concatenate([groups[labels[i]] for i in pick])
        v = stat(df.iloc[idx])
        if v is not None and not (isinstance(v, float) and math.isnan(v)):
            vals.append(v)
    if not vals:
        return (est, math.nan, math.nan, np.array([])) if return_dist else (est, math.nan, math.nan)
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return (est, lo, hi, np.array(vals)) if return_dist else (est, lo, hi)


def cluster_boot_rate(df, cluster, col, B=2000, seed=0, alpha=0.05):
    """Vectorised cluster bootstrap for a mean of a 0/1 (or numeric) column: identical estimand to
    cluster_bootstrap(df, cluster, lambda d: d[col].mean()), ~1000x faster."""
    d = df[[cluster, col]].dropna()
    if d.empty:
        return math.nan, math.nan, math.nan
    g = d.groupby(cluster)[col].agg(["sum", "size"])
    s, n = g["sum"].to_numpy(float), g["size"].to_numpy(float)
    K = len(g)
    rng = np.random.default_rng(seed)
    W = np.zeros((B, K))
    picks = rng.integers(0, K, (B, K))
    for b in range(B):
        W[b] = np.bincount(picks[b], minlength=K)
    vals = (W @ s) / (W @ n)
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return s.sum() / n.sum(), lo, hi


def cluster_boot_diff(df, cluster, col, group_col, g1, g0, B=2000, seed=0, alpha=0.05):
    """Vectorised cluster bootstrap for mean(col | group=g1) - mean(col | group=g0), resampling clusters
    (each resampled cluster brings both of its groups, so the comparison stays within-cluster)."""
    d = df[df[group_col].isin([g1, g0])][[cluster, group_col, col]].dropna()
    if d.empty:
        return math.nan, math.nan, math.nan
    d = d.assign(**{col: d[col].astype(float)})
    g = d.groupby([cluster, group_col])[col].agg(["sum", "size"]).unstack(group_col).fillna(0.0)
    s1, n1 = g[("sum", g1)].to_numpy(), g[("size", g1)].to_numpy()
    s0, n0 = g[("sum", g0)].to_numpy(), g[("size", g0)].to_numpy()
    if n1.sum() == 0 or n0.sum() == 0:
        return math.nan, math.nan, math.nan
    K = len(g)
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, K, (B, K))
    W = np.stack([np.bincount(picks[b], minlength=K) for b in range(B)]).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        vals = (W @ s1) / (W @ n1) - (W @ s0) / (W @ n0)
    vals = vals[np.isfinite(vals)]
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return s1.sum() / n1.sum() - s0.sum() / n0.sum(), lo, hi


def err(est, lo, hi):
    """Asymmetric error-bar lengths for matplotlib, never negative (a percentile CI can exclude the estimate)."""
    return [[max(0.0, est - lo)], [max(0.0, hi - est)]]


def fmt_ci(est, lo, hi, pct=True, digits=1):
    f = 100 if pct else 1
    return f"{est * f:.{digits}f} [{lo * f:.{digits}f}, {hi * f:.{digits}f}]"


def fmt_p(p):
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return "n/a"
    return "<0.001" if p < 0.001 else f"{p:.3f}"
