"""Paired statistics. All functions take aligned per-item arrays (same items, same order) for two conditions."""
from __future__ import annotations
import numpy as np
from scipy import stats


def mcnemar_exact(a: np.ndarray, b: np.ndarray) -> dict:
    """Exact McNemar test on paired binary outcomes a (reference) and b (condition)."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    n01 = int((~a & b).sum())   # reference wrong/absent -> condition right/present
    n10 = int((a & ~b).sum())
    n = n01 + n10
    p = 1.0 if n == 0 else float(stats.binomtest(min(n01, n10), n, 0.5, alternative="two-sided").pvalue)
    return {"n01": n01, "n10": n10, "flips": n, "flip_rate": n / len(a) if len(a) else float("nan"), "p": p}


def holm(pvals: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values (monotone), same order as input."""
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj.tolist()


def paired_bootstrap_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 5000, alpha: float = 0.05, seed: int = 0,
                        stat=np.mean) -> tuple[float, float, float]:
    """CI for stat(b) - stat(a) by resampling items jointly. Returns (diff, lo, hi). Uses mean by default."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = len(a)
    rng = np.random.default_rng(seed)
    if stat is np.mean:     # fast path: bootstrap the per-item difference
        d = b - a
        idx = rng.integers(0, n, size=(n_boot, n))
        boots = d[idx].mean(1)
        return float(d.mean()), float(np.quantile(boots, alpha / 2)), float(np.quantile(boots, 1 - alpha / 2))
    boots = np.empty(n_boot)
    for i in range(n_boot):
        j = rng.integers(0, n, n)
        boots[i] = stat(b[j]) - stat(a[j])
    return float(stat(b) - stat(a)), float(np.quantile(boots, alpha / 2)), float(np.quantile(boots, 1 - alpha / 2))


def tost_paired(a: np.ndarray, b: np.ndarray, margin: float, alpha: float = 0.05) -> dict:
    """Two one-sided tests that mean(b-a) lies inside (-margin, +margin). Normal approximation on paired differences.
    `equivalent` is True when both one-sided p-values are below alpha (i.e. the 90% CI lies inside the margin)."""
    d = np.asarray(b, float) - np.asarray(a, float)
    n = len(d)
    mean = float(d.mean())
    se = float(d.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
    if not np.isfinite(se) or se == 0:
        eq = bool(abs(mean) < margin) if se == 0 else False
        return {"diff": mean, "se": se, "p_lower": float("nan"), "p_upper": float("nan"), "p_tost": float("nan"), "equivalent": eq}
    p_lower = float(1 - stats.t.cdf((mean + margin) / se, n - 1))   # H0: diff <= -margin
    p_upper = float(stats.t.cdf((mean - margin) / se, n - 1))       # H0: diff >= +margin
    p = max(p_lower, p_upper)
    return {"diff": mean, "se": se, "p_lower": p_lower, "p_upper": p_upper, "p_tost": p, "equivalent": bool(p < alpha)}


def compare_binary(ref: np.ndarray, cond: np.ndarray, margin_pp: float, seed: int = 0) -> dict:
    """Everything the paper reports for one paired binary comparison, in percentage points."""
    ref, cond = np.asarray(ref, float), np.asarray(cond, float)
    diff, lo, hi = paired_bootstrap_ci(ref, cond, seed=seed)
    m = mcnemar_exact(ref > 0.5, cond > 0.5)
    t = tost_paired(ref, cond, margin_pp / 100)
    return {"n": int(len(ref)), "ref_rate": float(ref.mean() * 100), "cond_rate": float(cond.mean() * 100),
            "delta_pp": diff * 100, "ci_lo_pp": lo * 100, "ci_hi_pp": hi * 100, "flips": m["flips"],
            "flip_rate_pct": m["flip_rate"] * 100, "p_mcnemar": m["p"], "equivalent": t["equivalent"],
            "p_tost": t["p_tost"], "margin_pp": margin_pp}


def noise_floor_ratio(quant_flip_rate: float, noise_flip_rates: list[float]) -> float:
    """How large is the quantisation flip rate compared with the largest flip rate seen from non-quantisation noise
    (engine, batch order, repeats)? Ratios near or below 1 mean the 'effect' cannot be told apart from noise."""
    nf = max(noise_flip_rates) if noise_flip_rates else float("nan")
    return float("nan") if not nf or nf != nf else quant_flip_rate / nf
