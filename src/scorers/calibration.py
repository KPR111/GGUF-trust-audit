"""Calibration estimators. All take confidence/correctness arrays so they are cheap to re-run and easy to test."""
from __future__ import annotations
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import rankdata


def ece(conf: np.ndarray, correct: np.ndarray, bins: int = 10) -> float:
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, bins - 1)
    tot = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            tot += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(tot)


def ace(conf: np.ndarray, correct: np.ndarray, bins: int = 10) -> float:
    """Adaptive (equal-mass) calibration error."""
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    order = np.argsort(conf)
    parts = np.array_split(order, bins)
    return float(np.mean([abs(correct[p].mean() - conf[p].mean()) for p in parts if len(p)]))


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Rank-based AUROC (ties averaged). NaN if only one class."""
    s, y = np.asarray(scores, float), np.asarray(labels, int)
    n1, n0 = int(y.sum()), int((1 - y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _logit(p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


def recentre_binary(p_pos: np.ndarray, y: np.ndarray, folds: int = 2, seed: int = 0) -> np.ndarray:
    """Cross-fitted intercept on the answer logit: removes a shift in response bias (e.g. saying 'yes' less often)
    without changing the ranking of items inside each fold. Returns recentred P(positive)."""
    rng = np.random.default_rng(seed)
    n = len(p_pos)
    fid = rng.permutation(n) % folds
    z = _logit(np.asarray(p_pos, float))
    out = np.empty(n)
    for f in range(folds):
        tr, te = fid != f, fid == f
        nll = lambda b: -np.mean(y[tr] * np.log(_sigmoid(z[tr] + b) + 1e-12) + (1 - y[tr]) * np.log(1 - _sigmoid(z[tr] + b) + 1e-12))
        b = minimize_scalar(nll, bounds=(-8, 8), method="bounded").x
        out[te] = _sigmoid(z[te] + b)
    return out


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """Single temperature T>0 minimising NLL of softmax(logits/T). logits: (n, k)."""
    logits = np.asarray(logits, float)
    def nll(logT):
        z = logits / np.exp(logT)
        z = z - z.max(1, keepdims=True)
        lse = np.log(np.exp(z).sum(1))
        return -np.mean(z[np.arange(len(y)), y] - lse)
    return float(np.exp(minimize_scalar(nll, bounds=(-3, 3), method="bounded").x))


def temperature_scale_oof(logits: np.ndarray, y: np.ndarray, folds: int = 5, seed: int = 0) -> np.ndarray:
    """Out-of-fold temperature scaling: T is learned on other folds, so the reported 'after' numbers are honest."""
    n = len(y)
    fid = np.random.default_rng(seed).permutation(n) % folds
    probs = np.empty_like(logits, dtype=float)
    for f in range(folds):
        T = fit_temperature(logits[fid != f], y[fid != f])
        z = logits[fid == f] / T
        z = z - z.max(1, keepdims=True)
        e = np.exp(z)
        probs[fid == f] = e / e.sum(1, keepdims=True)
    return probs


def calibration_report(probs: np.ndarray, y: np.ndarray, bins: int = 10) -> dict:
    """probs: (n,k) option probabilities, y: gold index. Reports ECE/ACE on top-label confidence plus AUROC of
    confidence for separating right from wrong answers (discrimination), and accuracy."""
    pred = probs.argmax(1)
    conf = probs.max(1)
    correct = (pred == y).astype(int)
    return {"acc": float(correct.mean()), "ece": ece(conf, correct, bins), "ace": ace(conf, correct, bins),
            "auroc": auroc(conf, correct), "mean_conf": float(conf.mean()), "n": int(len(y))}
