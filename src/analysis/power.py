"""Sample-size planning for paired binary outcomes, so 'equivalent' and 'inconclusive' are interpretable."""
from __future__ import annotations
import numpy as np
from scipy.stats import norm


def min_detectable_pp(n: int, discordance: float, alpha: float = 0.05, power: float = 0.8) -> float:
    """Smallest true difference (pp) McNemar-type tests detect, given the share of items that flip."""
    return float((norm.ppf(1 - alpha / 2) + norm.ppf(power)) * np.sqrt(discordance / n) * 100)


def tost_power(n: int, discordance: float, margin_pp: float, true_diff_pp: float = 0.0, alpha: float = 0.05) -> float:
    """Probability of declaring equivalence when the true difference is true_diff_pp."""
    d, m = true_diff_pp / 100, margin_pp / 100
    se = np.sqrt(max(discordance - d * d, 1e-12) / n)
    z = norm.ppf(1 - alpha)
    return float(max(0.0, norm.cdf((m - d) / se - z) + norm.cdf((m + d) / se - z) - 1))


if __name__ == "__main__":
    print("n     flips  MDE(pp)  TOST power @2pp  @3pp")
    for n in (200, 520, 720, 1200, 2000, 5000):
        for disc in (0.02, 0.05, 0.10):
            print(f"{n:<6}{disc:<7}{min_detectable_pp(n, disc):<9.2f}{tost_power(n, disc, 2):<17.2f}{tost_power(n, disc, 3):.2f}")
