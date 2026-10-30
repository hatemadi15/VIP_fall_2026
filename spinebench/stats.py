"""Statistics for Section 5.6 of the paper-direction plan.

The unit is the patient. Every interval comes from a bootstrap that resamples patients with replacement and
keeps all of a patient's exams (or levels) together, with 2,000 resamples by default. Values that are NaN
(for example Dice where both masks are empty) are dropped before resampling, and the count kept is returned.
"""

from __future__ import annotations

from statistics import NormalDist
from typing import Callable, Sequence

import numpy as np
from scipy import stats as scipy_stats

RESAMPLES = 2000


def _clusters(clusters: Sequence) -> list[np.ndarray]:
    _, inverse = np.unique(np.asarray(clusters).astype(str), return_inverse=True)
    return [np.flatnonzero(inverse == k) for k in range(inverse.max() + 1)] if len(inverse) else []


def _finite(values: Sequence[float], clusters: Sequence) -> tuple[np.ndarray, np.ndarray]:
    values, clusters = np.asarray(values, dtype=float), np.asarray(clusters).astype(str)
    if values.shape != clusters.shape:
        raise ValueError("values and clusters must have the same length")
    keep = np.isfinite(values)
    return values[keep], clusters[keep]


def bootstrap_means(values: Sequence[float], clusters: Sequence, resamples: int = RESAMPLES,
                    seed: int = 0) -> np.ndarray:
    """Bootstrap distribution of the mean over observations, resampling whole clusters."""

    values, clusters = _finite(values, clusters)
    members = _clusters(clusters)
    if not members:
        return np.full(resamples, np.nan)
    sums = np.array([values[m].sum() for m in members])
    sizes = np.array([len(m) for m in members])
    picks = np.random.default_rng(seed).integers(0, len(members), size=(resamples, len(members)))
    return sums[picks].sum(axis=1) / sizes[picks].sum(axis=1)


def bootstrap_ci(values: Sequence[float], clusters: Sequence, level: float = 0.95, resamples: int = RESAMPLES,
                 seed: int = 0) -> dict[str, float]:
    """Mean with a percentile interval from the patient-level bootstrap."""

    kept, kept_clusters = _finite(values, clusters)
    distribution = bootstrap_means(kept, kept_clusters, resamples, seed)
    tail = (1 - level) / 2 * 100
    low, high = np.percentile(distribution, [tail, 100 - tail]) if kept.size else (np.nan, np.nan)
    return {"estimate": float(kept.mean()) if kept.size else float("nan"), "low": float(low), "high": float(high),
            "n": int(kept.size), "clusters": len(set(kept_clusters))}


def paired_difference(new: Sequence[float], reference: Sequence[float], clusters: Sequence, level: float = 0.95,
                      resamples: int = RESAMPLES, seed: int = 0) -> dict[str, float]:
    """Mean of new - reference over exams where both are finite, with its interval and a two-sided
    bootstrap p-value for no difference (from the bootstrap distribution shifted to the null)."""

    differences = np.asarray(new, dtype=float) - np.asarray(reference, dtype=float)
    kept, kept_clusters = _finite(differences, clusters)
    result = bootstrap_ci(kept, kept_clusters, level, resamples, seed)
    distribution = bootstrap_means(kept, kept_clusters, resamples, seed)
    observed = result["estimate"]
    extreme = np.abs(distribution - observed) >= abs(observed)
    result["p_value"] = float((1 + extreme.sum()) / (1 + resamples)) if kept.size else float("nan")
    return result


def noninferiority(new: Sequence[float], reference: Sequence[float], clusters: Sequence, margin: float = 0.01,
                   level: float = 0.95, resamples: int = RESAMPLES, seed: int = 0) -> dict[str, float]:
    """Is new no worse than reference by more than margin? H0: mean(new - reference) <= -margin.
    Non-inferiority holds when the lower end of the two-sided interval lies above -margin; the one-sided
    p-value comes from the bootstrap distribution shifted to the margin."""

    result = paired_difference(new, reference, clusters, level, resamples, seed)
    differences = np.asarray(new, dtype=float) - np.asarray(reference, dtype=float)
    kept, kept_clusters = _finite(differences, clusters)
    distribution = bootstrap_means(kept, kept_clusters, resamples, seed)
    observed = result["estimate"]
    beyond = (distribution - observed) >= (observed + margin)
    result.pop("p_value")
    result.update({
        "margin": margin,
        "p_one_sided": float((1 + beyond.sum()) / (1 + resamples)) if kept.size else float("nan"),
        "noninferior": bool(result["low"] > -margin),
    })
    return result


def noninferiority_power(n: int, sd: float, margin: float = 0.01, true_difference: float = 0.0,
                         alpha_one_sided: float = 0.025) -> float:
    """Normal-approximation power of the paired non-inferiority test on n patients."""

    z = NormalDist().inv_cdf(1 - alpha_one_sided)
    return NormalDist().cdf((true_difference + margin) * np.sqrt(n) / sd - z)


def holm(p_values: Sequence[float]) -> np.ndarray:
    """Holm-adjusted p-values, in the input order."""

    p = np.asarray(p_values, dtype=float)
    adjusted = np.empty_like(p)
    running = 0.0
    for rank, index in enumerate(np.argsort(p)):
        running = max(running, (len(p) - rank) * p[index])
        adjusted[index] = min(1.0, running)
    return adjusted


def wilson(successes: float, n: float, level: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for a proportion; n may be an effective (non-integer) sample size."""

    if n <= 0:
        return float("nan"), float("nan")
    z = NormalDist().inv_cdf((1 + level) / 2)
    p = successes / n
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return float(max(0.0, centre - half)), float(min(1.0, centre + half))


def clustered_wilson(outcomes: Sequence[float], clusters: Sequence, level: float = 0.95) -> dict[str, float]:
    """Proportion of successes (for example levels identified correctly) with a Wilson interval whose sample
    size is shrunk by the design effect of clustering within patients."""

    outcomes, clusters = _finite(outcomes, clusters)
    n = outcomes.size
    if n == 0:
        return {"estimate": float("nan"), "low": float("nan"), "high": float("nan"), "n": 0, "effective_n": 0.0}
    p = float(outcomes.mean())
    members = _clusters(clusters)
    k = len(members)
    residuals = np.array([outcomes[m].sum() - p * len(m) for m in members])
    variance = (residuals ** 2).sum() / n ** 2 * (k / (k - 1) if k > 1 else 1.0)
    effective_n = p * (1 - p) / variance if variance > 0 and 0 < p < 1 else float(n)
    effective_n = min(effective_n, float(n))
    low, high = wilson(p * effective_n, effective_n, level)
    return {"estimate": p, "low": low, "high": high, "n": n, "effective_n": float(effective_n)}


def weighted_kappa(a: Sequence, b: Sequence, categories: Sequence | None = None, weights: str = "quadratic") -> float:
    """Cohen's kappa with "quadratic", "linear" or "none" (unweighted) disagreement weights."""

    a, b = np.asarray(a), np.asarray(b)
    categories = list(categories) if categories is not None else sorted(set(a.tolist()) | set(b.tolist()))
    index = {c: i for i, c in enumerate(categories)}
    k = len(categories)
    if k < 2 or a.size == 0:
        return float("nan")
    observed = np.zeros((k, k))
    for x, y in zip(a.tolist(), b.tolist()):
        observed[index[x], index[y]] += 1
    observed /= observed.sum()
    expected = np.outer(observed.sum(axis=1), observed.sum(axis=0))
    i, j = np.indices((k, k))
    weight = {"quadratic": (i - j) ** 2 / (k - 1) ** 2, "linear": np.abs(i - j) / (k - 1),
              "none": (i != j).astype(float)}[weights]
    chance = (weight * expected).sum()
    return float(1 - (weight * observed).sum() / chance) if chance > 0 else float("nan")


def gwet_ac1(a: Sequence, b: Sequence, categories: Sequence | None = None) -> float:
    """Gwet's first-order agreement coefficient for two raters, robust to skewed prevalence."""

    a, b = np.asarray(a), np.asarray(b)
    categories = list(categories) if categories is not None else sorted(set(a.tolist()) | set(b.tolist()))
    q = len(categories)
    if a.size == 0 or q < 2:
        return float("nan")
    agreement = float(np.mean(a == b))
    shares = np.array([(np.sum(a == c) + np.sum(b == c)) / (2 * a.size) for c in categories])
    chance = float((shares * (1 - shares)).sum() / (q - 1))
    return (agreement - chance) / (1 - chance) if chance < 1 else float("nan")


def bootstrap_statistic(statistic: Callable[..., float], columns: Sequence[Sequence], clusters: Sequence,
                        level: float = 0.95, resamples: int = RESAMPLES, seed: int = 0) -> dict[str, float]:
    """Any statistic of paired columns (for example a kappa) with a patient-level bootstrap interval."""

    arrays = [np.asarray(column) for column in columns]
    members = _clusters(clusters)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(resamples):
        rows = np.concatenate([members[k] for k in rng.integers(0, len(members), size=len(members))])
        values.append(statistic(*(array[rows] for array in arrays)))
    values = np.asarray(values, dtype=float)
    tail = (1 - level) / 2 * 100
    low, high = np.nanpercentile(values, [tail, 100 - tail])
    return {"estimate": float(statistic(*arrays)), "low": float(low), "high": float(high),
            "n": int(arrays[0].size), "clusters": len(members)}


def mcnemar_exact(new_correct: Sequence[bool], reference_correct: Sequence[bool]) -> dict[str, float]:
    """Exact McNemar test on paired binary outcomes, for example 'every level right' per exam."""

    new, reference = np.asarray(new_correct, dtype=bool), np.asarray(reference_correct, dtype=bool)
    only_new, only_reference = int(np.sum(new & ~reference)), int(np.sum(~new & reference))
    discordant = only_new + only_reference
    p = scipy_stats.binomtest(min(only_new, only_reference), discordant, 0.5).pvalue if discordant else 1.0
    return {"only_new": only_new, "only_reference": only_reference, "p_value": float(min(1.0, p))}
