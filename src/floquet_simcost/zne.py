"""Shot-limited noisy-device baseline with zero-noise extrapolation (ZNE).

The device is emulated at the level of its measurement statistics: a +-1 observable with exact
noisy mean ``e(lambda)`` is sampled ``shots`` times at each noise-scale factor ``lambda`` (the
physical error rate multiplied by lambda, as in probabilistic error amplification).  The
zero-noise value is obtained by Richardson (polynomial) extrapolation.  Error statistics are
analytic: variance = sum_k w_k^2 (1 - e_k^2) / shots, bias = sum_k w_k e_k - e(0).
"""

from __future__ import annotations

import numpy as np


def richardson_weights(scales: np.ndarray) -> np.ndarray:
    """Weights w_k with sum_k w_k f(lambda_k) = f(0) for polynomials of degree len(scales)-1."""
    scales = np.asarray(scales, float)
    w = np.ones_like(scales)
    for k, lk in enumerate(scales):
        for j, lj in enumerate(scales):
            if j != k:
                w[k] *= lj / (lj - lk)
    return w


def shot_error(mean: float, shots: int) -> float:
    """Standard error of a +-1 observable's sample mean."""
    return float(np.sqrt(max(1.0 - mean**2, 0.0) / shots))


def zne_rmse(noisy_means: np.ndarray, ideal: float, scales: np.ndarray, shots: int) -> tuple[float, float, float]:
    """(rmse, bias, std) of the Richardson-extrapolated estimate with ``shots`` per scale."""
    w = richardson_weights(scales)
    bias = float(w @ noisy_means - ideal)
    var = float(sum(wk**2 * (1 - e**2) / shots for wk, e in zip(w, noisy_means)))
    return float(np.sqrt(bias**2 + var)), bias, float(np.sqrt(var))


def monte_carlo_zne(noisy_means: np.ndarray, scales: np.ndarray, shots: int, reps: int,
                    rng: np.random.Generator) -> np.ndarray:
    """Sampled extrapolated estimates (used in tests to validate the analytic formula)."""
    w = richardson_weights(scales)
    est = np.zeros(reps)
    for wk, e in zip(w, noisy_means):
        counts = rng.binomial(shots, (1 + e) / 2, size=reps)
        est += wk * (2 * counts / shots - 1)
    return est
