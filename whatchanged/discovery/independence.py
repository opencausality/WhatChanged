"""Conditional independence tests for causal discovery."""

from __future__ import annotations

import logging

import numpy as np
from scipy import stats

logger = logging.getLogger(__name__)


def fisher_z_test(
    data: np.ndarray,
    x: int,
    y: int,
    conditioning_set: list[int],
    alpha: float = 0.05,
) -> tuple[float, bool]:
    """
    Fisher's Z test for conditional independence of continuous variables.

    Tests H0: X ⊥ Y | conditioning_set

    Args:
        data: (n_samples, n_variables) array
        x: Index of variable X
        y: Index of variable Y
        conditioning_set: Indices of conditioning variables
        alpha: Significance level

    Returns:
        (p_value, is_independent) — True if we fail to reject H0
    """
    n = data.shape[0]

    if not conditioning_set:
        # Unconditional: simple Pearson correlation
        r, _ = stats.pearsonr(data[:, x], data[:, y])
    else:
        # Partial correlation via regression residuals
        r = _partial_correlation(data, x, y, conditioning_set)

    # Fisher's Z transformation
    if abs(r) >= 1.0:
        return 0.0, False

    z = 0.5 * np.log((1 + r) / (1 - r))
    se = 1.0 / np.sqrt(n - len(conditioning_set) - 3)
    z_stat = abs(z) / se
    p_value = 2 * (1 - stats.norm.cdf(z_stat))

    is_independent = p_value > alpha
    return float(p_value), is_independent


def _partial_correlation(
    data: np.ndarray,
    x: int,
    y: int,
    conditioning: list[int],
) -> float:
    """Compute partial correlation of X and Y given conditioning set."""
    # Regress X on conditioning set, get residuals
    cond_data = data[:, conditioning]
    x_data = data[:, x]
    y_data = data[:, y]

    # Add intercept
    cond_with_intercept = np.column_stack([np.ones(len(cond_data)), cond_data])

    # Residuals from regressing X on conditioning set
    try:
        beta_x = np.linalg.lstsq(cond_with_intercept, x_data, rcond=None)[0]
        resid_x = x_data - cond_with_intercept @ beta_x

        beta_y = np.linalg.lstsq(cond_with_intercept, y_data, rcond=None)[0]
        resid_y = y_data - cond_with_intercept @ beta_y

        r, _ = stats.pearsonr(resid_x, resid_y)
        return float(r)
    except Exception:
        return 0.0
