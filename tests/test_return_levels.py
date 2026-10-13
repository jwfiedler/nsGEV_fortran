"""
Time-dependent return levels (stats.getTimeDependentReturnValue).

For yearly models (km=1) each block is evaluated at its own time with its own
covariate value, which gives an exact GEV quantile. Monthly models (km=12)
integrate over the year.
"""
import numpy as np
import pytest

from nsgevf.stats import getTimeDependentReturnValue

RETURN_PERIODS = [2, 10, 100]

# Yearly model: trend + covariate in location + nodal
B0, A0, XI, BLT, BCI, BN1, BN2 = 2.0, 0.08, -0.15, 0.001, 0.03, 0.01, -0.005
X_YEARLY = [0, 0, 0, 1, 1, 0, 1, 0, 0]
W_YEARLY = [0.0, B0, A0, XI, BLT, BCI, BN1, BN2]        # leading slot is the log-likelihood
T = np.arange(40.0)                                     # block labels relative to year0
COV = np.tile([1.5, -1.0, 0.2, -2.0], 10)               # changes sharply between blocks


def exact_yearly_level(k, covariate, return_period):
    """GEV quantile for block k under the package's convention: a T-year level
    has an expected 1/T exceedances per year, i.e. -ln F = 1/T."""
    mu = (B0 * np.exp(BLT * k) + BCI * covariate
          + BN1 * np.cos(2 * np.pi * k / 18.61) + BN2 * np.sin(2 * np.pi * k / 18.61))
    return mu + A0 / XI * ((1.0 / return_period) ** (-XI) - 1.0)


def test_yearly_levels_are_exact_block_quantiles():
    years, RL, _, _ = getTimeDependentReturnValue(T, COV, W_YEARLY, X_YEARLY, RETURN_PERIODS,
                                                  None, errorCalculation=False, km=1)
    assert RL.shape == (len(RETURN_PERIODS), len(T))
    for i, rp in enumerate(RETURN_PERIODS):
        expected = np.array([exact_yearly_level(k, COV[int(k)], rp) for k in T])
        assert np.allclose(RL[i], expected, atol=1e-8)


def test_yearly_level_uses_only_its_own_blocks_covariate():
    """Changing block k+1's covariate must not move block k's return level --
    the covariate is not interpolated between neighbouring blocks."""
    base = getTimeDependentReturnValue(T, COV, W_YEARLY, X_YEARLY, [20], None,
                                       errorCalculation=False, km=1)[1][0]
    changed = COV.copy()
    changed[11] += 5.0
    moved = getTimeDependentReturnValue(T, changed, W_YEARLY, X_YEARLY, [20], None,
                                        errorCalculation=False, km=1)[1][0]
    diff = moved - base
    assert diff[11] == pytest.approx(BCI * 5.0, abs=1e-8)
    assert np.allclose(np.delete(diff, 11), 0.0, atol=1e-10)


def test_yearly_confidence_interval_brackets_the_level():
    mio = np.diag([0.01, 0.005, 0.05, 1e-4, 0.01, 0.005, 0.005]) ** 2   # parameter covariance
    _, RL, upper, lower = getTimeDependentReturnValue(T, COV, W_YEARLY, X_YEARLY, [100], mio,
                                                      errorCalculation=True, km=1)
    assert np.all(np.isfinite(upper)) and np.all(np.isfinite(lower))
    assert np.all(lower < RL) and np.all(RL < upper)


def test_monthly_stationary_level_matches_analytic_quantile():
    """km=12 integrates over the year: for a stationary model the T-year level
    solves 12 * h = 1/T, up to the integration grid's ~0.1% endpoint error."""
    b0, a0, xi = 1.5, 0.07, -0.1
    t = np.arange(240) / 12.0
    _, RL, _, _ = getTimeDependentReturnValue(t, np.zeros_like(t), [0.0, b0, a0, xi], [0] * 9,
                                              RETURN_PERIODS, None, errorCalculation=False, km=12)
    for i, rp in enumerate(RETURN_PERIODS):
        expected = b0 + a0 / xi * ((1.0 / (12 * rp)) ** (-xi) - 1.0)
        assert np.allclose(RL[i], expected, atol=5e-4)


def test_monthly_and_yearly_agree_for_the_same_stationary_distribution():
    """If annual maxima follow GEV(mu, sigma, xi), the monthly parameters that
    imply the same annual distribution give the same return levels."""
    mu_y, a_y, xi = 2.0, 0.10, -0.12
    a_m = a_y * 12.0 ** (-xi)                        # max-stability: 12 iid months -> one year
    mu_m = mu_y - a_m / xi * (12.0 ** xi - 1.0)
    ty, tm = np.arange(20.0), np.arange(240) / 12.0
    yearly = getTimeDependentReturnValue(ty, np.zeros_like(ty), [0.0, mu_y, a_y, xi], [0] * 9,
                                         RETURN_PERIODS, None, errorCalculation=False, km=1)[1]
    monthly = getTimeDependentReturnValue(tm, np.zeros_like(tm), [0.0, mu_m, a_m, xi], [0] * 9,
                                          RETURN_PERIODS, None, errorCalculation=False, km=12)[1]
    assert np.allclose(yearly[:, 0], monthly[:, 0], atol=1e-3)


def test_covariance_may_be_a_nested_list():
    """best_params.json stores mio as a list of lists; it must work as loaded."""
    mio = (np.diag([0.01, 0.005, 0.05, 1e-4, 0.01, 0.005, 0.005]) ** 2)
    from_array = getTimeDependentReturnValue(T, COV, W_YEARLY, X_YEARLY, [100], mio,
                                             errorCalculation=True, km=1)
    from_list = getTimeDependentReturnValue(T, COV, W_YEARLY, X_YEARLY, [100], mio.tolist(),
                                            errorCalculation=True, km=1)
    for a, b in zip(from_array[1:], from_list[1:]):
        assert np.allclose(a, b)
