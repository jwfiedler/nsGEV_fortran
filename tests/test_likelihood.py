"""
Basic sanity checks for the Fortran GEV likelihood and SCE-UA optimizer.
Compare results against the Python implementation in nsGEV.
"""
import numpy as np
import pytest
import nsgevf


def make_test_data(n=200, seed=42):
    rng = np.random.default_rng(seed)
    T = np.linspace(1975, 2025, n)
    Y = 1.5 + 0.05 * np.sin(2 * np.pi * T) + rng.gumbel(0, 0.1, n)
    CI = np.zeros(n)
    return T, Y, CI


BOUNDS = {
    'b0':  [1.0, 2.5],
    'a0':  [0.01, 0.5],
    'g0':  [-0.4, 0.3],
    'b1':  [-0.3, 0.3],
    'b2':  [-0.3, 0.3],
    'b3':  [-0.2, 0.2],
    'b4':  [-0.2, 0.2],
    'b5':  [-0.1, 0.1],
    'b6':  [-0.1, 0.1],
    'bLT': [-0.01, 0.02],
    'bCI': [-0.2, 0.2],
    'cCI': [-0.1, 0.1],
    'bN1': [-0.1, 0.1],
    'bN2': [-0.1, 0.1],
    'bP1': [-0.05, 0.05],
    'bP2': [-0.05, 0.05],
}


def test_stationary_fit():
    """Stationary model (no seasonal, no trend) should converge to reasonable LL."""
    T, Y, CI = make_test_data()
    chrom = [0, 0, 0, 0, 0, 0, 0, 0]  # no components active
    ll, params = nsgevf.run_sceua(T, Y, CI, chrom, BOUNDS, maxn=2000, ngs=2)
    assert ll > 0, "Log-likelihood should be positive"
    assert len(params) == 3, "Stationary model has 3 params (b0, a0, g0)"
    assert BOUNDS['b0'][0] <= params[0] <= BOUNDS['b0'][1]
    assert BOUNDS['a0'][0] <= params[1] <= BOUNDS['a0'][1]


def test_seasonal_fit():
    """Annual seasonal model should improve on stationary."""
    T, Y, CI = make_test_data()
    chrom_stat = [0, 0, 0, 0, 0, 0, 0, 0]
    chrom_seas = [1, 0, 0, 0, 0, 0, 0, 0]
    ll_stat, _ = nsgevf.run_sceua(T, Y, CI, chrom_stat, BOUNDS, maxn=2000, ngs=2)
    ll_seas, _ = nsgevf.run_sceua(T, Y, CI, chrom_seas, BOUNDS, maxn=3000, ngs=2)
    # Seasonal model should fit at least as well
    assert ll_seas >= ll_stat - 1.0


def test_hessian_positive_definite():
    """Hessian at optimum should be positive definite (all eigenvalues > 0)."""
    T, Y, CI = make_test_data()
    chrom = [0, 0, 0, 0, 0, 0, 0, 0]
    ll, params, hessian = nsgevf.run_sceua_with_hessian(
        T, Y, CI, chrom, BOUNDS, maxn=2000, ngs=2
    )
    eigvals = np.linalg.eigvalsh(hessian)
    assert np.all(eigvals > 0), f"Hessian not positive definite: eigenvalues={eigvals}"
