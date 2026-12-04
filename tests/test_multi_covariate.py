"""
Extra location covariates (run_sceua(..., CI_extra=...)).

Each extra covariate adds its own coefficient times its own series to the
location; the coefficients follow every chromosome-controlled parameter, so
leaving CI_extra out must give exactly the original model.
"""
import numpy as np
import pytest

import nsgevf
from nsgevf.core import run_sceua, run_sceua_with_hessian, MAX_EXTRA_COVARIATES
from nsgevf.stats import adjust_w_for_plotting, Quantilentime

BOUNDS = {
    'b0': [1.0, 2.5], 'a0': [0.01, 0.5], 'g0': [-0.4, 0.3],
    'b1': [-0.3, 0.3], 'b2': [-0.3, 0.3], 'b3': [-0.2, 0.2], 'b4': [-0.2, 0.2],
    'b5': [-0.1, 0.1], 'b6': [-0.1, 0.1], 'bLT': [-0.01, 0.02],
    'bCI': [-0.2, 0.2], 'cCI': [-0.1, 0.1],
    'bN1': [-0.1, 0.1], 'bN2': [-0.1, 0.1], 'bP1': [-0.05, 0.05], 'bP2': [-0.05, 0.05],
    'a1': [-0.1, 0.1], 'a2': [-0.1, 0.1],
}
CHROM_CI = [0, 0, 0, 0, 1, 0, 0, 0, 0]   # stationary + one covariate in location


def two_covariate_data(n=1500, seed=3, b1=0.05, b2=0.08):
    rng = np.random.default_rng(seed)
    T = np.linspace(1950, 2025, n)
    z1 = rng.standard_normal(n)
    z2 = 0.5 * z1 + np.sqrt(0.75) * rng.standard_normal(n)   # correlated, as ONI and MSLA are
    Y = 1.5 + b1 * z1 + b2 * z2 + rng.gumbel(0, 0.05, n)
    return T, Y, z1, z2


def _quiet(fn):
    import os
    devnull, old = os.open(os.devnull, os.O_WRONLY), os.dup(1)
    os.dup2(devnull, 1)
    try:
        return fn()
    finally:
        os.dup2(old, 1)
        os.close(devnull)


def test_omitting_extra_is_unchanged():
    """None, and an (n, 0) array, both give the original fit bit for bit."""
    T, Y, z1, _ = two_covariate_data(n=300)
    ref = _quiet(lambda: run_sceua(T, Y, z1, CHROM_CI, BOUNDS, maxn=2000, ngs=2))
    for extra in (None, np.zeros((len(T), 0))):
        ll, p = _quiet(lambda: run_sceua(T, Y, z1, CHROM_CI, BOUNDS, maxn=2000, ngs=2, CI_extra=extra))
        assert ll == ref[0]
        np.testing.assert_array_equal(p, ref[1])


def test_recovers_two_coefficients():
    """Known coefficients on two correlated covariates are recovered, each separately."""
    T, Y, z1, z2 = two_covariate_data()
    ll1, _ = _quiet(lambda: run_sceua(T, Y, z1, CHROM_CI, BOUNDS, maxn=8000, ngs=3))
    ll2, p = _quiet(lambda: run_sceua(T, Y, z1, CHROM_CI, BOUNDS, maxn=8000, ngs=3, CI_extra=z2))
    assert len(p) == 5                      # b0, a0, g0, bCI, bX1
    assert p[3] == pytest.approx(0.05, abs=0.01)
    assert p[4] == pytest.approx(0.08, abs=0.01)
    assert ll2 > ll1 + 50                   # the second covariate matters


def test_hessian_covers_extra_coefficients():
    T, Y, z1, z2 = two_covariate_data()
    ll, p, H = _quiet(lambda: run_sceua_with_hessian(T, Y, z1, CHROM_CI, BOUNDS, maxn=8000, CI_extra=z2))
    assert H.shape == (5, 5)
    se = np.sqrt(np.diag(np.linalg.inv(H)))
    assert np.all(np.isfinite(se)) and 0 < se[4] < 0.01


def test_extra_bounds():
    T, Y, z1, z2 = two_covariate_data(n=400)
    bounds = dict(BOUNDS, bX=[[0.0, 0.02]])
    _, p = _quiet(lambda: run_sceua(T, Y, z1, CHROM_CI, bounds, maxn=3000, CI_extra=z2))
    assert 0.0 <= p[4] <= 0.02


def test_input_validation():
    T, Y, z1, z2 = two_covariate_data(n=100)
    with pytest.raises(ValueError):
        run_sceua(T, Y, z1, CHROM_CI, BOUNDS, CI_extra=z2[:-1])
    with pytest.raises(ValueError):
        run_sceua(T, Y, z1, CHROM_CI, BOUNDS, CI_extra=np.where(np.arange(100) == 5, np.nan, z2))
    with pytest.raises(ValueError):
        run_sceua(T, Y, z1, CHROM_CI, BOUNDS, CI_extra=np.zeros((100, MAX_EXTRA_COVARIATES + 1)))
    with pytest.raises(ValueError):
        run_sceua(T, Y, z1, CHROM_CI, dict(BOUNDS, bX=[[0, 1], [0, 1]]), CI_extra=z2)


def test_expanded_layout():
    """Existing indices keep their meaning; extras follow at [18:]."""
    x = [1, 0, 0, 1, 1, 0, 1, 0, 1]
    w = np.arange(1.0, 15.0)        # LL, b0 a0 g0, b1 b2, bLT, bCI, bN1 bN2, a1 a2, bX1 bX2
    full = adjust_w_for_plotting(x, w)
    assert len(full) == 20
    np.testing.assert_array_equal(full[[3, 4, 9, 10, 12, 13, 16, 17]], [5, 6, 7, 8, 9, 10, 11, 12])
    np.testing.assert_array_equal(full[18:], [13, 14])
    assert len(adjust_w_for_plotting(x, w[:-2])) == 18
    with pytest.raises(ValueError):
        adjust_w_for_plotting(x, w[:-3])


def _w18():
    w = np.zeros(18)
    w[0], w[1], w[2], w[10] = 1.5, 0.05, -0.1, 0.03
    return w


def test_return_level_extra_column_matches_shift():
    """An extra covariate held at v with coefficient b moves the level by exactly b*v."""
    T = np.linspace(0, 10, 121)
    ci = np.sin(T)
    w, b, v = _w18(), 0.04, 0.5
    w_ex = np.r_[w, b]
    w_sh = w.copy()
    w_sh[0] += b * v
    for km, t0, t1 in ((12, 2.0, 3.0), (1, 4.0, 5.0)):
        for x0 in (1.6, 1.7):
            got = Quantilentime(x0, w_ex, None, t0, t1, 50, T, np.c_[ci, np.full_like(ci, v)], km)
            ref = Quantilentime(x0, w_sh, None, t0, t1, 50, T, ci, km)
            assert got == pytest.approx(ref, rel=1e-12, abs=1e-12)


def test_return_level_without_extras_unchanged():
    T = np.linspace(0, 10, 121)
    ci = np.sin(T)
    w = _w18()
    assert Quantilentime(1.6, w, None, 2.0, 3.0, 50, T, ci, 12) == \
        Quantilentime(1.6, w, None, 2.0, 3.0, 50, T, np.c_[ci], 12)
    with pytest.raises(ValueError):
        Quantilentime(1.6, np.r_[w, 0.04], None, 2.0, 3.0, 50, T, ci, 12)


# ---------------------------------------------------------------------------
# Guards in the Fortran entry point
# ---------------------------------------------------------------------------

def test_fortran_refuses_mismatched_parameter_count():
    from nsgevf import _sceua
    T, Y, z1, z2 = two_covariate_data(n=100)
    chrom = np.array(CHROM_CI, dtype=np.int32)
    bl, bu = np.array([1.0, .01, -.4, -.2]), np.array([2.5, .5, .3, .2])     # 4 params, but 1 extra covariate
    ll, p, _ = _quiet(lambda: _sceua.run_sceua(T, Y, z1, chrom, bl, bu, 500, 10, 0.001, 2, 1969, 0,
                                               cix_in=np.asfortranarray(z2[:, None]), ncovx_in=1))
    assert ll == -np.finfo(np.float64).max and np.all(p == 0)


def test_short_chromosome_does_not_inherit_previous_flags():
    """A 9-flag call with the seasonal scale on must not leave that flag on for a later 8-flag call."""
    T, Y, z1, _ = two_covariate_data(n=300)
    fresh = _quiet(lambda: run_sceua(T, Y, z1, CHROM_CI[:8], BOUNDS, maxn=1500, ngs=2))
    _quiet(lambda: run_sceua(T, Y, z1, [0, 0, 0, 0, 1, 0, 0, 0, 1], BOUNDS, maxn=500, ngs=2))
    again = _quiet(lambda: run_sceua(T, Y, z1, CHROM_CI[:8], BOUNDS, maxn=1500, ngs=2))
    assert again[0] == fresh[0]
    np.testing.assert_array_equal(again[1], fresh[1])


# ---------------------------------------------------------------------------
# Return levels with confidence intervals, storage, analysis, plotting
# ---------------------------------------------------------------------------

def _fitted_two_covariate_model():
    T, Y, z1, z2 = two_covariate_data(n=600)
    T = T - T[0]
    ll, p, H = _quiet(lambda: run_sceua_with_hessian(T, Y, z1, CHROM_CI, BOUNDS, maxn=6000, CI_extra=z2))
    w = np.r_[ll, p]
    mio = np.linalg.inv(H)
    mi = {'t': T.tolist(), 'monthlyMax': Y.tolist(), 'covariate': z1.tolist(), 'covariateExtra': [z2.tolist()],
          'covariateExtraNames': ['X'], 'covariateExtraLags': [1], 'covariateName': 'Z', 'ReturnPeriod': [2, 50],
          'station_name': 'synthetic', 'year0': 1950.0, 'km': 12, 'STNDtoMHHW': 0.0, 'error_calculation': True}
    return w, np.array(CHROM_CI), mio, mi


def test_return_levels_with_extra_covariate_and_ci():
    from nsgevf.stats import getTimeDependentReturnValue, covariate_series
    w, x, mio, mi = _fitted_two_covariate_model()
    S = covariate_series(mi)
    assert S.shape == (len(mi['t']), 2)
    years, RL, hi, lo = _quiet(lambda: getTimeDependentReturnValue(mi['t'], S, w, x, [2, 50], mio, km=12))
    assert np.all(np.isfinite(RL)) and np.all(hi > RL) and np.all(lo < RL)
    # the extra covariate matters: without its coefficient the levels change
    w0 = w.copy(); w0[-1] = 0.0
    _, RL0, _, _ = _quiet(lambda: getTimeDependentReturnValue(mi['t'], S, w0, x, [2], None, errorCalculation=False, km=12))
    assert np.max(np.abs(RL0[0] - RL[0])) > 1e-3


def test_netcdf_with_extra_covariate(tmp_path):
    import xarray as xr
    from nsgevf.stats import save_model_to_netcdf
    w, x, mio, mi = _fitted_two_covariate_model()
    ds = _quiet(lambda: save_model_to_netcdf(x, w, mio, 'two', tmp_path / 'RL.nc', mi))
    back = xr.open_dataset(tmp_path / 'RL.nc')
    assert back.attrs['covariateExtraNames'] == 'X'
    assert len(back.attrs['model_parameters']) == 19
    assert np.all(np.isfinite(back['ReturnLevel'].values))
    back.close()


def test_analysis_reports_extra_covariate(tmp_path):
    import json
    from nsgevf.analysis import get_amplitudes_and_tseries
    w, x, mio, mi = _fitted_two_covariate_model()
    d = tmp_path / 'S1'
    d.mkdir()
    json.dump({'w': w.tolist(), 'x': x.tolist(), 'mio': mio.tolist(), 'modelInfo': mi}, open(d / 'best_params.json', 'w'))
    df, amp = _quiet(lambda: get_amplitudes_and_tseries('S1', tmp_path, return_period=[10]))
    assert 'RL_CI_extra' in df and amp['RL_CI_extra'] > 0 and amp['RL_CI'] > 0


def test_plot_location_includes_extra_covariate():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from nsgevf.plotting import plot_location
    w, x, mio, mi = _fitted_two_covariate_model()
    full = adjust_w_for_plotting(x, w)
    a_all = plot_location(full, mi, 'all')
    no_x = full.copy(); no_x[18:] = 0
    a_main = plot_location(no_x, mi, 'main only')
    only_x = np.zeros_like(full); only_x[[0, 18]] = full[[0, 18]]
    a_x = plot_location(only_x, mi, 'extra only')
    plt.close('all')
    assert a_x > 0 and a_all != a_main


def test_largest_model_fits():
    """Every flag on (18 parameters) plus the maximum number of extra covariates."""
    rng = np.random.default_rng(9)
    n = 900
    T = np.linspace(0, 75, n)
    X = rng.standard_normal((n, MAX_EXTRA_COVARIATES))
    z1 = rng.standard_normal(n)
    Y = 1.5 + 0.03 * z1 + X @ np.linspace(0.02, 0.05, MAX_EXTRA_COVARIATES) + rng.gumbel(0, 0.05, n)
    ll, p = _quiet(lambda: run_sceua(T, Y, z1, [1] * 9, BOUNDS, maxn=3000, ngs=2, CI_extra=X))
    assert len(p) == 18 + MAX_EXTRA_COVARIATES and np.isfinite(ll)
    assert len(adjust_w_for_plotting([1] * 9, np.r_[ll, p])) == 18 + MAX_EXTRA_COVARIATES
