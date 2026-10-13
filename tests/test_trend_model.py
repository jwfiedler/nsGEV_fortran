"""
run_long_term_trend_model with a trend pinned from the monthly fit.

Regression test: when the pinned-trend fit did not beat the seasonal-only
log-likelihood, the function reverted to the seasonal parameters (a 3-element
x) and then, because the trend is forced into the yearly model, still returned
SignifTrend=True -- which crashed run_nodal_model at x_N[6]. The pinned fit
must be kept instead.
"""
import numpy as np
import pytest

from nsgevf.models import run_long_term_trend_model, save_model_json

PARAM_NAMES = ['b0', 'a0', 'g0', 'b1', 'b2', 'b3', 'b4', 'b5', 'b6',
               'bLT', 'bCI', 'cCI', 'bN1', 'bN2', 'bP1', 'bP2', 'a1', 'a2']


@pytest.fixture
def yearly_run(tmp_path):
    """A minimal run directory with 60 synthetic annual maxima."""
    rng = np.random.default_rng(1)
    t = np.arange(60.0)
    y = 2.0 * np.exp(0.001 * t) + rng.gumbel(0.0, 0.08, t.size)
    run_dir, out_dir = tmp_path / 'run', tmp_path / 'out'
    run_dir.mkdir()
    (out_dir / '1').mkdir(parents=True)
    np.savetxt(run_dir / 'T.txt', t)
    np.savetxt(run_dir / 'Y.txt', y)

    limits = {name: [-0.5, 0.5] for name in PARAM_NAMES}
    limits.update(b0=[1.5, 2.5], a0=[0.01, 0.5], g0=[-0.5, 0.5], bLT=[-0.01, 0.02])
    model_info = {'t': t, 'monthlyMax': y, 'covariate': np.zeros_like(t), 'covariateName': 'None',
                  'stationID': 1, 'station_name': 'Synthetic', 'year0': 1960,
                  'ReturnPeriod': [2, 10, 50, 100], 'STNDtoMHHW': 0.0, 'datum': 'STND', 'km': 1}
    dirs = {'run_dir': run_dir, 'model_output_dir': out_dir}
    return dirs, limits, model_info


def test_pinned_trend_is_kept_when_it_does_not_beat_seasonal(yearly_run):
    dirs, limits, model_info = yearly_run
    x_s = np.array([0, 0, 0])
    # A seasonal-only log-likelihood no trend fit can reach, so the trend fit
    # "fails to improve" -- the situation that used to trigger the revert.
    w_s = np.array([1e6, 2.0, 0.08, 0.0])
    save_model_json(dirs['model_output_dir'] / '1' / 'seasonal_params.json',
                    w_s, x_s, np.eye(3), np.zeros(3))

    x_T, w_T, signif = run_long_term_trend_model(
        x_s, w_s, '1', dirs, model_info, limits=limits,
        fixed_trend_params={'has_trend': True, 'bLT': 0.001})

    assert signif is True                       # forced in from the monthly model
    assert len(x_T) == 9 and x_T[3] == 1        # full flag vector with the trend on
    assert len(w_T) == 5                        # LL, b0, a0, xi, bLT
    assert abs(w_T[4] - 0.001) <= 0.0005 + 1e-9 # held within the pinned bounds
    x_N = np.array(x_T).copy()
    x_N[6] = 1                                  # what run_nodal_model does next


def test_unpinned_trend_still_reverts_when_it_does_not_improve(yearly_run):
    """Without a pinned trend the original behaviour is unchanged: a trend fit
    that does not beat the seasonal model is discarded."""
    dirs, limits, model_info = yearly_run
    x_s = np.array([0, 0, 0])
    w_s = np.array([1e6, 2.0, 0.08, 0.0])
    save_model_json(dirs['model_output_dir'] / '1' / 'seasonal_params.json',
                    w_s, x_s, np.eye(3), np.zeros(3))

    x_T, w_T, signif = run_long_term_trend_model(x_s, w_s, '1', dirs, model_info, limits=limits)

    assert signif is False
    assert w_T[0] == pytest.approx(1e6)         # seasonal parameters returned
