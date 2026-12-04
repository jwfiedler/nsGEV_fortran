"""
analysis.py — Cross-station summary utilities built on top of a fitted
              GEV model's best_params.json: per-year return-level time
              series, component amplitude decomposition, and return-level
              curves at year snapshots.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .stats import getTimeDependentReturnValue, covariate_series
from .core import _CHROM_PARAM_SEQUENCE as _PARAM_SEQUENCE

# Matches the RETURN_PERIODS convention already used in methods_boston.ipynb /
# methods_mayport.ipynb for return-level-curve plots.
RETURN_PERIODS_DEFAULT = [0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0]


def _compact_param_index_map(x, n_w=None):
    """Return {param_name: index into the compact w vector} for active params.

    Given the length of w, extra location covariates (coefficients after the
    flagged parameters) are included as 'bX1', 'bX2', ...
    """
    idx_map = {'b0': 1, 'a0': 2, 'xi': 3}
    idx = 4
    for flag_idx, names in _PARAM_SEQUENCE:
        if flag_idx < len(x) and x[flag_idx]:
            for name in names:
                idx_map[name] = idx
                idx += 1
    for j in range((n_w or idx) - idx):
        idx_map[f'bX{j + 1}'] = idx + j
    return idx_map


def _param_value(w, idx_map, name, default=0.0):
    idx = idx_map.get(name)
    return float(w[idx]) if idx is not None else default


def _isolate_w(w, idx_map, keep_names):
    """
    Return a copy of the compact w vector with every dynamic term zeroed
    except b0/a0/xi (always kept, since the quantile function needs them)
    and the terms named in keep_names.
    """
    w_iso = np.zeros_like(w)
    w_iso[0] = w[0]
    for name in ('b0', 'a0', 'xi'):
        idx = idx_map.get(name)
        if idx is not None:
            w_iso[idx] = w[idx]
    for name in keep_names:
        idx = idx_map.get(name)
        if idx is not None:
            w_iso[idx] = w[idx]
    return w_iso


def get_amplitudes_and_tseries(station_id, model_output_dir, return_period=[20]):
    """
    Build a per-year return-level time series and scalar amplitude summary
    for a station's best-fit model.

    RL_full is the actual model-predicted return level (via the GEV quantile
    function, same machinery as RL_best.nc). RL_Trend/RL_Nodal/RL_Perigean/RL_CI
    are each component's own return-level trajectory, computed the same way
    but with every other dynamic term zeroed (b0/a0/xi are always kept, so
    all five columns are on the same absolute STND scale and directly
    comparable/plottable together — e.g. after subtracting STNDtoMHHW).

    Parameters
    ----------
    station_id : str or int
    model_output_dir : Path — GEV_model_output directory (station subdirs live here)
    return_period : list of one return period (years) to evaluate at.

    Returns
    -------
    df : pd.DataFrame — columns 'years', 'RL_full', 'RL_Trend', 'RL_Nodal',
         'RL_Perigean', 'RL_CI', 'RL_ScaleSeasonal' (metres, STND datum).
         df.attrs['covariate_name'] holds the covariate name ('MMA' or 'NONE').
    amplitude : dict — 'RL_Trend' (half start-to-end change), 'RL_Nodal',
         'RL_Perigean', 'RL_CI', 'RL_ScaleSeasonal' (half peak-to-peak), and
         'RL_full' (half peak-to-peak of the actual model return level), all
         in cm. 0.0 for any component not active in the model.

         RL_ScaleSeasonal isolates a1/a2 (the annual seasonal cycle in the
         scale parameter psi = a0 + a1*cos(2*pi*t) + a2*sin(2*pi*t) + ...,
         added because monthly-maxima residuals showed ~2-4x higher standard
         deviation in winter vs. summer months at several stations -- see
         run_seasonal_scale_model in models.py). Unlike the other components,
         a1/a2 don't shift mu(t) directly; they widen/narrow the GEV scale
         itself, so this return-level swing reflects how a wider/narrower
         distribution moves the quantile, not a pure location shift -- still
         expressed in the same "cm of return-level amplitude" units as every
         other component for direct comparability, via the same isolate-and-
         evaluate machinery.
    """
    station_dir = Path(model_output_dir) / str(station_id)
    with open(station_dir / 'best_params.json') as f:
        bp = json.load(f)

    mi = bp['modelInfo']
    w = np.array(bp['w'], dtype=float)
    x = np.array(bp['x'], dtype=int)
    km = int(mi.get('km', 12))
    year0 = float(mi['year0'])
    T = np.array(mi['t'], dtype=float)
    CV = covariate_series(mi)
    rp = return_period[0] if isinstance(return_period, (list, tuple)) else return_period

    idx_map = _compact_param_index_map(x, len(w))
    bLT = _param_value(w, idx_map, 'bLT')
    bN1 = _param_value(w, idx_map, 'bN1'); bN2 = _param_value(w, idx_map, 'bN2')
    bP1 = _param_value(w, idx_map, 'bP1'); bP2 = _param_value(w, idx_map, 'bP2')
    bCI = _param_value(w, idx_map, 'bCI')
    a1 = _param_value(w, idx_map, 'a1'); a2 = _param_value(w, idx_map, 'a2')

    # monthly models: the year each level is integrated over (1: calendar; 5: May-April met year)
    block_start_month = int(mi.get('block_start_month') or 1)

    def _rl_trajectory(w_sub):
        _, YR, _, _ = getTimeDependentReturnValue(
            T, CV, w_sub, x, [rp], None, errorCalculation=False, km=km, block_start_month=block_start_month
        )
        return YR[0]

    years_edges, YR_full, _, _ = getTimeDependentReturnValue(
        T, CV, w, x, [rp], None, errorCalculation=False, km=km, block_start_month=block_start_month
    )
    years = (years_edges[:-1] + year0).astype(int)
    RL_full = YR_full[0]

    RL_Trend    = _rl_trajectory(_isolate_w(w, idx_map, ['bLT']))
    RL_Nodal    = _rl_trajectory(_isolate_w(w, idx_map, ['bN1', 'bN2']))
    RL_Perigean = _rl_trajectory(_isolate_w(w, idx_map, ['bP1', 'bP2']))
    RL_CI       = _rl_trajectory(_isolate_w(w, idx_map, ['bCI', 'cCI']))
    extra_names = [n for n in idx_map if n.startswith('bX')]

    df = pd.DataFrame({
        'years': years,
        'RL_full': RL_full,
        'RL_Trend': RL_Trend,
        'RL_Nodal': RL_Nodal,
        'RL_Perigean': RL_Perigean,
        'RL_CI': RL_CI,
    })
    if extra_names:   # extra location covariates, together (their own trajectory; RL_CI is the main covariate's)
        df['RL_CI_extra'] = _rl_trajectory(_isolate_w(w, idx_map, extra_names))
    df.attrs['covariate_name'] = mi.get('covariateName', 'MMA') if 'bCI' in idx_map else 'NONE'

    def _half_peak_to_peak_cm(series):
        return float(0.5 * (np.nanmax(series) - np.nanmin(series)) * 100)

    amplitude = {
        # Signed (not abs) so rising vs. falling trends stay distinguishable
        # downstream (e.g. diverging-colormap maps, "Delta" labels).
        'RL_Trend':    float(0.5 * (RL_Trend[-1] - RL_Trend[0]) * 100) if bLT else 0.0,
        'RL_Nodal':    _half_peak_to_peak_cm(RL_Nodal) if (bN1 or bN2) else 0.0,
        'RL_Perigean': _half_peak_to_peak_cm(RL_Perigean) if (bP1 or bP2) else 0.0,
        'RL_CI':       _half_peak_to_peak_cm(RL_CI) if bCI else 0.0,
        # a1/a2 vary *within* a year (monthly), unlike every other component
        # here (all inter-annual), so the annual-block return-level machinery
        # above averages the seasonal swing away to near-zero rather than
        # capturing it -- reported directly as the scale parameter's own
        # peak swing (sqrt(a1^2+a2^2), same units as a0) instead of routing
        # through _rl_trajectory like the other components.
        'ScaleSeasonal': float(np.sqrt(a1**2 + a2**2) * 100) if (a1 or a2) else 0.0,
        'RL_full':     _half_peak_to_peak_cm(RL_full),
    }
    if extra_names:
        amplitude['RL_CI_extra'] = _half_peak_to_peak_cm(df['RL_CI_extra'])
    return df, amplitude


def get_yeartuple_RL(best_params, yeartuple, return_periods=None):
    """
    Return-level curves (across a range of return periods) evaluated at two
    snapshot years, e.g. for a "then vs. now" return-level-curve comparison.

    Parameters
    ----------
    best_params : dict — a loaded best_params.json
    yeartuple : (year_a, year_b)
    return_periods : list, optional — defaults to RETURN_PERIODS_DEFAULT
        (0.1-100 yr, matching methods_boston.ipynb/methods_mayport.ipynb).

    Returns
    -------
    RLsA, RLsB : np.ndarray — return levels (m, STND) at yeartuple[0]/[1],
        across `return_periods`.
    return_periods : np.ndarray
    """
    if return_periods is None:
        return_periods = RETURN_PERIODS_DEFAULT

    mi = best_params['modelInfo']
    w = np.array(best_params['w'], dtype=float)
    x = np.array(best_params['x'], dtype=int)
    mio = np.array(best_params['mio']) if best_params.get('mio') is not None else None
    km = int(mi.get('km', 12))
    year0 = float(mi['year0'])
    T = np.array(mi['t'], dtype=float)
    CV = covariate_series(mi)

    years_edges, YR, _, _ = getTimeDependentReturnValue(
        T, CV, w, x, return_periods, mio, errorCalculation=False, km=km,
        block_start_month=int(mi.get('block_start_month') or 1)
    )
    years = years_edges[:-1] + year0
    n = YR.shape[1]

    yr_a, yr_b = yeartuple
    idx_a = min(int(np.argmin(np.abs(years - yr_a))), n - 1)
    idx_b = min(int(np.argmin(np.abs(years - yr_b))), n - 1)

    return YR[:, idx_a], YR[:, idx_b], np.array(return_periods)
