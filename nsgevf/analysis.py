import contextlib
import io
import json

import numpy as np
import pandas as pd
from scipy.stats import genextreme

from .stats import (
    getTimeDependentReturnValue,
    getTimeDependentReturnValueTidal,
    adjust_w_for_plotting,
)

STANDARD_RETURN_PERIODS = [0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0]


def get_mma_band(best_params, snap_year, ref_rp=10):
    """
    MMA variability band around the return level at snap_year.

    For km=12 (monthly): annualizes the covariate first so the band reflects
    year-to-year variability, not instantaneous monthly extremes.

    Parameters
    ----------
    best_params : dict
        Loaded best_params.json content.
    snap_year : int or float
        Year at which to evaluate the band (typically the end year of the record).
    ref_rp : float
        Reference return period in years (default 10). Band width is constant
        across return periods (pure location shift), so this only sets the
        baseline level used to compute lo/hi offsets.

    Returns
    -------
    lo_offset : float  — meters below snap_year RL
    hi_offset : float  — meters above snap_year RL
    label     : str    — e.g. 'MMA variability (17.6 cm)', or '' if no MMA
    """
    mi  = best_params['modelInfo']
    w   = list(best_params['w'])
    x   = np.array(best_params['x'], dtype=int)
    CV  = np.array(mi['covariate'])
    km  = int(mi.get('km', 12))
    yr0 = float(mi.get('year0', 1975))

    if len(x) < 5 or x[4] == 0:
        return 0.0, 0.0, ''

    if km == 12:
        n_complete   = (len(CV) // 12) * 12
        CV_ann       = CV[:n_complete].reshape(-1, 12).mean(axis=1)
        snap_ann_idx = int(np.clip(round(snap_year - yr0), 0, len(CV_ann) - 1))
        ci_actual    = float(CV_ann[snap_ann_idx])
        ci_max       = float(CV_ann.max())
        ci_min       = float(CV_ann.min())
    else:
        cv_idx    = int(np.clip(snap_year - yr0, 0, len(CV) - 1))
        ci_actual = float(CV[cv_idx])
        ci_max    = float(CV.max())
        ci_min    = float(CV.min())

    if abs(ci_max - ci_min) < 1e-6:
        return 0.0, 0.0, ''

    b0, a0, xi = w[1], w[2], w[3]
    x8 = list(x) + [0] * (8 - len(x))
    widx = 4; bLT = 0.0; bCI = 0.0
    for flag, n_params, name in zip(x8, [2, 2, 2, 1, 1, 1, 2, 2],
                                    ['ann', 'semi', 'tri', 'trend',
                                     'CI_loc', 'CI_scale', 'nodal', 'perigean']):
        if flag:
            if name == 'trend':   bLT = w[widx]
            if name == 'CI_loc':  bCI = w[widx]
            widx += n_params

    t_snap = float(np.clip(snap_year - yr0, 0, len(CV) - 1))
    prob   = 1.0 - 1.0 / ref_rp

    def gev_q(ci):
        mu = b0 * np.exp(bLT * t_snap) + bCI * ci
        return genextreme.ppf(prob, -xi, loc=mu, scale=a0)

    rl_hi   = gev_q(ci_max)
    rl_lo   = gev_q(ci_min)
    rl_snap = gev_q(ci_actual)

    amp_cm = 100 * (rl_hi - rl_lo)
    if amp_cm < 0.01:
        return 0.0, 0.0, ''
    return rl_snap - rl_lo, rl_hi - rl_snap, f'MMA variability ({amp_cm:.1f} cm)'


def get_yeartuple_RL(best_params, yeartuple=None, return_periods=None):
    """
    Compute return level curves at two specific years.

    Parameters
    ----------
    best_params : dict
        Loaded best_params.json content.
    yeartuple : list of two ints
        [yearA, yearB] at which to evaluate return levels. Default [1975, 2020].
    return_periods : list of float, optional
        Return periods in years. Defaults to STANDARD_RETURN_PERIODS.

    Returns
    -------
    RLsA : ndarray  — return levels at yearA
    RLsB : ndarray  — return levels at yearB
    return_periods : list
    """
    if yeartuple is None:
        yeartuple = [1975, 2020]
    if return_periods is None:
        return_periods = STANDARD_RETURN_PERIODS

    year_a, year_b = yeartuple
    mi  = best_params['modelInfo']
    km  = mi.get('km', 12)

    years, RL, _, _ = getTimeDependentReturnValue(
        mi['t'], mi['covariate'],
        best_params['w'], best_params['x'],
        return_periods, best_params['mio'],
        errorCalculation=False, km=km,
    )
    years = years + mi['year0']

    if year_a not in years or year_b not in years:
        raise ValueError(f"Years {year_a} or {year_b} not found in {years[[0, -1]]}")

    idx_a = np.where(years == year_a)[0][0]
    idx_b = np.where(years == year_b)[0][0]
    return RL[:, idx_a], RL[:, idx_b], return_periods


def get_amplitudes_and_tseries(station_id, model_output_dir, return_period=None):
    """
    Compute time-dependent return levels broken down by model component.

    Parameters
    ----------
    station_id : str
        Station ID — must match a subdirectory of model_output_dir.
    model_output_dir : Path
        Directory containing per-station subdirectories with best_params.json.
    return_period : list of float, optional
        Return periods in years. Defaults to [20].

    Returns
    -------
    df : DataFrame
        Columns: years, RL_seasonal, RL_Trend, RL_Nodal, RL_Perigean, RL_CI, RL_full
    amplitude : dict
        Half peak-to-peak amplitude (cm) for each component.
    """
    if return_period is None:
        return_period = [20]

    params_path = model_output_dir / str(station_id) / 'best_params.json'
    if not params_path.exists():
        raise FileNotFoundError(f"No best_params.json for {station_id}")

    with open(params_path) as f:
        output = json.load(f)

    params     = output['w']
    mio        = output['mio']
    x          = output['x']
    model_info = output['modelInfo']
    km         = model_info.get('km', 12)

    if len(x) == 7:
        x = x + [0]

    w_noLL = adjust_w_for_plotting(x, params, return_mapping=False)
    w      = np.insert(w_noLL, 0, 400)

    x_seas = x[:3]
    x8     = (x + [0] * 8)[:8]

    def _run(t, ci, ww, xx):
        with contextlib.redirect_stdout(io.StringIO()):
            return getTimeDependentReturnValue(
                t, ci, ww[ww != 0], xx, return_period, mio,
                errorCalculation=False, km=km,
            )

    def _run_tidal(t, ci, ww, xx, comp):
        with contextlib.redirect_stdout(io.StringIO()):
            return getTimeDependentReturnValueTidal(
                t, ci, ww[ww != 0], xx, return_period, mio,
                errorCalculation=False, tidecomp=comp, km=km,
            )

    t   = model_info['t']
    ci  = model_info['covariate']
    yr0 = model_info['year0']

    years, rl_full, _, _ = _run(t, ci, w, x)

    w_trend = w.copy(); w_trend[11:] = 0
    x_trend = x_seas + ([1, 0, 0, 0] if w[10] != 0 else [0, 0, 0, 0])
    _, rl_trend, _, _ = _run(t, ci, w_trend, x_trend)

    w_tidal = w.copy()
    w_tidal[10:13] = 0
    x_tidal = x8.copy(); x_tidal[3] = 0; x_tidal[4] = 0; x_tidal[5] = 0

    n = len(years) - 1
    rl_nodal    = np.zeros((len(return_period), n))
    rl_perigean = np.zeros((len(return_period), n))
    if x8[6] == 1:
        _, rl_nodal,    _, _ = _run_tidal(t, ci, w_tidal, x_tidal, 'Nodal')
    if x8[7] == 1:
        _, rl_perigean, _, _ = _run_tidal(t, ci, w_tidal, x_tidal, 'Perigean')

    # MMA-only: keep b0/a0/xi/bCI/cCI, zero everything else
    w_mma = w.copy(); w_mma[4:10] = 0; w_mma[10] = 0; w_mma[13:17] = 0
    x_mma = [0, 0, 0, 0, x8[4], x8[5], 0, 0]
    _, rl_mma, _, _ = _run(t, ci, w_mma, x_mma)

    w_seas  = w[:10].copy()
    x_seas4 = x_seas + [0, 0, 0, 0]
    _, rl_seas, _, _ = _run(t, None, w_seas, x_seas4)

    yrs = years[:-1] + yr0
    df = pd.DataFrame({
        'years':       yrs,
        'RL_seasonal': rl_seas[0],
        'RL_Trend':    rl_trend[0]    if x8[3] else np.zeros(n),
        'RL_Nodal':    rl_nodal[0],
        'RL_Perigean': rl_perigean[0],
        'RL_CI':       rl_mma[0]      if x8[4] else np.zeros(n),
        'RL_full':     rl_full[0],
    })
    df.attrs = {
        'return_period':  return_period[0],
        'station_id':     model_info.get('recordID', station_id),
        'covariate_name': model_info.get('covariateName', 'NONE') if x8[4] else 'NONE',
    }

    # # MMA amplitude: bCI × annualized CI range, consistent with methods_boston.
    # # Annualizing first avoids inflation by individual extreme months.
    # # Walk x8 to find bCI position in the compact w (best_params['w']).
    # ci_arr = np.array(model_info['covariate'])
    # raw_w  = output['w']
    # bCI    = 0.0
    # if x8[4]:
    #     widx = 4
    #     for flag, n, name in zip(x8, [2, 2, 2, 1, 1, 1, 2, 2],
    #                               ['ann', 'semi', 'tri', 'trend',
    #                                'CI_loc', 'CI_scale', 'nodal', 'perigean']):
    #         if flag:
    #             if name == 'CI_loc':
    #                 bCI = float(raw_w[widx])
    #                 break
    #             widx += n
    # if x8[4] and km == 12 and len(ci_arr) >= 12:
    #     n_complete = (len(ci_arr) // 12) * 12
    #     ci_ann     = ci_arr[:n_complete].reshape(-1, 12).mean(axis=1)
    #     amp_mma_cm = 0.5 * 100 * abs(bCI) * (ci_ann.max() - ci_ann.min())
    # elif x8[4]:
    #     amp_mma_cm = 0.5 * 100 * abs(bCI) * (ci_arr.max() - ci_arr.min())
    # else:
    #     amp_mma_cm = 0.0

    lo_off, hi_off, _ = get_mma_band(output, yr0 + len(model_info['t']) - 1)
    amp_mma_cm = 0.5 * 100 * (lo_off + hi_off) if (lo_off + hi_off) > 0 else 0.0

    # Analytical amplitudes from compact w vector
    raw_w = output['w']
    bLT = bN1 = bN2 = bP1 = bP2 = 0.0
    widx = 4
    for flag, n_p, name in zip(x8, [2, 2, 2, 1, 1, 1, 2, 2],
                                ['ann', 'semi', 'tri', 'trend',
                                 'CI_loc', 'CI_scale', 'nodal', 'perigean']):
        if flag:
            if name == 'trend':    bLT = raw_w[widx]
            if name == 'nodal':    bN1, bN2 = raw_w[widx], raw_w[widx + 1]
            if name == 'perigean': bP1, bP2 = raw_w[widx], raw_w[widx + 1]
            widx += n_p
    amp_nodal_cm    = 1e2 * np.sqrt(bN1**2 + bN2**2)
    amp_perigean_cm = 1e2 * np.sqrt(bP1**2 + bP2**2)
    b0 = raw_w[1]
    t_start = float(model_info['t'][0])
    t_end   = float(model_info['t'][-1])
    amp_trend_cm = 1e2 * b0 * (np.exp(bLT * t_end) - np.exp(bLT * t_start)) if bLT != 0 else 0.0

    amplitude = {
        'RL_Trend':    amp_trend_cm,
        'RL_Nodal':    amp_nodal_cm,
        'RL_Perigean': amp_perigean_cm,
        'RL_CI':       amp_mma_cm,
        'RL_full':     0.5 * 100 * (df['RL_full'].max()        - df['RL_full'].min()),
    }
    return df, amplitude
