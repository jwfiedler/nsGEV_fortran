"""
stats.py — GEV return-value calculations, confidence intervals, and
           the parameter-expansion helper (adjust_w_for_plotting).
"""

import numpy as np
from pathlib import Path
from scipy.optimize import brentq


# ---------------------------------------------------------------------------
# Parameter expansion
# ---------------------------------------------------------------------------

def adjust_w_for_plotting(x, w, return_mapping=False):
    """
    Expand the compact parameter vector ``w`` into a fixed 18-element vector
    based on the active-component flags in ``x``.

    The 18-element layout is:
      [0-2]  b0, a0, xi          (always present)
      [3-4]  b1, b2              (annual seasonal, if x[0])
      [5-6]  b3, b4              (semi-annual, if x[1])
      [7-8]  b5, b6              (quarterly, 4 cycles/yr, if x[2])
      [9]    bLT                 (long-term trend, if x[3])
      [10]   bCI                 (covariate in location, if x[4])
      [11]   cCI                 (covariate in scale, if x[5])
      [12-13] bN1, bN2           (nodal cycle, if x[6])
      [14-15] bP1, bP2           (perigean cycle, if x[7])
      [16-17] a1, a2             (annual seasonal in scale, if x[8])

    Accepts either an 8-element ``x`` (older saved models, predating the
    scale-seasonal term) or a 9-element ``x`` -- the 8-element case is
    padded with a 0 for the new flag, so a1/a2 default to 0 (no seasonal
    scale), matching the historical behavior exactly.

    Extra location covariates (``run_sceua(..., CI_extra=...)``) put their
    coefficients after everything the chromosome controls; ``w`` is then
    longer than ``x`` implies, and those trailing entries become
    elements [18:] (bX1, bX2, ...). Without them the result has 18 elements,
    as before.
    """
    w = np.asarray(w)
    _x = np.array(x)
    if len(_x) < 9:
        _x = np.append(_x, np.zeros(9 - len(_x)))
    n_compact = 4 + sum(2 if i in (0, 1, 2, 6, 7, 8) else 1 for i in range(9) if _x[i] == 1)
    n_extra = len(w) - n_compact
    if n_extra < 0:
        raise ValueError(f"w has {len(w)} entries; x implies at least {n_compact}")
    w_s_plot = np.zeros(18 + n_extra)
    if return_mapping:
        original_indices = [None] * 18

    icromo = np.array(x)
    if len(icromo) < 9:
        icromo = np.append(icromo, np.zeros(9 - len(icromo)))

    w_s_plot[:3] = w[1:4]
    idx = 4

    if icromo[0] == 1:
        w_s_plot[3:5] = w[idx:idx + 2]; idx += 2
    if icromo[1] == 1:
        w_s_plot[5:7] = w[idx:idx + 2]; idx += 2
    if icromo[2] == 1:
        w_s_plot[7:9] = w[idx:idx + 2]; idx += 2
    if icromo[3] == 1:
        w_s_plot[9] = w[idx]; idx += 1
    if icromo[4] == 1:
        w_s_plot[10] = w[idx]; idx += 1
    if icromo[5] == 1:
        w_s_plot[11] = w[idx]; idx += 1
    if icromo[6] == 1:
        w_s_plot[12:14] = w[idx:idx + 2]; idx += 2
    if icromo[7] == 1:
        w_s_plot[14:16] = w[idx:idx + 2]; idx += 2
    if icromo[8] == 1:
        w_s_plot[16:18] = w[idx:idx + 2]; idx += 2
    w_s_plot[18:] = w[idx:]

    return w_s_plot


def covariate_series(modelInfo):
    """
    The covariate input for the return-level functions, from a modelInfo dict.

    Without extra covariates this is ``modelInfo['covariate']`` unchanged. With
    them (``modelInfo['covariateExtra']``: one list of n values per extra
    covariate, in the order of their coefficients) it is an (n, 1 + k) array,
    the main covariate first; missing values become NaN (treated as 0, as for
    the main covariate).
    """
    extra = modelInfo.get('covariateExtra')
    if extra is None or len(extra) == 0:
        return modelInfo['covariate']
    main = np.array([np.nan if v is None else v for v in np.ravel(modelInfo['covariate'])], dtype=float)
    X = np.atleast_2d(np.array([[np.nan if v is None else v for v in col] for col in np.atleast_2d(extra)], dtype=float))
    if X.shape[1] != len(main):
        raise ValueError(f"covariateExtra has series of length {X.shape[1]}; covariate has {len(main)}")
    return np.column_stack([main, X.T])


# ---------------------------------------------------------------------------
# GEV location model
# ---------------------------------------------------------------------------

def Quantilentime(x0, w, x, t00, t11, return_period, T, serieCV, km=12):
    """
    Root function whose zero gives the time-averaged GEV return level.

    (Python port of Menendez's MATLAB ``Quantilentime``.)

    Parameters
    ----------
    km : int
        Number of block maxima per year: 12 for monthly, 1 for yearly.
    """
    b0, a0, xi, b1, b2, b3, b4, b5, b6 = w[:9]
    bLT, bCI, aCI, bN1, bN2, bP1, bP2 = w[9:16]
    a1, a2 = (w[16], w[17]) if len(w) > 16 else (0.0, 0.0)
    bX = np.asarray(w[18:], dtype=float)

    # serieCV: shape (n,) for the single covariate, or (n, 1 + k) when the model
    # has k extra location covariates (column 0 = the covariate, 1.. = extras).
    serieCVx = None
    if getattr(serieCV, 'dtype', None) != 'O' and np.ndim(serieCV) == 2:
        serieCVx = np.asarray(serieCV, dtype=float)[:, 1:]
        serieCV = np.asarray(serieCV, dtype=float)[:, 0]
    if len(bX) and (serieCVx is None or serieCVx.shape[1] != len(bX)):
        raise ValueError(f"model has {len(bX)} extra covariates; serieCV must have shape (n, {1 + len(bX)})")

    if km == 1:
        # Yearly (block) maxima: one block per year, fit with mu evaluated at
        # the block's own time t_k and its own covariate value. Evaluate the
        # block the same way here, rather than integrating over [t00, t11) and
        # linearly interpolating the covariate between neighbouring blocks --
        # that blended block k with block k+1 (e.g. one El Nino split across
        # two labels). Blocks missing from T take the nearest block's covariate.
        dt = 1.0
        ti = np.array([float(t00)])
        k_near = int(np.argmin(np.abs(np.asarray(T, dtype=float) - t00)))
        if serieCV.dtype == 'O':
            serieCV2 = np.zeros(1)
        else:
            serieCV2 = np.array([serieCV[k_near]], dtype=float)
        if len(bX):
            serieCVx2 = serieCVx[k_near:k_near + 1, :]
    else:
        dt = 0.001
        ti = np.arange(t00, t11 + dt, dt)

        if serieCV.dtype == 'O':
            serieCV2 = np.zeros(len(ti))
        else:
            serieCV2 = np.interp(ti, T, serieCV)
        if len(bX):
            serieCVx2 = np.column_stack([np.interp(ti, T, serieCVx[:, j]) for j in range(len(bX))])
    serieCV2[np.isnan(serieCV2)] = 0
    extra_mu = 0.0
    if len(bX):
        serieCVx2 = np.where(np.isnan(serieCVx2), 0.0, serieCVx2)
        extra_mu = serieCVx2 @ bX

    mut = (b0 * np.exp(bLT * ti)
           + b1 * np.cos(2 * np.pi * ti) + b2 * np.sin(2 * np.pi * ti)
           + b3 * np.cos(4 * np.pi * ti) + b4 * np.sin(4 * np.pi * ti)
           + b5 * np.cos(8 * np.pi * ti) + b6 * np.sin(8 * np.pi * ti)
           + bN1 * np.cos((2 * np.pi / 18.61) * ti) + bN2 * np.sin((2 * np.pi / 18.61) * ti)
           + bP1 * np.cos((2 * np.pi / 4.425) * ti) + bP2 * np.sin((2 * np.pi / 4.425) * ti)
           + bCI * serieCV2
           + extra_mu)
    psi = (a0 + a1 * np.cos(2 * np.pi * ti) + a2 * np.sin(2 * np.pi * ti)
           + aCI * serieCV2)
    xit = xi

    h = np.maximum(1 + xit * (x0 - mut) / psi, 0.0001) ** (-1 / xit)
    factor = np.sum(h)
    prob = np.exp(-1 / return_period)
    return -prob + np.exp(-km * factor * dt)


# ---------------------------------------------------------------------------
# Confidence interval propagation
# ---------------------------------------------------------------------------

def derivative_first_order(k, w, x, t00, t11, return_period, T, covariate, km=12):
    h = 0.0001
    x0_initial = w[1]

    def _brentq_bracketed(fn, x0):
        for half in [2, 5, 10, 20, 50, 100]:
            fa = fn(x0 - half)
            fb = fn(x0 + half)
            if fa * fb < 0:
                return brentq(fn, x0 - half, x0 + half)
        raise ValueError("brentq bracket failed in derivative_first_order")

    wbest = adjust_w_for_plotting(x, w)
    baseline_value = _brentq_bracketed(
        lambda x0: Quantilentime(x0, wbest, x, t00, t11, return_period, T, covariate, km),
        x0_initial
    )

    perturbed_w = np.copy(w)
    perturbed_w[k] += h
    wbest_perturbed = adjust_w_for_plotting(x, perturbed_w)
    perturbed_value = _brentq_bracketed(
        lambda x0: Quantilentime(x0, wbest_perturbed, x, t00, t11, return_period, T, covariate, km),
        x0_initial
    )

    return (perturbed_value - baseline_value) / h


def calculate_std(w, x, t00, t11, T, serieCV, mio, r, km=12):
    """
    Propagate parameter uncertainty to return-level uncertainty via a
    first-order Taylor expansion.

    ``mio`` is the inverse Hessian (covariance matrix of MLE estimates).
    Use it directly as the covariance — do NOT invert it.
    """
    # mio is the inverse Hessian (covariance matrix); use it directly
    mio = np.array(mio)
    if np.linalg.det(mio) == 0:
        cov_params = np.eye(len(mio))
    else:
        cov_params = mio  # mio IS the covariance matrix (= inv(Hessian))

    n = len(w)
    Zp1 = np.array([derivative_first_order(i, w, x, t00, t11, r, T, serieCV, km)
                    for i in range(n)])

    J = adjust_w_for_plotting(x, Zp1)
    wbest = adjust_w_for_plotting(x, w)
    J = J[wbest != 0]

    if len(J) != cov_params.shape[0]:
        print(f"Warning: Jacobian size ({len(J)}) ≠ covariance matrix size "
              f"({cov_params.shape[0]}). Using diagonal approximation.")
        return 0.01

    cov_solution = J @ cov_params @ J.T
    return float(np.sqrt(cov_solution))


# ---------------------------------------------------------------------------
# Time-dependent return values
# ---------------------------------------------------------------------------

def _year_edges(T, km, block_start_month=1):
    """Integration edges for the return-level time axis, and the label of each interval.

    Returns (edges, labels), both in years since year0; the last entry of each has no level.

    Monthly maxima (fractional T): one interval per year spanned. With
    block_start_month=1 these are calendar years; otherwise each year runs from
    block_start_month to the month before (e.g. 5: May-April, the met year) and is
    labeled by the year it ends in, the same convention as the yearly blocks.
    Yearly maxima (km == 1): T holds whole-number block labels, so
    ceil(T[-1]) == T[-1] and the calendar-year rule would leave the final block
    without an interval -- give every block from the first to the last its own.
    """
    if km == 1:
        edges = np.arange(np.floor(T[0]), np.floor(T[-1]) + 2)
        return edges, edges
    offset = (int(block_start_month) - 1) / 12
    edges = np.arange(np.floor(T[0] - offset), np.ceil(T[-1] - offset) + 1) + offset
    labels = edges - offset + (1 if offset else 0)
    return edges, labels


def getTimeDependentReturnValue(T0, serieCV, w, x, ReturnPeriod, mio, errorCalculation=True, km=12,
                                block_start_month=1):
    """
    Parameters
    ----------
    km : int
        Maxima per year: 12 for monthly data, 1 for yearly data.
    block_start_month : int
        Monthly data only: first month of each year the hazard is integrated over
        (1: calendar year; 5: May-April met year). Each year is labeled by the
        year it ends in. Ignored for yearly data, whose blocks are already set.

    Returns
    -------
    years : array of year labels (years since year0); the last entry has no level
    YR, upper_confidence, lower_confidence : arrays (n_return_periods, n_years)
    """
    T = np.array(T0)
    serieCV = np.array(serieCV)
    mio = np.asarray(mio, dtype=float) if mio is not None else None   # best_params.json stores it as a list
    edges, years = _year_edges(T, km, block_start_month)
    wbest = adjust_w_for_plotting(x, w)

    n_rp = len(ReturnPeriod)
    n_yr = len(years) - 1
    YR = np.zeros((n_rp, n_yr))
    ic_sqrt = np.zeros((n_rp, n_yr))
    upper_confidence = np.zeros((n_rp, n_yr))
    lower_confidence = np.zeros((n_rp, n_yr))

    if np.isnan(w[1]):
        print('Return value is nan, skipping calculation')
        return years, YR, upper_confidence, lower_confidence

    # Only compute CIs if we have a real covariance matrix (not the identity fallback).
    # Identity mio means the Hessian was never computed; using it would give wildly
    # incorrect CIs because parameter sensitivities (Jacobians) have very different scales.
    has_valid_mio = (
        errorCalculation and
        mio is not None and
        mio.ndim == 2 and
        not np.allclose(mio, np.eye(len(mio))) and
        not np.all(mio == 0)
    )

    for idx, r in enumerate(ReturnPeriod):
        x0 = w[1]
        for i in range(n_yr):
            t00, t11 = edges[i], edges[i + 1]
            # Try progressively wider brackets if the default [x0±2] doesn't straddle a root
            _bracketed = False
            for _half in [2, 5, 10, 20]:
                _fa = Quantilentime(x0 - _half, wbest, x, t00, t11, r, T, serieCV, km)
                _fb = Quantilentime(x0 + _half, wbest, x, t00, t11, r, T, serieCV, km)
                if _fa * _fb < 0:
                    YR[idx, i] = brentq(Quantilentime, x0 - _half, x0 + _half,
                                        args=(wbest, x, t00, t11, r, T, serieCV, km))
                    _bracketed = True
                    break
            if not _bracketed:
                print(f"Warning: brentq bracket failed at year {i}, RP={r}. Using NaN.")
                YR[idx, i] = np.nan
            x0 = YR[idx, i] if not np.isnan(YR[idx, i]) else w[1]
            if has_valid_mio:
                try:
                    ic_sqrt[idx, i] = calculate_std(w, x, t00, t11, T, serieCV, mio, r, km)
                except (ValueError, np.linalg.LinAlgError) as e:
                    print(f"Warning: CI calculation failed: {e}")
                    ic_sqrt[idx, i] = 0
            upper_confidence[idx, i] = YR[idx, i] + 1.96 * ic_sqrt[idx, i]
            lower_confidence[idx, i] = YR[idx, i] - 1.96 * ic_sqrt[idx, i]

    return years, YR, upper_confidence, lower_confidence


def getTimeDependentReturnValueTidal(T0, serieCV, w, x, ReturnPeriod, mio,
                                     errorCalculation=True, tidecomp='Both', km=12, block_start_month=1):
    T = np.array(T0)
    serieCV = np.array(serieCV)
    mio = np.asarray(mio, dtype=float) if mio is not None else None   # best_params.json stores it as a list
    edges, years = _year_edges(T, km, block_start_month)
    wbest = adjust_w_for_plotting(x, w)

    if tidecomp == 'Nodal':
        wbest[14:16] = 0
    elif tidecomp == 'Perigean':
        wbest[12:14] = 0

    n_rp = len(ReturnPeriod)
    n_yr = len(years) - 1
    YR = np.zeros((n_rp, n_yr))
    ic_sqrt = np.zeros((n_rp, n_yr))
    upper_confidence = np.zeros((n_rp, n_yr))
    lower_confidence = np.zeros((n_rp, n_yr))

    if np.isnan(w[1]):
        print('Return value is nan, skipping calculation')
        return years, YR, upper_confidence, lower_confidence

    for idx, r in enumerate(ReturnPeriod):
        x0 = w[1]
        for i in range(n_yr):
            t00, t11 = edges[i], edges[i + 1]
            _bracketed = False
            for _half in [2, 5, 10, 20]:
                _fa = Quantilentime(x0 - _half, wbest, x, t00, t11, r, T, serieCV, km)
                _fb = Quantilentime(x0 + _half, wbest, x, t00, t11, r, T, serieCV, km)
                if _fa * _fb < 0:
                    YR[idx, i] = brentq(Quantilentime, x0 - _half, x0 + _half,
                                        args=(wbest, x, t00, t11, r, T, serieCV, km))
                    _bracketed = True
                    break
            if not _bracketed:
                print(f"Warning: brentq bracket failed at year {i}, RP={r}. Using NaN.")
                YR[idx, i] = np.nan
            x0 = YR[idx, i] if not np.isnan(YR[idx, i]) else w[1]
            if errorCalculation:
                try:
                    ic_sqrt[idx, i] = calculate_std(w, x, t00, t11, T, serieCV, mio, r, km)
                except (ValueError, np.linalg.LinAlgError) as e:
                    print(f"Warning: CI calculation failed: {e}")
                    ic_sqrt[idx, i] = 0.01
            else:
                ic_sqrt[idx, i] = 0.01
            upper_confidence[idx, i] = YR[idx, i] + 1.96 * ic_sqrt[idx, i]
            lower_confidence[idx, i] = YR[idx, i] - 1.96 * ic_sqrt[idx, i]

    return years, YR, upper_confidence, lower_confidence


def getTimeDependentReturnValueSeasonal(T0, serieCV, w, x, ReturnPeriod, km=12):
    T = np.arange(0, 1, 0.01)
    serieCV = np.zeros_like(serieCV)
    years = np.arange(0, 1, 0.001)
    wbest = adjust_w_for_plotting(x, w)
    YR = np.zeros((len(ReturnPeriod), len(years) - 1))

    if np.isnan(w[1]):
        print('Return value is nan, skipping calculation')
        return years, YR

    for idx, r in enumerate(ReturnPeriod):
        x0 = w[1]
        for i in range(len(years) - 1):
            t00, t11 = years[i], years[i + 1]
            YR[idx, i] = brentq(Quantilentime, x0 - 1, x0 + 1,
                                 args=(wbest, x, t00, t11, r, T, serieCV, km))
            x0 = YR[idx, i]

    return years, YR


# ---------------------------------------------------------------------------
# NetCDF output
# ---------------------------------------------------------------------------

import pandas as pd
import xarray as xr


def save_model_to_netcdf(x, w, mio, modelName, savepath, modelInfo):
    """Compute time-dependent return levels and save them to a NetCDF file."""
    x = np.array(x)
    w = np.array(w)
    mio = np.array(mio)
    ReturnPeriod = modelInfo['ReturnPeriod']
    km = modelInfo.get('km', 12)  # 12 for monthly maxima, 1 for yearly maxima
    # monthly models: the year each level is integrated over (1: calendar; 5: May-April met year)
    block_start_month = int(modelInfo.get('block_start_month') or 1) if km != 1 else 1
    has_valid_mio = (
        mio is not None
        and mio.ndim == 2
        and np.linalg.det(mio) != 0
        and not np.allclose(mio, np.eye(len(mio)))   # reject identity-matrix fallback
        and not np.all(mio == 0)
    )
    error_calculation = modelInfo.get('error_calculation', True) and has_valid_mio
    years, RL, RL_high, RL_low = getTimeDependentReturnValue(
        modelInfo['t'], covariate_series(modelInfo), w, x, ReturnPeriod, mio,
        errorCalculation=True, km=km, block_start_month=block_start_month
    )

    cols = years[:-1] + modelInfo['year0']
    df      = pd.DataFrame(RL,      index=ReturnPeriod, columns=cols)
    df_low  = pd.DataFrame(RL_low,  index=ReturnPeriod, columns=cols)
    df_high = pd.DataFrame(RL_high, index=ReturnPeriod, columns=cols)
    for d in (df, df_low, df_high):
        d.index.name = 'ReturnPeriod'
        d.columns.name = 'Year'

    ds = xr.Dataset({
        'ReturnLevel': (['ReturnPeriod', 'Year'], df),
        'RL_low':      (['ReturnPeriod', 'Year'], df_low),
        'RL_high':     (['ReturnPeriod', 'Year'], df_high),
    })

    ds.attrs['description'] = (
        'Time-dependent return values for the nonstationary GEV model. '
        'x encodes active components: [seasonal(3), trend, bCI, cCI, nodal, perigean, scale_seasonal].'
    )
    ds.attrs['station_name'] = modelInfo['station_name']
    ds.attrs['datum'] = 'STND'
    ds.attrs['model_parameters'] = adjust_w_for_plotting(x, w)
    ds.attrs['station_id'] = modelInfo.get('stationID', modelInfo.get('recordID', ''))
    ds.attrs['units'] = 'm'
    ds.attrs['model'] = modelName
    ds.attrs['block_start_month'] = block_start_month
    ds.attrs['x'] = x.tolist()
    if 'covariateName' in modelInfo:
        ds.attrs['covariateName'] = modelInfo['covariateName']
        ds.attrs['covariateLag'] = modelInfo.get('lag', 0)
    ds.attrs['standard_error'] = (
        np.sqrt(mio.diagonal()).tolist()  # mio IS the covariance matrix; diagonal = variances
        if np.linalg.det(mio) != 0
        else np.full(len(w), np.nan).tolist()
    )
    ds.attrs['covariate'] = modelInfo['covariateName']
    if modelInfo.get('covariateExtra'):
        k = len(np.atleast_2d(modelInfo['covariateExtra']))
        names = list(modelInfo.get('covariateExtraNames') or [f'X{j + 1}' for j in range(k)])
        ds.attrs['covariateExtraNames'] = ','.join(map(str, names))
        ds.attrs['covariateExtraLags'] = [int(v) for v in (modelInfo.get('covariateExtraLags') or [0] * k)]

    ds = ds.assign_coords(Year=cols, ReturnPeriod=ReturnPeriod)
    savepath = Path(savepath)
    if savepath.exists():
        savepath.unlink()
    ds.to_netcdf(savepath)
    print('Model saved to netcdf file at: ', savepath)
    return ds
