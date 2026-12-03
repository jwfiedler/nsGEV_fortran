import os
import json
import numpy as np
import pandas as pd
import xarray as xr
from pathlib import Path
from scipy.stats import chi2
from scipy.optimize import brentq
import matplotlib.pyplot as plt
import subprocess
import warnings

from .io import get_monthly_max_time_series, get_yearly_max_time_series
from .correlation import get_covariate, get_covariate_MMA, calculate_p_value, _locked_read
from .core import _CHROM_PARAM_SEQUENCE as _PARAM_SEQUENCE
from .stats import save_model_to_netcdf
from .optimization import fitness, stepwise, remove_files, improve_convergence_limits


class _NumpyEncoder(json.JSONEncoder):
    """JSON encoder that handles numpy scalar/array types and pandas Series."""
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        try:
            import pandas as pd
            if isinstance(obj, pd.Series):
                return obj.tolist()
        except ImportError:
            pass
        return super().default(obj)



def load_mio_from_dict(data_dict, n_params):
    """
    Safely load mio (model information/covariance matrix) from a dictionary.
    
    Args:
        data_dict: Dictionary containing 'mio' key
        n_params: Expected number of parameters (for fallback)
        
    Returns:
        mio as a 2D numpy array
    """
    mio = np.array(data_dict['mio'])
    
    # Ensure mio is at least 2D for det() calculation
    if mio.ndim == 1:
        # If mio is 1D, it might have been flattened - try to reshape it
        # or fall back to identity matrix
        if len(mio) == n_params * n_params:
            mio = mio.reshape(n_params, n_params)
        else:
            print(f"Warning: mio has unexpected shape ({mio.shape}). Using identity matrix fallback.")
            mio = np.eye(n_params)
    
    return mio


def prep_model_input_data(rsl_xr, recordID, dirs, config, CIname=None, runWithoutModel=False, timescale='monthly'):
    """
    Prepare input data for GEV model fitting.

    Parameters
    ----------
    CIname : str or None
        Climate index name. If None, reads from config['COVARIATE'] (unwrapping
        lists automatically). Pass 'None' (string) or leave as None to skip.
    timescale : str
        ``'monthly'`` (default) — fit monthly block maxima.
        ``'yearly'``            — fit annual block maxima.
    """
    # Resolve CIname from config if not explicitly provided
    if CIname is None:
        raw = config.get('COVARIATE', 'None')
        CIname = raw[0] if isinstance(raw, list) else raw

    CI_dir = dirs['CI_dir']
    run_dir = dirs['run_dir']

    period = 'Y' if timescale == 'yearly' else 'M'

    if timescale == 'yearly':
        mm, STNDtoMHHW, station_name, year0 = get_yearly_max_time_series(recordID, rsl_xr, config)
        print(f"   Using YEARLY maxima ({len(mm)} observations)")
    else:
        mm, STNDtoMHHW, station_name, year0 = get_monthly_max_time_series(recordID, rsl_xr, config)
        print(f"   Using MONTHLY maxima ({len(mm)} observations)")

    mm['t'].to_csv(run_dir / 'T.txt', header=False, index=False)
    mm['monthly_max'].to_csv(run_dir / 'Y.txt', header=False, index=False)

    ci_lag = 0
    mm = mm.copy()
    mm.attrs['mma_trimmed'] = False
    if CIname != 'None' and CIname != None and CIname != 'O' and not CIname.startswith('MMA'):
        _monthly_ci_dir = config.get('MONTHLY_CI_DIR') if timescale == 'yearly' else None
        _covariate_names = config['COVARIATE'] if isinstance(config['COVARIATE'], list) else [config['COVARIATE']]
        _ci_values, ci_lag = get_covariate(mm['t_monthly_max'], CI_dir, CIname, recordID, period=period,
                                           monthly_ci_dir=_monthly_ci_dir, covariate_names=_covariate_names,
                                           block_start_month=config.get('BLOCK_START_MONTH', 10))
        mm['CI'] = _ci_values
        mm['CI'].to_csv(run_dir / 'CI.txt', header=False, index=False)
    else:
        mm['CI'] = np.zeros(len(mm))

    if isinstance(CIname, str) and CIname != 'None' and CIname.startswith('MMA'):
        if timescale == 'yearly':
            _mma_sampling = config.get('MMA_SAMPLING', 'instant')
            if _mma_sampling == 'yearly-avg':
                from .blocks import DEFAULT_BLOCK_START_MONTH, _MONTH_ABBR
                _bsm = config.get('BLOCK_START_MONTH', DEFAULT_BLOCK_START_MONTH)
                _bsm_name = _MONTH_ABBR[(_bsm - 1) % 12].title()
                print(f"   NOTE: MMA covariate averaged over the yearly block starting in {_bsm_name} containing each annual extreme.")
            else:
                print(f"   NOTE: MMA covariate sampled at the month of each annual extreme (instantaneous).")
        # Check if CI.txt already exists and runWithoutModel is True to avoid recalculating MMA
        ci_file = run_dir / 'CI.txt'

        # Check if file exists and has valid (non-zero) content
        skip_calculation = False
        if ci_file.exists() and runWithoutModel:
            try:
                existing_data = pd.read_csv(ci_file, header=None, names=['CI'])['CI']
                # Only skip if file has non-zero values (not just zeros from base model run)
                if len(existing_data) > 0 and not (existing_data == 0).all():
                    print(f"   Skipping MMA calculation - using existing CI.txt file with valid data")
                    mm['CI'] = existing_data
                    skip_calculation = True
                else:
                    print(f"   Found CI.txt but it contains only zeros - recalculating MMA...")
            except Exception as e:
                print(f"   Error reading existing CI.txt: {e} - recalculating MMA...")

        if not skip_calculation:
            print(f"   Calculating MMA covariate data...")
            mm['CI'], mm['sigma_MMA'], mma_valid_mask = get_covariate_MMA(
                mm['t_monthly_max'], CI_dir, config, recordID,
                timescale=timescale,
                mma_sampling=config.get('MMA_SAMPLING', 'instant'))

            if not mma_valid_mask.all():
                n_dropped = int((~mma_valid_mask).sum())
                print(f"   NOTE: {n_dropped} of {len(mm)} months have no real MMA coverage "
                      f"(outside the hourly record's range) and would otherwise be backfilled. "
                      f"Trimming to the {int(mma_valid_mask.sum())} months with real coverage "
                      f"so the covariate model isn't fit against fabricated data.")
                mm = mm[mma_valid_mask].reset_index(drop=True)
                mm.attrs['mma_trimmed'] = True
                mm.attrs['mma_trimmed_n'] = n_dropped
                mm['t'].to_csv(run_dir / 'T.txt', header=False, index=False)
                mm['monthly_max'].to_csv(run_dir / 'Y.txt', header=False, index=False)

            mm['CI'].to_csv(run_dir / 'CI.txt', header=False, index=False)

    print('Data prepared for model input in ', run_dir)
    return STNDtoMHHW, station_name, year0, mm, ci_lag

def assess_std_error(mio):
    """
    Calculate standard errors from the covariance matrix (mio).
    Note: mio is now stored as the inverse of the Hessian (covariance matrix),
    so we don't need to invert it again.
    """
    if np.linalg.det(mio) != 0:
        # mio is already the covariance matrix, just take sqrt of diagonal
        if np.all(np.diag(mio) > 0):
            standard_error = np.sqrt(np.diag(mio))
        else:
            standard_error = np.zeros_like(np.diag(mio))
            standard_error[np.diag(mio) > 0] = np.sqrt(np.diag(mio)[np.diag(mio) > 0])             
    else:
        print('Determinant of MIO is zero. Cannot compute standard error.')
        standard_error = np.zeros_like(np.diag(mio))
    return standard_error

def check_parameter_limits(w, limits):
    """
    Check if any parameters in w are at the limits specified in the limits dictionary.
    
    Args:
        w: Array of parameter values (first element is log-likelihood, rest are parameters)
        limits: Dictionary of parameter limits, e.g. {'b0': [lower, upper], 'a0': [lower, upper], ...}
    Raises:
        ValueError if any parameter is at its limit

    """
    for j, param_name in enumerate(['b0', 'a0', 'g0', 'b1', 'b2', 'b3', 'b4', 'b5', 'b6',
                                   'bLT', 'bCI', 'cCI', 'bN1', 'bN2', 'bP1', 'bP2', 'a1', 'a2'][:len(w)-1]):
        if param_name in limits:
            limits_for_param = limits[param_name]
            if abs(w[j+1] - limits_for_param[0]) < 1e-6 or abs(w[j+1] - limits_for_param[1]) < 1e-6:
                warnings.warn(f'Parameter #{j} ({param_name}) is at the limit: {w[j+1]:.5f} (limits: {limits_for_param[0]:.4f}, {limits_for_param[1]:.4f})')            # print(f'DEBUG: Parameter #{j} ({param_name}) is within limits: {w[j+1]:.5f} (limits: {limits_for_param[0]:.4f}, {limits_for_param[1]:.4f})')

def ensure_cromo_flags(x):
    x = np.asarray(x, dtype=int).copy()
    if x.size == 9:
        return x
    if x.size < 9: #<--Pad with zeros to ensure it has 9 components (to include all components for the model, even if some are inactive)
        x2 = np.zeros(9, dtype=int)
        x2[:x.size] = x
        return x2
    raise ValueError(f"Expected x of length 9 (or shorter), got {x.size}")


def load_model_json(path):
    """
    Load model results from JSON.

    Returns
    -------
    w : ndarray
        Parameter vector (including log-likelihood at index 0)
    x : ndarray
        Model flag vector
    mio : ndarray
        Inverse Hessian matrix (shape = n_params x n_params)
    se : ndarray
        Standard errors (length = n_params)
    """

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")

    with open(path, "r") as f:
        data = json.load(f)

    # ---- Required fields ----
    if "w" not in data or "x" not in data:
        raise KeyError(f"Missing required keys in {path}")

    w = np.asarray(data["w"], dtype=float)
    x = np.asarray(data["x"], dtype=int)

    n_params = len(w) - 1  # exclude LL

    # ---- Load mio ----
    raw_mio = data.get("mio", None)

    if raw_mio is None:
        # No Hessian info → fallback identity
        mio = np.eye(n_params)
    else:
        mio = np.asarray(raw_mio, dtype=float)

        # If flattened, reshape
        if mio.ndim == 1:
            if mio.size == n_params ** 2:
                mio = mio.reshape((n_params, n_params))
            else:
                print(f"WARNING: mio size mismatch in {path}, using identity.")
                mio = np.eye(n_params)

        # Final shape check
        if mio.shape != (n_params, n_params):
            print(f"WARNING: mio shape mismatch in {path}, using identity.")
            mio = np.eye(n_params)

    # ---- Load standard error ----
    se = data.get("standard_error", None)

    if se is None:
        se = np.zeros(n_params)
    else:
        se = np.asarray(se, dtype=float)

        # Fix wrong length
        if len(se) != n_params:
            print(f"WARNING: standard_error length mismatch in {path}")
            se = np.zeros(n_params)

    return w, x, mio, se   

def save_model_json(path, w, x, mio, se):
    """
    Save model results to JSON.
    """

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    w = np.asarray(w, dtype=float)
    x = np.asarray(x, dtype=int)
    mio = np.asarray(mio, dtype=float)
    se = np.asarray(se, dtype=float)

    data = {
        "w": w.tolist(),
        "x": x.tolist(),
        "mio": mio.tolist(),
        "standard_error": se.tolist(),
    }

    with open(path, "w") as f:
        json.dump(data, f, indent=2, cls=_NumpyEncoder)


def run_fitness(x, dirs, nproc, limits=None, calculate_uncertainty=True, hessian_only=False, initial_params=None):
    """
    Run fitness function with optional uncertainty calculation.
    
    Args:
        x: Model parameter flags
        dirs: Directory paths
        nproc: Number of processes
        limits: Parameter limits dictionary
        calculate_uncertainty: If False, skip expensive uncertainty calculation (default: True)
        hessian_only: If True, only calculate Hessian at initial_params without optimization (default: False)
        initial_params: Parameter values to use when hessian_only=True
    """
    remove_files(dirs)

    x = ensure_cromo_flags(x)

    # Treat empty dict same as None so sceua_optimization uses its built-in defaults
    if not limits:
        limits = None

    bestf, n, mio, standard_error = fitness(x, dirs, nproc, limits=limits, calculate_uncertainty=calculate_uncertainty,
            hessian_only=hessian_only, initial_params=initial_params)
    
    # Load best parameters from file (fitness() writes them)
    w = np.loadtxt(Path(dirs['run_dir']) / 'best.txt', dtype=float)
    
    # Ensure mio is never None (use identity matrix as placeholder)
    if mio is None:
        n_params = len(w) - 1  # Exclude log-likelihood
        mio = np.eye(n_params)
    
    # If standard_error wasn't calculated by fitness(), calculate it now
    if standard_error is None:
        if calculate_uncertainty and mio is not None:
            standard_error = assess_std_error(mio)
        else:
            # Return placeholder values when Hessian not computed
            standard_error = np.zeros(len(w) - 1)  # Exclude log-likelihood
    
    return w, mio, standard_error

## Seasonal model
def run_seasonal_model(ridString, dirs, runWithoutModel=False, modelType='GEV_SeasonalMu', nproc=1, limits=None, timescale='monthly'):
    print("\nRunning seasonal model selection...")
    model_output_dir = Path(dirs['model_output_dir'])
    run_dir = Path(dirs['run_dir'])

    if timescale == 'yearly':
        # Seasonal components (annual/semi-annual cycles) are undefined for yearly maxima
        # because t increments by 1.0 per observation making cos(2π*t) constant.
        print("  Yearly timescale: skipping seasonal component selection (forcing x_s=[0,0,0]).")
        x_s = np.array([0, 0, 0])
        if os.path.exists(model_output_dir / ridString / 'seasonal_params.json'):
            print("Loading existing seasonal model from disk...")
            w_s, _, mio, standard_error = load_model_json(model_output_dir / ridString / 'seasonal_params.json')
        else:
            x_s_full = ensure_cromo_flags(x_s)
            w_s, mio, standard_error = run_fitness(x_s_full, dirs, nproc, limits=limits, calculate_uncertainty=True)
            check_parameter_limits(w_s, limits)
            savepath = model_output_dir / ridString / 'seasonal_params.json'
            save_model_json(savepath, w_s, x_s, mio, standard_error)
        return x_s, w_s  # always [0,0,0] regardless of cache

    # Initial chromosome setup
    x_0 = np.array([0, 0, 0])

    if os.path.exists(model_output_dir / ridString / 'seasonal_params.json'):
        print("Loading existing seasonal model from disk...")
        w_s, x_s, mio, standard_error = load_model_json(model_output_dir / ridString / 'seasonal_params.json')
    else:
        # Use stepwise selection to determine which seasonal components to include
        print("Running stepwise seasonal model selection...")
        stepwise_nproc = nproc
        print(f"Using {stepwise_nproc} processes for stepwise selection")
        x_s, f = stepwise(x_0, dirs, modelType, stepwise_nproc, limits=limits)
        print(f"Stepwise selection complete. Final model: x_s = {x_s[-1]}")
        print(f"Selection history: x = {[x.tolist() for x in x_s]}")
        print(f"Fitness history: f = {f.tolist()}")
        w_s, mio, standard_error = run_fitness(x_s[-1], dirs, nproc, limits=limits, calculate_uncertainty=True)
        print("w_s is:", np.array2string(w_s, formatter={'float_kind': lambda x: f"{x:.2E}"}))
        x_s = x_s[-1]

    check_parameter_limits(w_s, limits)

    savepath = model_output_dir / ridString / 'seasonal_params.json'
    save_model_json(savepath, w_s, x_s, mio, standard_error)

    return x_s, w_s

## Seasonal cycle in scale
def run_seasonal_scale_model(x_s, w_s, ridString, dirs, modelInfo, runWithoutModel=False, modelType='GEV_Sscale', nproc=1, limits=None, timescale='monthly', skip=False):
    """
    Test whether an annual seasonal cycle in the scale parameter (psi = a0 +
    a1*cos(2*pi*t) + a2*sin(2*pi*t) + ...) improves the fit over the
    location-seasonal-only baseline, via LRT.

    Positioned right after run_seasonal_model and before every other stage
    (trend, nodal, perigean, covariate) so that later stages' comparisons
    are made against a baseline that already accounts for scale's seasonal
    structure, mirroring how location's own seasonality is settled first --
    added because monthly-maxima residuals showed ~2-2.5x higher standard
    deviation in winter vs. summer months at multiple stations (a real,
    physically-expected winter-storm-season signal), which the scale
    parameter previously had no way to represent (psi was a bare constant
    plus an optional covariate term).

    x_s is location's 3-element seasonal chromosome (unchanged, always
    exactly [b1/b2, b3/b4, b5/b6] flags) -- this function does NOT fold the
    scale-seasonal decision into x_s, since every downstream builder
    (run_long_term_trend_model, run_nodal_model, etc.) concatenates fixed
    suffixes onto x_s and assumes it stays 3 elements. Instead this returns
    has_seasonal_scale (bool) and the model's own x/w (9-element chromosome,
    single-purpose for this test) so the caller can carry the decision
    forward as a fixed-bounds override, the same pattern already used for
    _fix_nodal/_fix_trend/fixed_tidal_params -- see run_CI_models' handling
    of fixed_tidal for a1/a2 handled the same way.

    Skipped entirely for yearly timescale: yearly has one block maximum per
    year, so there's no within-year seasonal structure in variance to model
    (same reasoning run_seasonal_model already uses to skip location
    seasonality at yearly resolution).
    """
    print("\nRunning seasonal-in-scale model selection...")
    model_output_dir = Path(dirs['model_output_dir'])
    run_dir = Path(dirs['run_dir'])

    if timescale == 'yearly':
        print("  Yearly timescale: skipping seasonal-in-scale selection (no within-year variance to model).")
        return False, None, None

    if skip:
        print("  SKIP_SEASONAL_SCALE=True: skipping seasonal-in-scale selection.")
        return False, None, None

    x_ss = np.concatenate((x_s, [0, 0, 0, 0, 0, 1]))  # [seasonal(3), trend, bCI, cCI, nodal, perigean, scale-seasonal]

    _cache = model_output_dir / ridString / 'seasonal_scale_params.json'
    if _cache.exists():
        print("Loading existing seasonal-scale model from disk...")
        w_ss, x_ss, mio, standard_error = load_model_json(_cache)
    else:
        w_ss, mio, standard_error = run_fitness(x_ss, dirs, nproc, limits=limits, calculate_uncertainty=True)
        check_parameter_limits(w_ss, limits)
        savepath = model_output_dir / ridString / 'seasonal_scale_params.json'
        save_model_json(savepath, w_ss, x_ss, mio, standard_error)

    diffe = w_ss[0] - w_s[0]  # complex (seasonal-scale) minus simple (seasonal-only), both LL
    p = len(w_ss) - len(w_s)
    if diffe > 0:
        pvalue = 1 - chi2.cdf(2 * diffe, p)
    else:
        pvalue = 1.0

    if pvalue < 0.05:
        has_seasonal_scale = True
        print(f'Adding seasonal cycle in scale is significant at the 95% level! p-value: {pvalue:.2f}')
    else:
        has_seasonal_scale = False
        print(f'Adding seasonal cycle in scale is not significant at the 95% level! p-value: {pvalue:.2f}')

    return has_seasonal_scale, x_ss, w_ss


## Long-term trend model
def run_long_term_trend_model(x_s, w_s, ridString, dirs, modelInfo, runWithoutModel=False, modelType='GEV_S_T', nproc=1, limits=None, fixed_trend_params=None, fixed_seasonal_scale=None):
    print("\nRunning long-term trend model selection...")
    _ss_flag = 1 if (fixed_seasonal_scale is not None and fixed_seasonal_scale[0]) else 0
    x_T = np.concatenate((x_s, [1, 0, 0, 0, 0, _ss_flag]))  # [seasonal(3), trend(1), covariate(2), nodal, perigean, scale-seasonal]

    model_output_dir = Path(dirs['model_output_dir'])
    run_dir = Path(dirs['run_dir'])

    # Pin a1/a2 to the value/suppression decided by run_seasonal_scale_model,
    # same pattern as fixed_trend_params/fixed_tidal_params pinning bLT/nodal/
    # perigean once decided -- every later stage's LRT comparison should be
    # made against a baseline with scale-seasonality already settled, not
    # re-litigate it at every step. When scale-seasonality WAS selected, the
    # LRT baseline (w_s) must also be swapped for w_ss_fit (which already
    # includes a1/a2): otherwise the trend-vs-baseline degrees-of-freedom
    # count would include a1/a2 as if they were newly being tested here too,
    # inflating p and biasing the LRT p-value.
    if fixed_seasonal_scale is not None:
        has_ss, x_ss_fit, w_ss_fit = fixed_seasonal_scale
        limits = dict(limits) if limits else {}
        _eps = 0.003
        if has_ss:
            _a1, _a2 = w_ss_fit[-2], w_ss_fit[-1]
            limits['a1'] = [_a1 - _eps, _a1 + _eps]
            limits['a2'] = [_a2 - _eps, _a2 + _eps]
            w_s = w_ss_fit
        else:
            limits['a1'] = [-_eps, _eps]
            limits['a2'] = [-_eps, _eps]

    # Narrow trend bounds if fixing from monthly model — with only ~30-75 annual
    # block maxima, bLT is weakly identified and prone to hitting the LIMITS
    # boundary (same rationale as fixing nodal/perigean from the monthly fit,
    # which has ~12x more data).
    _fix_trend = fixed_trend_params is not None and fixed_trend_params.get('has_trend')
    if _fix_trend:
        limits = dict(limits) if limits else {}
        _eps = 0.0005
        _blt = fixed_trend_params['bLT']
        limits['bLT'] = [_blt - _eps, _blt + _eps]
        print(f'  [fix-trend] Constraining bLT to {limits["bLT"]} (from monthly model: {_blt:.6f})')

    _trend_cache = model_output_dir / ridString / 'trend_params.json'
    if _trend_cache.exists() and not _fix_trend:
        print("Loading existing trend model from disk...")
        w_T, x_T, mio, standard_error = load_model_json(_trend_cache)
    else:
        if _fix_trend and _trend_cache.exists():
            print('  [fix-trend] Ignoring cached trend model; re-optimizing with constrained bounds.')
        limits = improve_convergence_limits(
            run_dir, 'trend', model_output_dir, ridString,
            tighten_factor=0.7, write_to_file=False, fallback_limits=limits
        )
        w_T, mio, standard_error = run_fitness(x_T, dirs, nproc, limits=limits, calculate_uncertainty=True)
        
        # Check if optimization failed: trend must improve over seasonal (LL can be negative for yearly data).
        # When the trend is pinned from the monthly model (_fix_trend), it is forced into the yearly model
        # regardless of the LRT below, so keep the pinned fit unless it is genuinely invalid -- reverting to
        # the seasonal-only params (3-element x) and then forcing SignifTrend=True crashed run_nodal_model
        # (x_N[6] on a length-3 array), e.g. Nauru when its pinned-trend LL tied the seasonal LL.
        if np.isnan(w_T[0]) or np.isinf(w_T[0]) or (w_T[0] < w_s[0] and not _fix_trend):
            print(f"\n*** WARNING: Trend model optimization failed (LL={w_T[0]:.3f} did not improve over seasonal {w_s[0]:.3f}) ***")
            print(f"    Reverting to seasonal model parameters instead of storing invalid trend results.")
            # Load seasonal model's mio and standard_error
            seasonal_file = model_output_dir / ridString / 'seasonal_params.json'
            w_T, x_T, mio, standard_error = load_model_json(seasonal_file)
    
    # # If trend model failed, don't save it - just return seasonal model parameters
    # if w_T[0] < 0:
    #     print('   Trend model failed - will use seasonal model for subsequent steps')
    #     return x_s, w_s, False  # Return seasonal params with SignifTrend=False

    # Check against the limits from config
    check_parameter_limits(w_T, limits)

    # Validate that both models have reasonable log-likelihood values
    print(f"Model comparison: Seasonal LL = {w_s[0]:.3f}, Trend LL = {w_T[0]:.3f}")
    
    # check significance of adding the trend
    # w_T[0] and w_s[0] are LOG-LIKELIHOODS (stored as positive values in best.txt)
    # For LRT: we need 2 * (LL_complex - LL_simple) = 2 * (w_T[0] - w_s[0])
    # The complex model (trend) should have HIGHER log-likelihood (better fit)
    diffe = w_T[0] - w_s[0]  # CORRECTED: complex minus simple (both are LL)
    p = len(w_T) - len(w_s)  # degrees of freedom = difference in number of parameters
    
    print(f"LRT calculation: LL_trend ({w_T[0]:.3f}) - LL_seasonal ({w_s[0]:.3f}) = {diffe:.3f}")
    
    # Only calculate p-value if the complex model actually fits better
    if diffe > 0:  # Complex model has higher LL (better fit)
        pvalue = 1 - chi2.cdf(2 * diffe, p)
    else:  # Simple model fits better - complex model is not an improvement
        pvalue = 1.0  # Not significant by definition 
    
    if pvalue < 0.05:
        SignifTrend = True
        print(f'Adding the trend is significant at the 95% level! p-value: {pvalue:.2f}')
    else:
        SignifTrend = False
        print(f'Adding the trend is not significant at the 95% level! p-value: {pvalue:.2f}')

    # If monthly selected trend, force it into the yearly model regardless of yearly
    # LRT — same rationale as forcing nodal/perigean in from monthly: the ~30-75
    # annual block maxima are underpowered to independently confirm what the
    # ~300-900 monthly observations already established, and dropping it back to
    # x[3]=0 would misreport a real trend as zero rather than just less certain.
    if _fix_trend and not SignifTrend:
        SignifTrend = True
        print(f'  [fix-trend] Forcing trend into yearly model (selected by monthly, p={pvalue:.3f} not significant in yearly).')

    # Calculate trend from the GEV location parameter: mu(t) = b0 * exp(bLT * t) + ...
    # The trend in the location parameter is: d/dt[b0 * exp(bLT * t)] = b0 * bLT * exp(bLT * t)
    # For small bLT, this approximates to b0 * bLT per unit time
    if len(w_T) >= 2 and len(x_T) > 3 and x_T[3] == 1:  # Check if trend is active
        # bLT's position in the compact w vector depends on which earlier
        # flags (seasonal, and now scale-seasonal) are active -- it's no
        # longer safe to assume it's the last element now that a1/a2 (flag
        # index 8) can follow it. Use the shared _PARAM_SEQUENCE walk (same
        # one _compact_param_index_map in analysis.py uses) to find it.
        _idx = 4
        for _flag_idx, _names in _PARAM_SEQUENCE:
            if _flag_idx < len(x_T) and x_T[_flag_idx]:
                if 'bLT' in _names:
                    break
                _idx += len(_names)
        bLT_idx = _idx
        b0 = w_T[1]  # Base location parameter (first parameter after log-likelihood)
        bLT = w_T[bLT_idx]  # Long-term trend coefficient
        trend_rate = b0 * bLT * 1000  # Convert to mm/year

        # Standard error calculation
        if len(standard_error) >= len(w_T):
            # Propagate uncertainty: δ(a*b) ≈ |b|*δa + |a|*δb for small errors
            b0_se = standard_error[1]  # Base location parameter error
            bLT_se = standard_error[bLT_idx - 1]  # standard_error excludes the leading LL slot
            trend_se = abs(bLT) * b0_se * 1000 + abs(b0) * bLT_se * 1000
        else:
            trend_se = 0
        
        # Extract actual data range from modelInfo
        if 'year0' in modelInfo and 't' in modelInfo:
            year_start = int(modelInfo['year0'])
            t = np.asarray(modelInfo['t'])
            year_end = int(modelInfo['year0'] + t[-1])
            year_range = f"({year_start}-{year_end})"
        else:
            year_range = "(1950-2025)"  # Fallback if modelInfo unavailable
            
        print(f'Estimated Trend on monthly Maxima values is: {trend_rate:.2f} +/- {trend_se:.2f} mm/year {year_range}')
        print(f'   (Using base location b0={b0:.3f} × trend parameter bLT={bLT:.6f})')
    else:
        print('Trend parameter not found or not active')

    # print(f'x_T is: {x_T}')
    # print(f'x_T is: {x_T}')
    # print(f'w_T is: {w_T}')

    savepath = model_output_dir / ridString / 'trend_params.json'
    save_model_json(savepath, w_T, x_T, mio, standard_error)

    savepath = Path(model_output_dir) / ridString / "RL_muT.nc"
    # save_model_to_netcdf(x,w,t,covariate,standard_error,ReturnPeriod,modelName,ridString,savepath, station_name,year0):

    if os.path.exists(savepath) and runWithoutModel==True:
        print('Model already saved to netcdf file.')
    elif not (os.path.exists(savepath) and runWithoutModel==True):
        save_model_to_netcdf(x_T,w_T,mio, modelName=modelType,savepath=savepath, modelInfo=modelInfo)
        #save_model_to_netcdf(x,w,mio,ReturnPeriod,modelName,savepath, modelInfo):
    return x_T, w_T, SignifTrend

def _rephase_fixed_tidal_params(fixed_tidal_params, modelInfo):
    """
    Rotate fixed nodal/perigean coefficients to account for a year0 mismatch
    between the model they were fit on (usually monthly) and the model
    they're being pinned into (usually yearly).

    bN1/bN2/bP1/bP2 parameterize cos/sin terms in modelInfo['t'], which is
    years since that specific model's own year0 -- not a shared absolute
    epoch. year0 is independently computed per timescale (monthly: first
    calendar year of its first monthly maximum; yearly: first *water* year
    present), so the two can differ, typically by exactly 1 year when a
    station's record starts late in a calendar year and its first water
    year rolls forward. Reusing (bN1,bN2)/(bP1,bP2) unchanged across that
    offset amounts to evaluating the same cosine/sine pair at a shifted
    phase without correcting for it -- a 1-year offset is an ~81 degree
    phase error for the 4.425-yr perigean cycle (worse than nodal's ~19
    degrees, since perigean's shorter period makes it more sensitive to a
    fixed-size epoch shift). This showed up as a visible, growing phase
    drift between the monthly and yearly perigean/nodal curves in
    methods_climate_indices.ipynb's component plot for Anchorage, traced to
    its monthly year0=1978 vs yearly year0=1979.

    No-op (returns fixed_tidal_params unchanged) if year0 isn't present on
    the source dict (e.g. an older run before this was added) or matches
    the target model's year0 already.
    """
    if fixed_tidal_params is None:
        return None
    src_year0 = fixed_tidal_params.get('year0')
    if src_year0 is None:
        return fixed_tidal_params
    dst_year0 = float(modelInfo['year0'])
    delta = dst_year0 - src_year0
    if abs(delta) < 1e-9:
        return fixed_tidal_params

    out = dict(fixed_tidal_params)
    for period, (k1, k2) in ((18.61, ('bN1', 'bN2')), (4.425, ('bP1', 'bP2'))):
        b1, b2 = fixed_tidal_params.get(k1, 0.0), fixed_tidal_params.get(k2, 0.0)
        # b1*cos(w*t_src) + b2*sin(w*t_src) with t_src = t_dst + delta
        # (t_src = t_dst + delta since src_year0 + t_src == dst_year0 + t_dst)
        # = b1*cos(w*t_dst + w*delta) + b2*sin(w*t_dst + w*delta)
        # = [b1*cos(w*delta) + b2*sin(w*delta)]*cos(w*t_dst)
        #   + [-b1*sin(w*delta) + b2*cos(w*delta)]*sin(w*t_dst)
        w_ang = 2 * np.pi / period * delta
        out[k1] = b1 * np.cos(w_ang) + b2 * np.sin(w_ang)
        out[k2] = -b1 * np.sin(w_ang) + b2 * np.cos(w_ang)
    print(f'  [fix-tidal] Re-phasing fixed tidal params for year0 mismatch '
          f'(source={src_year0:.0f}, target={dst_year0:.0f}, delta={delta:+.2f}yr): '
          f"bN1/bN2 {fixed_tidal_params.get('bN1',0):.4f}/{fixed_tidal_params.get('bN2',0):.4f} -> "
          f"{out['bN1']:.4f}/{out['bN2']:.4f}, "
          f"bP1/bP2 {fixed_tidal_params.get('bP1',0):.4f}/{fixed_tidal_params.get('bP2',0):.4f} -> "
          f"{out['bP1']:.4f}/{out['bP2']:.4f}")
    return out


## Nodal cycle model
def run_nodal_model(x_T, w_T, x_s, w_s, SignifTrend, ridString, dirs, modelInfo, runWithoutModel=False, modelType='GEV_S_T_N', nproc=1, limits=None, fixed_tidal_params=None, fixed_seasonal_scale=None):
    print("\nRunning nodal cycle model selection...")
    fixed_tidal_params = _rephase_fixed_tidal_params(fixed_tidal_params, modelInfo)
    model_output_dir = Path(dirs['model_output_dir'])
    run_dir = Path(dirs['run_dir'])
    remove_files(dirs)

    # Narrow nodal bounds if fixing from monthly model
    _fix_nodal = fixed_tidal_params is not None and fixed_tidal_params.get('has_nodal')
    _suppress_nodal = fixed_tidal_params is not None and not fixed_tidal_params.get('has_nodal')
    if _fix_nodal:
        limits = dict(limits) if limits else {}
        _eps = 0.003  # ±3 mm tolerance around monthly estimate
        limits['bN1'] = [fixed_tidal_params['bN1'] - _eps, fixed_tidal_params['bN1'] + _eps]
        limits['bN2'] = [fixed_tidal_params['bN2'] - _eps, fixed_tidal_params['bN2'] + _eps]
        print(f'  [fix-tidal] Constraining nodal: bN1 in {limits["bN1"]}, bN2 in {limits["bN2"]}')
    elif _suppress_nodal:
        limits = dict(limits) if limits else {}
        _eps = 0.003
        limits['bN1'] = [-_eps, _eps]
        limits['bN2'] = [-_eps, _eps]
        print(f'  [fix-tidal] Suppressing nodal (not selected in monthly): bN1 in {limits["bN1"]}, bN2 in {limits["bN2"]}')

    # Pin a1/a2 the same way as run_long_term_trend_model -- see that function's
    # comment for why the LRT baseline must also be swapped when scale-seasonality
    # was selected (both wcomp branches below use this fixed-up w_s/w_T).
    _has_ss = False
    if fixed_seasonal_scale is not None:
        _has_ss, x_ss_fit, w_ss_fit = fixed_seasonal_scale
        limits = dict(limits) if limits else {}
        _eps = 0.003
        if _has_ss:
            _a1, _a2 = w_ss_fit[-2], w_ss_fit[-1]
            limits['a1'] = [_a1 - _eps, _a1 + _eps]
            limits['a2'] = [_a2 - _eps, _a2 + _eps]
        else:
            limits['a1'] = [-_eps, _eps]
            limits['a2'] = [-_eps, _eps]

    ## Nodal cycle model
    # x_T is already 9-element [seasonal(3), trend, bCI, cCI, nodal, perigean,
    # scale-seasonal] as of run_long_term_trend_model -- set nodal's flag (index
    # 6) in place rather than appending, which would add a 10th element instead
    # of turning nodal on.
    if SignifTrend == True:
        x_N = np.array(x_T).copy()
        x_N[6] = 1
        wcomp=w_T.copy()
        print('The trend is significant! \nInclude long-term trend and nodal cycle in final model.')
    else:
        _ss_flag = 1 if _has_ss else 0
        x_N=np.concatenate((x_s,[0, 0, 0, 1, 0, _ss_flag])) # [trend=0, bCI=0, cCI=0, nodal=1, perigean=0, scale-seasonal]
        wcomp = w_ss_fit if _has_ss else w_s.copy()

    # Check if the results are already saved; always re-run when tidal params are fixed
    # (the cache may have been computed with unconstrained bounds)
    _nodal_cache = model_output_dir / ridString / 'nodal_params.json'
    if _nodal_cache.exists() and not _fix_nodal:
        print("Loading existing nodal model from disk...")
        w_N, x_N, mio, standard_error = load_model_json(_nodal_cache)
    else:
        if _fix_nodal and _nodal_cache.exists():
            print('  [fix-tidal] Ignoring cached nodal model; re-optimizing with constrained bounds.')
        print('Running Nodal cycle model...')
        w_N, mio, standard_error = run_fitness(x_N, dirs, nproc, limits=limits, calculate_uncertainty=False)

    check_parameter_limits(w_N, limits)

    # CORRECTED: complex minus simple for proper LRT (both are log-likelihoods)
    diffe = w_N[0] - wcomp[0]  # complex (w_N) minus simple (wcomp)
    p = len(w_N) - len(wcomp)
    if diffe > 0:  # Only if complex model fits better (higher LL)
        pvalue = 1 - chi2.cdf(2 * diffe, p)
    else:
        pvalue = 1.0  # Not significant if simple model fits better
    if pvalue < 0.05:
        SignifN = True
        print(f'Adding the nodal cycle is significant at the 95% level! p-value: {pvalue:.2f}')
    else:
        SignifN = False
        print(f'Adding the nodal cycle is not significant at the 95% level! p-value: {pvalue:.2f}')

    # If monthly selected nodal, force it into the yearly model regardless of yearly LRT.
    # Nodal is a deterministic astronomical signal; monthly has more power to detect it.
    if _fix_nodal and not SignifN:
        SignifN = True
        print(f'  [fix-tidal] Forcing nodal into yearly model (selected by monthly, p={pvalue:.3f} not significant in yearly).')

    # Symmetric case: if monthly did NOT select nodal, never let it register as
    # "significant" here regardless of what the yearly LRT says. bN1/bN2 are
    # pinned to [-eps, eps] specifically because monthly (with far more
    # observations) already ruled nodal out -- but with only ~50-75 yearly
    # points, even a tightly-bounded extra parameter can produce a small LL
    # gain from noise that crosses the p<0.05 bar (found at Galveston Pier 21,
    # station 8771450: nodal came back "significant" at p=0.02 while pinned to
    # +-0.003, which doesn't reflect a real nodal signal monthly couldn't see).
    if _suppress_nodal and SignifN:
        print(f'  [fix-tidal] Overriding: nodal was NOT selected by monthly, so not including it in '
              f'the yearly model despite p={pvalue:.3f} (a tightly-bounded term can still look '
              f'"significant" at this sample size from noise alone).')
        SignifN = False

    if not SignifN:
        # Decide which comparison model to revert to
        if SignifTrend:
            source_file = model_output_dir / ridString / "trend_params.json"
            fallback_x = x_T
        elif _has_ss:
            source_file = model_output_dir / ridString / "seasonal_scale_params.json"
            fallback_x = x_ss_fit
        else:
            source_file = model_output_dir / ridString / "seasonal_params.json"
            fallback_x = x_s

        # Load mio/se from disk if available; otherwise fallback safely
        if source_file.exists():
            w_base, x_base, mio, standard_error = load_model_json(source_file)
        else:
            # Fallback sizes should be based on wcomp 
            w_base = wcomp.copy()
            x_base = np.asarray(fallback_x).copy()
            n_params = len(w_base) - 1
            mio = np.eye(n_params)
            standard_error = np.zeros(n_params)

        # Now set reverted outputs
        w_N = w_base.copy()
        x_N = np.asarray(x_base).copy()
        x_N = ensure_cromo_flags(x_N)

        # Force nodal flag off 
        if x_N.size > 6:
            x_N[6] = 0
        else:
            raise ValueError(f"x vector too short to contain nodal flag: len(x)={x_N.size}")

        # check that mio and standard_error are consistent with w_N
        if len(w_N) - 1 != len(standard_error):
            raise ValueError("standard_error length mismatch with w.")
        if mio.shape != (len(w_N) - 1, len(w_N) - 1):
            raise ValueError("mio shape mismatch with w.")
    

    # if not SignifN:
    #     # Nodal cycle not significant - revert to the comparison model instead of re-running optimization
    #     x_N[-1] = 0  # Set the nodal component flag to zero
    #     w_N = wcomp.copy()  # Use the previous (comparison) model results
        
    #     # We need to get the mio and standard_error from the comparison model
    #     # The comparison model (wcomp) corresponds to either trend or seasonal model
    #     if SignifTrend:
    #         # Load trend model results for mio and standard_error
    #         trend_file = model_output_dir / ridString / 'trend_params.json'
    #         w_N, x_N, mio, standard_error = load_model_json(trend_file) if trend_file.exists() else (wcomp.copy(), x_T.copy(), np.eye(len(w_N)-1), np.zeros(len(w_N)-1))
               
    #     else:
    #         # Load seasonal model results for mio and standard_error  
    #         seasonal_file = model_output_dir / ridString / 'seasonal_params.json'
    #         w_N, x_N, mio, standard_error = load_model_json(seasonal_file) if seasonal_file.exists() else (wcomp.copy(), x_s.copy(), np.eye(len(w_N)-1), np.zeros(len(w_N)-1))
    #         if seasonal_file.exists():
    #             with open(seasonal_file, 'r') as f:
    #                 seasonal_data = json.load(f)
    #                 mio = load_mio_from_dict(seasonal_data, len(w_N)-1)
    #                 standard_error = np.array(seasonal_data['standard_error'])
    #         else:
    #             # Fallback: compute from current results
    #             mio = np.eye(len(w_N)-1)  # Identity matrix as fallback
    #             standard_error = np.zeros(len(w_N)-1)   
                
        print('Nodal cycle is not significant! \nUsing previous comparison model results (no re-optimization needed).\n New x_N is: ', x_N)


    # Handle None values before saving (when calculate_uncertainty=False)
    if mio is None:
        mio = np.eye(len(w_N) - 1)  # Identity matrix as fallback
    if standard_error is None:
        standard_error = np.zeros(len(w_N) - 1)

    # save w_N, mioN, standard_error, x_N as json file
    savepath = model_output_dir / ridString / 'nodal_params.json'
    save_model_json(savepath, w_N, x_N, mio, standard_error)

    savepath = Path(model_output_dir) / ridString / "RL_muN.nc"


    if os.path.exists(savepath) and runWithoutModel:
       print('Model exists: ', savepath)
    else:
       save_model_to_netcdf(x_N,w_N, mio, modelName='Model_GEV_S_T_Cv_N.exe',savepath=savepath, modelInfo=modelInfo)

    return x_N, w_N, wcomp, SignifN


def run_perigean_model(x_T, w_T, x_s, w_s, SignifTrend, ridString, dirs, modelInfo, runWithoutModel=False, modelType='GEV_S_T_P', nproc=1, limits=None, fixed_tidal_params=None, fixed_seasonal_scale=None):
    print("\nRunning perigean cycle model selection...")
    fixed_tidal_params = _rephase_fixed_tidal_params(fixed_tidal_params, modelInfo)
    model_output_dir = Path(dirs['model_output_dir'])
    run_dir = Path(dirs['run_dir'])
    remove_files(dirs)

    # Narrow perigean bounds if fixing from monthly model
    _fix_perigean = fixed_tidal_params is not None and fixed_tidal_params.get('has_perigean')
    _suppress_perigean = fixed_tidal_params is not None and not fixed_tidal_params.get('has_perigean')
    if _fix_perigean:
        limits = dict(limits) if limits else {}
        _eps = 0.003
        limits['bP1'] = [fixed_tidal_params['bP1'] - _eps, fixed_tidal_params['bP1'] + _eps]
        limits['bP2'] = [fixed_tidal_params['bP2'] - _eps, fixed_tidal_params['bP2'] + _eps]
        print(f'  [fix-tidal] Constraining perigean: bP1 in {limits["bP1"]}, bP2 in {limits["bP2"]}')
    elif _suppress_perigean:
        limits = dict(limits) if limits else {}
        _eps = 0.003
        limits['bP1'] = [-_eps, _eps]
        limits['bP2'] = [-_eps, _eps]
        print(f'  [fix-tidal] Suppressing perigean (not selected in monthly): bP1 in {limits["bP1"]}, bP2 in {limits["bP2"]}')

    # Pin a1/a2 -- see run_long_term_trend_model's comment for why the LRT
    # baseline must also be swapped when scale-seasonality was selected.
    _has_ss = False
    if fixed_seasonal_scale is not None:
        _has_ss, x_ss_fit, w_ss_fit = fixed_seasonal_scale
        limits = dict(limits) if limits else {}
        _eps = 0.003
        if _has_ss:
            _a1, _a2 = w_ss_fit[-2], w_ss_fit[-1]
            limits['a1'] = [_a1 - _eps, _a1 + _eps]
            limits['a2'] = [_a2 - _eps, _a2 + _eps]
        else:
            limits['a1'] = [-_eps, _eps]
            limits['a2'] = [-_eps, _eps]

    ## Perigean cycle model
    # x_T is already 9-element [seasonal(3), trend, bCI, cCI, nodal, perigean,
    # scale-seasonal] -- set perigean's flag (index 7) in place rather than
    # appending, which would add extra trailing elements instead of turning
    # perigean on (same class of bug as run_nodal_model's x_T append).
    if SignifTrend == True:
        x_P = np.array(x_T).copy()
        x_P[7] = 1
        wcomp=w_T.copy()
        print('The trend is significant! \nInclude long-term trend and perigean cycle in final model.')
    else:
        _ss_flag = 1 if _has_ss else 0
        x_P=np.concatenate((x_s,[0, 0, 0, 0, 1, _ss_flag])) # [trend=0, bCI=0, cCI=0, nodal=0, perigean=1, scale-seasonal]
        wcomp = w_ss_fit if _has_ss else w_s.copy()

    # Check if the results are already saved; always re-run when tidal params are fixed
    _perigean_cache = model_output_dir / ridString / 'perigean_params.json'
    if _perigean_cache.exists() and not _fix_perigean:
        print("Loading existing perigean model from disk...")
        with open(_perigean_cache, 'r') as f:
            output = json.load(f)
            w_P, mio, standard_error = (np.array(output[key]) for key in ['w', 'mio', 'standard_error'])
            # DO NOT overwrite x_P - it should be determined by the logic above based on SignifTrend
            # x_P was already set correctly on lines above
    else:
        if _fix_perigean and _perigean_cache.exists():
            print('  [fix-tidal] Ignoring cached perigean model; re-optimizing with constrained bounds.')
        print('Running Perigean cycle model...')
        limits = improve_convergence_limits(
            run_dir, 'perigean', model_output_dir, ridString,
            tighten_factor=0.7, write_to_file=False, fallback_limits=limits
        )
        w_P, mio, standard_error = run_fitness(x_P, dirs, nproc, limits=limits, calculate_uncertainty=False)
        
        # Check if optimization failed (negative log-likelihood)
        if w_P[0] < 0:
            print(f"\n*** WARNING: Perigean model optimization failed (LL={w_P[0]:.3f} < 0) ***")
            print(f"    Reverting to comparison model parameters instead of storing invalid results.")
            # Use comparison model parameters instead (either trend or seasonal)
            w_P = wcomp.copy()
            x_P[7] = 0  # Turn off perigean flag (index 7, not necessarily the last element -- see note above)
            # Load comparison model's mio and standard_error
            if SignifTrend:
                comp_file = model_output_dir / ridString / 'trend_params.json'
            elif _has_ss:
                comp_file = model_output_dir / ridString / 'seasonal_scale_params.json'
            else:
                comp_file = model_output_dir / ridString / 'seasonal_params.json'
            
            if comp_file.exists():
                with open(comp_file, 'r') as f:
                    comp_data = json.load(f)
                    mio = load_mio_from_dict(comp_data, len(w_P)-1)
                    standard_error = np.array(comp_data['standard_error'])
            else:
                mio = np.eye(len(w_P)-1)
                standard_error = np.zeros(len(w_P)-1)

    check_parameter_limits(w_P, limits)
    
    # The complex model (trend) should have HIGHER log-likelihood (better fit)
    diffe = w_P[0] - w_T[0]  # CORRECTED: complex minus simple (both are LL)
    p = len(w_P) - len(w_T)  # degrees of freedom = difference in number of parameters

    if w_P[0] > 0:  
        pvalue = 1 - chi2.cdf(2 * diffe, p)
    else: # Complex model failed, so we consider it not significant by definition
        pvalue = 1.0  # Not significant if simple model fits better
    
    if pvalue < 0.05:
        SignifP = True
        print(f'Adding the perigean cycle is significant at the 95% level! p-value: {pvalue:.2f}')
    else:
        SignifP = False
        print(f'Adding the perigean cycle is not significant at the 95% level! p-value: {pvalue:.2f}')

    # If monthly selected perigean, force it into the yearly model regardless of yearly LRT.
    if _fix_perigean and not SignifP:
        SignifP = True
        print(f'  [fix-tidal] Forcing perigean into yearly model (selected by monthly, p={pvalue:.3f} not significant in yearly).')

    # Symmetric case: if monthly did NOT select perigean, never let it register
    # as "significant" here regardless of the yearly LRT -- see run_nodal_model's
    # matching override for the full rationale (found at Galveston Pier 21).
    if _suppress_perigean and SignifP:
        print(f'  [fix-tidal] Overriding: perigean was NOT selected by monthly, so not including it in '
              f'the yearly model despite p={pvalue:.3f} (a tightly-bounded term can still look '
              f'"significant" at this sample size from noise alone).')
        SignifP = False

    if not SignifP:
        # Perigean cycle not significant - revert to the comparison model instead of re-running optimization
        # Set perigean's flag (index 7) explicitly rather than x_P[-1] -- with
        # scale-seasonal (index 8) now potentially the true last element,
        # x_P[-1] would zero the wrong flag.
        x_P[7] = 0
        w_P = wcomp.copy()  # Use the previous (comparison) model results

        # We need to get the mio and standard_error from the comparison model
        # The comparison model (wcomp) corresponds to either trend, seasonal-scale, or seasonal model
        if SignifTrend:
            # Load trend model results for mio and standard_error
            trend_file = model_output_dir / ridString / 'trend_params.json'
            if trend_file.exists():
                with open(trend_file, 'r') as f:
                    trend_data = json.load(f)
                    mio = load_mio_from_dict(trend_data, len(w_P)-1)
                    standard_error = np.array(trend_data['standard_error'])
            else:
                # Fallback: compute from current results (shouldn't happen in normal workflow)
                mio = np.eye(len(w_P)-1)  # Identity matrix as fallback
                standard_error = np.zeros(len(w_P)-1)
        elif _has_ss:
            seasonal_scale_file = model_output_dir / ridString / 'seasonal_scale_params.json'
            if seasonal_scale_file.exists():
                with open(seasonal_scale_file, 'r') as f:
                    ss_data = json.load(f)
                    mio = load_mio_from_dict(ss_data, len(w_P)-1)
                    standard_error = np.array(ss_data['standard_error'])
            else:
                mio = np.eye(len(w_P)-1)
                standard_error = np.zeros(len(w_P)-1)
        else:
            # Load seasonal model results for mio and standard_error
            seasonal_file = model_output_dir / ridString / 'seasonal_params.json'
            if seasonal_file.exists():
                with open(seasonal_file, 'r') as f:
                    seasonal_data = json.load(f)
                    mio = load_mio_from_dict(seasonal_data, len(w_P)-1)
                    standard_error = np.array(seasonal_data['standard_error'])
            else:
                # Fallback: compute from current results
                mio = np.eye(len(w_P)-1)  # Identity matrix as fallback
                standard_error = np.zeros(len(w_P)-1)

        print('Perigean cycle is not significant! \nUsing previous comparison model results (no re-optimization needed).\n New x_P is: ', x_P)



    # save w_N, mioN, standard_error, x_N as json file
    savepath = model_output_dir / ridString / 'perigean_params.json'
    save_model_json(savepath, w_P, x_P, mio, standard_error)

    savepath = model_output_dir / ridString / 'RL_muP.nc'


    if os.path.exists(savepath) and runWithoutModel:
       print('Model exists: ', savepath)
    else:
       save_model_to_netcdf(x_P,w_P, mio, modelName='Model_GEV_S_T_Cv_N.exe',savepath=savepath, modelInfo=modelInfo)

    return x_P, w_P, wcomp, SignifP

def run_perigean_nodal_model(x_T, w_T, x_s, w_s, SignifTrend, ridString, dirs, modelInfo, runWithoutModel=False, modelType='GEV_S_T_P', nproc=1, limits=None, fixed_tidal_params=None, fixed_seasonal_scale=None):
    print("\nRunning perigean and nodal (combined) cycle model selection...")
    fixed_tidal_params = _rephase_fixed_tidal_params(fixed_tidal_params, modelInfo)
    model_output_dir = Path(dirs['model_output_dir'])
    run_dir = Path(dirs['run_dir'])
    remove_files(dirs)

    # Narrow nodal and/or perigean bounds if fixing from monthly model
    _fix_nodal = fixed_tidal_params is not None and fixed_tidal_params.get('has_nodal')
    _fix_perigean = fixed_tidal_params is not None and fixed_tidal_params.get('has_perigean')
    _suppress_nodal = fixed_tidal_params is not None and not fixed_tidal_params.get('has_nodal')
    _suppress_perigean = fixed_tidal_params is not None and not fixed_tidal_params.get('has_perigean')
    if _fix_nodal or _fix_perigean or _suppress_nodal or _suppress_perigean:
        limits = dict(limits) if limits else {}
        _eps = 0.003
        if _fix_nodal:
            limits['bN1'] = [fixed_tidal_params['bN1'] - _eps, fixed_tidal_params['bN1'] + _eps]
            limits['bN2'] = [fixed_tidal_params['bN2'] - _eps, fixed_tidal_params['bN2'] + _eps]
            print(f'  [fix-tidal] Combined: constraining nodal bN1 in {limits["bN1"]}, bN2 in {limits["bN2"]}')
        elif _suppress_nodal:
            limits['bN1'] = [-_eps, _eps]
            limits['bN2'] = [-_eps, _eps]
            print(f'  [fix-tidal] Combined: suppressing nodal (not in monthly): bN1 in {limits["bN1"]}, bN2 in {limits["bN2"]}')
        if _fix_perigean:
            limits['bP1'] = [fixed_tidal_params['bP1'] - _eps, fixed_tidal_params['bP1'] + _eps]
            limits['bP2'] = [fixed_tidal_params['bP2'] - _eps, fixed_tidal_params['bP2'] + _eps]
            print(f'  [fix-tidal] Combined: constraining perigean bP1 in {limits["bP1"]}, bP2 in {limits["bP2"]}')
        elif _suppress_perigean:
            limits['bP1'] = [-_eps, _eps]
            limits['bP2'] = [-_eps, _eps]
            print(f'  [fix-tidal] Combined: suppressing perigean (not in monthly): bP1 in {limits["bP1"]}, bP2 in {limits["bP2"]}')

    # Pin a1/a2 -- see run_long_term_trend_model's comment for why the LRT
    # baseline must also be swapped when scale-seasonality was selected.
    _has_ss = False
    if fixed_seasonal_scale is not None:
        _has_ss, x_ss_fit, w_ss_fit = fixed_seasonal_scale
        limits = dict(limits) if limits else {}
        _eps = 0.003
        if _has_ss:
            _a1, _a2 = w_ss_fit[-2], w_ss_fit[-1]
            limits['a1'] = [_a1 - _eps, _a1 + _eps]
            limits['a2'] = [_a2 - _eps, _a2 + _eps]
        else:
            limits['a1'] = [-_eps, _eps]
            limits['a2'] = [-_eps, _eps]

    ## Nodal+Perigean combined model
    # x_T is already 9-element -- set nodal (index 6) and perigean (index 7)
    # flags in place rather than appending (same class of bug as
    # run_nodal_model/run_perigean_model's x_T appends).
    if SignifTrend == True:
        x_NP = np.array(x_T).copy()
        x_NP[6] = 1
        x_NP[7] = 1
        wcomp=w_T.copy()
        print('The trend is significant! \nInclude long-term trend and nodal cycle in final model.')
    else:
        _ss_flag = 1 if _has_ss else 0
        x_NP=np.concatenate((x_s,[0, 0, 0, 1, 1, _ss_flag])) # [trend=0, bCI=0, cCI=0, nodal=1, perigean=1, scale-seasonal]
        wcomp = w_ss_fit if _has_ss else w_s.copy()

    # Check if the results are already saved; always re-run when tidal params are fixed
    _np_cache = model_output_dir / ridString / 'perigean_nodal_params.json'
    _force_rerun = _fix_nodal or _fix_perigean
    if _np_cache.exists() and not _force_rerun:
        print("Loading existing perigean nodal model from disk...")
        with open(_np_cache, 'r') as f:
            output = json.load(f)
            w_NP, mio, standard_error = (np.array(output[key]) for key in ['w', 'mio', 'standard_error'])
            # DO NOT overwrite x_NP - it should be determined by the logic above based on SignifTrend
    else:
        if _force_rerun and _np_cache.exists():
            print('  [fix-tidal] Ignoring cached nodal+perigean model; re-optimizing with constrained bounds.')
        print('Running Perigean and Nodal cycle model...')
        limits = improve_convergence_limits(
            run_dir, 'perigean_nodal', model_output_dir, ridString,
            tighten_factor=0.7, write_to_file=False, fallback_limits=limits
        )
        w_NP, mio, standard_error = run_fitness(x_NP, dirs, nproc, limits=limits, calculate_uncertainty=False)

    check_parameter_limits(w_NP, limits)

    # CORRECTED: complex minus simple for proper LRT (both are log-likelihoods)
    diffe = w_NP[0] - wcomp[0]  # complex (w_NP) minus simple (wcomp)
    p = len(w_NP) - len(wcomp) # parameter difference
    if diffe > 0:  # Only if complex model fits better (higher LL)
        pvalue = 1 - chi2.cdf(2 * diffe, p)
    else:
        pvalue = 1.0  # Not significant if simple model fits better
    if pvalue < 0.05:
        SignifNP = True
        print(f'Adding the perigean and nodal cycles is significant at the 95% level! p-value: {pvalue:.2f}')
    else:
        SignifNP = False
        print(f'Adding the perigean and nodal cycles is not significant at the 95% level! p-value: {pvalue:.2f}')

    # If monthly selected nodal or perigean, force the combined model regardless of yearly LRT.
    if (_fix_nodal or _fix_perigean) and not SignifNP:
        SignifNP = True
        print(f'  [fix-tidal] Forcing nodal+perigean into yearly model (selected by monthly, p={pvalue:.3f} not significant in yearly).')

    # Symmetric case: if monthly selected NEITHER nodal nor perigean, never let
    # this combined term register as "significant" regardless of the yearly
    # LRT -- see run_nodal_model's matching override for the full rationale
    # (found at Galveston Pier 21). A mixed case (one fixed, one suppressed)
    # is already handled by the "force" branch above, since fixing either term
    # is enough to make this combined model the one that should be reported.
    if _suppress_nodal and _suppress_perigean and SignifNP:
        print(f'  [fix-tidal] Overriding: neither nodal nor perigean was selected by monthly, so not '
              f'including the combined term in the yearly model despite p={pvalue:.3f} (a tightly-bounded '
              f'term can still look "significant" at this sample size from noise alone).')
        SignifNP = False

    if not SignifNP:
        # Perigean+Nodal cycles not significant - revert to the comparison model
        # Set nodal/perigean flags explicitly (indices 6,7) rather than
        # x_NP[-2:] -- with scale-seasonal (index 8) now potentially the true
        # last element, x_NP[-2:] would zero perigean+scale-seasonal instead
        # of nodal+perigean.
        x_NP[6] = 0
        x_NP[7] = 0
        w_NP = wcomp.copy()  # Use the previous (comparison) model results

        # We need to get the mio and standard_error from the comparison model
        # The comparison model (wcomp) corresponds to either trend, seasonal-scale, or seasonal model
        if SignifTrend:
            # Load trend model results for mio and standard_error
            trend_file = model_output_dir / ridString / 'trend_params.json'
            if trend_file.exists():
                with open(trend_file, 'r') as f:
                    trend_data = json.load(f)
                    mio = load_mio_from_dict(trend_data, len(w_NP)-1)
                    standard_error = np.array(trend_data['standard_error'])
            else:
                # Fallback: compute from current results (shouldn't happen in normal workflow)
                mio = np.eye(len(w_NP)-1)  # Identity matrix as fallback
                standard_error = np.zeros(len(w_NP)-1)
        elif _has_ss:
            seasonal_scale_file = model_output_dir / ridString / 'seasonal_scale_params.json'
            if seasonal_scale_file.exists():
                with open(seasonal_scale_file, 'r') as f:
                    ss_data = json.load(f)
                    mio = load_mio_from_dict(ss_data, len(w_NP)-1)
                    standard_error = np.array(ss_data['standard_error'])
            else:
                mio = np.eye(len(w_NP)-1)
                standard_error = np.zeros(len(w_NP)-1)
        else:
            # Load seasonal model results for mio and standard_error
            seasonal_file = model_output_dir / ridString / 'seasonal_params.json'
            if seasonal_file.exists():
                with open(seasonal_file, 'r') as f:
                    seasonal_data = json.load(f)
                    mio = load_mio_from_dict(seasonal_data, len(w_NP)-1)
                    standard_error = np.array(seasonal_data['standard_error'])
            else:
                # Fallback: compute from current results
                mio = np.eye(len(w_NP)-1)  # Identity matrix as fallback
                standard_error = np.zeros(len(w_NP)-1)

        print('Perigean and Nodal cycle is not significant! \nUsing previous comparison model results (no re-optimization needed).\n New x_NP is: ', x_NP)



    # save w_N, mioN, standard_error, x_N as json file
    savepath = model_output_dir / ridString / 'perigean_nodal_params.json'
    save_model_json(savepath, w_NP, x_NP, mio, standard_error)

    savepath = model_output_dir / ridString / 'RL_muNP.nc'


    if os.path.exists(savepath) and runWithoutModel:
       print('Model exists: ', savepath)
    else:
       save_model_to_netcdf(x_NP,w_NP, mio, modelName='Model_GEV_S_T_Cv_N.exe',savepath=savepath, modelInfo=modelInfo)

    return x_NP, w_NP, wcomp, SignifNP





## Covariate in location model
def run_covariate_in_location_model(x_NP, w_NP, wcomp, ridString, SignifNP, dirs, modelInfo, runWithoutModel=False, modelType='GEV_S_T_Cv',saveModel=True, nproc=1, limits=None, calculate_uncertainty=False):
    print("\nRunning covariate in location model selection...")
    model_output_dir = Path(dirs['model_output_dir'])
    run_dir = Path(dirs['run_dir'])
    remove_files(dirs)
    covariate_params = 'cvte_location_params_'+ modelInfo['covariateName'] + '.json'

    # x_NP structure: [seasonal(3), trend(1), covariate(2), nodal(1), perigean(1)]
    # Indices: [0,1,2] = seasonal, [3] = trend, [4,5] = covariate, [6] = nodal, [7] = perigean (if there)
    
    # create a copy of x_NP to modify for covariate in location model
    x_cvte1 = x_NP.copy()
    x_cvte1[4] = 1  # Turn on covariate in location (bCI)
    x_cvte1[5] = 0  # Turn off covariate in scale (cCI)

    if SignifNP:
        # Perigean was tested and significant - compare against nodal+perigean model
        wcomp = w_NP.copy()
        print(f'Testing covariate with long tidal cycles')
    else:
        # Neither significant - use previous comparison model (seasonal or trend)
        print(f'Testing covariate without long tidal cycles')


    cached_path = model_output_dir / ridString / covariate_params
    if cached_path.exists():
        w_cvte1, x_cvte1, mio, standard_error = load_model_json(cached_path)
        # Discard cached result if LL is worse than baseline — indicates a previous failed run
        if w_cvte1[0] < wcomp[0]:
            print(f'  WARNING: Cached LL ({w_cvte1[0]:.2f}) < baseline ({wcomp[0]:.2f}). '
                  f'Discarding stale result and re-optimizing.')
            cached_path.unlink()
            w_cvte1, mio, standard_error = run_fitness(x_cvte1, dirs, nproc, limits=limits, calculate_uncertainty=calculate_uncertainty)
            # Retry in serial mode if still worse than baseline
            if w_cvte1[0] < wcomp[0]:
                print(f'  WARNING: Parallel result still worse than baseline. Retrying in serial mode.')
                w_cvte1, mio, standard_error = run_fitness(x_cvte1, dirs, nproc=1, limits=limits, calculate_uncertainty=calculate_uncertainty)
    else:
        w_cvte1, mio, standard_error = run_fitness(x_cvte1, dirs, nproc, limits=limits, calculate_uncertainty=calculate_uncertainty)
        # Retry in serial if result is worse than baseline
        if w_cvte1[0] < wcomp[0]:
            print(f'  WARNING: LL ({w_cvte1[0]:.2f}) < baseline ({wcomp[0]:.2f}). Retrying in serial mode.')
            w_cvte1, mio, standard_error = run_fitness(x_cvte1, dirs, nproc=1, limits=limits, calculate_uncertainty=calculate_uncertainty)

    # CORRECTED: complex minus simple for proper LRT (both are log-likelihoods)
    diffe = w_cvte1[0] - wcomp[0]  # complex (w_cvte1) minus simple (wcomp)
    p = len(w_cvte1) - len(wcomp)
    if diffe > 0:  # Only if complex model fits better (higher LL)
        pvalue = 1 - chi2.cdf(2 * diffe, p)
    else:
        pvalue = 1.0  # Not significant if simple model fits better

    if pvalue < 0.05:
        SignifCvte1 = True
        print(f'Adding the covariate in location is significant at the 95% level! p-value: {pvalue:.2f}')
    else:
        SignifCvte1 = False
        print(f'Adding the covariate in location is not significant at the 95% level! p-value: {pvalue:.2f}')

    # Always save the JSON output
    savepath = model_output_dir / ridString / covariate_params
    save_model_json(savepath, w_cvte1, x_cvte1, mio, standard_error)

    # Determine NetCDF filename based on tidal components
    if SignifNP:
        savepath = model_output_dir / ridString / 'RL_muT_NP_cv1.nc'
    else:
        savepath = model_output_dir / ridString / 'RL_muT_cv1.nc'    

    if os.path.exists(savepath) and runWithoutModel==True:
        print('Model already saved to netcdf file.')
    elif saveModel and w_cvte1[0] >0 and not (os.path.exists(savepath) and runWithoutModel==True):
        save_model_to_netcdf(x_cvte1,w_cvte1,mio, modelName=modelType,savepath=savepath, modelInfo=modelInfo)

    return x_cvte1, w_cvte1, wcomp, SignifCvte1

## Covariate in scale model
def run_covariate_in_scale_model(x_cvte1, w_cvte1, wcomp, ridString, SignifCvte1, SignifNP, dirs, modelInfo, runWithoutModel=False, modelType='GEV_S_T_Cv',saveModel=True, nproc=1, limits=None, calculate_uncertainty=False):
    print("\nRunning covariate in scale model selection...")
    model_output_dir = Path(dirs['model_output_dir'])
    run_dir = Path(dirs['run_dir'])
    covariate_params = 'cvte_scale_params_'+ modelInfo['covariateName'] + '.json'
    remove_files(dirs)
    
    ## Covariate in scale model
    if SignifCvte1:
        x_cvte2 = x_cvte1.copy()
        x_cvte2[4:6] = [1,1]  
        wcomp = w_cvte1.copy()
    else:
        x_cvte2 = x_cvte1.copy()
        x_cvte2[4:6] = [0,1]
        wcomp = wcomp.copy()


    cached_path = model_output_dir / ridString / covariate_params
    if cached_path.exists():
        w_cvte2, _, mio, standard_error = load_model_json(cached_path)
        if w_cvte2[0] < wcomp[0]:
            print(f'  WARNING: Cached LL ({w_cvte2[0]:.2f}) < baseline ({wcomp[0]:.2f}). '
                  f'Discarding stale result and re-optimizing.')
            cached_path.unlink()
            w_cvte2, mio, standard_error = run_fitness(x_cvte2, dirs, nproc, limits=limits, calculate_uncertainty=calculate_uncertainty)
            if w_cvte2[0] < wcomp[0]:
                print(f'  WARNING: Parallel result still worse than baseline. Retrying in serial mode.')
                w_cvte2, mio, standard_error = run_fitness(x_cvte2, dirs, nproc=1, limits=limits, calculate_uncertainty=calculate_uncertainty)
    else:
        w_cvte2, mio, standard_error = run_fitness(x_cvte2, dirs, nproc, limits=limits, calculate_uncertainty=calculate_uncertainty)
        if w_cvte2[0] < wcomp[0]:
            print(f'  WARNING: LL ({w_cvte2[0]:.2f}) < baseline ({wcomp[0]:.2f}). Retrying in serial mode.')
            w_cvte2, mio, standard_error = run_fitness(x_cvte2, dirs, nproc=1, limits=limits, calculate_uncertainty=calculate_uncertainty)

    # CORRECTED: complex minus simple for proper LRT (both are log-likelihoods)
    diffe = w_cvte2[0] - wcomp[0]  # complex (w_cvte2) minus simple (wcomp)
    p = len(w_cvte2) - len(wcomp) 
    if diffe > 0:  # Only if complex model fits better (higher LL)
        pvalue = 1 - chi2.cdf(2 * diffe, p)
    else:
        pvalue = 1.0  # Not significant if simple model fits better

    if pvalue < 0.05:
        SignifCvte2 = True
        print(f'Adding the covariate in scale is significant at the 95% level! p-value: {pvalue:.2f}')
    else:
        SignifCvte2 = False
        print(f'Adding the covariate in scale is not significant at the 95% level! p-value: {pvalue:.2f}')


    if not SignifCvte2:
        x_cvte2[5] = 0 # set the covariate in scale component to zero
        print('Covariate in scale is not significant! \nUse previous model without covariate in scale.\n New x_cvte2 is: ', x_cvte2)
        # x_cvte2 is now identical to x_cvte1 (location only), so just reuse those results
        w_cvte2 = w_cvte1.copy()
        # Check if w_cvte1 has uncertainty calculated
        cvte_location_file = model_output_dir / ridString / f'cvte_location_params_{modelInfo["covariateName"]}.json'
        if cvte_location_file.exists():
            with open(cvte_location_file, 'r') as f:
                cvte1_data = json.load(f)
                if cvte1_data.get('standard_error') and not np.all(np.array(cvte1_data['standard_error']) == 0):
                    # Use existing uncertainty from location model
                    mio = load_mio_from_dict(cvte1_data, len(w_cvte2)-1)
                    standard_error = np.array(cvte1_data['standard_error'])
                    print('Using uncertainty from location model (no need to recalculate)')
                else:
                    # Calculate uncertainty using hessian_only mode
                    print('Calculating uncertainty for location-only model (Hessian only)...')
                    w_cvte2, mio, standard_error = run_fitness(x_cvte2, dirs, nproc=1, limits=limits, 
                                                               calculate_uncertainty=True,
                                                               hessian_only=True, initial_params=w_cvte2)
        else:
            # Fallback: calculate uncertainty
            print('Location model file not found, calculating uncertainty...')
            w_cvte2, mio, standard_error = run_fitness(x_cvte2, dirs, nproc=1, limits=limits, 
                                                       calculate_uncertainty=True,
                                                       hessian_only=True, initial_params=w_cvte2)
    else:
        # SignifCvte2 is True, need to calculate uncertainty for the scale model
        # Check if mio is valid (not placeholder identity matrix or zeros)
        is_valid_mio = (isinstance(mio, np.ndarray) and mio.size > 0 and 
                       not (np.allclose(mio, np.eye(len(mio))) or np.all(mio == 0)))
        if not is_valid_mio:
            print('Calculating uncertainty for covariate in scale model...')
            w_cvte2, mio, standard_error = run_fitness(x_cvte2, dirs, nproc=1, limits=limits, 
                                                       calculate_uncertainty=True,
                                                       hessian_only=True, initial_params=w_cvte2)
 

   # Always save the JSON output
    savepath = model_output_dir / ridString / covariate_params
    save_model_json(savepath, w_cvte2, x_cvte2, mio, standard_error)

    # Determine NetCDF filename based on tidal components
    if SignifNP:
        savepath = model_output_dir / ridString / 'RL_muT_NP_cv2.nc'
    else:
        savepath = model_output_dir / ridString / 'RL_muT_cv2.nc'    

    # If savepath is not None, save the model to a netcdf file

    if os.path.exists(savepath) and runWithoutModel==True:
        print('Model already saved to netcdf file.')
    elif saveModel and SignifCvte2 and not (os.path.exists(savepath) and runWithoutModel==True):
        save_model_to_netcdf(x_cvte2,w_cvte2,mio,modelName='Model_GEV_S_T_Cv',savepath=savepath, modelInfo=modelInfo)

    return x_cvte2, w_cvte2, wcomp, SignifCvte2

def _veto_unidentifiable_covariate(x_best, w_best, mio, standard_error, limits, ridString, dirs, nproc=1):
    """
    Drop bCI/cCI from the saved model if its standard error is wildly out of
    scale for the parameter's own bound range -- the signature of a singular
    or near-singular Hessian (some parameter direction is aliased/collinear
    with another given too few observations), not a real, well-constrained
    covariate effect.

    Found at Woods Hole's yearly fit (71 observations): the location+scale
    model won the LRT purely on log-likelihood, but its fixed trend term
    (bLT, nominally pinned from the monthly model) came back with a Hessian
    standard error of ~3e8 against a [-0.01, 0.02] bound -- ~1e10x too large,
    meaning bLT and bP1 (the 4.4-yr perigean cycle) are collinear at this
    sample size and the fit is numerically degenerate. The LRT step can't see
    this since it only compares log-likelihoods of an otherwise-valid-looking
    optimum, so this check runs after the fact, right before the "best" model
    is persisted, over whichever standard_error was actually computed for it.
    Checks bCI/cCI specifically (not every parameter) since those are the
    ones whose amplitude gets reported and could mislead a reader if wrong;
    an unstable bLT/bP1 pair is a symptom worth logging, but isn't vetoed
    here since trend/perigean terms are validated elsewhere in the pipeline.

    If bCI or cCI needs dropping, re-optimizes with that term's flag turned
    off (dropping a param changes the compact w vector's layout, so the
    surviving parameters can't just be sliced out of the old w/mio/se) and
    returns the corrected (x, w, mio, standard_error). Otherwise returns the
    inputs unchanged.
    """
    if standard_error is None or np.all(np.asarray(standard_error) == 0):
        return x_best, w_best, mio, standard_error  # uncertainty not computed; nothing to check

    se = np.asarray(standard_error, dtype=float)
    idx_map = {}  # param name -> index into the compact w vector (0=LL, 1=b0, 2=a0, 3=xi, 4+=dynamic)
    idx = 4
    for flag_idx, names in _PARAM_SEQUENCE:
        if flag_idx < len(x_best) and x_best[flag_idx]:
            for name in names:
                idx_map[name] = idx
                idx += 1

    veto_flag_idx = None
    for name in idx_map:
        se_idx = idx_map[name] - 1  # se excludes only the leading LL slot, so se[i] pairs with w[i+1]
        if se_idx < 0 or se_idx >= len(se):
            continue
        bound = abs(limits[name][1] - limits[name][0]) if (limits and name in limits) else None
        if not bound or se[se_idx] <= 100 * bound:
            continue
        if name in ('bCI', 'cCI'):
            print(f'  WARNING [{ridString}]: {name} standard error ({se[se_idx]:.3g}) is >100x its '
                  f'bound range ({bound:.3g}) -- unidentifiable fit, dropping {name} from best model.')
            veto_flag_idx = 4 if name == 'bCI' else 5
        else:
            print(f'  NOTE [{ridString}]: {name} standard error ({se[se_idx]:.3g}) is >100x its '
                  f'bound range ({bound:.3g}) -- likely collinear with another term at this sample '
                  f'size; not vetoing since {name} is not a reported covariate amplitude.')

    if veto_flag_idx is None:
        return x_best, w_best, mio, standard_error

    x_trimmed = x_best.copy()
    x_trimmed[veto_flag_idx] = 0
    w_trimmed, mio_trimmed, se_trimmed = run_fitness(
        x_trimmed, dirs, nproc=1, limits=limits, calculate_uncertainty=True
    )
    return x_trimmed, w_trimmed, mio_trimmed, se_trimmed


def save_best_model_from_memory(x_best, w_best, ridString, dirs, modelInfo, limits=None):
    """
    Save best_params.json / RL_best.nc directly from an in-memory (x, w) pair,
    without re-reading a cvte_*_params_<name>.json cache file.

    Used by the no-nodal covariate fallback in run_CI_models: that path and the
    tidal-inclusive covariate test both write to the same
    cvte_location_params_<name>.json filename, so re-reading from disk (as
    run_best_model does) can silently pick up the wrong test's result. Taking
    x/w directly from the caller's local variables avoids that collision.
    """
    print("\nFinalizing best model selection...")
    model_output_dir = Path(dirs['model_output_dir'])
    x_best = ensure_cromo_flags(x_best)
    w_best = np.asarray(w_best, dtype=float)

    print("Calculating uncertainty for best model (Hessian only, no re-optimization)...")
    w_best, mio, standard_error = run_fitness(
        x_best, dirs, nproc=1,
        limits=limits,
        calculate_uncertainty=True,
        hessian_only=True,
        initial_params=w_best
    )

    x_best, w_best, mio, standard_error = _veto_unidentifiable_covariate(
        x_best, w_best, mio, standard_error, limits, ridString, dirs, nproc=1)

    output = {
        'w': w_best.tolist(),
        'mio': mio.tolist() if mio is not None else np.eye(len(w_best)-1).tolist(),
        'standard_error': standard_error.tolist() if standard_error is not None else np.zeros(len(w_best)-1).tolist(),
        'x': x_best.tolist()
    }
    output['modelInfo'] = modelInfo
    for _key in ('covariate', 't', 'monthlyMax'):
        _val = output['modelInfo'][_key]
        if hasattr(_val, 'tolist'):
            output['modelInfo'][_key] = _val.tolist()

    stnd_to_mhhw = output['modelInfo']['STNDtoMHHW']
    if hasattr(stnd_to_mhhw, '__len__') and not isinstance(stnd_to_mhhw, str):
        output['modelInfo']['STNDtoMHHW'] = stnd_to_mhhw[0]
    else:
        output['modelInfo']['STNDtoMHHW'] = stnd_to_mhhw

    savepath = Path(model_output_dir) / ridString / "best_params.json"
    with open(savepath, 'w') as f:
        json.dump(output, f, cls=_NumpyEncoder)

    savepath = Path(model_output_dir) / ridString / "RL_best.nc"
    save_model_to_netcdf(x_best, w_best, mio, modelName='Model_GEV_S_T_Cv_N.exe', savepath=savepath, modelInfo=modelInfo)


def run_best_model(x_cvte, w_cvte, wcomp, SignifCvte2, ridString, dirs, modelInfo, runWithoutModel=False, modelType='GEV_S_T_Cv_NP', nproc=1, limits=None):
    print("\nFinalizing best model selection...")
    model_output_dir = Path(dirs['model_output_dir'])
    run_dir = Path(dirs['run_dir'])
    remove_files(dirs)

    x_best = x_cvte.copy()
    w_best = w_cvte.copy()
    # ## Best model
    # if SignifCvte2:
    #     x_best = x_cvte.copy()
    #     w_best = w_cvte.copy()
    # else:
    #     x_best = x_cvte1.copy()
    #     x_best[5] = 0
    #     w_best = w_cvte1.copy()  # Already has the right parameters

    # The best model parameters are ALREADY in w_cvte1 from run_covariate_in_location_model
    # No need to re-optimize! Just load the mio and standard_error from the covariate file
    
    covariate_name = modelInfo.get('covariateName', 'Unknown')
    if SignifCvte2:
        cvte_params_file = model_output_dir / ridString / f'cvte_scale_params_{covariate_name}.json'
    else:
        cvte_params_file = model_output_dir / ridString / f'cvte_location_params_{covariate_name}.json'
    
    if cvte_params_file.exists():
        w_best, x_best, mio, standard_error = load_model_json(cvte_params_file)  # This will print the loading message and return the parameters
        x_best = ensure_cromo_flags(x_best)
        # If we need uncertainty and it wasn't calculated before, calculate it now
        # Check if mio is valid (not placeholder identity matrix, all zeros, or all ones)
        is_valid_mio = (mio.size > 0 and mio.ndim == 2 and
                       not (np.allclose(mio, np.eye(len(mio))) or 
                            np.all(mio == 0) or 
                            (standard_error.size > 0 and np.all(standard_error == 1.0))))
        
        if not is_valid_mio:
            print("Calculating uncertainty for best model (Hessian only, no re-optimization)...")
            print(f"DEBUG: Using x_best from file: {x_best}")
            print(f"DEBUG: Using w_best from file (LL={w_best[0]:.2f})")
            
            # Use hessian_only mode to calculate uncertainty without re-optimizing
            w_best, mio, standard_error = run_fitness(
                x_best, dirs, nproc=1,  # Use serial for Hessian calculation
                limits=limits, 
                calculate_uncertainty=True,
                hessian_only=True,
                initial_params=w_best
            )
    else:
        # Shouldn't happen, but fallback to optimization if covariate file missing
        print(f"WARNING: Covariate file not found, running optimization for best model...")
        w_best, mio, standard_error = run_fitness(x_best, dirs, nproc, limits=limits, calculate_uncertainty=True)

    x_best, w_best, mio, standard_error = _veto_unidentifiable_covariate(
        x_best, w_best, mio, standard_error, limits, ridString, dirs, nproc=1)

    # Save as best_params.json
    # Handle None values for mio and standard_error (when calculate_uncertainty=False)
    output = {
        'w': w_best.tolist(),
        'mio': mio.tolist() if mio is not None else np.eye(len(w_best)-1).tolist(),
        'standard_error': standard_error.tolist() if standard_error is not None else np.zeros(len(w_best)-1).tolist(),
        'x': x_best.tolist()
    }
    output['modelInfo'] = modelInfo
    for _key in ('covariate', 't', 'monthlyMax'):
        _val = output['modelInfo'][_key]
        if hasattr(_val, 'tolist'):
            output['modelInfo'][_key] = _val.tolist()
    
    stnd_to_mhhw = output['modelInfo']['STNDtoMHHW']
    if hasattr(stnd_to_mhhw, '__len__') and not isinstance(stnd_to_mhhw, str):
        output['modelInfo']['STNDtoMHHW'] = stnd_to_mhhw[0]
    else:
        output['modelInfo']['STNDtoMHHW'] = stnd_to_mhhw

    savepath = Path(model_output_dir) / ridString / "best_params.json"
    with open(savepath, 'w') as f:
        json.dump(output, f, cls=_NumpyEncoder)

    savepath = Path(model_output_dir) / ridString / "RL_best.nc"
    save_model_to_netcdf(x_best, w_best, mio, modelName='Model_GEV_S_T_Cv_N.exe', savepath=savepath, modelInfo=modelInfo)

    return x_best, w_best, wcomp, True

def _block_start_month(config):
    """Month each yearly block starts in (config BLOCK_START_MONTH), recorded in modelInfo so a monthly
    model's return levels are annualized over the same years as the yearly blocks. 1 (calendar year)
    when the run doesn't set it."""
    try:
        return int((config or {}).get('BLOCK_START_MONTH') or 1)
    except (TypeError, ValueError):
        return 1


def make_modelInfo(mm, recordID, station_name, year0, STNDtoMHHW, config, CIname=None, timescale='monthly'):
    """
    Build the modelInfo dict used by run_long_term_trend_model, run_nodal_model, etc.
    Call this after prep_model_input_data when you want to run model steps individually.
    """
    if CIname is None:
        raw = config.get('COVARIATE', 'None')
        CIname = raw[0] if isinstance(raw, list) else raw
    km = 1 if timescale == 'yearly' else 12
    return {
        't':               mm['t'],
        'monthlyMax':      mm['monthly_max'],
        'covariate':       mm.get('CI', None),
        'covariateName':   CIname,
        'stationID':       recordID,
        'station_name':    station_name,
        'year0':           year0,
        'ReturnPeriod':    config['RETURN_PERIOD'],
        'STNDtoMHHW':      STNDtoMHHW,
        'datum':           'STND',
        'km':              km,
        'block_start_month': _block_start_month(config),
        'error_calculation': config.get('ERROR_CALCULATION', True),
    }


## Run All Models
def run_noClimateIndex_models(rsl_xr, recordID, dirs, config, CIname='None', timescale='monthly'):
    print('')
    print('******Running models without climate index...******')
    print(f'   Timescale: {timescale}')

    ridString = str(recordID)
    model_output_dir = dirs['model_output_dir']
    CI_dir = dirs['CI_dir']
    runWithoutModel = config['RUN_WITHOUT_MODEL']
    ReturnPeriod = config['RETURN_PERIOD']
    nproc = config['NPROC']

    STNDtoMHHW, station_name, year0, mm, ci_lag = prep_model_input_data(
        rsl_xr, recordID, dirs, config, CIname=None,
        runWithoutModel=runWithoutModel, timescale=timescale)

    # make empty CI.txt file
    run_dir = dirs['run_dir']
    with open(run_dir / 'CI.txt', 'w') as f:
        np.savetxt(f, np.zeros(len(mm['t'])), fmt='%d')

    km = 1 if timescale == 'yearly' else 12

    # make dictionary of STNDtoMHHW, station_name, year0, mm,t,monthly_max,covariate
    modelInfo = {'t': mm['t'],
                 'monthlyMax': mm['monthly_max'],
                 'covariate': None,
                 'covariateName': CIname,
                 'stationID': recordID,
                 'station_name': station_name,
                 'year0': year0,
                 'ReturnPeriod': ReturnPeriod,
                 'STNDtoMHHW': STNDtoMHHW,
                 'datum': 'STND',
                 'km': km,
                 'block_start_month': _block_start_month(config),
                 'error_calculation': config.get('ERROR_CALCULATION', True)}

    # Get limits from config
    limits = config['LIMITS']
    nodal_only = config.get('NODAL_ONLY', False)

    # Optional: tidal parameters fixed from monthly model
    fixed_tidal = config.get('FIXED_TIDAL_PARAMS')
    if fixed_tidal:
        print(f'\n  [fix-tidal] Fixed tidal params from monthly model: {fixed_tidal}')

    # Run the basic models for seasonal, seasonal-in-scale, trend, and nodal/perigean cycle
    x_s, w_s = run_seasonal_model(ridString, dirs, limits=limits, runWithoutModel=runWithoutModel, modelType='GEV_SeasonalMu', nproc=nproc, timescale=timescale)
    fixed_seasonal_scale = run_seasonal_scale_model(x_s, w_s, ridString, dirs, modelInfo, limits=limits, runWithoutModel=runWithoutModel, nproc=nproc, timescale=timescale, skip=config.get('SKIP_SEASONAL_SCALE', False))
    x_T, w_T, SignifTrend = run_long_term_trend_model(x_s, w_s, ridString, dirs, modelInfo, limits=limits, runWithoutModel=runWithoutModel, modelType='GEV_S_T_Cv', nproc=nproc, fixed_trend_params=fixed_tidal, fixed_seasonal_scale=fixed_seasonal_scale)

    # Run nodal and perigean models, using previous results for comparison
    x_N, w_N, wcompN, SignifN = run_nodal_model(x_T, w_T, x_s, w_s, SignifTrend, ridString, dirs, modelInfo, limits=limits, runWithoutModel=runWithoutModel, modelType='GEV_S_T_Cv_NP', nproc=nproc, fixed_tidal_params=fixed_tidal, fixed_seasonal_scale=fixed_seasonal_scale)
    x_P, w_P, wcompP, SignifP = run_perigean_model(x_T, w_T, x_s, w_s, SignifTrend, ridString, dirs, modelInfo, limits=limits, runWithoutModel=runWithoutModel, modelType='GEV_S_T_NP', nproc=nproc, fixed_tidal_params=fixed_tidal, fixed_seasonal_scale=fixed_seasonal_scale)
    x_NP, w_NP, wcompNP, SignifNP = run_perigean_nodal_model(x_T, w_T, x_s, w_s, SignifTrend, ridString, dirs, modelInfo, limits=limits, runWithoutModel=runWithoutModel, modelType='GEV_S_T_NP', nproc=nproc, fixed_tidal_params=fixed_tidal, fixed_seasonal_scale=fixed_seasonal_scale)

    # Pick the best tidal model based on AIC
    tidal_models = {
        'nodal': (w_N[0], len(w_N)-1),
        'perigean': (w_P[0], len(w_P)-1),
        'nodal_perigean': (w_NP[0], len(w_NP)-1)
    }

    print('\nTidal model log-likelihoods and parameter counts:')
    for name, (ll, k) in tidal_models.items():
        print(f'  {name}: Log-Likelihood={ll:.2f}, Parameters={k}')

    aic_models = {
        name: 2 * tidal_models[name][1] - 2 * tidal_models[name][0]
        for name in tidal_models
    }

    # If monthly fixed tidal terms, force the selection to match what monthly selected
    # rather than letting AIC drop terms that yearly lacks power to detect.
    _force_nodal   = fixed_tidal is not None and fixed_tidal.get('has_nodal')
    _force_perigean = fixed_tidal is not None and fixed_tidal.get('has_perigean')
    if _force_nodal and _force_perigean:
        best_model_name = 'nodal_perigean'
        print(f'  [fix-tidal] Forcing nodal_perigean selection (both selected by monthly).')
    elif _force_nodal:
        best_model_name = 'nodal'
        print(f'  [fix-tidal] Forcing nodal selection (selected by monthly).')
    elif _force_perigean:
        best_model_name = 'perigean'
        print(f'  [fix-tidal] Forcing perigean selection (selected by monthly).')
    else:
        best_model_name = min(aic_models, key=aic_models.get)
        print(f'Best tidal model selected by AIC: {best_model_name}')

    if best_model_name == 'nodal':
        x_NPT, w_NPT = x_N, w_N
        wcomp = wcompN
    elif best_model_name == 'perigean':
        x_NPT, w_NPT = x_P, w_P
        wcomp = wcompP
    elif best_model_name == 'nodal_perigean':
        x_NPT, w_NPT = x_NP, w_NP
        wcomp = wcompNP

    return STNDtoMHHW, station_name, year0, mm, x_s, w_s, SignifN, x_NPT, w_NPT, wcomp, SignifNP, fixed_seasonal_scale


def _pin_baseline_limits(x, w, limits, eps=1e-4, free=('bCI', 'cCI')):
    """
    Return a copy of ``limits`` with every active parameter in ``w`` pinned to a
    tight window around its fitted value, except those named in ``free``.

    Used to refit only the covariate coefficient on a trimmed subset of the data
    while holding the seasonal/trend/tidal shape fixed at its full-record estimate
    (mirrors the existing --fix-tidal-from-monthly epsilon-pinning approach).
    """
    pinned = dict(limits)
    pinned['b0'] = [w[1] - eps, w[1] + eps]
    pinned['a0'] = [max(w[2] - eps, 1e-6), w[2] + eps]
    pinned['g0'] = [w[3] - eps, w[3] + eps]

    idx = 4
    for flag_idx, names in _PARAM_SEQUENCE:
        if flag_idx < len(x) and x[flag_idx]:
            for name in names:
                if name not in free and name in pinned:
                    pinned[name] = [w[idx] - eps, w[idx] + eps]
                idx += 1
    return pinned


def _compact_param_value(x, w, name):
    """Return the fitted value of a named active parameter from a compact w
    vector (w[0]=LL, w[1]=b0, w[2]=a0, w[3]=g0, then active params in
    _PARAM_SEQUENCE order), or None if the parameter isn't active in x."""
    idx = 4
    for flag_idx, names in _PARAM_SEQUENCE:
        if flag_idx < len(x) and x[flag_idx]:
            for n in names:
                if n == name:
                    return w[idx]
                idx += 1
    return None


def _at_limit(value, limits, name, eps=1e-4):
    if value is None or name not in limits:
        return False
    lo, hi = limits[name]
    return abs(value - lo) < eps or abs(value - hi) < eps


def _refit_covariate_if_bLT_pinned(x_cvte1, w_cvte1, wcomp, x_NPT, w_NP_effective, ridString,
                                    SignifNP, dirs, modelInfo, runWithoutModel, modelType,
                                    saveModel, nproc, limits, calculate_uncertainty, already_pinned):
    """
    Detect-and-retry safeguard: bLT is only weakly identified once a covariate
    with its own embedded secular trend (e.g. an MSLA source) enters the joint
    refit, and can collinearly drift to its LIMITS boundary even when the
    trend-only baseline model found a perfectly stable estimate. The existing
    MMA-coverage-trimming safeguard (_pin_baseline_limits) already handles this
    correctly when trimming happens to be triggered — this generalizes it to
    fire on the boundary itself, so stations with full covariate coverage (no
    trimming) are protected too, without touching the ~95% of stations whose
    covariate refit already converges away from the boundary.
    """
    if already_pinned:
        return x_cvte1, w_cvte1, wcomp, None
    bLT_val = _compact_param_value(x_cvte1, w_cvte1, 'bLT')
    if not _at_limit(bLT_val, limits, 'bLT'):
        return x_cvte1, w_cvte1, wcomp, None

    print(f'  [bLT-guard] {modelInfo["covariateName"]}: bLT landed at its limit ({bLT_val:.5f}) during '
          f'the covariate refit — retrying with baseline params pinned to the trend-only estimate.')
    model_output_dir = Path(dirs['model_output_dir'])
    cached_path = model_output_dir / ridString / f'cvte_location_params_{modelInfo["covariateName"]}.json'
    if cached_path.exists():
        cached_path.unlink()

    pinned_limits = _pin_baseline_limits(x_NPT, w_NP_effective, limits)
    x_retry, w_retry, wcomp_retry, signif_retry = run_covariate_in_location_model(
        x_NPT, w_NP_effective, w_NP_effective.copy(), ridString, SignifNP, dirs, modelInfo,
        runWithoutModel=False, modelType=modelType, saveModel=saveModel, nproc=nproc,
        limits=pinned_limits, calculate_uncertainty=calculate_uncertainty)
    return x_retry, w_retry, wcomp_retry, signif_retry


def _get_raw_correlation(CI_dir, recordID, CIname, timescale, monthly_ci_dir=None):
    """
    Read a covariate's own raw (pre-fit) correlation against the block maxima
    from CI_correlation_results.csv -- the same lag-search output used by
    get_covariate() to decide the lag, but here used to gate which candidates
    are even allowed to compete in model selection.

    Mirrors get_covariate()'s lag_source_dir logic: yearly always defers to
    the monthly search (12x more observations to detect a real correlation).

    Returns (correlation, n_used) or (None, None) if not found.
    """
    lag_source_dir = Path(monthly_ci_dir) if (timescale == 'yearly' and monthly_ci_dir is not None) else Path(CI_dir)
    lag_suffix = '_yearly' if (timescale == 'yearly' and monthly_ci_dir is None) else ''
    corr_csv = lag_source_dir / f'CI_correlation_results{lag_suffix}.csv'
    if not corr_csv.exists():
        return None, None
    with _locked_read(corr_csv):
        df = pd.read_csv(corr_csv)
    id_col = 'stationID' if 'stationID' in df.columns else 'recordID'
    df = df[df[id_col].notna()].copy()
    df[id_col] = df[id_col].astype(float).astype(int).astype(str)
    rows = df[(df[id_col] == str(int(recordID))) & (df['climateIndex'] == CIname)]
    if len(rows) == 0:
        return None, None
    row = rows.iloc[-1]
    r, n = row.get('max_corr'), row.get('n_obs')
    # Both can come back as strings if the CSV column has a mixed dtype (e.g.
    # one non-numeric row elsewhere gave the whole column object dtype on
    # read) -- coerce defensively rather than letting downstream comparisons
    # (calculate_p_value, abs()) crash on a str.
    try:
        r = float(r) if r is not None else None
    except (TypeError, ValueError):
        r = None
    try:
        n = float(n) if n is not None else None
    except (TypeError, ValueError):
        n = None
    return r, n


def _correlation_gate(CI_list, LL_values, CI_dir, recordID, timescale, monthly_ci_dir, n_obs, alpha=0.05, min_r=0.10):
    """
    Restrict model selection to covariates whose own raw correlation is both
    statistically significant AND at least a small real effect size at this
    sample size, rather than letting any candidate win model comparison
    purely on log-likelihood.

    Found via Toke Point (station 9440910): PDO won monthly model selection
    with raw correlation r=0.036 (nowhere near significant at n=589, which
    needs r>~0.08) by a log-likelihood margin of just 0.73 over RONI, whose
    own raw correlation (r=0.179, lag 15mo) *was* significant and exceeded
    the fixed min_corr=0.15 threshold get_covariate() already uses elsewhere
    -- PDO should never have been in contention. A broader survey found 93 of
    170 monthly stations had a "winning" covariate below that same fixed
    0.15 threshold, and it's disproportionately PDO (21/22 of its wins).

    Using a fixed correlation cutoff is itself wrong, though: statistical
    significance for a Pearson r depends on sample size (a t-test on the
    correlation), and n varies enormously between stations/timescales (~50
    yearly vs ~600-900 monthly) and even between candidate covariates at the
    same station (indices have different record-length overlaps with the
    station). So this computes each candidate's own p-value via
    calculate_p_value(r, n) rather than reusing a single magic-number
    threshold for significance.

    Significance alone isn't enough either, though: at n~600-900 (typical
    monthly sample size), the significance threshold is only r~0.06-0.08, so
    a plain p<0.05 gate passed 89% of all candidates fleet-wide (median
    r=0.12) -- "distinguishable from exactly zero" isn't the same as "a
    correlation worth building a covariate model on". min_r adds a floor on
    effect size itself (0.10 = Cohen's conventional "small effect" for a
    correlation coefficient) on top of significance, so a candidate must
    clear both bars to be eligible.

    Disqualifies (sets LL to -inf) any candidate that fails either test.
    Returns (eligible_LL_values, any_eligible: bool). If no candidate
    qualifies, the caller should fall back to NONE rather than pick a
    disqualified "best" -- returns all -inf in that case, so np.nanargmax
    would misleadingly pick index 0; check any_eligible before using the
    result.
    """
    out = LL_values.copy()
    any_eligible = False
    for i, CIname in enumerate(CI_list):
        r, n = _get_raw_correlation(CI_dir, recordID, CIname, timescale, monthly_ci_dir)
        n_use = n if n else n_obs
        if r is None or n_use is None or n_use < 3:
            print(f'  [min-corr] {CIname}: no correlation data found; excluding from selection.')
            out[i] = -np.inf
            continue
        p = calculate_p_value(r, n_use)
        if np.isnan(p) or p >= alpha:
            print(f'  [min-corr] {CIname}: raw correlation r={r:.3f} (n={n_use:.0f}) not significant '
                  f'(p={p:.3f} >= {alpha}) -- excluding from selection.')
            out[i] = -np.inf
        elif abs(r) < min_r:
            print(f'  [min-corr] {CIname}: raw correlation r={r:.3f} (n={n_use:.0f}) is significant '
                  f'(p={p:.3f}) but below the minimum effect size (|r|={abs(r):.3f} < {min_r}) '
                  f'-- excluding from selection.')
            out[i] = -np.inf
        else:
            any_eligible = True
            print(f'  [min-corr] {CIname}: raw correlation r={r:.3f} (n={n_use:.0f}) significant '
                  f'(p={p:.3f} < {alpha}) and clears the effect-size floor -- eligible.')
    return out, any_eligible


def _break_ll_ties_by_correlation(CI_list, LL_values, CI_dir, recordID, timescale, monthly_ci_dir):
    """
    Among candidates whose log-likelihood is statistically indistinguishable
    from the LL-based winner, prefer whichever has the strongest raw
    correlation instead of the marginally-higher LL.

    Two models with the same parameter count differing by less than
    chi2.ppf(0.95, df=1)/2 in log-likelihood aren't distinguishable by the
    LRT (that's the same 3.84 critical value used elsewhere in this file,
    just expressed as a raw LL gap instead of 2*deltaLL) -- picking between
    them on LL alone is picking noise. Found at Toke Point (station
    9440910): PDO beat RONI by only 0.73 LL (not significant), yet RONI's
    raw correlation (r=0.179, lag 15mo) was 50% stronger than PDO's
    (r=0.122, lag 0) -- PDO winning was an artifact of that statistical tie
    being broken arbitrarily in log-likelihood's favor rather than by which
    covariate actually has better independent evidence.

    Only reorders within the tied group (by |raw correlation|, descending);
    never overturns a genuinely-decisive LL margin. Returns a possibly
    different best-index than np.nanargmax(LL_values) would give; the
    original LL_values are left untouched (this only affects which index
    gets returned as the winner, not the reported LL for any candidate).
    """
    if len(LL_values) < 2:
        return int(np.nanargmax(LL_values))

    ll_tie_margin = chi2.ppf(0.95, df=1) / 2  # ~1.92 LL units
    ll_winner = int(np.nanargmax(LL_values))
    best_ll = LL_values[ll_winner]

    tied = [i for i in range(len(LL_values))
            if np.isfinite(LL_values[i]) and (best_ll - LL_values[i]) < ll_tie_margin]
    if len(tied) < 2:
        return ll_winner

    corrs = {}
    for i in tied:
        r, _ = _get_raw_correlation(CI_dir, recordID, CI_list[i], timescale, monthly_ci_dir)
        corrs[i] = abs(r) if r is not None else -1.0

    tiebreak_winner = max(tied, key=lambda i: corrs[i])
    if tiebreak_winner != ll_winner:
        print(f'  [tiebreak] {CI_list[ll_winner]} (LL={LL_values[ll_winner]:.2f}) and '
              f'{CI_list[tiebreak_winner]} (LL={LL_values[tiebreak_winner]:.2f}) are statistically tied '
              f'(within {ll_tie_margin:.2f} LL) -- preferring {CI_list[tiebreak_winner]} for its '
              f'stronger raw correlation ({corrs[tiebreak_winner]:.3f} vs {corrs[ll_winner]:.3f}).')
    return tiebreak_winner


def run_CI_models(rsl_xr, recordID, runWithoutModel, dirs, config, x_NPT, w_NPT, wcomp, SignifN, SignifNP, limits=None, timescale='monthly', fixed_seasonal_scale=None):
    print('')
    print('****Running models with climate index...****')
    print(f'   Timescale: {timescale}')
    ReturnPeriod = config['RETURN_PERIOD']
    nproc = config['NPROC']
    km = 1 if timescale == 'yearly' else 12

    # Get limits from config if not provided
    if limits is None:
        limits = config['LIMITS']

    # Propagate tight tidal bounds from monthly model into covariate optimizations.
    # Without this the covariate re-optimization uses the original wide limits and
    # bN1/bN2/bP1/bP2 drift freely, undoing the phase/amplitude constraint.
    # NOTE: the bounds themselves aren't built here -- they depend on this
    # timescale's own year0 (for phase-correcting bN1/bN2/bP1/bP2 against the
    # monthly source's year0, see _rephase_fixed_tidal_params), which isn't
    # known until year0 comes back from prep_model_input_data inside the loop
    # below. Only cache-clearing (which doesn't need year0) happens here.
    fixed_tidal = config.get('FIXED_TIDAL_PARAMS')
    if fixed_tidal:
        print(f'  [fix-tidal] Propagating tight tidal bounds to all covariate models.')
        # Stale covariate cache files were fit with unconstrained tidal bounds and must
        # be deleted so the covariate step re-optimizes under the tight constraints.
        _model_out = Path(dirs['model_output_dir'])
        _rid = str(recordID)
        _ci_names = config['COVARIATE'] if isinstance(config['COVARIATE'], list) else [config['COVARIATE']]
        # Also delete tidal model caches — their LLs form the LRT baseline for the
        # covariate significance test, so they must be re-run under the same tight
        # bounds to get a consistent comparison (SCEUA stochasticity can inflate the
        # cached LL, making the covariate look insignificant by chance).
        _tidal_fnames = ('nodal_params.json', 'perigean_params.json',
                         'perigean_nodal_params.json', 'seasonal_params.json',
                         'trend_params.json',
                         'RL_muN.nc', 'RL_muP.nc', 'RL_muNP.nc', 'RL_muT.nc',
                         'RL_muT_cv1.nc', 'RL_muT_NP_cv1.nc', 'RL_best.nc',
                         'model_comparison.json')
        for _ci in _ci_names:
            for _fname in (f'cvte_location_params_{_ci}.json',
                           f'cvte_scale_params_{_ci}.json',
                           'best_params.json') + _tidal_fnames:
                _p = _model_out / _rid / _fname
                if _p.exists():
                    _p.unlink()
                    print(f'  [fix-tidal] Removed stale cache: {_fname}')
    CI_list = config['COVARIATE'] if isinstance(config['COVARIATE'], list) else [config['COVARIATE']]
    ridString = str(recordID)
    model_output_dir = dirs['model_output_dir']
    CI_dir = dirs['CI_dir']

    # Note: RUN_WITHOUT_MODEL=True means "skip optimization if results exist, otherwise run it"
    # It does NOT mean "skip everything" - it means "don't re-run what's already done"
    
    remove_files(dirs)

    SignifCvte1 = np.zeros(len(CI_list))
    magCvte1 = np.zeros(len(CI_list))
    LL_values = np.zeros(len(CI_list))  # Log-likelihood values
    baseline_LL_values = np.zeros(len(CI_list))  # Baseline LL used for each CI's comparison
    n_obs = 0

    # Run the models with covariates, looping through the covariates
    for i, CIname in enumerate(CI_list):
        STNDtoMHHW, station_name, year0, mm, ci_lag = prep_model_input_data(
            rsl_xr, recordID, dirs, config, CIname,
            runWithoutModel=runWithoutModel, timescale=timescale)
        if n_obs == 0:
            n_obs = len(mm['monthly_max'])
        modelInfo = {'t': mm['t'],
                     'monthlyMax': mm['monthly_max'],
                     'covariate': mm['CI'],
                     'covariateName': CIname,
                     'stationID': recordID,
                     'station_name': station_name,
                     'year0': year0,
                     'ReturnPeriod': ReturnPeriod,
                     'STNDtoMHHW': STNDtoMHHW,
                     'datum': 'STND',
                     'lag': ci_lag,
                     'km': km,
                     'block_start_month': _block_start_month(config),
                     'sigma_MMA': mm.get('sigma_MMA'),
                     'error_calculation': config.get('ERROR_CALCULATION', True)}

        if fixed_tidal and i == 0:
            # Build the tight tidal bounds once (year0 is the same across
            # covariates for a given station/timescale), using the phase
            # rephased against this timescale's own year0.
            #
            # Also handles suppression (has_nodal/has_perigean False): pins
            # bN1/bN2 (or bP1/bP2) to [-eps, eps] rather than leaving limits
            # unset, which would silently fall back to the wide default bound
            # (e.g. [-0.15, 0.15]) for this step even though the earlier
            # tidal-selection steps (run_nodal_model etc.) correctly
            # suppressed it -- found at Galveston Pier 21 (station 8771450):
            # monthly had no nodal, the yearly log correctly printed
            # "Suppressing nodal... bN1 in [-0.003, 0.003]" from those earlier
            # steps, but the saved yearly best_params.json still had nodal
            # active with bN1=0.046 (~15x the intended bound) because this
            # covariate-testing step's limits never got the suppression bound
            # in the first place.
            _rephased = _rephase_fixed_tidal_params(fixed_tidal, modelInfo)
            limits = dict(limits)
            _eps = 0.003
            if _rephased.get('has_nodal'):
                limits['bN1'] = [_rephased['bN1'] - _eps, _rephased['bN1'] + _eps]
                limits['bN2'] = [_rephased['bN2'] - _eps, _rephased['bN2'] + _eps]
            else:
                limits['bN1'] = [-_eps, _eps]
                limits['bN2'] = [-_eps, _eps]
            if _rephased.get('has_perigean'):
                limits['bP1'] = [_rephased['bP1'] - _eps, _rephased['bP1'] + _eps]
                limits['bP2'] = [_rephased['bP2'] - _eps, _rephased['bP2'] + _eps]
            else:
                limits['bP1'] = [-_eps, _eps]
                limits['bP2'] = [-_eps, _eps]

        if fixed_seasonal_scale is not None and i == 0:
            # Same reasoning as the nodal/perigean block above, but for a1/a2:
            # this covariate-testing step needs its own bounds set to pin
            # scale-seasonality to whatever run_seasonal_scale_model already
            # decided, or config['LIMITS'] (which has no a1/a2 keys) would
            # KeyError the moment x_NPT[8]==1, or -- if a1/a2 were left
            # unbounded -- silently drift like nodal/perigean did before that
            # fix, undoing the earlier stages' pinning.
            _has_ss, x_ss_fit, w_ss_fit = fixed_seasonal_scale
            limits = dict(limits)
            _eps_ss = 0.003
            if _has_ss:
                _a1, _a2 = w_ss_fit[-2], w_ss_fit[-1]
                limits['a1'] = [_a1 - _eps_ss, _a1 + _eps_ss]
                limits['a2'] = [_a2 - _eps_ss, _a2 + _eps_ss]
            else:
                limits['a1'] = [-_eps_ss, _eps_ss]
                limits['a2'] = [-_eps_ss, _eps_ss]

        if mm.attrs.get('mma_trimmed'):
            print(f'  [MMA-coverage] {CIname}: refitting baseline on {len(mm)} months with real '
                  f'coverage (dropped {mm.attrs.get("mma_trimmed_n", 0)} fabricated/backfilled '
                  f'months) for a valid comparison.')
            pinned_limits = _pin_baseline_limits(x_NPT, w_NPT, limits)
            w_NP_effective, _, _ = run_fitness(x_NPT, dirs, nproc, limits=pinned_limits, calculate_uncertainty=False)
        else:
            w_NP_effective = w_NPT

        wcomptemp = w_NP_effective.copy()
        calculate_uncertainty = config.get('ERROR_CALCULATION', False)

        x_cvte1, w_cvte1, wcomptemp, SignifCvte1[i] = run_covariate_in_location_model(x_NPT, w_NP_effective, wcomptemp, ridString, SignifNP, dirs, modelInfo, runWithoutModel=runWithoutModel, modelType='GEV_S_T_Cv_NP',saveModel=False, nproc=nproc, limits=limits, calculate_uncertainty=False)
        x_cvte1, w_cvte1, wcomptemp, _signif_retry = _refit_covariate_if_bLT_pinned(
            x_cvte1, w_cvte1, wcomptemp, x_NPT, w_NP_effective, ridString, SignifNP, dirs, modelInfo,
            runWithoutModel, 'GEV_S_T_Cv_NP', False, nproc, limits, False,
            already_pinned=bool(mm.attrs.get('mma_trimmed')))
        if _signif_retry is not None:
            SignifCvte1[i] = _signif_retry
        magCvte1[i] = w_cvte1[-1]

        # Store log-likelihood (all models have same number of parameters, so LL comparison is sufficient)
        LL_values[i] = w_cvte1[0]  # stored as first element
        baseline_LL_values[i] = w_NP_effective[0]

    # Restrict selection to covariates whose own raw correlation is
    # statistically significant at this sample size -- otherwise log-likelihood
    # comparison alone can pick a candidate with essentially zero real
    # correlation just because it edges out equally-uninformative rivals by a
    # small margin (found at Toke Point: PDO won with r=0.036 over RONI's
    # r=0.179, by a LL margin of just 0.73). See _correlation_gate's docstring.
    #
    # This gate only makes sense when multiple candidate covariates are
    # competing (climate indices) -- it reads CI_correlation_results.csv,
    # which is never populated for MMA (MMA is always the sole candidate, not
    # one of several competing indices), so it would unconditionally
    # disqualify MMA regardless of how significant its LRT is. Skip it for
    # MMA runs and treat all (i.e. the one) candidate as eligible.
    _monthly_ci_dir = config.get('MONTHLY_CI_DIR') if timescale == 'yearly' else None
    if config.get('MODEL_TYPE') == 'MMA':
        gated_LL_values, _any_corr_eligible = LL_values.copy(), True
    else:
        gated_LL_values, _any_corr_eligible = _correlation_gate(
            CI_list, LL_values, CI_dir, recordID, timescale, _monthly_ci_dir, n_obs)

    # Find the model with the best fit based on log-likelihood (all models have same # of parameters)
    # Use the ungated LL_values for indexing when nothing passed the correlation
    # gate, purely so CI_list[best_model] below stays valid -- SignifCvte1_any
    # is forced False in that case regardless of the LRT, so this "best_model"
    # is never actually reported as a real covariate selection.
    if _any_corr_eligible:
        best_model = _break_ll_ties_by_correlation(
            CI_list, gated_LL_values, CI_dir, recordID, timescale, _monthly_ci_dir)
    else:
        best_model = np.nanargmax(LL_values)
    best_LL = LL_values[best_model]

    # Check if the best covariate is significantly better than baseline.
    # Uses the baseline matching whatever sample the winning covariate was fit on
    # (the full record, or a trimmed real-MMA-coverage subset — see prep_model_input_data).
    baseline_LL = baseline_LL_values[best_model]
    delta_LL_vs_baseline = best_LL - baseline_LL
    LRT_vs_baseline = 2 * delta_LL_vs_baseline
    critical_value = chi2.ppf(0.95, df=1)  # 3.84 for 1 degree of freedom

    print(f'\nChecking if best covariate is significant vs baseline:')
    print(f'  Best covariate: {CI_list[best_model]}')
    print(f'  Best LL: {best_LL:.2f}')
    print(f'  Baseline LL: {baseline_LL:.2f}')
    print(f'  dLL: {delta_LL_vs_baseline:.2f}')
    print(f'  LRT: {LRT_vs_baseline:.2f} (critical value: {critical_value:.2f})')

    if not _any_corr_eligible:
        SignifCvte1_any = False
        print(f'  => No candidate covariate has a statistically significant raw correlation')
        print(f'  => Will use baseline model without covariate')
    elif LRT_vs_baseline > critical_value:
        SignifCvte1_any = True
        print(f'  => Best covariate IS significant (p < 0.05)')
    else:
        SignifCvte1_any = False
        print(f'  => Best covariate NOT significant (p >= 0.05)')
        print(f'  => Will use baseline model without covariate')
    
    # Raw (pre-fit) correlation used to gate the winning covariate's eligibility --
    # see _correlation_gate's docstring. Re-fetched here (rather than threaded
    # through from the gate) purely for reporting; it does not affect selection.
    # Not applicable to MMA runs (never in CI_correlation_results.csv, and the
    # gate is skipped for MMA above) -- left as None rather than a misleading 0/None.
    if config.get('MODEL_TYPE') == 'MMA':
        best_raw_r = best_raw_n = best_raw_p = None
    else:
        best_raw_r, best_raw_n = _get_raw_correlation(
            CI_dir, recordID, CI_list[best_model], timescale, _monthly_ci_dir)
        best_raw_p = calculate_p_value(best_raw_r, best_raw_n) if (best_raw_r is not None and best_raw_n) else None

    # Prepare comparison results for output
    comparison_results = {
        'selection_method': 'log_likelihood',
        'station_id': str(recordID),
        'station_name': str(station_name),
        'n_observations': int(n_obs),
        'note': 'All covariate models have identical parameter counts, so selection is based on log-likelihood',
        'baseline_comparison': {
            'baseline_LL': float(baseline_LL),
            'best_LL': float(best_LL),
            'delta_LL_vs_baseline': float(delta_LL_vs_baseline),
            'LRT_vs_baseline': float(LRT_vs_baseline),
            'critical_value_chi2_df1_p05': float(critical_value),
            'significant': bool(SignifCvte1_any),
            'raw_correlation_r': float(best_raw_r) if best_raw_r is not None else None,
            'raw_correlation_n': float(best_raw_n) if best_raw_n is not None else None,
            'raw_correlation_p': float(best_raw_p) if best_raw_p is not None else None,
        },
        'models': []
    }

    print(f'\nCovariate selection based on log-likelihood (all models have same complexity):')
    for i, ci in enumerate(CI_list):
        delta_LL = LL_values[i] - best_LL  # Difference from best (negative = worse)
        print(f'  {ci}: LL={LL_values[i]:.2f} (dLL={delta_LL:.2f}), Significant={SignifCvte1[i]}')
        comparison_results['models'].append({
            'covariate': ci,
            'log_likelihood': float(LL_values[i]),
            'delta_LL': float(delta_LL),
            'LRT_significant(p<0.05)': bool(SignifCvte1[i]),
            'selected': bool(i == best_model)
        })

    print(f'\nBest model selected: {CI_list[best_model]}')
    comparison_results['best_model'] = CI_list[best_model]
    
    # Save comparison results to JSON
    comparison_file = Path(model_output_dir) / str(recordID) / "model_comparison.json"
    comparison_file.parent.mkdir(parents=True, exist_ok=True)
    with open(comparison_file, 'w') as f:
        json.dump(comparison_results, f, indent=2, cls=_NumpyEncoder)
    print(f'Model comparison saved to: {comparison_file}')
    
    # Also append to summary CSV for easy plotting across all stations
    summary_csv = Path(model_output_dir).parent / "model_comparison_summary.csv"
    
    # Load lag data from CI_correlation_results.csv if it exists
    lag_dict = {}
    CI_corr_file = CI_dir / 'CI_correlation_results.csv'
    if CI_corr_file.exists():
        with _locked_read(CI_corr_file):
            lag_df = pd.read_csv(CI_corr_file)
        # Ensure recordID types match for comparison
        recordID_int = int(recordID)
        # Support both old ('recordID') and new ('stationID') CSV column names
        id_col = 'stationID' if 'stationID' in lag_df.columns else 'recordID'
        station_lags = lag_df[lag_df[id_col] == recordID_int]
        if len(station_lags) == 0:
            print(f"WARNING: No lag data found for station {recordID_int} in CI_correlation_results.csv")
            print(f"         Available stations: {lag_df[id_col].unique()}")
        else:
            for _, row in station_lags.iterrows():
                lag_dict[row['climateIndex']] = {'lag': int(row['lag']), 'max_corr': float(row['max_corr'])}
            print(f"Loaded lag data for station {recordID_int}: {list(lag_dict.keys())}")
    
    summary_rows = []
    for i, ci in enumerate(CI_list):
        row_data = {
            'station_id': recordID,
            'station_name': station_name,
            'covariate': ci,
            'covariate_magnitude': magCvte1[i],
            'lag': lag_dict.get(ci, {}).get('lag', 0),
            'max_correlation': lag_dict.get(ci, {}).get('max_corr', np.nan),
            'log_likelihood': LL_values[i],
            'delta_LL': LL_values[i] - np.nanmax(LL_values),
            'LRT_significant(p<0.05)': SignifCvte1[i],
            'selected': i == best_model,
            'selection_method': 'log_likelihood'
        }
        summary_rows.append(row_data)
        
        # Also add lag info to comparison_results for JSON
        for model_entry in comparison_results['models']:
            if model_entry['covariate'] == ci:
                model_entry['lag'] = int(lag_dict.get(ci, {}).get('lag', 0))
                model_entry['max_correlation'] = float(lag_dict.get(ci, {}).get('max_corr', 0.0)) if not np.isnan(lag_dict.get(ci, {}).get('max_corr', np.nan)) else 0.0
    
    summary_df = pd.DataFrame(summary_rows)
    if os.path.exists(summary_csv):
        existing_df = pd.read_csv(summary_csv)
        # Remove old entries for this station to avoid duplicates
        existing_df = existing_df[existing_df['station_id'] != recordID]
        summary_df = pd.concat([existing_df, summary_df], ignore_index=True)
    summary_df.to_csv(summary_csv, index=False)
    print(f'Summary appended to: {summary_csv}')
    
    # Validation: Check if the selected model is statistically significant
    if not SignifCvte1[best_model]:
        print(f'WARNING: Best model by log-likelihood ({CI_list[best_model]}) is NOT statistically significant!')
        print(f'         Consider using a model without covariates or revising selection criteria.')
    STNDtoMHHW, station_name, year0, mm, ci_lag = prep_model_input_data(
        rsl_xr, recordID, dirs, config, CI_list[best_model],
        runWithoutModel=runWithoutModel, timescale=timescale)
    modelInfo = {'t': mm['t'],
                 'covariate': mm['CI'],
                 'monthlyMax': mm['monthly_max'],
                 'covariateName': CI_list[best_model],
                 'stationID': recordID,
                 'station_name': station_name,
                 'year0': year0,
                 'ReturnPeriod': ReturnPeriod,
                 'STNDtoMHHW': STNDtoMHHW,
                 'datum': 'STND',
                 'lag': ci_lag,
                 'km': km,
                 'block_start_month': _block_start_month(config),
                 'sigma_MMA': mm.get('sigma_MMA'),
                 'error_calculation': config.get('ERROR_CALCULATION', True)}
    
    w_NP_final, wcomp_final = w_NPT, wcomp
    if mm.attrs.get('mma_trimmed'):
        print(f'  [MMA-coverage] {CI_list[best_model]}: refitting final baseline on {len(mm)} months '
              f'with real coverage (dropped {mm.attrs.get("mma_trimmed_n", 0)} fabricated/backfilled '
              f'months).')
        pinned_limits = _pin_baseline_limits(x_NPT, w_NPT, limits)
        w_NP_final, _, _ = run_fitness(x_NPT, dirs, nproc, limits=pinned_limits, calculate_uncertainty=False)
        wcomp_final = w_NP_final.copy()

    wcomp_noN = wcomp_final.copy()

    x_cvte1, w_cvte1, wcomp, SignifCvte1_best = run_covariate_in_location_model(x_NPT, w_NP_final, wcomp_final, ridString, SignifNP, dirs, modelInfo, runWithoutModel=runWithoutModel, modelType='GEV_S_T_Cv_NP', saveModel=True, nproc=nproc, limits=limits, calculate_uncertainty=False)
    x_cvte1, w_cvte1, wcomp, _signif_retry = _refit_covariate_if_bLT_pinned(
        x_cvte1, w_cvte1, wcomp, x_NPT, w_NP_final, ridString, SignifNP, dirs, modelInfo,
        runWithoutModel, 'GEV_S_T_Cv_NP', True, nproc, limits, False,
        already_pinned=bool(mm.attrs.get('mma_trimmed')))
    if _signif_retry is not None:
        SignifCvte1_best = _signif_retry
    
    # We are not running the scale model here, as it is not needed for the final model.
    # If you want to run the scale model, uncomment the following lines:

    print('Running models with climate index in scale...')
    if config.get('LOCATION_ONLY', False):
        print('LOCATION_ONLY mode: skipping covariate-in-scale model entirely.')
        x_cvte2, w_cvte2, SignifCvte2 = x_cvte1.copy(), w_cvte1.copy(), False
    else:
        x_cvte2, w_cvte2, wcomp, SignifCvte2 = run_covariate_in_scale_model(x_cvte1, w_cvte1, wcomp, ridString, SignifCvte1_best, SignifNP, dirs, modelInfo, runWithoutModel=runWithoutModel, modelType='GEV_S_T_Cv_NP', saveModel=True, nproc=nproc, limits=limits)

    # If no scale model, we set SignifCvte2 to False
    # SignifCvte2 = False  # No scale model run, so set to False
    # wcomp_scale = w_cvte1.copy()  # Use the same covariate model for scale as location


    
    if SignifCvte1_any and SignifCvte1_best:  # Only if covariate is significant
        print('Running best model with covariate in location and/or scale...')
        if SignifCvte2:
            # Run the best model with the covariate in location
            print('Running best model with covariate in scale')
            run_best_model(x_cvte2, w_cvte2, wcomp, SignifCvte2, ridString, dirs, modelInfo, runWithoutModel=runWithoutModel, modelType='GEV_S_T_Cv_NP', nproc=nproc, limits=limits)
        else:
            print('Covariate in scale not significant, running best model without it')
            run_best_model(x_cvte1, w_cvte1, w_cvte1.copy(), False, ridString, dirs, modelInfo, runWithoutModel=runWithoutModel, modelType='GEV_S_T_Cv_NP', nproc=nproc, limits=limits)
    else:
        print('Covariate in location is not significant! \nUsing previous model without covariate in location.\n New x_cvte1 is: ', x_cvte1)
        # If the covariate in location is not significant, we use the previous model without covariate in location
        # run_best_model(x_NPT, w_NPT, wcomp_noN, SignifCvte2, ridString, dirs, modelInfo, runWithoutModel=runWithoutModel, modelType='GEV_S_T_Cv_NP', nproc=nproc, limits=limits)
        run_dir = Path(dirs['run_dir'])
        with open(run_dir / 'CI.txt', 'w') as f:
            np.savetxt(f, np.zeros(len(mm['t'])), fmt='%d')
        
        
        w_NPT_with_error, mio, standard_error = run_fitness(x_NPT, dirs, nproc, limits=limits, calculate_uncertainty=True)

        # Handle None values for mio and standard_error (when calculate_uncertainty=False)
        output = {
            'w': w_NPT_with_error.tolist(),
            'mio': mio.tolist() if mio is not None else np.eye(len(w_NPT_with_error)-1).tolist(),
            'standard_error': standard_error.tolist() if standard_error is not None else np.zeros(len(w_NPT_with_error)-1).tolist(),
            'x': x_NPT.tolist(),
            'modelInfo': modelInfo
        }
        
        output['modelInfo']['covariate'] = output['modelInfo']['covariate'].tolist()
        output['modelInfo']['t'] = output['modelInfo']['t'].tolist()
        output['modelInfo']['monthlyMax'] = output['modelInfo']['monthlyMax'].tolist()

        # Handle STNDtoMHHW - ensure it's a scalar (not array)
        stnd_to_mhhw = output['modelInfo']['STNDtoMHHW']
        if hasattr(stnd_to_mhhw, '__len__') and not isinstance(stnd_to_mhhw, str):
            # It's an array-like object, take the first element
            output['modelInfo']['STNDtoMHHW'] = stnd_to_mhhw[0]
        else:
            # It's already a scalar, keep as is
            output['modelInfo']['STNDtoMHHW'] = stnd_to_mhhw

        savepath = Path(model_output_dir) / ridString / "best_params.json"
        with open(savepath, 'w') as f:
            json.dump(output, f, cls=_NumpyEncoder)
        savepath = Path(model_output_dir) / ridString / "RL_best.nc"
        save_model_to_netcdf(x_NPT,w_NPT_with_error,mio,modelName='Model_GEV_S_T_Cv_N.exe',savepath=savepath, modelInfo=modelInfo)


    # Explore a no-nodal covariate comparison ONLY when tidal params aren't being
    # forced in from the monthly model. When fixed_tidal is set, nodal/perigean
    # were already independently validated on ~12x more data and must stay in
    # the final model regardless of what a tidal-free covariate comparison finds
    # — dropping them here would silently override --fix-tidal-from-monthly.
    if fixed_tidal:
        print('\nSkipping no-nodal covariate comparison: tidal params are fixed from the '
              'monthly model and must remain in the final model.')
    else:
        print('Running models with climate index without nodal component...')
        x_s, w_s = run_seasonal_model(ridString, dirs, limits=limits, runWithoutModel=runWithoutModel, modelType='GEV_SeasonalMu', nproc=nproc, timescale=timescale)
        fixed_seasonal_scale = run_seasonal_scale_model(x_s, w_s, ridString, dirs, modelInfo, limits=limits, runWithoutModel=runWithoutModel, nproc=nproc, timescale=timescale, skip=config.get('SKIP_SEASONAL_SCALE', False))
        x_T, w_T, SignifTrend = run_long_term_trend_model(x_s, w_s, ridString, dirs, modelInfo, limits=limits, runWithoutModel=runWithoutModel, modelType='GEV_S_T_Cv', nproc=nproc, fixed_trend_params=fixed_tidal, fixed_seasonal_scale=fixed_seasonal_scale)
        # Test covariate against trend model (if trend significant) or seasonal model (if not)
        if SignifTrend:
            x_cvte1, w_cvte1, wcomp, SignifCvte1_noNodal = run_covariate_in_location_model(
                x_T, w_T, w_T, ridString, SignifNP = False, dirs=dirs, modelInfo=modelInfo,
                runWithoutModel=runWithoutModel, modelType='GEV_S_T_Cv',saveModel=True,nproc=nproc, limits=limits
            )
            comparison_base = 'trend'
        else:
            # If trend not significant, compare covariate against seasonal model
            # Expand x_s to include trend and covariate placeholders: [seasonal(3), trend(0), covariate(0,0)]
            x_s_expanded = np.concatenate((x_s, [0, 0, 0]))
            x_cvte1, w_cvte1, wcomp, SignifCvte1_noNodal = run_covariate_in_location_model(
                x_s_expanded, w_s, w_s, ridString, SignifNP = False, dirs=dirs, modelInfo=modelInfo,
                runWithoutModel=runWithoutModel, modelType='GEV_S_T_Cv',saveModel=True,nproc=nproc, limits=limits
            )
            comparison_base = 'seasonal'

        print(f'\n*** Covariate Model WITHOUT Tidal Cycles ***')
        print(f'   Base model: {comparison_base}')
        print(f'   Covariate ({modelInfo["covariateName"]}) in location significant: {SignifCvte1_noNodal}')
        print(f'   Model saved to: RL_muT_cv1.nc')

        # If the primary LRT (vs tidal baseline) failed but the no-nodal LRT (vs fresh
        # trend baseline) passes, the covariate IS real — the primary failure was due to
        # SCEUA stochasticity inflating the tidal baseline LL. Update RL_best.nc with
        # the no-nodal result we just computed in memory (not a re-read from disk —
        # cvte_location_params_<name>.json is shared with the tidal-inclusive test
        # above and may hold that test's result instead of this one's).
        if SignifCvte1_noNodal and not SignifCvte1_any:
            print(f'\n  [fix] Primary LRT failed but no-nodal LRT passed.')
            print(f'  [fix] Updating RL_best.nc with covariate model (trend + {modelInfo["covariateName"]}).')
            save_best_model_from_memory(x_cvte1, w_cvte1, ridString, dirs, modelInfo, limits=limits)

    print('All models run successfully! Results save to ', model_output_dir)
    return STNDtoMHHW, station_name, year0, mm, magCvte1, SignifCvte1


## Run All Models
def run_all_models(rsl_xr, recordID, runWithoutModel, dirs, config, ReturnPeriod, CIname='None', nproc=1, timescale='monthly'):
    print('Running all models with climate index: ', CIname)
    print(f'   Timescale: {timescale}')
    ridString = str(recordID)
    model_output_dir = dirs['model_output_dir']
    CI_dir = dirs['CI_dir']
    remove_files(dirs)
    km = 1 if timescale == 'yearly' else 12
    STNDtoMHHW, station_name, year0, mm, ci_lag = prep_model_input_data(
        rsl_xr, recordID, dirs, config, CIname,
        runWithoutModel=runWithoutModel, timescale=timescale)

    modelInfo = {'t': mm['t'], 'covariate': mm['CI'], 'monthlyMax': mm['monthly_max'],
                 'covariateName': CIname, 'stationID': recordID, 'station_name': station_name,
                 'year0': year0, 'ReturnPeriod': ReturnPeriod, 'lag': ci_lag, 'km': km,
                 'block_start_month': _block_start_month(config),
                 'sigma_MMA': mm.get('sigma_MMA'),
                 'error_calculation': config.get('ERROR_CALCULATION', True)}

    # Run the basic models for seasonal, seasonal-in-scale, trend and nodal cycle
    x_s, w_s = run_seasonal_model(ridString, dirs, runWithoutModel=runWithoutModel, modelType='GEV_SeasonalMu', timescale=timescale)
    fixed_seasonal_scale = run_seasonal_scale_model(x_s, w_s, ridString, dirs, modelInfo, runWithoutModel=runWithoutModel, nproc=nproc, timescale=timescale, skip=config.get('SKIP_SEASONAL_SCALE', False))
    x_T, w_T, SignifTrend = run_long_term_trend_model(x_s, w_s, ridString, dirs, modelInfo, runWithoutModel=runWithoutModel, modelType='GEV_S_T_Cv', nproc=nproc, fixed_seasonal_scale=fixed_seasonal_scale)
    x_N, w_N, wcompN, SignifN = run_nodal_model(x_T, w_T, x_s, w_s, SignifTrend, ridString, dirs, modelInfo, runWithoutModel=runWithoutModel, modelType='GEV_S_T_Cv_NP', nproc=nproc, fixed_seasonal_scale=fixed_seasonal_scale)
    x_P, w_P, wcompP, SignifP = run_perigean_model(x_T, w_T, x_s, w_s, SignifTrend, ridString, dirs, modelInfo, runWithoutModel=runWithoutModel, modelType='GEV_S_T_NP', nproc=nproc, fixed_seasonal_scale=fixed_seasonal_scale)
    x_NP, w_NP, wcompNP, SignifNP = run_perigean_nodal_model(x_T, w_T, x_s, w_s, SignifTrend, ridString, dirs, modelInfo, runWithoutModel=runWithoutModel, modelType='GEV_S_T_NP', nproc=nproc, fixed_seasonal_scale=fixed_seasonal_scale)
    
    # Pick the best tidal model based on AIC
    tidal_models = {
        'nodal': (w_N[0], len(w_N)-1),
        'perigean': (w_P[0], len(w_P)-1),
        'nodal_perigean': (w_NP[0], len(w_NP)-1)
    }

    print ('\nTidal model log-likelihoods and parameter counts:')
    for name, (ll, k) in tidal_models.items():
        print(f'  {name}: Log-Likelihood={ll:.2f}, Parameters={k}')

     # Calculate AIC for each model and select the best
    aic_models = {
        name: 2 * (tidal_models[name][1]) - 2 * tidal_models[name][0]  # AIC = 2k - 2ln(L)
        for name in tidal_models
    }

    best_model_name = min(aic_models, key=aic_models.get)
    # best_model_name = max(tidal_models, key=lambda k: tidal_models[k][0][0])  # Compare log-likelihoods
    print(f'Best tidal model selected: {best_model_name}')
    
    if best_model_name == 'nodal':
        x_NPT, w_NPT = x_N, w_N
        wcomp = wcompN
    elif best_model_name == 'perigean':
        x_NPT, w_NPT = x_P, w_P
        wcomp = wcompP
    elif best_model_name == 'nodal_perigean':
        x_NPT, w_NPT = x_NP, w_NP
        wcomp = wcompNP
    
    # x_cvte1, w_cvte1, wcomp, SignifCvte1 = run_covariate_in_location_model(x_NPT, w_NPT, wcomp, ridString, SignifNP, dirs, modelInfo, runWithoutModel=runWithoutModel, modelType='GEV_S_T_Cv_NP', nproc=nproc)
    # x_cvte2, w_cvte2, wcomp, SignifCvte2 = run_covariate_in_scale_model(x_cvte1, w_cvte1, wcomp, ridString,SignifCvte1, dirs, modelInfo, runWithoutModel=runWithoutModel, modelType='GEV_S_T_Cv_NP', nproc=nproc)
    # w_cvte2 = w_cvte1.copy()  # Use the same covariate model for scale as location

    # run_best_model(x_cvte2, w_cvte2, w_s, wcomp, SignifCvte2, ridString, dirs, modelInfo, runWithoutModel=runWithoutModel, modelType='GEV_S_T_Cv_NP', nproc=nproc)
    print('All models run successfully! Results save to ', model_output_dir)
    # return STNDtoMHHW, station_name, year0, mm, x_s, w_s, w_cvte1, w_cvte2, w_T
    return STNDtoMHHW, station_name, year0, mm, x_s, w_s, w_NPT