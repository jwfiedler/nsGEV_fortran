"""
optimization.py — SCEUA fitness wrapper, stepwise model selection,
                  and parameter-limit helpers.

Optimization is performed by the nsgevf Fortran SCE-UA extension.
"""

import os
import json
import numpy as np
from pathlib import Path
from scipy.stats import chi2

from . import core as _nsgevf_core
from .core import run_sceua_with_hessian as _run_sceua_with_hessian

PARAM_NAMES = [
    'Annual seasonal cycle',
    'Semiannual seasonal cycle',
    'Triannual seasonal cycle',
    'Long-term Trend in Location',
    'Covariate in Location',
    'Covariate in Scale',
    'Nodal Cycle',
    'Perigean Cycle',
    'Annual seasonal cycle in Scale',
]


# ---------------------------------------------------------------------------
# File helpers
# ---------------------------------------------------------------------------

def remove_files(dirs):
    """Remove SCEUA scratch files (best.txt, mio.txt) before a new run."""
    run_dir = Path(dirs['run_dir'])
    for fname in ('best.txt', 'mio.txt'):
        try:
            os.remove(run_dir / fname)
        except FileNotFoundError:
            pass


# ---------------------------------------------------------------------------
# Core fitness function
# ---------------------------------------------------------------------------

def fitness(x, dirs, nproc=8, limits=None, calculate_uncertainty=True,
            hessian_only=False, initial_params=None):
    """
    Evaluate the GEV log-likelihood for chromosome ``x`` using the Fortran SCE-UA.

    hessian_only and initial_params are ignored — the Fortran Hessian is fast
    enough that we always re-optimize and always compute the Hessian.

    Returns
    -------
    bestf : float
    n : int                number of parameters
    mio : np.ndarray       inverse Hessian (covariance matrix)
    standard_error : np.ndarray
    """
    run_dir = Path(dirs['run_dir'])
    remove_files(dirs)

    T  = np.loadtxt(run_dir / 'T.txt')
    Y  = np.loadtxt(run_dir / 'Y.txt')
    CI_file = run_dir / 'CI.txt'
    CI = np.loadtxt(CI_file) if CI_file.exists() else np.zeros_like(T)

    chrom = np.asarray(x, dtype=int)
    if len(chrom) < 9:
        chrom = np.concatenate([chrom, np.zeros(9 - len(chrom), dtype=int)])

    if limits is None:
        raise ValueError("limits must be provided to fitness()")

    # Scale maxn with model complexity (mirrors old spotpy rep logic)
    nopt = 3 + sum(
        len(_nsgevf_core._CHROM_PARAMS[i])
        for i in range(9) if i < len(chrom) and chrom[i]
    )
    if nopt <= 5:
        maxn, kstop, ngs = 3000, 5, 2
    elif nopt <= 8:
        maxn, kstop, ngs = 5000, 10, 3
    else:
        maxn, kstop, ngs = max(8000, 1000 + 800 * nopt), 10, max(3, nopt // 3)

    # Decode chromosome into a human-readable model label for progress reporting
    _stage_labels = {0:'annual', 1:'semiannual', 2:'triannual', 3:'trend',
                     4:'cov-loc', 5:'cov-scale', 6:'nodal', 7:'perigean',
                     8:'scale-seasonal'}
    active = [_stage_labels[i] for i in range(9) if i < len(chrom) and chrom[i]]
    import sys
    print(f"  [{'+'.join(active)}]  nopt={nopt}  maxn={maxn}  ngs={ngs}  kstop={kstop}", flush=True)
    sys.stdout.flush()

    bestf, best_params, hessian = _run_sceua_with_hessian(
        T, Y, CI, chrom, limits,
        maxn=maxn, kstop=kstop, pcento=0.001, ngs=ngs, iseed=1969
    )

    try:
        mio = np.linalg.inv(hessian)
        standard_error = np.sqrt(np.abs(np.diag(mio)))
        print(f"  Standard errors (first 3): {standard_error[:3]}")
    except np.linalg.LinAlgError:
        mio = np.eye(len(best_params))
        standard_error = np.ones(len(best_params))

    _write_outputs(run_dir, bestf, best_params, mio)
    return bestf, len(best_params), mio, standard_error


def _write_outputs(run_dir, ll, params, mio):
    """Write best.txt and mio.txt so downstream code can read them."""
    run_dir = Path(run_dir)
    with open(run_dir / 'best.txt', 'w') as f:
        f.write(f"{ll}\n")
        for v in params:
            f.write(f"{v}\n")
    if mio is not None:
        np.savetxt(run_dir / 'mio.txt', mio)


# ---------------------------------------------------------------------------
# Stepwise seasonal model selection
# ---------------------------------------------------------------------------

def stepwise(x_inisol, dirs, modelType='GEV_SeasonalMu', nproc=8, limits=None):
    """Greedily add seasonal components while the LRT remains significant."""
    cont = 0
    x = np.array([x_inisol])
    bestf, n, mio, se = fitness(x[cont], dirs, nproc, limits=limits,
                                 calculate_uncertainty=False)
    f = np.array([bestf])
    pa = np.array([n])
    better = True
    prob = 0.95

    while better:
        allowed_idx = np.array([0, 1, 2])
        dum = np.intersect1d(np.where(x[cont] == 0)[0], allowed_idx)

        if dum.size != 0:
            x_temp = np.tile(x[cont], (len(dum), 1))
            f_temp = np.zeros(len(dum))
            pa_temp = np.zeros(len(dum))

            for i in range(len(dum)):
                x_temp[i, dum[i]] = 1
                bestf_i, n_i, _, _ = fitness(x_temp[i], dirs, nproc=nproc,
                                              limits=limits, calculate_uncertainty=False)
                f_temp[i], pa_temp[i] = bestf_i, n_i
                print(f'Testing x[{dum[i]}]=1: x_seasonal = {x_temp[i][:3]}, '
                      f'fitness = {f_temp[i]:.3f}')

            print(f'x_temp (seasonal only): {x_temp[:, :3]}')
            print(f'f_temp: {f_temp}')
            best, indi = np.max(f_temp), np.argmax(f_temp)

            if (best - f[cont]) >= 0.5 * chi2.ppf(prob, df=(pa_temp[indi] - pa[cont])):
                cont += 1
                x = np.vstack((x, [x_temp[indi]]))
                f = np.vstack((f, [best]))
                pa = np.vstack((pa, [pa_temp[indi]]))
                print(f'Added component {dum[indi]}: new x = {x[cont]}, LL = {best:.3f}')
                bestf_cont, n_cont, _, _ = fitness(x[cont], dirs, nproc=nproc,
                                                    limits=limits, calculate_uncertainty=False)
                f[cont], pa[cont] = bestf_cont, n_cont
            else:
                better = False
        else:
            better = False

    return x, f


# ---------------------------------------------------------------------------
# Convergence-limit helpers
# ---------------------------------------------------------------------------

def improve_convergence_limits(run_dir, model_name, model_output_dir, ridString,
                               tighten_factor=0.7, write_to_file=False, fallback_limits=None):
    """
    Optionally tighten parameter limits based on previous best-fit values.

    Returns a dict ``{param_name: [lower, upper]}`` compatible with
    ``run_GEVt_model``.
    """
    run_dir = Path(run_dir)
    model_output_dir = Path(model_output_dir)

    limits_file = run_dir / 'limits.txt'
    param_names = ['b0', 'a0', 'g0', 'b1', 'b2', 'b3', 'b4', 'b5', 'b6',
                   'bLT', 'bCI', 'cCI', 'bN1', 'bN2', 'bP1', 'bP2', 'a1', 'a2']
    if not limits_file.exists():
        if fallback_limits is not None:
            print(f"   limits.txt not found — building from passed limits for {model_name} model")
            limits_array = np.array([fallback_limits[p] for p in param_names])
        else:
            raise FileNotFoundError(f"{limits_file} not found.")
    else:
        limits_array = np.loadtxt(limits_file)

    param_file = None
    if model_name == 'trend':
        param_file = model_output_dir / ridString / 'seasonal_params.json'
    elif model_name == 'nodal':
        param_file = model_output_dir / ridString / 'trend_params.json'
    elif model_name == 'perigean':
        param_file = model_output_dir / ridString / 'nodal_params.json'
    elif model_name == 'best':
        for fname in ['cvte_scale_params.json', 'cvte_location_params.json', 'trend_params.json']:
            candidate = model_output_dir / ridString / fname
            if candidate.exists():
                param_file = candidate
                break

    # Never tighten g0 (index 2) — already constrained by xi enforcement or physically bounded.
    # Never tighten b0/a0 (indices 0,1) — location/scale shift meaningfully between stages.
    NO_TIGHTEN = {0, 1, 2}

    if param_file and param_file.exists():
        try:
            with open(param_file) as f:
                prev_output = json.load(f)
            prev_x = np.array(prev_output.get('x', []))
            active_flags = np.array(prev_x)
            for i in range(len(limits_array)):
                if i in NO_TIGHTEN:
                    continue
                if i < len(active_flags) and active_flags[i] == 1:
                    current_range = limits_array[i, 1] - limits_array[i, 0]
                    center = prev_output['w'][i + 1]
                    limits_array[i, 0] = max(limits_array[i, 0], center - current_range / 2)
                    limits_array[i, 1] = min(limits_array[i, 1], center + current_range / 2)
            print(f"   Tightened limits around previous {model_name} model parameters (seasonal/trend params only)")
        except Exception as e:
            print(f"   Warning: Could not load previous parameters: {e}")

    if write_to_file:
        np.savetxt(run_dir / 'limits.txt', limits_array)

    limits_dict = {name: [limits_array[i, 0], limits_array[i, 1]]
                   for i, name in enumerate(param_names)}

    if model_name == 'trend':
        for p in ['bN1', 'bN2', 'bP1', 'bP2']:
            limits_dict[p] = [0, 0]
    elif model_name == 'nodal':
        # nodal-only: suppress perigean
        for p in ['bP1', 'bP2']:
            limits_dict[p] = [0, 0]
    # 'perigean_nodal' and 'best': leave all tidal bounds free

    return limits_dict
