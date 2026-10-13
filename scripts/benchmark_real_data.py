"""
Compare nsgevf (Fortran) vs Python spotpy on real tide-gauge data.

Loads data and bounds directly from the monthly pipeline config for a given station.
Data is in STND (station datum), so b0 is not offset by MHHW.

Development benchmark: it needs a completed monthly pipeline run and the
earlier pure-Python implementation (`nonstationaryGEV`, with spotpy), neither
of which ships with this package. Point to them with environment variables:

    NSGEV_MONTHLY_RUN_DIR   run directory containing output/configs/config_<id>.json
    NSGEV_PYTHON_DIR        checkout of the pure-Python implementation

Usage:
    python scripts/benchmark_real_data.py [station_id]
    python scripts/benchmark_real_data.py 59
"""

import os
import sys
import json
import time
import numpy as np
import xarray as xr
import pandas as pd
from pathlib import Path

# ── paths ──────────────────────────────────────────────────────────────────────
try:
    MONTHLY_DIR = Path(os.environ['NSGEV_MONTHLY_RUN_DIR'])
    NSGE_DIR    = Path(os.environ['NSGEV_PYTHON_DIR'])
except KeyError as missing:
    sys.exit(f"Set {missing} (see the docstring at the top of this script).")

if str(NSGE_DIR) not in sys.path:
    sys.path.insert(0, str(NSGE_DIR))

ICROMO = [1, 1, 0, 1, 0, 0, 0, 0]   # annual + semiannual + trend


# ── 1. Load config and data ────────────────────────────────────────────────────
def load_station(station_id):
    config_path = MONTHLY_DIR / 'output' / 'configs' / f'config_{station_id}.json'
    with open(config_path) as f:
        config = json.load(f)

    bounds = config['LIMITS']
    rsl_file = Path(config['RSL_FILENAME'])

    with xr.open_dataset(rsl_file) as ds:
        mhhw = float(ds.attrs.get('MHHW', 0.0))
        sl = ds['observed'].sel(time=slice('1975', '2025')).dropna('time')

    monthly_max = sl.resample(time='1ME').max().squeeze()
    t_monthly_max = sl.resample(time='1ME').map(lambda x: x.idxmax(dim='time'))
    t_monthly_max['time'] = pd.to_datetime(t_monthly_max.values)

    t_yearDay = (t_monthly_max['time'].dt.dayofyear
                 + t_monthly_max['time'].dt.hour / 24)
    t_year = t_monthly_max['time'].dt.year
    year0  = int(t_year.values[0])

    t = (t_year.values - year0) + t_yearDay.values / 366
    Y = monthly_max.values   # already in metres (STND datum)

    mask = ~np.isnan(Y) & (Y >= (np.nanmean(Y) - 3 * np.nanstd(Y)))
    t, Y = t[mask], Y[mask]

    CI = np.zeros_like(Y)

    print(f"  Station file : {rsl_file.name}")
    print(f"  MHHW         : {mhhw:.4f} m (not subtracted — b0 is in STND)")
    print(f"  Monthly maxima: {len(Y)}  (year0={year0})")
    print(f"  Y range      : {Y.min():.3f} – {Y.max():.3f} m")
    print(f"  b0 bounds    : {bounds['b0']}")
    print(f"  bLT bounds   : {bounds['bLT']}")

    return t.astype(np.float64), Y.astype(np.float64), CI.astype(np.float64), bounds


# ── 2. Fortran run ─────────────────────────────────────────────────────────────
def run_fortran(T, Y, CI, icromo, bounds):
    import nsgevf
    t0 = time.perf_counter()
    ll, params = nsgevf.run_sceua(
        T, Y, CI, icromo, bounds,
        maxn=10000, kstop=10, pcento=0.001, ngs=3, iseed=1969
    )
    elapsed = time.perf_counter() - t0
    return ll, list(params), elapsed


# ── 3. Python (spotpy) run ─────────────────────────────────────────────────────
def run_python(T, Y, CI, icromo, bounds):
    from nonstationaryGEV.sceua_optimization import gev_spot_setup
    import spotpy

    setup = gev_spot_setup(T, Y, CI, icromo, limits=bounds)
    sampler = spotpy.algorithms.sceua(
        setup, dbname='bench_py', dbformat='ram', parallel='seq', save_sim=False
    )

    t0 = time.perf_counter()
    sampler.sample(10000, ngs=3, kstop=10, pcento=0.001, peps=1e-4)
    elapsed = time.perf_counter() - t0

    results  = sampler.getdata()
    bestindex, bestobjf = spotpy.analyser.get_minlikeindex(results)
    best     = results[bestindex]
    par_cols = [n for n in best.dtype.names if n.startswith('par')]
    return -bestobjf, list(best[par_cols]), elapsed


# ── 4. Compare vs saved JSON ───────────────────────────────────────────────────
def load_saved(station_id, model='trend'):
    p = MONTHLY_DIR / 'GEV_model_output' / str(station_id) / f'{model}_params.json'
    with open(p) as f:
        d = json.load(f)
    w = d['w']
    return w[0], w[1:]   # ll, params (w[0] is log-lik)


# ── 5. Pretty-print ────────────────────────────────────────────────────────────
def compare(ll_f, p_f, t_f, ll_py, p_py, t_py, ll_saved, p_saved, icromo):
    param_names = ['b0', 'a0', 'g0']
    labels = {
        0: ['b1', 'b2'], 1: ['b3', 'b4'], 2: ['b5', 'b6'],
        3: ['bLT'], 4: ['bCI'], 5: ['cCI'], 6: ['bN1', 'bN2'], 7: ['bP1', 'bP2'],
    }
    for i, flag in enumerate(icromo):
        if flag and i in labels:
            param_names.extend(labels[i])

    w = 12
    print("\n" + "=" * 72)
    print(f"  {'Parameter':<10}  {'Fortran':>{w}}  {'Python':>{w}}  {'Saved JSON':>{w}}")
    print("  " + "-" * 68)
    for i, name in enumerate(param_names):
        vf  = p_f[i]  if i < len(p_f)     else float('nan')
        vp  = p_py[i] if i < len(p_py)    else float('nan')
        vs  = p_saved[i] if i < len(p_saved) else float('nan')
        print(f"  {name:<10}  {vf:>{w}.6f}  {vp:>{w}.6f}  {vs:>{w}.6f}")
    print("  " + "-" * 68)
    print(f"  {'log-lik':<10}  {ll_f:>{w}.4f}  {ll_py:>{w}.4f}  {ll_saved:>{w}.4f}")
    print(f"  {'time (s)':<10}  {t_f:>{w}.2f}  {t_py:>{w}.2f}  {'(cached)':>{w}}")
    if t_py > 0 and t_f > 0:
        print(f"  {'speedup':<10}  {t_py/t_f:>{w}.1f}x")
    print("=" * 72)


# ── main ───────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    station_id = sys.argv[1] if len(sys.argv) > 1 else '59'

    print(f"\nStation {station_id}  —  loading from pipeline config ...")
    T, Y, CI, bounds = load_station(station_id)

    print(f"\nRunning Fortran optimizer  (icromo={ICROMO}) ...")
    ll_f, p_f, t_f = run_fortran(T, Y, CI, ICROMO, bounds)
    print(f"  Done in {t_f:.2f}s  |  log-lik = {ll_f:.4f}")
    print(f"  b0={p_f[0]:.4f}  a0={p_f[1]:.4f}  g0={p_f[2]:.4f}")

    print(f"\nRunning Python optimizer   (icromo={ICROMO}) ...")
    ll_py, p_py, t_py = run_python(T, Y, CI, ICROMO, bounds)
    print(f"  Done in {t_py:.2f}s  |  log-lik = {ll_py:.4f}")
    print(f"  b0={p_py[0]:.4f}  a0={p_py[1]:.4f}  g0={p_py[2]:.4f}")

    print(f"\nLoading saved trend_params.json ...")
    ll_s, p_s = load_saved(station_id)
    print(f"  log-lik = {ll_s:.4f}  b0={p_s[0]:.4f}  a0={p_s[1]:.4f}  g0={p_s[2]:.4f}")

    compare(ll_f, p_f, t_f, ll_py, p_py, t_py, ll_s, p_s, ICROMO)
