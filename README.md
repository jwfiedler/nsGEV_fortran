# nsgevf

Nonstationary GEV analysis of sea-level extremes, with a Fortran SCE-UA optimizer.  
Adapted from Fortran and MATLAB code by Melisa Menéndez; see [Origins and credits](#origins-and-credits).

`nsgevf` fits generalized extreme value (GEV) distributions to tide-gauge block
maxima whose parameters vary in time with the seasons, a long-term trend, the
nodal and perigean tidal cycles, and a covariate (a climate index or the
station's own mean monthly anomaly). It provides:

- a compiled likelihood and SCE-UA global optimizer (`run_sceua`), with the
  Hessian for standard errors;
- a model-selection pipeline that adds terms one at a time and keeps those the
  data support;
- block-maxima extraction from hourly records, at monthly or yearly resolution;
- time-dependent return levels with confidence intervals, and per-component
  summaries of a fitted model.

It is the shared engine for the [nsGEV_CI](https://github.com/jwfiedler/nsGEV_CI)
(climate-index covariates) and [nsGEV_MMA](https://github.com/jwfiedler/nsGEV_MMA)
(mean-monthly-anomaly covariate) analyses, whose `batch_gev_analysis.py`
scripts drive it across many stations.

---

## The model

Block maxima follow a GEV distribution whose location and scale vary in time;
*t* is in years since the start of the record.

**Location**

```
μ(t) = b0·exp(bLT·t)                                       base level and trend
     + b1·cos(2πt) + b2·sin(2πt)                           annual cycle
     + b3·cos(4πt) + b4·sin(4πt)                           semiannual cycle
     + b5·cos(8πt) + b6·sin(8πt)                           quarterly cycle
     + bN1·cos(2πt/18.61) + bN2·sin(2πt/18.61)             nodal cycle
     + bP1·cos(2πt/4.425) + bP2·sin(2πt/4.425)             perigean cycle
     + bCI·C(t)                                            covariate
     + bX1·X1(t) + … + bXk·Xk(t)                           extra covariates (k ≤ 4)
```

The three seasonal cycles have periods of 12, 6 and 3 months. The trend
multiplies the base level, so its rate in sea-level units is
`b0·bLT·exp(bLT·t)`.

**Scale**

```
ψ(t) = a0 + a1·cos(2πt) + a2·sin(2πt)                      base scale and annual cycle
          + cCI·C(t)                                       covariate
```

**Shape**: ξ, constant.

Every term except the base level, base scale and shape is optional; model
selection decides which a station keeps. The extra covariates are the
exception: they are fit when you supply them, and model selection does not
consider them (see [Extra covariates](#extra-covariates)).

---

## Model selection

`nsgevf.models` builds a station's model in stages, each compared with the
previous one by a likelihood-ratio test at the 5% level:

1. **Seasonal cycle in location** (stepwise over the three harmonics)
2. **Seasonal cycle in scale** (monthly models only)
3. **Long-term trend**
4. **Nodal, perigean, or both**
5. **Covariate in location**, then optionally in scale. With several candidate
   climate indices, the best by log-likelihood is chosen among those whose raw
   lagged correlation with the residual is significant and at least 0.10.

Each stage tests one group of terms against the model selected so far. Every
stage is saved (`seasonal_params.json`, `trend_params.json`, …) along with the
selected model:

| File | Contents |
|---|---|
| `best_params.json` | `x` (flags), `w` (log-likelihood + parameters), `mio` (parameter covariance), `standard_error`, and `modelInfo` (times, block maxima, covariate series and name, lag, `year0`, `STNDtoMHHW`, `km`) |
| `model_comparison.json` | Candidate-covariate comparison and the test against the no-covariate baseline |
| `RL_best.nc` | Return levels by year and return period, with 95% confidence bounds |

### How a fitted model is stored

Which optional terms are active is recorded in `x`, a list of nine on/off flags
(the "chromosome"). The fitted values are in `w`: the log-likelihood first,
then the parameters of the active terms only, in flag order.

| Flag | Term | Parameters |
|---|---|---|
| 0 | Annual cycle (location) | `b1`, `b2` |
| 1 | Semiannual cycle (location) | `b3`, `b4` |
| 2 | Quarterly cycle (location) | `b5`, `b6` |
| 3 | Trend | `bLT` |
| 4 | Covariate in location | `bCI` |
| 5 | Covariate in scale | `cCI` |
| 6 | Nodal cycle | `bN1`, `bN2` |
| 7 | Perigean cycle | `bP1`, `bP2` |
| 8 | Annual cycle in scale | `a1`, `a2` |

`b0`, `a0` and `ξ` are always present and come first in `w`, after the
log-likelihood. `nsgevf.stats.adjust_w_for_plotting(x, w)` expands `w` to a
fixed 18-slot layout with zeros for inactive terms. Coefficients of any
[extra covariates](#extra-covariates) come last in `w` and occupy elements 18
onward of the expanded layout.

This is the storage order only; terms are tested in the order listed under
Model selection.

### Yearly models

A yearly model (`TIMESCALE: "yearly"`, one maximum per block, `km = 1`) has no
seasonal terms. It is normally conditioned on a monthly fit: the trend and the
nodal and perigean terms are constrained to the monthly estimates
(`FIXED_TIDAL_PARAMS`), and the covariate and lag chosen by the monthly model
are offered to the yearly model, averaged over each block, and kept only if
the yearly likelihood-ratio test supports them.

Blocks begin in `BLOCK_START_MONTH` and are labeled by the year they end in.
The package default is 10, the October–September water year, so that configs
written before the setting existed are read as they were fit. The nsGEV_CI and
nsGEV_MMA scripts pass 5, the May–April meteorological year used by NOAA's
annual high tide flooding outlook. `nsgevf.blocks.seasonal_block_start_month`
offers a station-specific alternative from a fitted monthly model: the middle
of the three-month window with the lowest probability of an extreme. A
boundary outside the active storm season keeps one season, or one ENSO event,
inside a single block.

---

## Modules

| Module | Purpose |
|---|---|
| `core` | `run_sceua`, `run_sceua_with_hessian`: the Fortran likelihood and optimizer |
| `models` | Staged model selection; reading and writing fitted models |
| `runGEVsceua` | Run the whole pipeline for the stations in a config file |
| `io` | Station files, datums, monthly and yearly block maxima |
| `blocks` | Yearly block definitions and the automatic block start month |
| `correlation` | Climate-index and MMA covariates, lag search |
| `stats` | Time-dependent return levels, confidence intervals, NetCDF output |
| `analysis` | Per-year return-level series, component amplitudes, return-level curves for chosen years |
| `plotting` | Return-level and location-component figures |
| `tsunami_detect` | Flag tsunami-contaminated hours for exclusion (`python -m nsgevf.tsunami_detect --help`) |
| `optimization` | Fitness wrapper and parameter-limit helpers used by `models` |

---

## Requirements

| Requirement | Version |
|---|---|
| Python | ≥ 3.9 |
| NumPy | ≥ 1.23 |
| gfortran | ≥ 9 (must match Python's architecture) |
| meson-python | ≥ 0.15 |
| ninja | any recent |

The package is built with **meson-python** and **f2py**.  
A C compiler (gcc/clang/MSVC) is also needed for the f2py runtime object.

---

## Installation

### macOS (Anaconda / conda)

Anaconda on macOS ships an x86_64 Python even on Apple Silicon (Rosetta).  
The system Homebrew gfortran is arm64 and **cannot** be used — it will produce a
linker architecture mismatch.  Install the matching x86_64 gfortran from conda-forge:

```bash
conda install -n <your-env> -c conda-forge gfortran meson-python meson ninja -y
```

Then build and install in editable mode (so edits to `.f90` and `.py` files take
effect immediately):

```bash
conda activate <your-env>
cd /path/to/nsGEV_fortran

FC=/path/to/anaconda3/envs/<your-env>/bin/gfortran \
  pip install -e . --no-build-isolation
```

`--no-build-isolation` is required so meson-python finds the already-installed
numpy in your environment instead of downloading a fresh copy.

The `-B/Library/Developer/CommandLineTools/usr/bin` flag is added automatically by
`meson.build` on macOS so the system linker (`ld`) is used instead of the old
Anaconda one (which cannot read the macOS 14+ SDK `.tbd` files).

#### Confirm the right gfortran is used

```bash
which gfortran          # should be inside your conda env
gfortran --version      # should say x86_64
python -c "import platform; print(platform.machine())"   # x86_64
```

If `gfortran` is not on your PATH after activating the env, set `FC` explicitly as
shown above.

---

### Linux

Standard conda or system gfortran works:

```bash
conda install -n <your-env> -c conda-forge gfortran meson-python meson ninja -y
conda activate <your-env>
cd /path/to/nsGEV_fortran
pip install -e . --no-build-isolation
```

---

### Windows

Install gfortran via MSYS2/mingw-w64 or conda-forge, then:

```powershell
conda activate <your-env>
cd C:\path\to\nsGEV_fortran
pip install -e . --no-build-isolation
```

Make sure `gfortran` is on your PATH before running pip.

---

## Verifying the build

```bash
cd /path/to/nsGEV_fortran
python -m pytest tests/ -v
```

The suite uses synthetic data only (no station files or network access) and covers:

| File | What it checks |
|---|---|
| `test_likelihood.py` | Fortran likelihood and SCE-UA optimizer, Hessian |
| `test_blocks.py` | Yearly block labels for any start month; automatic choice of the quietest season |
| `test_yearly_maxima.py` | Yearly block maxima from an hourly record: default water year, custom blocks, partial blocks, gaps |
| `test_return_levels.py` | Return levels: exact block quantiles for yearly models, analytic checks for monthly |
| `test_trend_model.py` | Trend step when the trend is pinned from the monthly fit |
| `test_multi_covariate.py` | Extra location covariates: recovery, Hessian, bounds, layout, return levels, storage; fits without them unchanged |

---

## Quick usage

```python
import numpy as np
from nsgevf import run_sceua, run_sceua_with_hessian

# Synthetic monthly maxima: 50 years, annual cycle, slow upward trend
rng = np.random.default_rng(0)
T = np.arange(600) / 12                       # time in years since the record start
Y = (1.0 * np.exp(0.002 * T) + 0.10 * np.cos(2 * np.pi * T)
     + rng.gumbel(0.0, 0.08, T.size))         # metres
CI = np.zeros_like(T)                         # covariate (unused here)

# Model terms, 9 flags: annual, semiannual, quarterly, trend,
#   covariate-in-location, covariate-in-scale, nodal, perigean, seasonal-in-scale
chromosome = [1, 0, 0, 1, 0, 0, 0, 0, 0]      # annual cycle + trend

# Bounds are keyed by parameter name; only the active terms are needed.
# Location: mu(t) = b0*exp(bLT*t) + b1*cos(2*pi*t) + b2*sin(2*pi*t) + ...
bounds = {
    'b0':  [0.5, 1.5],      # location
    'a0':  [0.01, 0.5],     # scale
    'g0':  [-0.5, 0.5],     # shape (xi)
    'b1':  [-0.5, 0.5],     # annual cosine
    'b2':  [-0.5, 0.5],     # annual sine
    'bLT': [-0.01, 0.02],   # trend
}

ll, params = run_sceua(T, Y, CI, chromosome, bounds)
b0, a0, xi, b1, b2, bLT = params
print(f"log-likelihood = {ll:.2f}")
print(f"b0={b0:.3f}  a0={a0:.3f}  xi={xi:+.3f}  annual amp={np.hypot(b1, b2):.3f}  bLT={bLT:.4f}")

# With the Hessian of the negative log-likelihood, for standard errors
ll, params, H = run_sceua_with_hessian(T, Y, CI, chromosome, bounds)
se = np.sqrt(np.diag(np.linalg.inv(H)))
print("standard errors:", np.round(se, 4))
```

---

## Running the pipeline

`runGEVsceua` runs every stage for the stations named in a JSON config:

```bash
python -m nsgevf.runGEVsceua --config config_<station_id>.json
```

Required keys: `BASE_DIR` (run directory), `RSL_FILENAME` (hourly sea-level
NetCDF), `STATION_IDS`, `MODEL_TYPE` (`MMA`, `CLIMATE_INDICES` or
`LAG_CLIMATE_INDICES`), `COVARIATE`, and `LIMITS` (bounds for every parameter).
Common optional keys: `TIMESCALE`, `BLOCK_START_MONTH`, `LOCATION_ONLY`,
`RETURN_PERIOD`, `MONTHLY_CI_DIR`, `FIXED_TIDAL_PARAMS`, `FLAGGED_TSUNAMIS_CSV`.

In practice these configs are written by `scripts/batch_gev_analysis.py` in
nsGEV_CI or nsGEV_MMA, which also prepares the data and covariates.

---

## Return levels

```python
import json
from nsgevf.stats import getTimeDependentReturnValue

bp = json.load(open('best_params.json'))
mi = bp['modelInfo']
years, RL, upper, lower = getTimeDependentReturnValue(
    mi['t'], mi['covariate'], bp['w'], bp['x'], [2, 10, 100], bp['mio'],
    errorCalculation=True, km=mi['km'])
# RL[i, j]: level for return period i in year years[j] + mi['year0'] (m, station datum)
```

Conventions worth knowing:

- **Return period.** A *T*-year level is the level with an expected 1/*T*
  exceedances per year. For rare levels this equals an annual exceedance
  probability of 1/*T*; the two differ for return periods near or below a year.
- **Monthly models (`km = 12`)** integrate over each calendar year, so the
  seasonal cycle and within-year covariate changes are included. Return periods
  below one year are meaningful (levels reached several times a year).
- **Yearly models (`km = 1`)** evaluate each block at its own time and its own
  covariate value, which is exactly how the model was fit. Return periods
  below one year have no meaning for annual maxima.
- **Datum.** Levels are relative to the station datum; subtract
  `modelInfo['STNDtoMHHW']` for levels above MHHW.

`nsgevf.analysis.get_amplitudes_and_tseries` gives each component's
contribution to a chosen return level through time, and `get_yeartuple_RL`
gives return-level curves for two snapshot years.

---

## Extra covariates

Up to four extra covariates can be added to the location, each with its own
coefficient, series and timing: for example ONI at *t* as `C(t)` and
sea-level anomaly at *t* − 1 as `X1(t)`. They are not flags in the chromosome;
they are fit whenever they are passed, and model selection (`nsgevf.models`)
and the pipeline consider only the single covariate `C(t)`.

```python
import numpy as np
from nsgevf import run_sceua_with_hessian
from nsgevf.stats import getTimeDependentReturnValue

X = np.column_stack([msla_lag1])          # (n, k), k ≤ 4; an (n,) array also works
bounds['bX'] = [-0.2, 0.2]                # one pair for all, or one pair per column
ll, params, H = run_sceua_with_hessian(T, Y, oni, chromosome, bounds, CI_extra=X)

# Return levels: C(t) first, then the extras
CV = np.column_stack([oni, X])            # (n, 1 + k)
w = [ll, *params]
years, RL, upper, lower = getTimeDependentReturnValue(
    T, CV, w, chromosome, [2, 10, 100], np.linalg.inv(H), km=12)
```

- **Bounds** come from `bounds['bX']`, else from `bounds['bCI']`.
- **Parameters.** The extra coefficients follow every flagged parameter in
  `params` and in the Hessian. Without `CI_extra`, fits are exactly as before.
- **Storing a model.** Add `covariateExtra` to `modelInfo` (one list of n
  values per extra covariate, in coefficient order), and optionally
  `covariateExtraNames` and `covariateExtraLags`.
  `nsgevf.stats.covariate_series(modelInfo)` builds the (n, 1 + k) array, and
  `save_model_to_netcdf`, `analysis.get_amplitudes_and_tseries` (which adds an
  `RL_CI_extra` component) and `plotting.plot_location` use it.

---

## Limitations

- **Independence.** Standard errors and likelihood-ratio tests treat block
  maxima as independent. Monthly maxima are autocorrelated, and high months can
  cluster within a year, so monthly-model confidence intervals are too narrow
  and short-return-period levels can be too high where clustering is strong.
- **Heavy tails from short records.** Where one or two events dominate (ξ above
  ~0.3 with a few decades of data), long-return-period levels are poorly
  constrained and sensitive to how blocks are defined.
- **Yearly block timing.** Yearly blocks are placed at whole-year times when
  the fixed tidal cycles are evaluated, not at the block midpoint, an offset of
  up to a few months.
- **Extra covariates.** The model pipeline currently doesn't test for lags or significance of any secondary covariates - this needs to be tested outside of the pipeline. You can do this by refitting with the extra covariates and comparing the log-likelihoods to see if the extra terms are warranted. Use orthogonal covariates (i.e. remove ENSO signal from MSLA) to make each coefficient have interpretable meaning. As it is likely easy to overfit with this, use caution, tread lightly, and good luck.

---

## Rebuilding after Fortran edits

Because the package is installed in editable mode, meson-python rebuilds the
extension automatically the next time Python imports `nsgevf`.  To force a manual
rebuild:

```bash
cd /path/to/nsGEV_fortran
FC=/path/to/gfortran ninja -C build/cp312
```

or simply re-run the pip install command.

---

## Origins and credits

- The GEV likelihood and model structure are adapted from Fortran code by
  **Melisa Menéndez**, used with her permission on condition of attribution.
- The return-level routines are Python ports of her MATLAB code, as updated by
  **Ayesha Genz** and **John Marra**.
- The optimizer is a Fortran 90 conversion of the SCE-UA code by
  **Qingyun Duan** (Duan, Sorooshian and Gupta, 1992).
- The model-selection pipeline, block-maxima and yearly-block code, covariate
  handling, analysis utilities and tests are by **Julia Fiedler**.

See [`NOTICE`](NOTICE) for details and references, and [`LICENSE`](LICENSE)
(MIT) for terms.
