# nsgevf

Nonstationary GEV analysis with a Fortran SCE-UA optimizer.  
Original Fortran code by Melisa Mendez, translated to free-form Fortran 90.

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

# Model terms, 9 flags: annual, semiannual, triannual, trend,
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

## Rebuilding after Fortran edits

Because the package is installed in editable mode, meson-python rebuilds the
extension automatically the next time Python imports `nsgevf`.  To force a manual
rebuild:

```bash
cd /path/to/nsGEV_fortran
FC=/path/to/gfortran ninja -C build/cp312
```

or simply re-run the pip install command.
