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
cd ~/Projects/nsGEV_fortran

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
cd ~/Projects/nsGEV_fortran
python -m pytest tests/ -v
```

Expected output:

```
tests/test_likelihood.py::test_stationary_fit          PASSED
tests/test_likelihood.py::test_seasonal_fit            PASSED
tests/test_likelihood.py::test_hessian_positive_definite PASSED
3 passed in ~0.6s
```

---

## Quick usage

```python
import numpy as np
from nsgevf import run_sceua, run_sceua_with_hessian

# chromosome flags (8 elements): seasonal, semi-annual, tri-annual,
#   trend, covariate-loc, covariate-scale, nodal, perigean
chromosome = [1, 1, 0, 1, 0, 0, 0, 0]   # seasonal + trend

# parameter order: [mu0, g0, sigma0, b1, b2, b3, b4, bLT]
bounds = [
    (-1.0, 3.0),   # mu0
    (-0.5, 0.5),   # g0  (xi, shape)
    (0.01, 1.0),   # sigma0
    (-0.5, 0.5),   # b1
    (-0.5, 0.5),   # b2
    (-0.2, 0.2),   # b3
    (-0.2, 0.2),   # b4
    (-0.1, 0.1),   # bLT
]

T  = np.linspace(0, 50, 500)   # time in years
Y  = np.random.gumbel(1.0, 0.2, 500)
CI = np.zeros(500)             # no covariate

ll, params = run_sceua(T, Y, CI, chromosome, bounds)
print(f"log-likelihood = {ll:.4f}")
print(f"mu0={params[0]:.3f}  g0={params[1]:.3f}  sigma0={params[2]:.3f}")

# with Hessian (for standard errors)
ll, params, H = run_sceua_with_hessian(T, Y, CI, chromosome, bounds)
se = np.sqrt(np.diag(np.linalg.inv(-H)))
```

---

## Rebuilding after Fortran edits

Because the package is installed in editable mode, meson-python rebuilds the
extension automatically the next time Python imports `nsgevf`.  To force a manual
rebuild:

```bash
cd ~/Projects/nsGEV_fortran
FC=/path/to/gfortran ninja -C build/cp312
```

or simply re-run the pip install command.
