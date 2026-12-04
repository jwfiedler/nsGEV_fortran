"""
Python interface to the Fortran SCE-UA GEV optimizer.
"""
import numpy as np
from . import _sceua  # compiled Fortran extension


def _prep_extra(CI_extra, n, bounds):
    """Additional location covariates as an (n, max(k, 1)) Fortran array, k, and their bounds.

    ``CI_extra`` is None, shape (n,) for one covariate, or (n, k). Bounds come
    from ``bounds['bX']`` -- one [lower, upper] pair for all, or a list of k
    pairs -- and default to ``bounds['bCI']``.
    """
    if CI_extra is None:
        return np.zeros((n, 1), dtype=np.float64, order='F'), 0, np.empty(0), np.empty(0)
    X = np.asarray(CI_extra, dtype=np.float64)
    if X.ndim == 1:
        X = X[:, None]
    if X.ndim != 2 or X.shape[0] != n:
        raise ValueError(f"CI_extra must have shape (n,) or (n, k) with n={n}; got {X.shape}")
    k = X.shape[1]
    if k > MAX_EXTRA_COVARIATES:
        raise ValueError(f"at most {MAX_EXTRA_COVARIATES} extra covariates are supported; got {k}")
    if not np.all(np.isfinite(X)):
        raise ValueError("CI_extra contains NaN or inf")
    b = np.asarray(bounds.get('bX', bounds['bCI']), dtype=np.float64)
    if b.ndim == 1:
        b = np.tile(b, (k, 1))
    if b.shape != (k, 2):
        raise ValueError(f"bounds['bX'] must be one [lower, upper] pair or {k} of them")
    if k == 0:
        return np.zeros((n, 1), dtype=np.float64, order='F'), 0, np.empty(0), np.empty(0)
    return np.asfortranarray(X), k, b[:, 0], b[:, 1]


def _check_fortran_ok(best_ll):
    if best_ll == -np.finfo(np.float64).max:
        raise RuntimeError("run_sceua refused the call: the parameter count does not match the "
                           "chromosome and extra covariates (see the message printed above)")


# Must match MAXCOV in fortran/gev_module.f90; 18 + MAXCOV must fit MAXPAR (24) in sceua.f90.
MAX_EXTRA_COVARIATES = 4


def run_sceua(T, Y, CI, chromosome, bounds, *,
              maxn=5000, kstop=10, pcento=0.001, ngs=3, iseed=1969, CI_extra=None):
    """
    Fit a nonstationary GEV model using SCE-UA optimization.

    Parameters
    ----------
    T : array_like, shape (n,)
        Time vector in fractional years.
    Y : array_like, shape (n,)
        Block maxima (monthly or yearly sea-level maxima, metres).
    CI : array_like, shape (n,)
        Covariate time series (e.g. MMA). Pass zeros if unused.
    CI_extra : array_like, shape (n,) or (n, k), optional
        Additional location covariates, each with its own coefficient:
        mu gains bX1*CI_extra[:, 0] + ... + bXk*CI_extra[:, k-1]. Their
        coefficients are the last k entries of the returned parameter vector,
        after every chromosome-controlled parameter, so None (the default)
        gives exactly the original model. Bounds: ``bounds['bX']`` (one pair
        for all, or k pairs), else ``bounds['bCI']``.
    chromosome : array_like, shape (8,) or (9,), dtype int
        Binary flags activating model components:
          [annual, semiannual, quarterly, trend, cov_location,
           cov_scale, nodal, perigean, scale_seasonal]
        A length-8 chromosome (no scale_seasonal flag) is still accepted
        for backward compatibility -- the ninth flag is treated as 0.
    bounds : dict
        Parameter bounds keyed by name. Required keys (in order):
          b0, a0, g0, [b1, b2], [b3, b4], [b5, b6], [bLT],
          [bCI], [cCI], [bN1, bN2], [bP1, bP2], [a1, a2]
        Each value is [lower, upper]. Only the keys needed for whichever
        chromosome flags are active must be present.
    maxn : int
        Maximum number of likelihood evaluations.
    kstop : int
        Shuffling loops without improvement before stopping.
    pcento : float
        Required fractional improvement over kstop loops.
    ngs : int
        Number of complexes.
    iseed : int
        Random seed.

    Returns
    -------
    best_ll : float
        Best log-likelihood (positive).
    best_params : ndarray
        Best-fit parameter vector.
    """
    T   = np.asarray(T,          dtype=np.float64)
    Y   = np.asarray(Y,          dtype=np.float64)
    CI  = np.asarray(CI,         dtype=np.float64)
    chrom = np.asarray(chromosome, dtype=np.int32)

    bl, bu = _build_bounds(chrom, bounds)
    X, k, xl, xu = _prep_extra(CI_extra, len(T), bounds)
    bl, bu = np.r_[bl, xl], np.r_[bu, xu]

    best_ll, best_params, _ = _sceua.run_sceua(
        T, Y, CI, chrom, bl, bu,
        maxn, kstop, pcento, ngs, iseed,
        calc_hessian=0, cix_in=X, ncovx_in=k
    )
    _check_fortran_ok(best_ll)
    return float(best_ll), best_params


def run_sceua_with_hessian(T, Y, CI, chromosome, bounds, **kwargs):
    """
    Same as run_sceua but also returns the Hessian matrix for
    standard error estimation. Accepts the same keyword arguments,
    including ``CI_extra``.

    Returns
    -------
    best_ll : float
    best_params : ndarray
    hessian : ndarray, shape (nopt, nopt)
        Hessian of the negative log-likelihood at best_params.
        Invert with np.linalg.inv to get the covariance matrix;
        take sqrt of diagonal for standard errors.
    """
    T   = np.asarray(T,          dtype=np.float64)
    Y   = np.asarray(Y,          dtype=np.float64)
    CI  = np.asarray(CI,         dtype=np.float64)
    chrom = np.asarray(chromosome, dtype=np.int32)

    maxn    = kwargs.get('maxn',    5000)
    kstop   = kwargs.get('kstop',   10)
    pcento  = kwargs.get('pcento',  0.001)
    ngs     = kwargs.get('ngs',     3)
    iseed   = kwargs.get('iseed',   1969)

    bl, bu = _build_bounds(chrom, bounds)
    X, k, xl, xu = _prep_extra(kwargs.get('CI_extra'), len(T), bounds)
    bl, bu = np.r_[bl, xl], np.r_[bu, xu]

    best_ll, best_params, hessian = _sceua.run_sceua(
        T, Y, CI, chrom, bl, bu,
        maxn, kstop, pcento, ngs, iseed,
        calc_hessian=1, cix_in=X, ncovx_in=k
    )
    _check_fortran_ok(best_ll)
    return float(best_ll), best_params, hessian


# Ordered parameter names matching the Fortran unpacking sequence
_PARAM_ORDER = ['b0', 'a0', 'g0',
                'b1', 'b2',   # annual (icromo[0])
                'b3', 'b4',   # semiannual (icromo[1])
                'b5', 'b6',   # quarterly, 4 cycles/yr (icromo[2])
                'bLT',        # trend (icromo[3])
                'bCI',        # covariate location (icromo[4])
                'cCI',        # covariate scale (icromo[5])
                'bN1', 'bN2', # nodal (icromo[6])
                'bP1', 'bP2', # perigean (icromo[7])
                'a1', 'a2']   # annual seasonal in scale (icromo[8])

_CHROM_PARAMS = {
    0: ['b1', 'b2'],
    1: ['b3', 'b4'],
    2: ['b5', 'b6'],
    3: ['bLT'],
    4: ['bCI'],
    5: ['cCI'],
    6: ['bN1', 'bN2'],
    7: ['bP1', 'bP2'],
    8: ['a1', 'a2'],
}

# (chromosome flag index, [compact-w param names]) in Fortran-unpacking order --
# same information as _CHROM_PARAMS, as an ordered list instead of a dict, for
# callers that need to walk the sequence in order (e.g. building a compact w
# vector's index map). This used to be hand-copied in analysis.py and (twice)
# in models.py; those now import it from here so there is exactly one place
# that defines the chromosome layout.
_CHROM_PARAM_SEQUENCE = [(i, _CHROM_PARAMS[i]) for i in sorted(_CHROM_PARAMS)]


def _build_bounds(chromosome, bounds):
    """Build bl and bu arrays in the order Fortran expects."""
    active = ['b0', 'a0', 'g0']
    for i, params in _CHROM_PARAMS.items():
        if i < len(chromosome) and chromosome[i] == 1:
            active.extend(params)

    bl = np.array([bounds[p][0] for p in active], dtype=np.float64)
    bu = np.array([bounds[p][1] for p in active], dtype=np.float64)
    return bl, bu
