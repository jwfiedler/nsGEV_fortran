"""
Python interface to the Fortran SCE-UA GEV optimizer.
"""
import numpy as np
from . import _sceua  # compiled Fortran extension


def run_sceua(T, Y, CI, chromosome, bounds, *,
              maxn=5000, kstop=10, pcento=0.001, ngs=3, iseed=1969):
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

    best_ll, best_params, _ = _sceua.run_sceua(
        T, Y, CI, chrom, bl, bu,
        maxn, kstop, pcento, ngs, iseed,
        calc_hessian=0
    )
    return float(best_ll), best_params


def run_sceua_with_hessian(T, Y, CI, chromosome, bounds, **kwargs):
    """
    Same as run_sceua but also returns the Hessian matrix for
    standard error estimation.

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

    best_ll, best_params, hessian = _sceua.run_sceua(
        T, Y, CI, chrom, bl, bu,
        maxn, kstop, pcento, ngs, iseed,
        calc_hessian=1
    )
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
