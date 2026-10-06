"""
Annual block definition for yearly block maxima.

A yearly block runs from the first day of ``block_start_month`` to the end of
the month before it, and is labeled by the calendar year it ENDS in. The
default (10) is the Oct-Sep water year this package has always used; a block
starting in January is the plain calendar year.

The boundary should sit in a station's quietest season, so that one storm
season (or one El Nino winter) can't supply the maximum for two neighbouring
blocks -- the Oct-Sep water year does this for winter-dominated stations, but
puts the boundary in the middle of the hurricane season at Gulf/Atlantic
stations. ``seasonal_block_start_month`` picks the boundary per station from
its fitted monthly model.
"""
import numpy as np
import pandas as pd

DEFAULT_BLOCK_START_MONTH = 10
_MONTH_ABBR = ['JAN', 'FEB', 'MAR', 'APR', 'MAY', 'JUN', 'JUL', 'AUG', 'SEP', 'OCT', 'NOV', 'DEC']


def _check(start_month):
    start_month = int(start_month)
    if not 1 <= start_month <= 12:
        raise ValueError(f"block_start_month must be 1-12, got {start_month}")
    return start_month


def block_freqs(start_month=DEFAULT_BLOCK_START_MONTH):
    """Pandas (resample, period) frequency strings for blocks starting in
    ``start_month`` -- e.g. ('YE-SEP', 'Y-SEP') for the default water year."""
    end = _MONTH_ABBR[(_check(start_month) - 2) % 12]
    return f'YE-{end}', f'Y-{end}'


def block_year(dates, start_month=DEFAULT_BLOCK_START_MONTH):
    """Block label (the calendar year the block ends in) for each date."""
    start_month = _check(start_month)
    dates = pd.DatetimeIndex(pd.to_datetime(dates))
    if start_month == 1:
        return np.asarray(dates.year)
    return np.asarray(dates.year + (dates.month >= start_month).astype(int))


def block_end(label_year, start_month=DEFAULT_BLOCK_START_MONTH):
    """Last day of the block labeled ``label_year``."""
    start_month = _check(start_month)
    if start_month == 1:
        return pd.Timestamp(int(label_year), 12, 31)
    return pd.Timestamp(int(label_year), start_month, 1) - pd.Timedelta(days=1)


def block_first_start(first_year, start_month=DEFAULT_BLOCK_START_MONTH):
    """Start date of the block that ends in ``first_year`` (its first day)."""
    start_month = _check(start_month)
    return pd.Timestamp(int(first_year) - (start_month > 1), start_month, 1)


def seasonal_block_start_month(best_params, window=3):
    """
    Quietest month for extremes, from a fitted MONTHLY model's seasonal cycle.

    Evaluates the per-block GEV hazard h(t) = [1 + xi (z - mu_s(t)) / psi_s(t)]^(-1/xi)
    over one year using only the seasonal terms (location harmonics b1-b6 and
    the annual cycle in scale a1/a2; trend, tidal and covariate terms are left
    out because they don't vary with time of year), at the level z exceeded
    once a year on average. The block starts at the middle month of the
    ``window``-month span with the least hazard.

    Returns (start_month 1-12, fraction of the year's hazard in that window).
    """
    from .stats import adjust_w_for_plotting
    w = adjust_w_for_plotting(best_params['x'], best_params['w'], return_mapping=False)
    b0, a0, xi = w[0], w[1], w[2]
    tt = np.arange(0, 1, 1 / 1200)
    mu = (b0 + w[3]*np.cos(2*np.pi*tt) + w[4]*np.sin(2*np.pi*tt) + w[5]*np.cos(4*np.pi*tt)
          + w[6]*np.sin(4*np.pi*tt) + w[7]*np.cos(8*np.pi*tt) + w[8]*np.sin(8*np.pi*tt))
    psi = a0 + w[16]*np.cos(2*np.pi*tt) + w[17]*np.sin(2*np.pi*tt)
    km = best_params['modelInfo'].get('km', 12)

    def hazard(z):
        return np.maximum(1 + xi * (z - mu) / psi, 1e-4) ** (-1 / xi)

    lo, hi = b0 - 1.0, b0 + 3.0                      # bisection on km * mean(h) = 1
    for _ in range(60):
        z = 0.5 * (lo + hi)
        if km * hazard(z).mean() > 1:
            lo = z
        else:
            hi = z
    h = hazard(z)
    monthly = np.array([h[(tt >= m / 12) & (tt < (m + 1) / 12)].mean() for m in range(12)])
    share = monthly / monthly.sum()
    half = window // 2
    win = np.array([share[[(m + k) % 12 for k in range(-half, half + 1)]].sum() for m in range(12)])
    m = int(np.argmin(win))
    return m + 1, float(win[m])
