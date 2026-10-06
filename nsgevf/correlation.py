"""
correlation.py — Climate-index covariate retrieval, lag-correlation analysis,
                 and the CSV upsert helper.
"""

import contextlib
import fcntl
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.signal import detrend
from scipy.stats import t as t_dist, linregress

from .blocks import DEFAULT_BLOCK_START_MONTH, block_freqs


@contextlib.contextmanager
def _locked_read(csv_path):
    """
    Shared (read) lock on a '.<name>.lock' file next to csv_path, matching the
    exclusive lock batch_gev_analysis.py's compute_and_save_mma/_msla take
    while rewriting the same CSV under parallel --jobs workers. Blocks only
    while a writer holds the exclusive lock; concurrent readers don't block
    each other. Best-effort: proceeds unlocked if the lock file can't be
    created (e.g. read-only mount).
    """
    csv_path = Path(csv_path)
    lock_path = csv_path.parent / f'.{csv_path.name}.lock'
    try:
        f = open(lock_path, 'w')
    except OSError:
        yield
        return
    try:
        fcntl.flock(f, fcntl.LOCK_SH)
        yield
    finally:
        fcntl.flock(f, fcntl.LOCK_UN)
        f.close()


@contextlib.contextmanager
def _locked_write(csv_path):
    """
    Exclusive lock on a '.<name>.lock' file next to csv_path. Mirrors
    batch_gev_analysis.py's `_locked` used for the shared covariates/MMA.csv
    read-modify-write. Without this, concurrent --jobs workers calling
    upsert_correlation_results race on CI_correlation_results.csv: each reads
    the whole file, adds its own station's rows, and rewrites the whole file,
    so a writer whose read predates another worker's write silently clobbers
    that worker's just-added rows on its own overwrite (a classic lost-update
    race). Found via Honolulu/Neah Bay (among 100+ affected stations in one
    --jobs 6 batch): a worker's own upsert would report success, but a
    concurrent worker's overwrite moments later erased it, so downstream lag
    lookups and the correlation gate saw "no data" for a station that had, in
    fact, just written its own results.
    """
    csv_path = Path(csv_path)
    lock_path = csv_path.parent / f'.{csv_path.name}.lock'
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, 'w') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def climate_indices_norm_filename(covariate_names):
    """
    Filename for the normalized-climate-indices CSV for a given covariate
    set, e.g. ['ONI', 'AO', 'PDO'] -> 'climate_indices_norm_ao_oni_pdo.csv'.

    Keyed by the (sorted, so order-independent) set of covariates rather than
    a fixed name, because make_normed_climate_indices_csv normalizes each
    index over the date window common to just that covariate set -- e.g. SAM
    only starts in 1979 while ENSO indices go back to ~1950, so a station
    using SAM needs a different (later-starting) normalization window than
    one that doesn't. Different stations in the same parallel batch run can
    have different (basin/hemisphere-restricted) covariate lists, so a fixed
    shared filename would let concurrent workers race to overwrite each
    other's file with the wrong window/columns.
    """
    return 'climate_indices_norm_' + '_'.join(sorted(c.lower() for c in covariate_names)) + '.csv'


# ---------------------------------------------------------------------------
# CSV persistence
# ---------------------------------------------------------------------------

def upsert_correlation_results(CI_dir, new_df, timescale='monthly'):
    """
    Write correlation lag results to CSV, replacing any existing rows for the
    same (stationID, climateIndex) combinations so stale entries never accumulate.
    Supports both 'stationID' (new) and 'recordID' (legacy) column names.
    """
    suffix = '_yearly' if timescale == 'yearly' else ''
    csv_path = Path(CI_dir) / f'CI_correlation_results{suffix}.csv'

    # Determine which ID column name is in use
    id_col = 'stationID' if 'stationID' in new_df.columns else 'recordID'

    with _locked_write(csv_path):
        if csv_path.exists() and csv_path.stat().st_size > 0:
            try:
                existing = pd.read_csv(csv_path)
                # Normalize column name in existing CSV to match new_df
                existing_id_col = 'stationID' if 'stationID' in existing.columns else 'recordID'
                if existing_id_col != id_col:
                    existing = existing.rename(columns={existing_id_col: id_col})
                # Drop any corrupted rows (e.g. from a pre-fix concurrent-write
                # collision) with a missing ID rather than crashing on them.
                existing = existing[existing[id_col].notna()].copy()
                existing[id_col] = existing[id_col].astype(float).astype(int).astype(str)
                new_df = new_df.copy()
                new_df[id_col] = new_df[id_col].astype(float).astype(int).astype(str)
                mask = existing.set_index([id_col, 'climateIndex']).index.isin(
                    new_df.set_index([id_col, 'climateIndex']).index
                )
                existing = existing[~mask]
                combined = pd.concat([existing, new_df], ignore_index=True)
            except pd.errors.EmptyDataError:
                combined = new_df.copy()
        else:
            combined = new_df.copy()

        # Deduplicate — keep the last entry for each (stationID, climateIndex) pair
        combined = combined.drop_duplicates(subset=[id_col, 'climateIndex'], keep='last')

        combined.to_csv(csv_path, index=False)
        print(f"   Updated CI_correlation_results.csv "
              f"({len(new_df)} row(s) upserted, {len(combined)} total rows)")


# ---------------------------------------------------------------------------
# p-value helper
# ---------------------------------------------------------------------------

def calculate_p_value(r, n):
    """Two-tailed p-value for a Pearson correlation coefficient."""
    if r is None or np.isnan(r):
        return np.nan
    t_stat = r * np.sqrt((n - 2) / (1 - r ** 2))
    return 2 * (1 - t_dist.cdf(abs(t_stat), df=n - 2))


# ---------------------------------------------------------------------------
# Covariate retrieval
# ---------------------------------------------------------------------------

def get_covariate(t_monthly_max, CI_dir, CIname='PMM', recordID=None, interpolate=True, period='M',
                  monthly_ci_dir=None, min_corr=0.10, covariate_names=None,
                  block_start_month=DEFAULT_BLOCK_START_MONTH):
    """
    Retrieve and (optionally) lag-shift a normalized climate index to align
    with the monthly- or yearly-maxima dates.

    Parameters
    ----------
    t_monthly_max : array-like of datetime
        Dates corresponding to the maxima (monthly or yearly).
    CI_dir : Path
        Directory containing the normalized-climate-indices CSV (and, for the
        monthly case, ``CI_correlation_results.csv``) -- see covariate_names.
    CIname : str
        Column name of the climate index.
    covariate_names : list of str or None
        The full covariate set this run was configured with (config['COVARIATE']),
        used to build the normalized-indices filename via
        climate_indices_norm_filename -- see that function's docstring for why
        it's keyed by the covariate set rather than fixed. Pass None to fall
        back to the legacy fixed filename 'climate_indices_norm.csv' (e.g. for
        standalone/notebook use where a single shared file is fine).
    recordID : int or None
        If provided, the lag is looked up from the correlation CSV and applied.
        Pass ``None`` to skip the lag (e.g. during the correlation search).
    interpolate : bool
        Whether to interpolate missing values.  Set ``False`` for correlation
        calculations to preserve NaNs.
    period : str
        ``'M'`` for monthly alignment (default) or ``'Y'`` for yearly.
        When ``'Y'``, the lag-shifted *monthly* series is resampled to
        yearly-block means (blocks start in ``block_start_month``; default
        Oct-Sep water year) — see ``monthly_ci_dir`` below.
    monthly_ci_dir : Path or None
        Only used when ``period == 'Y'``. Directory holding the *monthly*
        model's ``CI_correlation_results.csv`` (typically
        ``RUN_DIR_MONTHLY/covariates``, a different directory than ``CI_dir``
        for a yearly run). When given, the lag is sourced from the monthly
        correlation search — which has ~12x the observations to reliably
        determine it — and applied to the raw monthly series *before*
        resampling to yearly-block means. This preserves sub-annual lag
        precision (empirically, most climate-index lags are well under a
        year) that resampling to annual means first and then independently
        searching whole-year shifts cannot represent. Mirrors
        ``get_covariate_MMA``'s ``mma_sampling='yearly-avg'`` shift-then-average
        pattern. When ``None``, falls back to the old behavior: an
        independent lag search against ``CI_dir/CI_correlation_results_yearly.csv``,
        resampled to calendar-year means before shifting by whole years.
    min_corr : float
        Minimum |correlation| (from the correlation-search CSV's ``max_corr``
        column) required to trust the searched lag. Below this, ``lag`` is
        forced to 0 rather than applying a weakly-supported shift — searching
        many lags x several climate indices means some spurious "significant"
        (by p-value) but practically weak peak will turn up by chance, and a
        long lag built on such a peak is more likely noise than a real
        teleconnection. Does not affect the covariate's inclusion/significance
        in the GEV fit itself, only which lag gets applied if it is included.
    block_start_month : int
        First month of each yearly block (period == 'Y' with monthly_ci_dir
        only), matching the block maxima -- see nsgevf.blocks. Default 10.

        Matches ``_correlation_gate``'s ``min_r=0.10`` in models.py (Cohen's
        "small effect" floor) -- previously this was a separate, stricter
        0.15 threshold, so a covariate could be *selected* because
        ``_correlation_gate`` found its lagged correlation significant and
        above 0.10, then silently get fit with lag=0 anyway because that same
        correlation fell short of this function's own 0.15 bar. Found via a
        172-station audit: 34 stations (~20%) had a selected covariate with a
        genuine r in [0.10, 0.15) at a nonzero lag that was being discarded
        this way, spanning many regions (Gulf/Atlantic coast, Alaska, Japan,
        South Pacific) -- not an isolated case. Aligning the two thresholds
        means a covariate that clears selection also gets its lag trusted.

    Returns
    -------
    covariate : np.ndarray  (1-D)
    lag : int
    """
    CI_dir = Path(CI_dir)
    norm_filename = climate_indices_norm_filename(covariate_names) if covariate_names else 'climate_indices_norm.csv'
    df = pd.read_csv(CI_dir / norm_filename, parse_dates=['time'])

    # Which directory's correlation results supply the lag: for the yearly
    # case with monthly_ci_dir given, always defer to the monthly search.
    lag_source_dir = Path(monthly_ci_dir) if (period == 'Y' and monthly_ci_dir is not None) else CI_dir
    lag_suffix = '_yearly' if (period == 'Y' and monthly_ci_dir is None) else ''

    if recordID is not None:
        corr_csv = lag_source_dir / f'CI_correlation_results{lag_suffix}.csv'
        if not corr_csv.exists():
            print(f"INFO: No correlation results file found at {corr_csv}. Using lag=0.")
            lag = 0
        else:
            with _locked_read(corr_csv):
                dfLags = pd.read_csv(corr_csv)
            id_col = 'stationID' if 'stationID' in dfLags.columns else 'recordID'
            dfLags = dfLags[dfLags[id_col].notna()].copy()
            dfLags[id_col] = dfLags[id_col].astype(float).astype(int).astype(str)
            recordID_str = str(int(recordID))
            lags = dfLags[(dfLags[id_col] == recordID_str) & (dfLags['climateIndex'] == CIname)]
            if len(lags) == 0:
                print(f"WARNING: No lag data found for station {recordID_str} and index '{CIname}'. "
                      f"Using lag=0.")
                lag = 0
            else:
                if len(lags) > 1:
                    print(f"WARNING: Multiple lag entries found for station {recordID_str} / '{CIname}'. "
                          f"Using the last one.")
                row = lags.iloc[-1]
                lag = int(row['lag'])
                row_corr = row.get('max_corr')
                # max_corr can come back as a string if the CSV column has a
                # mixed dtype (e.g. one non-numeric row elsewhere gave the
                # whole column object dtype on read) -- coerce defensively
                # rather than crashing this station's entire model run.
                if row_corr is not None:
                    try:
                        row_corr = float(row_corr)
                    except (TypeError, ValueError):
                        row_corr = None
                if lag != 0 and row_corr is not None and abs(row_corr) < min_corr:
                    print(f"   [min-corr] Lag={lag} for {CIname} at station {recordID_str} has weak "
                          f"correlation ({row_corr:.3f} < {min_corr}) — using lag=0 instead of a "
                          f"weakly-supported shift.")
                    lag = 0
    else:
        lag = 0

    df.set_index('time', inplace=True)
    CI_df = df[CIname].sort_index()

    if isinstance(t_monthly_max, pd.Series):
        t_dates = pd.to_datetime(t_monthly_max.values)
    else:
        t_dates = pd.to_datetime(t_monthly_max)

    if period == 'Y':
        if monthly_ci_dir is not None:
            # Shift the raw MONTHLY series by the monthly-determined lag (in
            # months) FIRST, then resample to yearly-block means (same blocks
            # as the block maxima) -- preserves sub-annual lag precision; see
            # monthly_ci_dir docstring.
            resample_freq, period_freq = block_freqs(block_start_month)
            CI_df = CI_df.shift(lag)
            CI_df = CI_df.resample(resample_freq).mean()
            CI_df.index = CI_df.index.to_period(period_freq)
            t_periods = t_dates.to_period(period_freq)
        else:
            # Old behavior: resample monthly CI to calendar-year means, then
            # shift by lag years (lag here came from an independent
            # annual-resolution search against CI_correlation_results_yearly.csv).
            CI_df = CI_df.resample('YE').mean()
            CI_df = CI_df.shift(lag)
            CI_df.index = CI_df.index.to_period('Y')
            t_periods = t_dates.to_period('Y')
    else:
        CI_df = CI_df.shift(lag)
        CI_df.index = CI_df.index.to_period('M')
        t_periods = t_dates.to_period('M')

    CI_aligned = CI_df.reindex(t_periods)

    if interpolate:
        CI_aligned = CI_aligned.interpolate(method='linear', limit_direction='both')

    # Detrend over this station's own window, on top of the global detrend
    # already applied when climate_indices_norm.csv was built. The global
    # detrend removes the index's overall secular trend across its full
    # multi-decade record, but a given station's fitting window is often a
    # much shorter slice of that -- a globally-flat series can still wander
    # with its own local slope over just 20-40 years by chance (these are
    # slow, autocorrelated indices), which would let the covariate re-absorb
    # the GEV model's trend term the same way the pre-fix undetrended series
    # did. Preserves the window's own mean (subtract the fitted line, add the
    # mean back) so this only removes local trend, not the covariate's level.
    CI_values = CI_aligned.to_numpy(dtype=float)
    valid = ~np.isnan(CI_values)
    if valid.sum() > 2:
        idx = np.arange(len(CI_values))
        slope, intercept = np.polyfit(idx[valid], CI_values[valid], 1)
        CI_values = CI_values - (slope * idx + intercept) + CI_values[valid].mean()

    return CI_values, lag


def get_covariate_MMA(t_monthly_max, CI_dir, config, record_id, timescale='monthly',
                      mma_sampling='instant'):
    """
    Retrieve the MMA (Mean Monthly Anomaly) covariate, detrend it, and
    return a normalized 1-D array aligned to ``t_monthly_max``.

    Parameters
    ----------
    mma_sampling : str
        ``'instant'`` (default) — use the monthly MMA value for the month
        in which each (monthly or annual) maximum occurred.
        ``'yearly-avg'`` — for the yearly timescale only, resample MMA to
        yearly-block means before alignment (blocks start in
        ``config['BLOCK_START_MONTH']``, default Oct-Sep water year).  Has no
        effect when ``timescale='monthly'``.
    """
    CI_dir = Path(CI_dir)
    CIname_raw = config['COVARIATE'] if config else 'MMA'
    CIname = CIname_raw[0] if isinstance(CIname_raw, list) else CIname_raw

    csv_path = CI_dir / (CIname + '.csv')
    with _locked_read(csv_path):
        df = pd.read_csv(csv_path, parse_dates=['time'],
                         na_values=['""', '', 'NA', 'nan'])
    df.set_index('time', inplace=True)
    CI_df = df[str(record_id)]

    if timescale == 'yearly' and mma_sampling == 'yearly-avg':
        # Resample monthly MMA to yearly-block means (same blocks as the
        # block maxima) then align; the anchored period maps each date to its
        # block without duplicate labels.
        resample_freq, period_freq = block_freqs(
            (config or {}).get('BLOCK_START_MONTH', DEFAULT_BLOCK_START_MONTH))
        CI_df = CI_df.resample(resample_freq).mean()
        t_dates = pd.DatetimeIndex(pd.to_datetime(np.asarray(t_monthly_max)))
        t_periods = t_dates.to_period(period_freq)
        CI_df.index = CI_df.index.to_period(period_freq)
    else:
        # Instantaneous: look up the MMA for the month of each extreme event.
        # Works identically for monthly and yearly timescales.
        t_dates = pd.DatetimeIndex(pd.to_datetime(np.asarray(t_monthly_max)))
        t_periods = t_dates.to_period('M')
        CI_df.index = CI_df.index.to_period('M')

    # Capture genuine (non-null) coverage before reindexing/interpolation, so
    # valid_mask reflects real observations only — not interior-gap-filled or
    # forward-extrapolated values from pandas' .interpolate().
    real_periods = CI_df.dropna().index

    all_dates = CI_df.index.union(t_periods)
    CI_df = CI_df.reindex(all_dates)
    CI_interp_df = CI_df.interpolate()
    covariate = CI_interp_df.reindex(t_periods).to_numpy()

    # valid_mask marks months with genuine MMA coverage (real data, not
    # interpolated/extrapolated) — callers can use this to avoid fitting a
    # covariate model against fabricated data for months outside the hourly
    # record's range.
    valid_mask = t_periods.isin(real_periods)

    # Fill any remaining NaNs
    n_nans = np.isnan(covariate).sum()
    if n_nans > 0:
        print(f"[DEBUG] Filling {n_nans} NaNs in MMA covariate...")
        covariate = (pd.Series(covariate)
                     .ffill()
                     .bfill()
                     .fillna(0)
                     .to_numpy())

    # Detrend
    time_years = np.array([
        (t - pd.Timestamp('1900-01-01')).total_seconds() / (365.25 * 24 * 3600) + 1900
        for t in t_monthly_max
    ])
    slope, intercept, r_value, p_value, std_err = linregress(time_years, covariate)
    trend_component = slope * time_years + intercept
    covariate_detrended = covariate - trend_component + covariate.mean()

    print(f"   Detrending MMA covariate:")
    print(f"   - Original trend: {slope * 10 * 100:.2f} cm/decade (p={p_value:.4f})")
    print(f"   - Trend removed from covariate before normalization")

    sigma_mma = covariate_detrended.std()
    covariate_normalized = (covariate_detrended - covariate_detrended.mean()) / sigma_mma
    return covariate_normalized, sigma_mma, valid_mask


# ---------------------------------------------------------------------------
# Lag-correlation analysis
# ---------------------------------------------------------------------------

def get_CI_correlationLag(mm, CI_dir, CIname, recordID=None, station_name=None, timescale='monthly',
                          covariate_names=None):
    """
    Find the lag that maximizes |correlation| between maxima sea level and a
    climate index.

    For monthly timescale, lag units are **months** (0–30).
    For yearly timescale, lag units are **years** (0–5).

    The CI is always fetched **without** a pre-applied lag (``recordID=None``)
    so that the search is always performed on raw, unshifted data.

    Parameters
    ----------
    mm : DataFrame
        Must contain columns ``monthly_max`` and ``t_monthly_max``.
    CI_dir : Path
    CIname : str
    recordID : unused (kept for API compatibility)
    station_name : unused (kept for API compatibility)
    timescale : str
        ``'monthly'`` (default) or ``'yearly'``.
    covariate_names : list of str or None
        Full covariate set for this run; forwarded to get_covariate to select
        the correct per-covariate-set normalized-indices file. See
        get_covariate's docstring.

    Returns
    -------
    rmax : float
    lagmax : int
    p_value : float
    plot_data : dict
    """
    CI_dir = Path(CI_dir)
    mmax = mm['monthly_max'].to_numpy()

    period = 'Y' if timescale == 'yearly' else 'M'

    # Always use raw unshifted CI for the correlation search
    CI, _ = get_covariate(mm['t_monthly_max'], CI_dir, CIname=CIname,
                          recordID=None, interpolate=False, period=period,
                          covariate_names=covariate_names)

    # Detrend CI over the record period. Belt-and-suspenders: build_climate_indices.py
    # already detrends each index before writing climate_indices_norm.csv (so the
    # correlation search here and the actual GEV fit in get_covariate/prep_model_input_data
    # see the same detrended series -- they used to disagree, letting a
    # trend-confounded covariate like PDO or TNA look non-significant in this search
    # but still "win" the full model fit). Kept here too in case CI_dir points at an
    # older, not-yet-detrended climate_indices_norm.csv.
    valid = ~np.isnan(CI)
    if valid.sum() > 2:
        CI = CI.copy()
        CI[valid] = detrend(CI[valid])

    if timescale == 'yearly':
        orig_lag = 5   # search up to 5-year lag
        max_lag = orig_lag
    else:
        orig_lag = 30
        max_lag = orig_lag
        if CIname == 'PDO':
            max_lag = 20
        if CIname == 'PMM':
            max_lag = 15

    corr = np.zeros(orig_lag + 1)

    mask0 = ~(np.isnan(CI) | np.isnan(mmax))
    corr[0] = np.corrcoef(CI[mask0], mmax[mask0])[0, 1] if mask0.sum() > 2 else np.nan

    for i in range(1, max_lag + 1):
        mask = ~(np.isnan(CI[:-i]) | np.isnan(mmax[i:]))
        corr[i] = np.corrcoef(CI[:-i][mask], mmax[i:][mask])[0, 1] if mask.sum() > 2 else np.nan

    valid_corr = ~np.isnan(corr)
    if np.any(valid_corr):
        rmax = corr[valid_corr][np.argmax(np.abs(corr[valid_corr]))]
        lagmax = int(np.where(valid_corr)[0][np.argmax(np.abs(corr[valid_corr]))])
    else:
        rmax = np.nan
        lagmax = 0

    if not np.isnan(lagmax):
        mask_final = (~(np.isnan(CI) | np.isnan(mmax)) if lagmax == 0
                      else ~(np.isnan(CI[:-lagmax]) | np.isnan(mmax[lagmax:])))
        n = int(mask_final.sum())
    else:
        mask_final = np.ones(len(mmax), dtype=bool)
        n = len(mmax)

    p_value = calculate_p_value(rmax, n)

    plot_data = {
        'CIname': CIname,
        'corr': corr,
        'orig_lag': orig_lag,
        'lagmax': lagmax,
        'rmax': rmax,
        'n': n,
        'p_value': p_value,
        'CI': CI,
        'mmax': mmax,
        'mask_final': mask_final,
    }

    return rmax, lagmax, p_value, plot_data