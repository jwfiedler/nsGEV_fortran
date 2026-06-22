"""
correlation.py — Climate-index covariate retrieval, lag-correlation analysis,
                 and the CSV upsert helper.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from scipy.signal import detrend
from scipy.stats import t as t_dist, linregress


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

    if csv_path.exists() and csv_path.stat().st_size > 0:
        try:
            existing = pd.read_csv(csv_path)
            # Normalize column name in existing CSV to match new_df
            existing_id_col = 'stationID' if 'stationID' in existing.columns else 'recordID'
            if existing_id_col != id_col:
                existing = existing.rename(columns={existing_id_col: id_col})
            existing[id_col] = existing[id_col].astype(str)
            new_df = new_df.copy()
            new_df[id_col] = new_df[id_col].astype(str)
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

def get_covariate(t_monthly_max, CI_dir, CIname='PMM', recordID=None, interpolate=True, period='M'):
    """
    Retrieve and (optionally) lag-shift a normalized climate index to align
    with the monthly- or yearly-maxima dates.

    Parameters
    ----------
    t_monthly_max : array-like of datetime
        Dates corresponding to the maxima (monthly or yearly).
    CI_dir : Path
        Directory containing ``climate_indices_norm.csv`` and
        ``CI_correlation_results[_yearly].csv``.
    CIname : str
        Column name of the climate index.
    recordID : int or None
        If provided, the lag is looked up from the correlation CSV and applied.
        Pass ``None`` to skip the lag (e.g. during the correlation search).
    interpolate : bool
        Whether to interpolate missing values.  Set ``False`` for correlation
        calculations to preserve NaNs.
    period : str
        ``'M'`` for monthly alignment (default) or ``'Y'`` for yearly.
        When ``'Y'``, the monthly CI series is first resampled to annual means
        before alignment.

    Returns
    -------
    covariate : np.ndarray  (1-D)
    lag : int
    """
    CI_dir = Path(CI_dir)
    df = pd.read_csv(CI_dir / 'climate_indices_norm.csv', parse_dates=['time'])

    if recordID is not None:
        suffix = '_yearly' if period == 'Y' else ''
        corr_csv = CI_dir / f'CI_correlation_results{suffix}.csv'
        if not corr_csv.exists():
            print(f"INFO: No correlation results file found at {corr_csv}. Using lag=0.")
            lag = 0
        else:
            dfLags = pd.read_csv(corr_csv)
            id_col = 'stationID' if 'stationID' in dfLags.columns else 'recordID'
            dfLags[id_col] = dfLags[id_col].astype(str)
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
                lag = int(lags['lag'].values[-1])
    else:
        lag = 0

    df.set_index('time', inplace=True)
    CI_df = df[CIname].sort_index()

    if isinstance(t_monthly_max, pd.Series):
        t_dates = pd.to_datetime(t_monthly_max.values)
    else:
        t_dates = pd.to_datetime(t_monthly_max)

    if period == 'Y':
        # Resample monthly CI to annual means, then shift by lag years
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

    return CI_aligned.to_numpy(), lag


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
        water-year (Oct–Sep) means before alignment.  Has no effect when
        ``timescale='monthly'``.
    """
    CI_dir = Path(CI_dir)
    CIname_raw = config['COVARIATE'] if config else 'MMA'
    CIname = CIname_raw[0] if isinstance(CIname_raw, list) else CIname_raw

    df = pd.read_csv(CI_dir / (CIname + '.csv'), parse_dates=['time'],
                     na_values=['""', '', 'NA', 'nan'])
    df.set_index('time', inplace=True)
    CI_df = df[str(record_id)]

    if timescale == 'yearly' and mma_sampling == 'yearly-avg':
        # Resample monthly MMA to water-year means (Oct–Sep) then align.
        CI_df = CI_df.resample('YE-SEP').mean()
        t_dates = pd.DatetimeIndex(pd.to_datetime(np.asarray(t_monthly_max)))
        # A-SEP maps each date to its Oct–Sep water year without duplicate labels.
        t_periods = t_dates.to_period('Y-SEP')
        CI_df.index = CI_df.index.to_period('Y-SEP')
    else:
        # Instantaneous: look up the MMA for the month of each extreme event.
        # Works identically for monthly and yearly timescales.
        t_dates = pd.DatetimeIndex(pd.to_datetime(np.asarray(t_monthly_max)))
        t_periods = t_dates.to_period('M')
        CI_df.index = CI_df.index.to_period('M')

    all_dates = CI_df.index.union(t_periods)
    CI_df = CI_df.reindex(all_dates)
    CI_interp_df = CI_df.interpolate()
    covariate = CI_interp_df.reindex(t_periods).to_numpy()

    # Fill any remaining NaNs
    n_nans = np.isnan(covariate).sum()
    if n_nans > 0:
        print(f"[DEBUG] Filling {n_nans} NaNs in MMA covariate...")
        covariate = (pd.Series(covariate)
                     .fillna(method='ffill')
                     .fillna(method='bfill')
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
    return covariate_normalized, sigma_mma


# ---------------------------------------------------------------------------
# Lag-correlation analysis
# ---------------------------------------------------------------------------

def get_CI_correlationLag(mm, CI_dir, CIname, recordID=None, station_name=None, timescale='monthly'):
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
                          recordID=None, interpolate=False, period=period)

    # Detrend CI over the record period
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