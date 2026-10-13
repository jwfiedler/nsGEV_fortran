"""
Yearly block maxima extraction (io.get_yearly_max_time_series) on a synthetic
hourly record: the default water year, a custom block start month, partial
blocks at the ends of the record, and gaps in the middle.
"""
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from nsgevf import blocks
from nsgevf.io import get_yearly_max_time_series

WINDOW_END = pd.Timestamp('2025-12-31 23:00')


def make_hourly(start='1950-01-01', end='2025-12-31 23:00', gap=None, seed=0):
    """Hourly sea level (m, STND) with a winter-peaking annual cycle."""
    time = pd.date_range(start, end, freq='h')
    rng = np.random.default_rng(seed)
    doy = time.dayofyear.values
    values = 1.5 + 0.2 * np.cos(2 * np.pi * (doy - 15) / 365.25) + rng.gumbel(0, 0.05, time.size)
    if gap is not None:
        values[(time >= gap[0]) & (time <= gap[1])] = np.nan
    ds = xr.Dataset({'sea_level': ('time', values)}, coords={'time': time},
                    attrs={'id': 1, 'name': 'Synthetic', 'MHHW': 1.2})
    return ds, pd.Series(values, index=time)


def expected_block_maxima(series, start_month):
    """Independent pandas computation: max per block, keeping blocks with at
    least half a year of data that end inside the data window."""
    s = series[series.index >= blocks.block_first_start(1950, start_month)].dropna()
    labels = blocks.block_year(s.index, start_month)
    grouped = s.groupby(labels)
    out = grouped.max()[grouped.size() >= 0.5 * 365 * 24]
    keep = [blocks.block_end(y, start_month) <= WINDOW_END for y in out.index]
    return out[keep]


def test_default_matches_water_year():
    ds, series = make_hourly()
    df, stnd_to_mhhw, name, year0 = get_yearly_max_time_series(1, ds)
    expected = expected_block_maxima(series, 10)
    assert stnd_to_mhhw == pytest.approx(1.2)
    assert year0 == expected.index[0] == 1950            # Jan-Sep 1950: 9 months, kept
    assert np.allclose(df['monthly_max'].values, expected.values)
    assert np.array_equal(df['t'].values + year0, expected.index.values)
    assert expected.index[-1] == 2025                    # Oct-Dec 2025 (block 2026) dropped


def test_missing_config_key_equals_explicit_default():
    ds, _ = make_hourly()
    a = get_yearly_max_time_series(1, ds, {})[0]
    b = get_yearly_max_time_series(1, ds, {'BLOCK_START_MONTH': 10})[0]
    pd.testing.assert_frame_equal(a, b)


@pytest.mark.parametrize('start_month', [1, 2, 4, 8])
def test_custom_block_start(start_month):
    ds, series = make_hourly()
    df, _, _, year0 = get_yearly_max_time_series(1, ds, {'BLOCK_START_MONTH': start_month})
    expected = expected_block_maxima(series, start_month)
    assert np.allclose(df['monthly_max'].values, expected.values)
    assert np.array_equal(df['t'].values + year0, expected.index.values)
    # each maximum falls inside the block it is labeled with
    for when, label in zip(pd.to_datetime(df['t_monthly_max'].values), df['t'].values + year0):
        assert blocks.block_first_start(label, start_month) <= when.normalize() <= blocks.block_end(label, start_month)


def test_block_running_past_the_data_is_dropped():
    """An April-March block ending March 2026 has nine months of 2025 data --
    enough to pass the half-year coverage check, but it lacks its last three
    months, so it must not be used."""
    ds, _ = make_hourly()
    df, _, _, year0 = get_yearly_max_time_series(1, ds, {'BLOCK_START_MONTH': 4})
    assert (df['t'].values + year0).max() == 2025


@pytest.mark.parametrize('start_month', [10, 4])
def test_gap_in_record_drops_empty_blocks(start_month):
    """A multi-year gap leaves empty blocks (no maximum, NaN label). They are
    dropped, not an error."""
    ds, series = make_hourly(gap=('1970-01-01', '1973-06-30'))
    df, _, _, year0 = get_yearly_max_time_series(1, ds, {'BLOCK_START_MONTH': start_month})
    labels = df['t'].values + year0
    expected = expected_block_maxima(series, start_month)
    assert np.array_equal(labels, expected.index.values)
    assert not set(labels) & {1971, 1972}
    assert np.all(np.isfinite(df['monthly_max'].values))


def test_winter_peak_is_split_by_calendar_year_but_not_by_summer_blocks():
    """The point of choosing the boundary: with a mid-winter peak, calendar-year
    blocks put neighbouring maxima on either side of 1 January, while blocks
    starting in the quiet season keep them a year apart."""
    ds, _ = make_hourly()

    def close_pairs(start_month):
        df = get_yearly_max_time_series(1, ds, {'BLOCK_START_MONTH': start_month})[0]
        when = pd.Series(pd.to_datetime(df['t_monthly_max'].values)).sort_values()
        return int((when.diff().dt.days < 60).sum())

    assert close_pairs(1) > 5
    assert close_pairs(7) == 0
