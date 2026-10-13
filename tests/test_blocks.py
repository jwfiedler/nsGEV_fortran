"""
Yearly block definitions (nsgevf.blocks): labels, pandas frequencies, and the
automatic choice of a station's block start month from its monthly model.
"""
import numpy as np
import pandas as pd
import pytest

from nsgevf import blocks

DATES = pd.date_range('1949-01-01', '2026-12-31', freq='13D')


def test_default_is_oct_sep_water_year():
    """The default block must reproduce the water-year label used before
    block_start_month existed: year + 1 for October-December."""
    expected = DATES.year + (DATES.month >= 10)
    assert blocks.DEFAULT_BLOCK_START_MONTH == 10
    assert np.array_equal(blocks.block_year(DATES), expected)
    assert blocks.block_freqs() == ('YE-SEP', 'Y-SEP')


def test_january_start_is_calendar_year():
    assert np.array_equal(blocks.block_year(DATES, 1), DATES.year)
    assert blocks.block_freqs(1) == ('YE-DEC', 'Y-DEC')
    assert blocks.block_end(2020, 1) == pd.Timestamp('2020-12-31')
    assert blocks.block_first_start(2020, 1) == pd.Timestamp('2020-01-01')


@pytest.mark.parametrize('start_month', range(1, 13))
def test_every_date_falls_inside_its_labeled_block(start_month):
    labels = blocks.block_year(DATES, start_month)
    for date, label in zip(DATES, labels):
        assert blocks.block_first_start(label, start_month) <= date <= blocks.block_end(label, start_month)


@pytest.mark.parametrize('start_month', range(1, 13))
def test_labels_match_pandas_anchored_periods(start_month):
    """get_covariate aligns block means with to_period(period_freq); those
    period labels must agree with block_year, and blocks must span 12 months."""
    _, period_freq = blocks.block_freqs(start_month)
    assert np.array_equal(DATES.to_period(period_freq).year, blocks.block_year(DATES, start_month))
    span = blocks.block_end(2020, start_month) - blocks.block_first_start(2020, start_month)
    assert span.days in (364, 365)


@pytest.mark.parametrize('bad', [0, 13, -1])
def test_invalid_start_month_raises(bad):
    with pytest.raises(ValueError):
        blocks.block_year(DATES, bad)


def _monthly_model(peak_month, amplitude=0.10):
    """A minimal monthly best_params: stationary GEV plus an annual cycle in
    location peaking mid-`peak_month`."""
    phase = 2 * np.pi * (peak_month - 0.5) / 12
    b1, b2 = amplitude * np.cos(phase), amplitude * np.sin(phase)
    return {'x': [1, 0, 0, 0, 0, 0, 0, 0, 0],            # annual cycle only
            'w': [0.0, 1.5, 0.08, -0.1, b1, b2],         # LL, b0, a0, xi, b1, b2
            'modelInfo': {'km': 12}}


@pytest.mark.parametrize('peak_month', [1, 4, 9, 12])
def test_seasonal_block_starts_opposite_the_peak(peak_month):
    """With a single annual cycle, the quietest window is six months from the
    peak, and holds far less than a uniform share (3/12) of the hazard."""
    start, share = blocks.seasonal_block_start_month(_monthly_model(peak_month))
    expected = (peak_month - 1 + 6) % 12 + 1
    assert start == expected
    assert 0 <= share < 0.05


def test_seasonal_block_no_seasonality_is_uniform():
    start, share = blocks.seasonal_block_start_month(_monthly_model(1, amplitude=0.0))
    assert 1 <= start <= 12
    assert share == pytest.approx(3 / 12, abs=1e-6)
