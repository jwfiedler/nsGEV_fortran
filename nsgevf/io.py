"""
io.py — Station data I/O, MHHW fetching, monthly-maxima extraction,
        and directory helpers.
"""

import os
import glob
import json
import re
import warnings
import numpy as np
import pandas as pd
import xarray as xr
import requests
from pathlib import Path
from datetime import datetime

from .blocks import (DEFAULT_BLOCK_START_MONTH, block_freqs, block_year,
                     block_end, block_first_start)


def mask_flagged_tsunamis(sea_level_series, recordID, flagged_csv_path, window_hours=36):
    """
    Drop timestamps around known tsunami spikes for this station from a
    time-indexed sea-level DataArray, using a report produced by
    nsgevf.tsunami_detect (station_id, peak_time columns). No-ops if the
    file doesn't exist or has no rows for this station.
    """
    flagged_csv_path = Path(flagged_csv_path)
    if not flagged_csv_path.exists():
        return sea_level_series

    flagged = pd.read_csv(flagged_csv_path, parse_dates=['peak_time'])
    flagged = flagged[flagged['station_id'].astype(str) == str(recordID)]
    if flagged.empty:
        return sea_level_series

    half = pd.Timedelta(hours=window_hours)
    for peak_time in flagged['peak_time']:
        lo, hi = peak_time - half, peak_time + half
        sea_level_series = sea_level_series.where(
            ~((sea_level_series['time'] >= lo) & (sea_level_series['time'] <= hi)), drop=True)
    return sea_level_series


# ---------------------------------------------------------------------------
# Warning formatting
# ---------------------------------------------------------------------------

def simple_warning_format(message, category, filename, lineno, file=None, line=None):
    return f"{category.__name__}: {message}\n"

warnings.formatwarning = simple_warning_format


# ---------------------------------------------------------------------------
# NetCDF helpers
# ---------------------------------------------------------------------------

def extract_scalar_value(ds, var_names, default_value, var_type=float):
    """Extract a scalar value from a NetCDF dataset, trying multiple variable names."""
    if not isinstance(var_names, list):
        var_names = [var_names]
    for var_name in var_names:
        try:
            if var_name in ds.variables:
                val = ds[var_name].values
                return var_type(val.flat[0] if hasattr(val, 'flat') else val)
            elif var_name in ds.attrs:
                return var_type(ds.attrs[var_name])
        except (ValueError, IndexError, TypeError):
            continue
    return default_value


def extract_station_name_from_dataset(ds, data_path=None):
    """
    Extract a station name from an xarray Dataset.

    Priority:
      1) dataset attributes: station_name, name, station
      2) dataset variables:  station_name, name, station (first element)
      3) fallback from filename (e.g. h554...) using a lookup table
      4) "Unknown Station"
    """
    namekeys = ("station_name", "name", "station")

    def _coerce_to_str(val) -> str:
        if val is None:
            return ""
        if hasattr(val, "values"):
            val = val.values
        if isinstance(val, np.ndarray):
            if val.size == 0:
                return ""
            val = val.flat[0]
        if hasattr(val, "item") and not isinstance(val, (str, bytes)):
            try:
                val = val.item()
            except Exception:
                pass
        if isinstance(val, (bytes, np.bytes_)):
            try:
                val = val.decode("utf-8", errors="replace")
            except Exception:
                val = str(val)
        else:
            val = str(val)
        return val.strip()

    for key in namekeys:
        if key in ds.attrs:
            name = _coerce_to_str(ds.attrs.get(key))
            if name:
                return name

    for key in namekeys:
        if key in ds.variables:
            try:
                name = _coerce_to_str(ds[key])
            except Exception:
                name = ""
            if name:
                return name

    if data_path is not None:
        filename = getattr(data_path, "name", str(data_path))
        m = re.search(r"h(\d+)", filename)
        if m:
            station_id = int(m.group(1))
            known = {554: "La Jolla, CA", 57: "Honolulu, HI",
                     58: "Hilo, HI", 83: "Nawiliwili, HI"}
            return known.get(station_id, f"Station_{station_id}")

    return "Unknown Station"


def extract_station_name(rsl_hourly, ridIndex):
    """Safely extract a station name from a potentially multi-dimensional dataset."""
    try:
        if isinstance(ridIndex, (list, np.ndarray)):
            ridIndex = ridIndex[0]
        ridIndex = int(ridIndex)

        station_name_val = rsl_hourly.station_name[ridIndex]

        if hasattr(station_name_val, 'values'):
            station_name_val = station_name_val.values
        if hasattr(station_name_val, 'shape') and station_name_val.shape:
            station_name_val = station_name_val.item() if station_name_val.size == 1 else station_name_val.flat[0]
        if isinstance(station_name_val, bytes):
            station_name = station_name_val.decode('utf-8')
        elif hasattr(station_name_val, 'decode'):
            station_name = station_name_val.decode('utf-8')
        else:
            station_name = str(station_name_val)

        return station_name.strip()
    except Exception as e:
        print(f"Warning: Could not extract station name for index {ridIndex}: {e}")
        return "No Clue"


def find_sea_level_variable(ds):
    """Find the sea-level data variable in a dataset."""
    for var_name in ['sea_level', 'sl', 'height', 'rsl', 'ssh', 'observed']:
        if var_name in ds.variables:
            return ds[var_name]
    time_vars = [var for var in ds.data_vars if 'time' in ds[var].dims]
    if time_vars:
        print(f"   Using variable '{time_vars[0]}' as sea level data")
        return ds[time_vars[0]]
    raise ValueError("Could not find sea level data variable in the NetCDF file")


def detect_single_station_file(ds):
    """Return True if the dataset contains a single station."""
    if 'record_id' in ds.dims and len(ds.record_id) > 1:
        return False
    if 'station' in ds.dims and len(ds.station) > 1:
        return False
    if 'time' in ds.dims and ('record_id' not in ds.dims or len(ds.record_id) == 1):
        return True
    if hasattr(ds, 'sea_level'):
        return len(ds.sea_level.dims) == 1
    return True


# ---------------------------------------------------------------------------
# MHHW / datum fetching
# ---------------------------------------------------------------------------

def extract_datum_value(data, datum_name):
    for datum in data.get('datums', []):
        if datum.get('name') == datum_name:
            return datum.get('value')
    return None


def get_MHHW_NOAA(station_id, datum_name='MHHW'):
    """Fetch MHHW datum from the NOAA Tides & Currents API (returns metres)."""
    url = f"https://api.tidesandcurrents.noaa.gov/mdapi/prod/webapi/stations/{station_id}/datums.json"
    response = requests.get(url + '?units=metric')
    datums = json.loads(response.text)
    for datum in datums.get('datums', []):
        if datum.get('name') == datum_name:
            return datum.get('value')


def get_MHHW_uhslc_datums(id, datumname, table=None):
    """Fetch datum from the UHSLC database."""
    url = (f"https://uhslc.soest.hawaii.edu/stations/TIDES_DATUMS/fd/LST/"
           f"fd{int(id):03}/datumTable_{int(id):03}_mm_GMT.csv")
    print(f"   Attempting to fetch MHHW from UHSLC URL: {url}")
    try:
        datumtable = pd.read_csv(url)
        datum = float(datumtable[datumtable['Name'] == datumname]['Value'].values[0])
        print(f"   Successfully retrieved {datumname} = {datum} mm from UHSLC database")
        return (datum, datumtable) if table else datum
    except Exception as e:
        print(f"   ERROR: Failed to retrieve {datumname} from UHSLC database: {e}")
        raise


# ---------------------------------------------------------------------------
# Monthly/yearly-maxima extraction
# ---------------------------------------------------------------------------

def _detect_station_dim(rsl_hourly):
    """Return the station dimension name ('record_id', 'station_id', …) or None."""
    for name in ('record_id', 'station_id', 'station'):
        if name in rsl_hourly.dims:
            return name
    return None


def _select_station(rsl_hourly, recordID, station_dim):
    """Return rsl_hourly subset to a single station using isel."""
    ids = rsl_hourly[station_dim].values
    # Match by value, trying both typed and string comparison
    mask = ids == recordID
    if not mask.any():
        mask = ids.astype(str) == str(recordID)
    if not mask.any():
        raise ValueError(
            f"Record ID {recordID!r} not found in {station_dim}. "
            f"Available: {list(ids)}"
        )
    idx = int(np.where(mask)[0][0])
    return rsl_hourly.isel({station_dim: idx})


def _get_station_sea_level(recordID, rsl_hourly):
    """
    Extract the raw sea-level DataArray plus station metadata from a dataset.

    Handles both single-station and multi-station files, and both
    'record_id' (UHSLC) and 'station_id' (NOAA) dimension names.

    Returns
    -------
    sea_level_series : xarray.DataArray
    STNDtoMHHW : float  (metres)
    station_name : str
    """
    station_dim = _detect_station_dim(rsl_hourly)
    is_single_station = station_dim is None or len(rsl_hourly[station_dim]) == 1

    if is_single_station:
        # ---- Single-station file ----
        if 'id' in rsl_hourly.attrs:
            actual_record_id = int(rsl_hourly.attrs['id'])
            if str(recordID) != str(actual_record_id):
                print(f"   WARNING: Requested record_id {recordID}, "
                      f"but file contains {actual_record_id}. Using file's record_id.")
                recordID = actual_record_id

        station_name = extract_station_name_from_dataset(rsl_hourly)

        try:
            if 'MHHW' in rsl_hourly.variables or 'MHHW' in rsl_hourly.attrs:
                raw_mhhw = extract_scalar_value(rsl_hourly, 'MHHW', 0.0)
                if raw_mhhw > 50:
                    STNDtoMHHW = raw_mhhw * 0.001
                    print(f"   MHHW from NetCDF: {raw_mhhw} mm -> {STNDtoMHHW:.4f} m")
                else:
                    STNDtoMHHW = raw_mhhw
                    print(f"   MHHW from NetCDF: {raw_mhhw} m (already in metres)")
            else:
                STNDtoMHHW = get_MHHW_NOAA(recordID, datum_name='MHHW')
                print(f"   MHHW from NOAA datums for STATION_ID {recordID}: {STNDtoMHHW:.4f} m")
        except Exception as e:
            STNDtoMHHW = 0.0
            print(f"   WARNING: MHHW data not available ({type(e).__name__}: {e})")
            print(f"   Working relative to station datum (STNDtoMHHW = 0.0)")

        sea_level_var = find_sea_level_variable(rsl_hourly)
        if station_dim and station_dim in sea_level_var.dims:
            sea_level_series = sea_level_var.isel({station_dim: 0})
        elif len(sea_level_var.dims) > 1:
            sea_level_series = sea_level_var.squeeze()
        else:
            sea_level_series = sea_level_var

    else:
        # ---- Multi-station file ----
        ds = _select_station(rsl_hourly, recordID, station_dim)

        sn_val = ds['station_name'].values
        station_name = sn_val.item() if hasattr(sn_val, 'item') else str(sn_val)
        if isinstance(station_name, bytes):
            station_name = station_name.decode('utf-8')
        if not station_name or station_name == '':
            station_name = f"Station {recordID}"

        try:
            raw_mhhw = ds['MHHW'].values.item()
            if raw_mhhw > 50:
                STNDtoMHHW = 0.001 * raw_mhhw
                print(f"   MHHW from multi-station NetCDF: {raw_mhhw} mm -> {STNDtoMHHW:.4f} m")
            else:
                STNDtoMHHW = float(raw_mhhw)
                print(f"   MHHW from multi-station NetCDF: {STNDtoMHHW:.4f} m")
        except Exception as e:
            STNDtoMHHW = 0.0
            print(f"   WARNING: MHHW data not available ({type(e).__name__}: {e})")

        try:
            raw_mhhw = ds['MHHW'].values.item()
            sea_level_series = (0.001 * ds['sea_level'] if raw_mhhw > 50
                                else ds['sea_level'])
        except (KeyError, Exception):
            sea_level_series = 0.001 * ds['sea_level']

    return sea_level_series, STNDtoMHHW, station_name


def load_premade_monthly_maxima(file_path):
    """
    Load a pre-made monthly maxima file, auto-detecting the NOAA CO-OPS export format.

    Supports two formats:
    - 'Extreme Water Levels' product: an arbitrary number of metadata header lines,
      followed by a 'Year,Month,<value column>' CSV (Month as a 3-letter abbreviation,
      e.g. 'Jan'), value in MHHW datum.
    - Monthly 'Water Levels' datums product (e.g. 'CO-OPS_<id>_met.csv'), used as a
      fallback when a station has no EWL product: a 'Date,Time (GMT),Highest,...'
      CSV, value in whatever datum was selected at download time (STND for the
      files used in this project).

    Every row is stamped at the 15th of its month, 12:00, regardless of source
    format — neither format carries the true day/hour of the observed maximum,
    so this is a proxy used only for phasing the seasonal harmonics, not an
    exact observation time.

    Returns
    -------
    pd.DataFrame — columns 'date' (mid-month timestamp), 'sea_level', and
    'datum' ('MHHW' or 'STND') so callers know whether a MHHW->STND conversion
    is still needed.
    """
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"Pre-made monthly maxima file not found at {file_path}")

    with open(file_path) as f:
        lines = f.readlines()
    header_idx = next((i for i, l in enumerate(lines) if l.strip().startswith('Year,Month')), None)

    if header_idx is not None:
        raw = pd.read_csv(file_path, skiprows=header_idx)
        value_col = raw.columns[2]
        year = raw['Year'].astype(int)
        month = pd.to_datetime(raw['Month'].astype(str), format='%b').dt.month
        df = raw.rename(columns={value_col: 'sea_level'})[['sea_level']].copy()
        df['datum'] = 'MHHW'
    elif lines and lines[0].strip().startswith('"Date"'):
        raw = pd.read_csv(file_path)
        raw_date = pd.to_datetime(raw['Date'], format='%Y/%m/%d')
        year = raw_date.dt.year
        month = raw_date.dt.month
        df = raw.rename(columns={'Highest': 'sea_level'})[['sea_level']].copy()
        df['datum'] = 'STND'
    else:
        raise ValueError(f"Unrecognized pre-made monthly maxima file format in {file_path}")

    df['date'] = pd.to_datetime(dict(year=year, month=month, day=15, hour=12))
    df['sea_level'] = pd.to_numeric(df['sea_level'], errors='coerce')
    df = df.dropna(subset=['sea_level']).sort_values('date').reset_index(drop=True)
    return df


def _premade_maxima_path(recordID, config):
    """
    Return the pre-made monthly maxima CSV path for recordID if config requests
    one and it exists, else None. Tries '{recordID}_EWL_MHHW.csv' first, then
    falls back to 'CO-OPS_{recordID}_*.csv' (the monthly Water Levels datums
    product, used when a station has no Extreme Water Levels product).
    """
    if not config:
        return None
    premade_dir = config.get('PREMADE_MONTHLY_MAXIMA_DIR')
    if not premade_dir:
        return None
    premade_dir = Path(premade_dir)
    ewl_path = premade_dir / f"{recordID}_EWL_MHHW.csv"
    if ewl_path.exists():
        return ewl_path
    matches = sorted(premade_dir.glob(f"CO-OPS_{recordID}_*.csv"))
    return matches[0] if matches else None


def get_monthly_max_time_series(recordID, rsl_hourly, config=None):
    """
    Extract monthly-maxima time series and datum offset for a given station.

    If ``config['PREMADE_MONTHLY_MAXIMA_DIR']`` is set and a matching
    ``{recordID}_EWL_MHHW.csv`` file exists, the monthly maxima are taken from
    that file (converted from MHHW to STND datum) instead of being resampled
    from ``rsl_hourly``. Station name and the STND->MHHW offset are always
    resolved from ``rsl_hourly``/NOAA regardless of the source used.

    Returns
    -------
    df : DataFrame with columns t, monthly_max, t_monthly_max
    STNDtoMHHW : float  (metres)
    station_name : str
    year0 : int
    """
    premade_path = _premade_maxima_path(recordID, config)
    if premade_path is not None:
        _, STNDtoMHHW, station_name = _get_station_sea_level(recordID, rsl_hourly)
        print(f"   Using pre-made monthly maxima file: {premade_path}")

        df = load_premade_monthly_maxima(premade_path)
        df = df[(df['date'] >= '1950-01-01') & (df['date'] <= '2025-12-31')].reset_index(drop=True)

        if df['datum'].iloc[0] == 'MHHW':
            monthly_max = df['sea_level'].values + STNDtoMHHW  # MHHW -> STND
        else:
            monthly_max = df['sea_level'].values  # already STND
        t_monthly_max = df['date'].values
        t_year = df['date'].dt.year.values
        t_yearDay = (df['date'].dt.dayofyear + 0.5).values  # mid-month, noon proxy
        year0 = int(t_year[0])
        t = (t_year - year0) + t_yearDay / 366

        # Remove spuriously low monthly maxima
        mean_mm = np.nanmean(monthly_max)
        std_mm = np.nanstd(monthly_max)
        mask = monthly_max >= (mean_mm - 3 * std_mm)
        t, monthly_max, t_monthly_max = t[mask], monthly_max[mask], t_monthly_max[mask]

        out = pd.DataFrame({'t': t, 'monthly_max': monthly_max, 't_monthly_max': t_monthly_max}).dropna()

        print(f"   FINAL STNDtoMHHW value: {STNDtoMHHW:.4f} m")
        print(f"   This will be used to convert from station datum to MHHW")

        return out, STNDtoMHHW, station_name, year0

    station_dim = _detect_station_dim(rsl_hourly)
    is_single_station = station_dim is None or len(rsl_hourly[station_dim]) == 1

    if is_single_station:
        # ---- Single-station file ----
        if 'id' in rsl_hourly.attrs:
            actual_record_id = int(rsl_hourly.attrs['id'])
            if str(recordID) != str(actual_record_id):
                print(f"   WARNING: Requested record_id {recordID}, "
                      f"but file contains {actual_record_id}. Using file's record_id.")
                recordID = actual_record_id

        station_name = extract_station_name_from_dataset(rsl_hourly)

        try:
            if 'MHHW' in rsl_hourly.variables or 'MHHW' in rsl_hourly.attrs:
                raw_mhhw = extract_scalar_value(rsl_hourly, 'MHHW', 0.0)
                if raw_mhhw > 50:
                    STNDtoMHHW = raw_mhhw * 0.001
                    print(f"   MHHW from NetCDF: {raw_mhhw} mm -> {STNDtoMHHW:.4f} m")
                else:
                    STNDtoMHHW = raw_mhhw
                    print(f"   MHHW from NetCDF: {raw_mhhw} m (already in metres)")
            else:
                STNDtoMHHW = get_MHHW_NOAA(recordID, datum_name='MHHW')
                print(f"   MHHW from NOAA datums for STATION_ID {recordID}: {STNDtoMHHW:.4f} m")
        except Exception as e:
            STNDtoMHHW = 0.0
            print(f"   WARNING: MHHW data not available ({type(e).__name__}: {e})")
            print(f"   Working relative to station datum (STNDtoMHHW = 0.0)")

        sea_level_var = find_sea_level_variable(rsl_hourly)
        if station_dim and station_dim in sea_level_var.dims:
            sea_level_series = sea_level_var.isel({station_dim: 0})
        elif len(sea_level_var.dims) > 1:
            sea_level_series = sea_level_var.squeeze()
        else:
            sea_level_series = sea_level_var

    else:
        # ---- Multi-station file ----
        ds = _select_station(rsl_hourly, recordID, station_dim)

        sn_val = ds['station_name'].values
        station_name = sn_val.item() if hasattr(sn_val, 'item') else str(sn_val)
        if isinstance(station_name, bytes):
            station_name = station_name.decode('utf-8')
        if not station_name or station_name == '':
            station_name = f"Station {recordID}"

        try:
            raw_mhhw = ds['MHHW'].values.item()
            if raw_mhhw > 50:
                STNDtoMHHW = 0.001 * raw_mhhw
                print(f"   MHHW from multi-station NetCDF: {raw_mhhw} mm -> {STNDtoMHHW:.4f} m")
            else:
                STNDtoMHHW = float(raw_mhhw)
                print(f"   MHHW from multi-station NetCDF: {STNDtoMHHW:.4f} m")
        except Exception as e:
            STNDtoMHHW = 0.0
            print(f"   WARNING: MHHW data not available ({type(e).__name__}: {e})")

        try:
            raw_mhhw = ds['MHHW'].values.item()
            sea_level_series = (0.001 * ds['sea_level'] if raw_mhhw > 50
                                else ds['sea_level'])
        except (KeyError, Exception):
            sea_level_series = 0.001 * ds['sea_level']

    # ---- Common processing ----
    sea_level_series = sea_level_series.sel(time=slice('1950', '2025'))
    sea_level_series = sea_level_series.dropna('time')
    flagged_csv = (config or {}).get('FLAGGED_TSUNAMIS_CSV')
    if flagged_csv:
        sea_level_series = mask_flagged_tsunamis(sea_level_series, recordID, flagged_csv)

    monthly_max = sea_level_series.resample(time='1ME').max().squeeze()
    t_monthly_max = sea_level_series.resample(time='1ME').map(lambda x: x.idxmax(dim='time'))
    t_monthly_max['time'] = pd.to_datetime(t_monthly_max.values)
    hourly_count = sea_level_series.resample(time='1ME').count().squeeze()

    t_yearDay = (t_monthly_max['time'].dt.dayofyear
                 + t_monthly_max['time'].dt.hour / 24
                 + t_monthly_max['time'].dt.minute / 1440
                 + t_monthly_max['time'].dt.second / 86400)
    t_year = t_monthly_max['time'].dt.year
    year0 = t_year[0].item()

    t_yearDay = np.array(t_yearDay)
    monthly_max = np.array(monthly_max)
    t_monthly_max = np.array(t_monthly_max)
    t_year = np.array(t_year)
    hourly_count = np.array(hourly_count)

    t = (t_year - t_year[0]) + t_yearDay / 366

    # Drop months with too little hourly coverage to trust their maximum
    # (e.g. instrument gaps) -- a direct data-completeness check rather than
    # inferring "bad month" from how extreme the value is relative to a
    # mean/std that shifts depending on unrelated filtering (e.g. tsunami
    # exclusion) applied upstream.
    days_in_month = pd.to_datetime(t_monthly_max).days_in_month.values
    expected_hours = days_in_month * 24
    mask = hourly_count >= (0.5 * expected_hours)
    t = t[mask]
    monthly_max = monthly_max[mask]
    t_monthly_max = t_monthly_max[mask]

    df = pd.DataFrame({'t': t, 'monthly_max': monthly_max, 't_monthly_max': t_monthly_max})
    df = df.dropna()

    print(f"   FINAL STNDtoMHHW value: {STNDtoMHHW:.4f} m")
    print(f"   This will be used to convert from station datum to MHHW")

    return df, STNDtoMHHW, station_name, year0


def get_yearly_max_time_series(recordID, rsl_hourly, config=None):
    """
    Extract yearly-maxima time series and datum offset for a given station.

    Column names in the returned DataFrame are kept identical to
    ``get_monthly_max_time_series`` (``monthly_max``, ``t_monthly_max``) so
    that all downstream code works without modification.

    If ``config['PREMADE_MONTHLY_MAXIMA_DIR']`` is set and a matching
    ``{recordID}_EWL_MHHW.csv`` file exists, the yearly maxima are derived by
    taking the max pre-made monthly value (converted MHHW->STND) within each
    yearly block, instead of resampling ``rsl_hourly`` directly.

    Blocks start in ``config['BLOCK_START_MONTH']`` (default 10, the Oct-Sep
    water year) and are labeled by the year they end in -- see nsgevf.blocks.
    Blocks that run past the end of the data window are dropped, so a partial
    final block can't lack the station's busy season (with the default water
    year this block was already excluded by the coverage check / never formed).

    Returns
    -------
    df : DataFrame with columns t, monthly_max, t_monthly_max
         (values are yearly maxima despite the column names)
    STNDtoMHHW : float  (metres)
    station_name : str
    year0 : int
    """
    sea_level_series, STNDtoMHHW, station_name = _get_station_sea_level(recordID, rsl_hourly)
    block_start_month = int((config or {}).get('BLOCK_START_MONTH', DEFAULT_BLOCK_START_MONTH))
    resample_freq, _ = block_freqs(block_start_month)
    window_start = block_first_start(1950, block_start_month)   # first block ends in 1950
    window_end = pd.Timestamp('2025-12-31')
    if block_start_month != DEFAULT_BLOCK_START_MONTH:
        print(f"   Yearly blocks start in month {block_start_month} (labeled by the year they end in)")

    premade_path = _premade_maxima_path(recordID, config)
    if premade_path is not None:
        print(f"   Using pre-made monthly maxima file: {premade_path}")

        df = load_premade_monthly_maxima(premade_path)
        df = df[(df['date'] >= window_start) & (df['date'] <= window_end)].reset_index(drop=True)
        if df['datum'].iloc[0] == 'MHHW':
            df['sea_level'] = df['sea_level'] + STNDtoMHHW  # MHHW -> STND
        df['water_year'] = block_year(df['date'], block_start_month)
        if block_start_month != DEFAULT_BLOCK_START_MONTH:
            # drop a final block that runs past the data window (kept as-is for
            # the default water year, to leave existing runs unchanged)
            df = df[[block_end(y, block_start_month) <= window_end for y in df['water_year']]].reset_index(drop=True)

        idx = df.groupby('water_year')['sea_level'].idxmax()
        yearly = df.loc[idx].sort_values('water_year').reset_index(drop=True)

        yearly_max = yearly['sea_level'].values
        t_yearly_max = yearly['date'].values
        water_year = yearly['water_year'].values
        year0 = int(water_year[0])
        t = (water_year - year0).astype(float)

        # Remove spuriously low yearly maxima
        mean_ym = np.nanmean(yearly_max)
        std_ym = np.nanstd(yearly_max)
        mask = yearly_max >= (mean_ym - 3 * std_ym)
        t, yearly_max, t_yearly_max = t[mask], yearly_max[mask], t_yearly_max[mask]

        out = pd.DataFrame({'t': t, 'monthly_max': yearly_max, 't_monthly_max': t_yearly_max}).dropna()

        print(f"   FINAL STNDtoMHHW value: {STNDtoMHHW:.4f} m")
        print(f"   This will be used to convert from station datum to MHHW")

        return out, STNDtoMHHW, station_name, year0

    # ---- Common processing ----
    sea_level_series = sea_level_series.sel(time=slice(window_start, window_end + pd.Timedelta(hours=23)))
    sea_level_series = sea_level_series.dropna('time')
    flagged_csv = (config or {}).get('FLAGGED_TSUNAMIS_CSV')
    if flagged_csv:
        sea_level_series = mask_flagged_tsunamis(sea_level_series, recordID, flagged_csv)

    yearly_max = sea_level_series.resample(time=resample_freq).max().squeeze()
    t_yearly_max = sea_level_series.resample(time=resample_freq).map(lambda x: x.idxmax(dim='time'))
    t_yearly_max['time'] = pd.to_datetime(t_yearly_max.values)
    hourly_count = sea_level_series.resample(time=resample_freq).count().squeeze()

    t_year = t_yearly_max['time'].dt.year
    t_month = t_yearly_max['time'].dt.month

    yearly_max = np.array(yearly_max)
    t_yearly_max = np.array(t_yearly_max)
    t_year = np.array(t_year)
    t_month = np.array(t_month)
    hourly_count = np.array(hourly_count)

    # Label each block by the year it ends in, so t aligns with the resampling
    # blocks and with the RL_best.nc Year axis (default water year: events in
    # Oct-Dec belong to the next year).
    water_year = block_year(pd.to_datetime(t_yearly_max), block_start_month)
    year0 = int(water_year[0])
    t = (water_year - water_year[0]).astype(float)

    # Drop water years with too little hourly coverage to trust their maximum
    # -- a direct data-completeness check (see get_monthly_max_time_series for
    # the rationale) rather than a mean/std threshold that shifts depending on
    # unrelated filtering (e.g. tsunami exclusion) applied upstream.
    mask = hourly_count >= (0.5 * 365 * 24)
    # ...and any block that runs past the end of the data window (empty blocks
    # have no maximum, hence a NaN label -- the coverage check already drops them)
    mask &= np.array([np.isfinite(y) and block_end(y, block_start_month) <= window_end for y in water_year])
    t = t[mask]
    yearly_max = yearly_max[mask]
    t_yearly_max = t_yearly_max[mask]

    df = pd.DataFrame({'t': t, 'monthly_max': yearly_max, 't_monthly_max': t_yearly_max})
    df = df.dropna()

    print(f"   FINAL STNDtoMHHW value: {STNDtoMHHW:.4f} m")
    print(f"   This will be used to convert from station datum to MHHW")

    return df, STNDtoMHHW, station_name, year0


# ---------------------------------------------------------------------------
# Data-validation utilities (used in batch pre-processing)
# ---------------------------------------------------------------------------

def validate_sea_level_data(df):
    if df.empty:
        raise ValueError("No valid sea level data found")
    if df['sea_level'].isna().all():
        raise ValueError("All sea level values are NaN")
    extreme_values = df['sea_level'].abs() > 10
    if extreme_values.any():
        print(f"   Warning: {extreme_values.sum()} extreme sea level values found (>10m)")
    print(f"   Loaded {len(df)} valid records from {df['date'].min()} to {df['date'].max()}")
    return df


def remove_outliers(df, column='sea_level', n_std=4):
    mean_val = df[column].mean()
    std_val = df[column].std()
    mask = abs(df[column] - mean_val) < n_std * std_val
    return df[mask].reset_index(drop=True)


def calculate_monthly_climatology(df):
    return df.groupby('month')['sea_level'].apply(lambda x: np.nanmean(x))


def calculate_mma(df, monthly_climatology=None):
    if monthly_climatology is None:
        monthly_climatology = calculate_monthly_climatology(df)
    return df.apply(lambda row: row['sea_level'] - monthly_climatology[row['month']], axis=1)


def create_monthly_maxima(df):
    return df.set_index('date').resample('ME').agg({'sea_level': 'max'})


# ---------------------------------------------------------------------------
# Directory helpers
# ---------------------------------------------------------------------------

def make_directories(rsl_xr, dirs):
    """Ensure model output directories exist and create per-station sub-dirs."""
    model_output_dir = Path(dirs['model_output_dir'])
    run_dir = Path(dirs['run_dir'])
    model_output_dir.mkdir(parents=True, exist_ok=True)

    if 'record_id' in rsl_xr.coords:
        id_coord = rsl_xr.record_id
    elif 'station_id' in rsl_xr.coords:
        id_coord = rsl_xr.station_id
    else:
        # single-station fallback
        id_val = rsl_xr.attrs.get('id', rsl_xr.attrs.get('station_id', 'unknown'))
        (model_output_dir / str(id_val)).mkdir(parents=True, exist_ok=True)
        id_coord = None

    if id_coord is not None:
        for rid in id_coord:
            (model_output_dir / str(rid.values)).mkdir(parents=True, exist_ok=True)

    cleanup_files = ['best.txt', 'T.txt', 'CI.txt', 'Y.txt', 'mio.txt', 'scein.dat', 'sceout.dat']
    for file_name in cleanup_files:
        fp = run_dir / file_name
        if fp.exists():
            fp.unlink()


def make_directoryDict(base_dir):
    base_dir = Path(base_dir)
    data_dir = base_dir / 'data'
    return {
        'data_dir':        data_dir,
        'input_dir':       base_dir / 'model_input',
        'model_output_dir': data_dir / 'GEV_model_output',
        'CI_dir':          base_dir / 'covariates',
        'run_dir':         data_dir / 'model_run',
    }


# ---------------------------------------------------------------------------
# Combined NetCDF output helper
# ---------------------------------------------------------------------------

def combine_datasets(model_output_dir):
    """Combine per-station RL_muN.nc files into a single multi-station Dataset."""
    file_paths = glob.glob(str(model_output_dir / '**/RL_muN.nc'), recursive=True)
    datasets = []
    for file_path in file_paths:
        try:
            ds = xr.open_dataset(file_path, engine='netcdf4')
        except Exception as e:
            print(f"Warning: netcdf4 failed for {file_path} ({e}), trying h5netcdf...")
            ds = xr.open_dataset(file_path, engine='h5netcdf')

        record_id = int(ds.attrs.get('record_id'))
        station_name = ds.attrs.get('station_name')
        x = ds.attrs.get('x')

        ds = ds.expand_dims({'record_id': [record_id]})
        ds['x'] = xr.DataArray(x, dims=['x_dim'])
        ds.attrs['station_name'] = station_name
        datasets.append(ds)

    try:
        combined_ds = xr.concat(datasets, dim='record_id', combine_attrs='override')
        print("Combined dataset created successfully.")
    except Exception as e:
        print(f"An error occurred during dataset concatenation: {e}")
        return None

    for attr in ['station_name', 'model_parameters', 'model_standard_error', 'model', 'x', 'record_id']:
        combined_ds.attrs.pop(attr, None)

    return combined_ds
