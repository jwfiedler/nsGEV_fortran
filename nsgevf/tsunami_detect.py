"""
tsunami_detect.py — scan tide-gauge stations for hourly sea-level spikes near
known tsunamigenic earthquakes, to build a verified per-station exclusion list.

Candidate events come from an NOAA NGDC tsunami-event TSV export
(https://www.ngdc.noaa.gov/hazel/view/hazards/tsunami/event-data). A candidate
is only reported for a station if its hourly record actually shows an
anomalous spike in a window around the event — this avoids blindly excluding
dates where the event didn't reach that gauge.

Usage:
    python -m nsgevf.tsunami_detect --tsv tsunamis.tsv --stations-dir /path/to/stations \
        --min-magnitude 7.5 --out flagged_tsunamis.csv
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr


def _in_pacific_basin(lat, lon):
    """
    Rough source-region filter for earthquakes capable of a basin-wide Pacific
    teletsunami: within the Pacific Ring of Fire's latitude band, and NOT in
    the Atlantic/Mediterranean/Indian Ocean longitude ranges that some
    countries bordering the Pacific also have territory in (e.g. Turkey,
    Portugal, India). Deliberately generous — false positives here are cheap
    (they just get checked against real station data downstream); the goal is
    only to drop sources that plainly can't propagate to the Pacific.
    """
    if lat is None or lon is None:
        return False
    if not (-60 <= lat <= 65):
        return False
    # Longitude ranges that ARE the Pacific basin (crossing the antimeridian):
    # roughly 100E through 180 through -60W.
    return lon >= 100 or lon <= -60


def load_candidate_events(tsv_path, min_magnitude=7.5, pacific_only=True):
    """Parse the NGDC tsunami TSV into a DataFrame of candidate event dates.

    pacific_only : restrict to earthquakes located in the Pacific basin
        (see _in_pacific_basin), since only those can produce a teletsunami
        reaching Pacific tide gauges. Non-Pacific M7.5+ events (Atlantic,
        Mediterranean, Indian Ocean) are otherwise indistinguishable from
        coincidental storm-driven tide-residual noise at a Pacific station.
    """
    with open(tsv_path) as f:
        reader = csv.reader(f, delimiter='\t')
        rows = list(reader)
    header = rows[0]
    idx = {name: i for i, name in enumerate(header)}
    data_rows = [r for r in rows[2:] if len(r) >= len(header)]

    def to_float(s):
        try:
            return float(s)
        except (ValueError, TypeError):
            return None

    events = []
    for r in data_rows:
        mag = to_float(r[idx['Earthquake Magnitude']])
        if mag is None or mag < min_magnitude:
            continue
        lat, lon = to_float(r[idx['Latitude']]), to_float(r[idx['Longitude']])
        if pacific_only and not _in_pacific_basin(lat, lon):
            continue
        year, mo, dy = r[idx['Year']], r[idx['Mo']] or '1', r[idx['Dy']] or '1'
        try:
            date = pd.Timestamp(year=int(year), month=int(mo), day=int(dy))
        except (ValueError, TypeError):
            continue
        events.append({
            'date': date, 'magnitude': mag, 'latitude': lat, 'longitude': lon,
            'country': r[idx['Country']], 'location': r[idx['Location Name']],
        })
    return pd.DataFrame(events).sort_values('date').reset_index(drop=True)


def _load_hourly_series(nc_path):
    with xr.open_dataset(nc_path) as ds:
        sl_var = next(v for v in ['sea_level', 'water_level', 'ssh', 'observed'] if v in ds)
        has_predicted = 'predicted' in ds.variables
        df = pd.DataFrame({
            'date': pd.to_datetime(ds[sl_var]['time'].values),
            'sea_level': ds[sl_var].values.flatten(),
            'predicted': ds['predicted'].values.flatten() if has_predicted else np.nan,
        }).dropna(subset=['sea_level'])
        station_id = ds.attrs.get('id', nc_path.stem)
        station_name = ds.attrs.get('name', nc_path.stem)
    if df['sea_level'].abs().mean() > 100:
        df['sea_level'] /= 1000.0
        if has_predicted:
            df['predicted'] /= 1000.0
    df = df.sort_values('date').drop_duplicates(subset=['date']).reset_index(drop=True)
    df['residual'] = df['sea_level'] - df['predicted'] if has_predicted else np.nan
    return df, station_id, station_name


def check_station_for_event(df, event_date, window_hours=36, sigma_threshold=3.0):
    """
    Check whether a station's hourly record shows an anomalous non-tidal
    residual (observed - predicted astronomical tide) within +/- window_hours
    of event_date. A tsunami rides on top of the normal tidal cycle, so
    comparing against the tide prediction isolates it directly rather than
    requiring the raw observed value to be extreme in absolute terms.

    Falls back to a global-MAD check on raw sea level if the station has no
    'predicted' tide (rare), using a higher, absolute-value-appropriate
    threshold since that check is much less sensitive.

    Returns (is_flagged, peak_value, peak_time, sigma_above) or None if no
    data covers the window.
    """
    lo = event_date - pd.Timedelta(hours=window_hours)
    hi = event_date + pd.Timedelta(hours=window_hours)
    window = df[(df['date'] >= lo) & (df['date'] <= hi)]
    if window.empty:
        return None

    has_predicted = df['predicted'].notna().any()
    if has_predicted:
        signal = df['residual']
        window_signal = window['residual']
        threshold = sigma_threshold
    else:
        signal = df['sea_level']
        window_signal = window['sea_level']
        threshold = max(sigma_threshold, 6.0)

    med = signal.median()
    mad = np.median(np.abs(signal - med))
    sigma = 1.4826 * mad
    if sigma <= 0 or window_signal.isna().all():
        return None

    peak_idx = window_signal.abs().idxmax()
    peak_val = window.loc[peak_idx, 'sea_level']
    peak_time = window.loc[peak_idx, 'date']
    sigma_above = abs(window_signal.loc[peak_idx] - med) / sigma

    return (sigma_above >= threshold, peak_val, peak_time, sigma_above)


def scan_stations(stations_dir, events, window_hours=36, sigma_threshold=5.0):
    """Scan every station's .nc file against every candidate event. Returns a DataFrame of flags."""
    flags = []
    nc_files = sorted(Path(stations_dir).glob('*.nc'))
    for i, nc_path in enumerate(nc_files):
        try:
            df, station_id, station_name = _load_hourly_series(nc_path)
        except Exception as e:
            print(f"  [{i+1}/{len(nc_files)}] SKIP {nc_path.name}: {e}")
            continue

        print(f"  [{i+1}/{len(nc_files)}] {station_id} ({station_name}) — {len(df):,} hourly obs")
        for _, ev in events.iterrows():
            result = check_station_for_event(df, ev['date'], window_hours, sigma_threshold)
            if result is None:
                continue
            is_flagged, peak_val, peak_time, sigma_above = result
            if is_flagged:
                flags.append({
                    'station_id': station_id, 'station_name': station_name,
                    'event_date': ev['date'].date(), 'event_location': f"{ev['country']} — {ev['location']}",
                    'event_magnitude': ev['magnitude'],
                    'peak_time': peak_time, 'peak_value_m': peak_val, 'sigma_above': round(sigma_above, 2),
                })

    return pd.DataFrame(flags)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tsv', required=True, help='Path to the NGDC tsunami-event TSV export.')
    parser.add_argument('--stations-dir', required=True, help='Directory of station .nc files.')
    parser.add_argument('--min-magnitude', type=float, default=7.5,
                         help='Minimum earthquake magnitude for a candidate event (default: 7.5).')
    parser.add_argument('--window-hours', type=float, default=36,
                         help='Hours before/after the event date to search for a spike (default: 36).')
    parser.add_argument('--sigma-threshold', type=float, default=5.0,
                         help='Global-MAD sigma threshold (on the tide-residual, or raw sea level if no '
                              'predicted-tide variable) above which a spike is flagged (default: 5.0).')
    parser.add_argument('--include-non-pacific', action='store_true',
                         help='Include candidate earthquakes outside the Pacific basin (default: excluded, '
                              'since they cannot produce a teletsunami reaching Pacific tide gauges).')
    parser.add_argument('--out', default='flagged_tsunamis.csv', help='Output CSV path.')
    args = parser.parse_args()

    events = load_candidate_events(args.tsv, min_magnitude=args.min_magnitude,
                                    pacific_only=not args.include_non_pacific)
    print(f"Loaded {len(events)} candidate events (magnitude >= {args.min_magnitude}"
          f"{', Pacific basin only' if not args.include_non_pacific else ''}).")

    flagged = scan_stations(args.stations_dir, events, args.window_hours, args.sigma_threshold)
    flagged.to_csv(args.out, index=False)
    print(f"\nFlagged {len(flagged)} station/event spikes -> {args.out}")
    if not flagged.empty:
        print(flagged.to_string(index=False))


if __name__ == '__main__':
    main()
