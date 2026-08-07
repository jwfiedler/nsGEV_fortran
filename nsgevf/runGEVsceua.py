#%%
import os
import json
import numpy as np
import pandas as pd
import xarray as xr

from .models import run_CI_models, run_noClimateIndex_models
from .stats import adjust_w_for_plotting
from .io import make_directories, make_directoryDict, get_monthly_max_time_series, get_yearly_max_time_series
from .correlation import upsert_correlation_results, get_CI_correlationLag, climate_indices_norm_filename
from .plotting import plotTimeDependentReturnValue, plotExtremeSeasonality


#%%
def load_and_clean_data(data_dir,rsl_filename, station_ids):
    """Load and clean the sea level dataset."""
    try:
        with xr.open_dataset(data_dir / rsl_filename, engine='netcdf4') as rsl:
            rsl_hourly = rsl.load()
    except Exception as e:
        print(f"Warning: netcdf4 backend failed ({e}), trying h5netcdf...")
        with xr.open_dataset(data_dir / rsl_filename, engine='h5netcdf') as rsl:
            rsl_hourly = rsl.load()
    return rsl_hourly

def get_correlation_lag_csv(rsl_hourly, climateIndex, CI_dir, config, x_NPT, w_NPT, timescale='monthly', stationID=None):
    """Compute correlation lags for the current station and upsert into the CSV.
    Always recomputes so that stale entries are replaced rather than accumulated.

    ``stationID`` can be passed directly (preferred when calling from a notebook
    loop). Falls back to ``config['STATION_IDS'][0]`` for backward compatibility
    with the full runGEVsceua pipeline.
    """
    csv_path = CI_dir / 'CI_correlation_results.csv'
    if stationID is not None:
        current_station = stationID
    else:
        current_station = config['STATION_IDS'][0]

    # Always recompute for current station so results stay fresh
    print(f"Computing correlation lags for station {current_station} (will replace any existing results)...")
    results = []
    plot_data_list = []
    recordID = current_station
    if timescale == 'yearly':
        mm, _, station_name, _ = get_yearly_max_time_series(recordID, rsl_hourly, config)
    else:
        mm, _, station_name, _ = get_monthly_max_time_series(recordID, rsl_hourly, config)
    
    # create mm_mu, by removing the mu(t) component from mm
    # Define mu(t) using the parameters from x_NPT,w_NPT from run_noClimateIndex_models and the time array from mm
    ti = mm['t'].values
    w = adjust_w_for_plotting(x_NPT, w_NPT)  # Adjust w for plotting if needed
    b0, b1, b2, b3, b4, b5, b6 = w[0], w[3], w[4], w[5], w[6], w[7], w[8]  # location + seasonal
    bLT, bN1, bN2, bP1, bP2 = w[9], w[12], w[13], w[14], w[15]  # scale + trends        
    mut = (b0 * np.exp(bLT * ti) +
       b1 * np.cos(2 * np.pi * ti) + b2 * np.sin(2 * np.pi * ti) +
       b3 * np.cos(4 * np.pi * ti) + b4 * np.sin(4 * np.pi * ti) +
       b5 * np.cos(8 * np.pi * ti) + b6 * np.sin(8 * np.pi * ti) +
       bN1 * np.cos((2 * np.pi / 18.61) * ti) + bN2 * np.sin((2 * np.pi / 18.61) * ti) +
       bP1 * np.cos((2 * np.pi / 4.425) * ti) + bP2 * np.sin((2 * np.pi / 4.425) * ti))

    mm_mu = mm.copy()
    mm_mu['monthly_max'] = mm['monthly_max'] - mut

    for CIname in climateIndex:
        rmax, lag, p_value, plot_data = get_CI_correlationLag(mm_mu, CI_dir, CIname, recordID=recordID, station_name=station_name, timescale=timescale, covariate_names=climateIndex)
        results.append({
            'climateIndex': CIname,
            'max_corr': rmax,
            'lag': lag,
            'p_value': p_value,
            'station': station_name,
            'stationID': recordID,
            'significant': p_value < 0.05
        })
        plot_data_list.append(plot_data)
    
    # Upsert new results into the CSV (replaces existing rows for this station)
    new_df = pd.DataFrame(results)
    upsert_correlation_results(CI_dir, new_df, timescale=timescale)
    print(f"Updated correlation results for station {current_station} ({station_name}).")
        
    # Generate combined correlation plot for this station
    import matplotlib.pyplot as plt
    n_plots = len(plot_data_list)
    n_cols = 2
    n_rows = (n_plots + n_cols - 1) // n_cols
    
    fig = plt.figure(figsize=(14, 5 * n_rows))
    
    for idx, pdata in enumerate(plot_data_list):
        # Calculate correct subplot positions
        row = idx // n_cols
        col_offset = idx % n_cols
        left_plot = row * (n_cols * 2) + col_offset * 2 + 1
        right_plot = row * (n_cols * 2) + col_offset * 2 + 2
        
        # Left subplot: Correlation vs lag
        ax1 = plt.subplot(n_rows, n_cols * 2, left_plot)
        ax1.plot(range(pdata['orig_lag'] + 1), pdata['corr'], marker='o')
        ax1.axhline(y=0, color='k', linestyle='--', alpha=0.3)
        ax1.scatter(pdata['lagmax'], pdata['rmax'], color='red', s=100, 
                   label=f"Max: r={pdata['rmax']:.3f} at lag={pdata['lagmax']}", zorder=5)
        ax1.set_title(f"Correlation vs Lag: {pdata['CIname']}")
        ax1.set_xlabel('Lag (months)')
        ax1.set_ylabel('Correlation Coefficient')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Right subplot: Scatter plot at max lag
        ax2 = plt.subplot(n_rows, n_cols * 2, right_plot)
        if pdata['lagmax'] == 0:
            CI_lagged = pdata['CI'][pdata['mask_final']]
            mmax_lagged = pdata['mmax'][pdata['mask_final']]
        else:
            mask_lag = ~(np.isnan(pdata['CI'][:-pdata['lagmax']]) | np.isnan(pdata['mmax'][pdata['lagmax']:]))
            CI_lagged = pdata['CI'][:-pdata['lagmax']][mask_lag]
            mmax_lagged = pdata['mmax'][pdata['lagmax']:][mask_lag]
        
        ax2.scatter(CI_lagged, mmax_lagged, alpha=0.5)
        ax2.set_xlabel(f"{pdata['CIname']} (normalized)")
        ax2.set_ylabel('Monthly Max Sea Level')
        ax2.set_title(f"Scatter (lag={pdata['lagmax']}, n={pdata['n']}, r={pdata['rmax']:.3f}, p={pdata['p_value']:.2e})")
        ax2.grid(True, alpha=0.3)
        
        # Add trendline
        if len(CI_lagged) > 1:
            z = np.polyfit(CI_lagged, mmax_lagged, 1)
            p_fit = np.poly1d(z)
            ax2.plot(sorted(CI_lagged), p_fit(sorted(CI_lagged)), "r--", alpha=0.8, linewidth=2)
    
    plt.suptitle(f'Climate Index Correlations - Station {recordID} ({station_name})', fontsize=16, y=0.995)
    plt.tight_layout()
    
    # Create correlation_plots subfolder
    plot_dir = CI_dir / 'correlation_plots'
    plot_dir.mkdir(exist_ok=True)
    
    plot_path = plot_dir / f'correlation_analysis_station_{recordID}.png'
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"   Saved combined correlation plot: {plot_path.relative_to(CI_dir.parent)}")

    _suffix = '_yearly' if timescale == 'yearly' else ''
    return pd.read_csv(CI_dir / f'CI_correlation_results{_suffix}.csv')



    
    # make normed covariate csv
def make_normed_climate_indices_csv(config, dirs):
    """Create a CSV file with normalized covariates.

    Sentinel missing-data values (e.g. -9999, -999.9) are replaced with NaN
    before normalization.  All indices are trimmed to their common date overlap
    so that each is normalized over the same period and statistics are
    comparable across indices.

    Writes to a per-covariate-set filename (see climate_indices_norm_filename)
    rather than a fixed 'climate_indices_norm.csv', because config['COVARIATE']
    (and therefore the correct normalization window -- indices differ in how
    far back their data goes) can differ per station, and dirs['CI_dir'] is a
    single shared directory across a parallel batch run. A fixed shared
    filename would let concurrent workers race to overwrite each other's file
    with a different column set / window.
    """
    SENTINELS = [-9999, -9999.0, -999.9, -999, -999.0, -99, -99.0]

    climate_indices = pd.DataFrame()
    for CIname in config['COVARIATE']:
        CI_df = pd.read_csv(dirs['CI_dir'] / f'{CIname.lower()}.csv', index_col=0)
        CI_df = CI_df.rename(columns={'value': CIname.upper()})
        # Replace common missing-data sentinels with NaN
        CI_df = CI_df.replace(SENTINELS, np.nan)
        climate_indices = pd.concat([climate_indices, CI_df], axis=1)

    # Trim to the window where every index has valid data, so normalization
    # statistics are computed over the same period for all indices.
    climate_indices.index = pd.to_datetime(climate_indices.index)
    valid_mask = climate_indices.notna().all(axis=1)
    valid_dates = climate_indices.index[valid_mask]
    if len(valid_dates) == 0:
        raise ValueError("No overlapping valid data found across climate indices -- "
                         "check for sentinel values or mismatched date ranges.")
    first_valid, last_valid = valid_dates[0], valid_dates[-1]
    climate_indices = climate_indices.loc[first_valid:last_valid]
    print(f"Normalizing climate indices over common period: "
          f"{first_valid.date()} - {last_valid.date()} ({len(valid_dates)} months)")

    # Normalize over the common window
    climate_indices = (climate_indices - climate_indices.mean()) / climate_indices.std()

    filename = climate_indices_norm_filename(config['COVARIATE'])
    climate_indices.to_csv(dirs['CI_dir'] / filename)


def runGEVsceua(configFile):
    """ Main function to run the nonstationary GEV models for sea level data. """
    
    # Validate config file exists
    if not os.path.exists(configFile):
        raise FileNotFoundError(f"Configuration file not found: {configFile}")
    
    with open(configFile, 'r') as f:
        config = json.load(f)
    
    # Validate required configuration keys
    required_keys = ['BASE_DIR', 'RSL_FILENAME', 'STATION_IDS', 'MODEL_TYPE', 'COVARIATE', 'LIMITS']
    missing_keys = [key for key in required_keys if key not in config]
    if missing_keys:
        raise KeyError(f"Missing required configuration keys: {missing_keys}")

    # Parse the configuration file
    # base_dir = os.getcwd()  # Get the current working directory
    print(f"Base directory: {config['BASE_DIR']}")  # This is where the script will run
    dirs = make_directoryDict(config['BASE_DIR'])  # Create directory structure

    # Make run_dir station-specific so parallel jobs don't clobber each other's T.txt/Y.txt/CI.txt
    station_ids = config.get('STATION_IDS', [])
    if len(station_ids) == 1:
        dirs['run_dir'] = dirs['run_dir'] / str(station_ids[0])

    # Create run directory
    run_dir = dirs['run_dir']
    run_dir.mkdir(parents=True, exist_ok=True)  # Ensure directory exists
    
    timescale = config.get('TIMESCALE', 'monthly').lower()
    print(f"Timescale: {timescale}")

    print(f"Using limits from config file:")
    for param, lim in config['LIMITS'].items():
        print(f"  {param}: {lim}")
    
    # Load and clean the dataset
    rsl_hourly = load_and_clean_data(dirs['data_dir'], config['RSL_FILENAME'], config['STATION_IDS'])    
    make_directories(rsl_hourly, dirs)  # Create necessary directories    # Get runWithoutModel setting from config
    runWithoutModel = config.get('RUN_WITHOUT_MODEL', False)
    print(f"Running models with RUN_WITHOUT_MODEL = {runWithoutModel}")

    if config['MODEL_TYPE'] == 'MMA':   
        print("Processing MMA (Mean Monthly Anomaly) model type...")
        # MMA data will be handled in prep_model_input_data when CIname starts with 'MMA'
        pass

    if config['MODEL_TYPE'] == 'CLIMATE_INDICES':
        print("Processing CLIMATE_INDICES model type...")
        make_normed_climate_indices_csv(config, dirs)

    if config['MODEL_TYPE'] == 'LAG_CLIMATE_INDICES':
        print("Processing LAG_CLIMATE_INDICES model type...")
        make_normed_climate_indices_csv(config, dirs)
        # get_correlation_lag_csv(rsl_hourly, config['COVARIATE'], dirs['CI_dir'], config)

    # run the models for all recordIDs
    print(f"\nRunning models for station IDs: {config['STATION_IDS']}")
    for recordID in config['STATION_IDS']:
        print(f"\n=== Processing Station ID: {recordID} ===")
        
        # Run base models (seasonal, trend, nodal)
        print("Running base models (no climate index)...")
        try:
            print(f"  Calling run_noClimateIndex_models for station {recordID}")
            STNDtoMHHW, station_name, year0, mm, _, _, SignifN, x_NPT, w_NPT, wcomp, SignifNP, fixed_seasonal_scale = run_noClimateIndex_models(rsl_hourly,recordID,dirs, config, CIname='None', timescale=timescale)
            
            print(f"  Base models completed successfully for station {station_name}")
            print(f"  Returned arrays: x_NPT={x_NPT}, w_NPT length={len(w_NPT)}")
        except Exception as e:
            print(f"ERROR in base models for station {recordID}: {str(e)}")
            import traceback
            traceback.print_exc()
            continue
        
        # Ensure COVARIATE is a list
        COVARIATE = config['COVARIATE']
        if isinstance(COVARIATE, str):
            COVARIATE = [COVARIATE]
        
        # Optionally strip perigean from covariate models (INCLUDE_PERIGEAN=False)
        if not config.get('INCLUDE_PERIGEAN', True):
            x_NPT = list(x_NPT)
            if len(x_NPT) > 7:
                x_NPT[7] = 0
            SignifNP = False
            print("  Perigean component excluded from covariate models (INCLUDE_PERIGEAN=False)")

        # Run models with climate indices/covariates
        print(f"Running models with covariates: {COVARIATE}")
        try:
            if config['MODEL_TYPE'] == 'LAG_CLIMATE_INDICES':
                get_correlation_lag_csv(rsl_hourly, COVARIATE, dirs['CI_dir'], config, x_NPT, w_NPT, timescale=timescale)
            results = run_CI_models(rsl_hourly,recordID,False,dirs, config,x_NPT, w_NPT, wcomp, SignifN,SignifNP, timescale=timescale, fixed_seasonal_scale=fixed_seasonal_scale)
            # results = None
            if results is None or results[0] is None:
                print(f"Covariate models skipped")
            else:
                print(f"Covariate models completed successfully!")
                print(f"Results summary: {type(results)} with {len(results) if hasattr(results, '__len__') else 'N/A'} elements")
        except Exception as e:
            print(f"ERROR in covariate models for station {recordID}: {str(e)}")
            import traceback
            traceback.print_exc()
            continue
            
    print(f"\n=== Analysis Complete ===")
    print(f"Results saved to: {dirs['model_output_dir']}")



def main():
    """Main entry point for the command-line interface."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Run nonstationary GEV models for sea level data')
    parser.add_argument('--config', '-c', 
                       default='config.json',
                       help='Path to configuration JSON file (default: config.json)')
    
    args = parser.parse_args()
    
    print("Running nsGEV_MMA analysis...")
    print(f"Using configuration file: {args.config}")
    
    runGEVsceua(configFile=args.config)


#%%
if __name__ == "__main__":
    main()