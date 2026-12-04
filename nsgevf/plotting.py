import os
import numpy as np
import pandas as pd
import xarray as xr
from pathlib import Path
from scipy.optimize import brentq
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns
import plotly.graph_objects as go

from .stats import adjust_w_for_plotting

def plotTimeDependentReturnValue_plotly(ridString, STNDtoMHHW, model_output_dir, station_name, year0plot, mm=None, model='best'):
    # Load the best model dataset
    _model_files = {
        'best':   'RL_best.nc',
        'nodal':  'RL_muN.nc',
        'trend':  'RL_muT.nc',
    }
    nc_name = _model_files.get(model, model)
    nc_path = Path(model_output_dir) / ridString / nc_name
    if not nc_path.exists() and model == 'best':
        nc_path = Path(model_output_dir) / ridString / "RL_muN.nc"
    ds = xr.open_dataset(nc_path)

    # NOTE: NetCDF files have datum='STND', so values are relative to station datum
    # Convert to MHHW by subtracting STNDtoMHHW ONCE
    dsMHHW = ds - STNDtoMHHW
    dsMHHW.attrs['units'] = 'm, MHHW'

    # Get the first year
    year0 = dsMHHW['Year'][0].item()

    # Generate the Seaborn color palette and convert to hex
    seaborn_palette = sns.color_palette()  # Adjust the palette as needed
    cmap = [mcolors.to_hex(color) for color in seaborn_palette]

    # Create Plotly figure
    fig = go.Figure()

    # Only annotate years that exist in the dataset
    all_years = dsMHHW['Year'].values
    # Shift by 0.5 so lines are centered in each year rather than at Jan 1
    year_centers = all_years + 0.5
    yearseval = [y for y in [2008, 2020] if y in all_years]

    # Layout configuration
    fig.update_layout(
        title=f'Nonstationary GEV Return Levels: {station_name}',
        xaxis_title='Year',
        yaxis_title='Sea level (m, MHHW)',
        yaxis=dict(showline=True, linecolor='black', mirror=True, tickformat='.2f', autorange=True),
        xaxis=dict(showline=True, linecolor='black', mirror=True, tickformat='.0f', range=[year0plot, int(all_years[-1]) + 1]),
        legend_title='Return Period',
        legend=dict(
            x=1.1,  # Position the legend horizontally
            y=1,  # Position the legend at the top
        ),    
        template='plotly_white',
        width = 900,
        height = 600
    )

    # Plot each return period

    for i, rp in enumerate(dsMHHW['ReturnPeriod']):
        fig.add_trace(go.Scatter(
            x=year_centers,
            y=dsMHHW['ReturnLevel'][i].values,
            mode='lines',
            line=dict(color=cmap[i], width=2),
            name=f'{rp.values}y',
            hovertemplate='%{x:.0f}: %{y:.3f} m'
        ))
        for year in yearseval:
            yrval = dsMHHW['ReturnLevel'][i].sel(Year=year).values
            std = dsMHHW['RL_high'][i].sel(Year=year).values - yrval
            fig.add_trace(go.Scatter(
                x=[year + 0.5],
                y=[yrval],
                mode='markers+text',
                marker=dict(color=cmap[i], size=10),
                hovertemplate='%{x:.0f}: %{y:.3f} m',
                textposition='top right',
                name=f'{year}: {yrval:.2f} ± {std:.3f} m'
            ))

    for i in range(2):
        rgba_color = mcolors.to_rgba(cmap[i], alpha=0.2)  # Adjust alpha for transparency

        # Convert the RGBA color to Plotly-friendly format
        fillcolor = f'rgba({rgba_color[0]*255}, {rgba_color[1]*255}, {rgba_color[2]*255}, {rgba_color[3]})'
        fillcolor0 = f'rgba({rgba_color[0]*255}, {rgba_color[1]*255}, {rgba_color[2]*255}, 0)'

        # Add fill between RL_high and RL_low using rgba for transparency
        fig.add_trace(go.Scatter(
            x=year_centers,
            y=dsMHHW['RL_high'][i].values,
            mode='lines',  # This can be 'none' if you don't want the line, but usually 'lines' is good
            line=dict(color=fillcolor0),  # Hide the line if desired
            fillcolor=fillcolor,  # Custom RGBA color with transparency
            name='Upper Confidence Interval',
            showlegend=False,
            hoverlabel=dict(
                bgcolor=fillcolor,  # Set background color for the hover box
                font_color=cmap[i]  # Set font color to match the color map
            ),
            hovertemplate='%{x:.0f}: %{y:.3f} m'
        ))

        fig.add_trace(go.Scatter(
            x=year_centers,
            y=dsMHHW['RL_low'][i].values,
            mode='lines',  # Again, this can be 'none' if you don't want a line drawn
            fill='tonexty',  # This tells Plotly to fill to the previous trace
            fillcolor=fillcolor,  # Same fillcolor for consistency
            line=dict(color=fillcolor0),  # Hide the line if desired
            showlegend=False,
            name = 'Lower Confidence Interval',
            hoverlabel=dict(
                bgcolor=fillcolor,  # Set background color for the hover box
                font_color=cmap[i]  # Set font color to match the color map
            ),
            hovertemplate='%{x:.0f}: %{y:.3f} m'
        ))





    # Plot observed monthly maxima if provided
    if mm is not None:
        obs_x = mm['t_monthly_max']
        if hasattr(obs_x.iloc[0], 'year'):
            # datetime index — convert to fractional year
            import pandas as pd
            obs_x = obs_x.apply(lambda d: d.year + (d.month - 1) / 12)
        fig.add_trace(go.Scatter(
            x=obs_x.values,
            y=mm['monthly_max'].values - STNDtoMHHW,
            mode='markers',
            marker=dict(color='black', size=4, symbol='cross'),
            name='Monthly maxima',
            hovertemplate='%{x:.1f}: %{y:.3f} m'
        ))

    # Save the figure
    savename = f'TimeDependentReturnValue_{ridString}.html'


    plotly_dir = Path(model_output_dir) / ridString
    plotly_dir.mkdir(parents=True, exist_ok=True)
    fig.write_html(plotly_dir / savename, full_html=True)
    return fig

def plotExtremeSeasonality(T0, seaLevel, x_s,w_s, recordID, STNDtoMHHW, dirs, station_name, ReturnPeriod=50, SampleRate=12, saveToFile=True):
    
    
    dt = 0.001
    t2 = np.arange(0, 1.101, dt)
    w = adjust_w_for_plotting(x_s,w_s)
    b0, a0, xi, b1, b2, b3, b4, b5, b6 = w[:9] # basics + seasonal cycle
    
    # Define the mu using the harmonic series
    mu = (b0 + b1 * np.cos(2 * np.pi * t2) + b2 * np.sin(2 * np.pi * t2) +
          b3 * np.cos(4 * np.pi * t2) + b4 * np.sin(4 * np.pi * t2) +
          b5 * np.cos(8 * np.pi * t2) + b6 * np.sin(8 * np.pi * t2))
    psi = a0
    
    # Define the time within the year
    twinthinyear =T0-np.floor(T0)
    
    T = T0
    R = ReturnPeriod
    S = SampleRate

    # get seaLevelS for all ReturnPeriods
    # preallocate seaLevelS with Nans for each ReturnPeriod
    seaLevelS = np.zeros((len(R), len(t2)))
    
    for i in range(len(R)):
        prob = 1 - (1 / (R[i]*S)) ### ALTERED FROM MATLAB CODE!!! ###
        seaLevelS[i,:] = mu - (psi/xi) * (1 - (-np.log(prob)) ** (-xi))
    
    
    serieCV = np.ones(len(T))
    
    # Find the root of the Quantilentime function
    def Quantilentime(x, R):
        t00, t11 = 0.00001, 1.00001
        km = 12
        dt = 0.001
        ti = np.arange(t00, t11, dt)

        # x is the base location level we are solving for
        # seasonal harmonics modulate around x
        mut = (b0 +
               w[3] * np.cos(2 * np.pi * ti) + w[4] * np.sin(2 * np.pi * ti) +
               w[5] * np.cos(4 * np.pi * ti) + w[6] * np.sin(4 * np.pi * ti) +
               w[7] * np.cos(8 * np.pi * ti) + w[8] * np.sin(8 * np.pi * ti))

        psi = a0   # scale parameter a0
        xit = xi   # shape parameter xi

        # vectorized factor (equation 10, Menendez & Woodworth 2009)
        factor = np.sum(np.maximum(1 + xit * (x - mut) / psi, 1e-4) ** (-1.0 / xit))

        Pr = 1 - (1.0 / R)
        y = -Pr + np.exp(-km * factor * dt)
        return y
    
    YY = np.zeros(len(ReturnPeriod))  # Preallocate for storing results
    x0 = np.mean(mu)  # Initial guess for root finding, can be adjusted if needed

    for i, R in enumerate(ReturnPeriod):
        found = False
        for width in [0.5, 1, 2, 5]:  # Try increasing widths if root is not found
            a,b = x0 - width, x0 + width
            try:
                fa = Quantilentime(a, R)
                fb = Quantilentime(b, R)
                if fa * fb < 0:  # Check if there is a root in the interval
                    YY[i] = brentq(Quantilentime, a, b, args=(R,))
                    found = True
                    break
            except Exception:
                continue  # If an error occurs, try the next width
        if not found:
            print(f"Warning: Could not find a root for R={R} with the given bounds. Consider adjusting the initial guess or bounds.")
            YY[i] = x0
    
   # Start plotting
    fig, sss = plt.subplots(figsize=(10, 5))

    cmap = sns.color_palette()

    
    
    for i, R in enumerate(ReturnPeriod):
        # seaLevelS and YY are calculated relative to station datum, convert to MHHW
        sss.plot(t2, seaLevelS[i, :] - STNDtoMHHW, '-.', linewidth=2, color=cmap[i])
        sss.plot(t2, np.ones(len(t2)) * YY[i] - STNDtoMHHW, linewidth=2, color=cmap[i], label=f'R={R} years')
    # seaLevel (monthly maxima) is also relative to station datum, convert to MHHW
    sss.plot(twinthinyear, seaLevel-STNDtoMHHW, '+k', markersize=5, label='Monthly maxima',alpha=1)
    sss.grid(True,alpha=0.5)

    # arrange yaxis for breathing room
    meanmaxSL = np.nanmean(seaLevel-STNDtoMHHW)
    rangemaxSL = np.nanmax(seaLevel) - np.nanmin(seaLevel) # Range

    plt.axis([0, 1.001, meanmaxSL-rangemaxSL, meanmaxSL+rangemaxSL])
    plt.xticks(np.arange(0.08333/2, 1, 1/6), ['Jan', 'Mar', 'May', 'Jul', 'Sep', 'Nov'])
    
    # add legend
    fig.legend(loc='lower center', fontsize=11, ncol = 3, bbox_to_anchor=(0.5, -0.1))

    
    plt.ylabel('Sea level (m, MHHW)')
    plt.tight_layout()

    plt.title('Seasonal sea level extremes:  ' + station_name + ' (' + str(recordID) +')')

    # save the figure
    figure_dir = Path(dirs['model_output_dir']).parent / 'figures'
    if saveToFile:
        figure_dir.mkdir(parents=True, exist_ok=True)
        savename = 'SeasonalExtremeVariations_'+ str(recordID) +'.png'
        savedir = figure_dir / savename
        plt.savefig(savedir, dpi=250, bbox_inches='tight')

    return fig, cmap


def plotTimeDependentReturnValue(ridString, STNDtoMHHW, model_output_dir, station_name, output_dir, mm, year0plot, saveToFile=True, model='best'):
    """
    model : str
        Which NetCDF to load. Options: 'best' (RL_best.nc), 'nodal' (RL_muN.nc),
        'trend' (RL_muT.nc), or a full filename string.
    """
    _model_files = {
        'best':                 'RL_best.nc',
        'trend':                'RL_muT.nc',
        'nodal':                'RL_muN.nc',
        'perigean':             'RL_muP.nc',
        'nodal_perigean':       'RL_muNP.nc',
        'cvte_location':        'RL_muT_cv1.nc',
        'nodal_cvte_location':  'RL_muT_NP_cv1.nc',
        'nodal_cvte_scale':     'RL_muT_NP_cv2.nc',
    }
    nc_name = _model_files.get(model, model)
    ds = xr.open_dataset(Path(model_output_dir) / ridString / nc_name)
    
    # NOTE: NetCDF files have datum='STND', so values are relative to station datum
    # Convert to MHHW by subtracting STNDtoMHHW ONCE
    dsMHHW = ds - STNDtoMHHW
    dsMHHW.attrs['units'] = 'm, MHHW'

    # Get the first year
    year0 = dsMHHW['Year'][0].item()

    # Generate the Seaborn color palette and convert to hex
    seaborn_palette = sns.color_palette()  # Adjust the palette as needed
    cmap = [mcolors.to_hex(color) for color in seaborn_palette]

    # Create the figure
    fig = plt.figure(figsize=(10,5))
    sss = fig.add_subplot(1, 1, 1)

    yearseval = [2008,2023]

    for i, rp in enumerate(dsMHHW['ReturnPeriod']):
        sss.plot(dsMHHW['Year'], dsMHHW['ReturnLevel'][i], color=cmap[i], linewidth=2, label=f'{rp.values}y')
        for year in yearseval:
            if year in dsMHHW['Year'].values:
                try:
                    yrval = dsMHHW['ReturnLevel'][i].sel(Year = year).values
                    std = dsMHHW['RL_high'][i].sel(Year = year).values - yrval
                    sss.scatter(year, yrval, color=cmap[i], s=50, label=f'{year}: {yrval:.2f} ± {std:.3f}  m')
                except Exception as e:
                    print(f"Error processing year {year} for return period {rp.values}: {e}")
            else:
                print(f"Year {year} not in dataset for return period {rp.values}, skipping.")

    sss.fill_between(dsMHHW['Year'], dsMHHW['RL_low'][0,:], dsMHHW['RL_high'][0,:], color=cmap[0], alpha=0.2)
    sss.fill_between(dsMHHW['Year'], dsMHHW['RL_low'][1,:], dsMHHW['RL_high'][1,:], color=cmap[1], alpha=0.2)

    # add monthly maxima
    # mm values are relative to station datum, so convert to MHHW for consistency
    tvalues = np.array(mm['t'])  # Assuming mm['t'] is a numpy array
    monthly_max_values = np.array(mm['monthly_max'])  # Assuming mm['monthly_max'] is a numpy array
    sss.plot(tvalues+year0, monthly_max_values-STNDtoMHHW, '+k', markersize=5, label='Monthly maxima',alpha=1)    

    # add title of station name
    sss.set_title('Nonstationary GEV Return Levels: ' + station_name)

    sss.set_xlabel('Year')
    sss.set_ylabel('Sea level (m, MHHW)')
    sss.grid(True,alpha=0.2)

    sss.legend(title='Return Period', loc='upper left', bbox_to_anchor=(1, 1),fontsize=10)

    # arrange yaxis for breathing room
    meanmaxSL = np.nanmean(monthly_max_values-STNDtoMHHW)
    rangemaxSL = np.nanmax(monthly_max_values) - np.nanmin(monthly_max_values) # Range

    sss.axis([year0plot, 2023, meanmaxSL-0.5*rangemaxSL, meanmaxSL+0.75*rangemaxSL])

    # save the figure
    if saveToFile:
        savename = 'TimeDependentReturnValue_'+ ridString +'.png'
        savedir = Path(output_dir) / savename
        plt.savefig(savedir, dpi=300, bbox_inches='tight')

    return fig


def plot_location(w, modelInfo, label, offset=0, component=True):
    """
    Plot location parameter components from the GEV model.
    
    Args:
        w: Model parameters array
        modelInfo: Model information dictionary
        label: Label for the plot
        offset: Vertical offset for the plot
        component: Whether to demean the component
    
    Returns:
        amp: Amplitude of the component
    """
    # After adjust_w_for_plotting, the parameters are arranged as:
    b0, b1, b2, b3, b4, b5, b6 = w[0], w[3], w[4], w[5], w[6], w[7], w[8]  # location + seasonal
    bLT, bCI, aCI, bN1, bN2, bP1, bP2 = w[9], w[10], w[11], w[12], w[13], w[14], w[15]  # scale + trends

    # extra location covariates (elements 18 onward), with their series in modelInfo['covariateExtra']
    bX = np.asarray(w[18:], dtype=float)
    has_extra = bool(np.any(bX != 0))

    # Check if w[10] (bCI) is zero (i.e., no covariate contribution)
    if bCI == 0 and not has_extra:
        ti = np.arange(0, modelInfo['t'][-1], 0.01)
        CI = 0  # Covariate is zero if bCI is zero
    else:
        ti = pd.Series(modelInfo['t']) 
        CI = pd.Series(modelInfo['covariate']) if bCI != 0 else 0  # Covariate values

    # Make sure CI and ti are aligned (if CI is a series)
    if isinstance(CI, pd.Series) and len(CI) != len(ti):
        raise ValueError("Length of covariate CI does not match the length of ti.")

    # Define mut (location(t)) as a function of ti and CI
    mut = (b0 * np.exp(bLT * ti) +
           b1 * np.cos(2 * np.pi * ti) + b2 * np.sin(2 * np.pi * ti) +
           b3 * np.cos(4 * np.pi * ti) + b4 * np.sin(4 * np.pi * ti) +
           b5 * np.cos(8 * np.pi * ti) + b6 * np.sin(8 * np.pi * ti) +
           bN1 * np.cos((2 * np.pi / 18.61) * ti) + bN2 * np.sin((2 * np.pi / 18.61) * ti) +
           bP1 * np.cos((2 * np.pi / 4.425) * ti) + bP2 * np.sin((2 * np.pi / 4.425) * ti) +
           (bCI * CI))
    extra_mu = 0
    if has_extra:
        X = np.atleast_2d(np.asarray(modelInfo['covariateExtra'], dtype=float))
        if X.shape != (len(bX), len(ti)):
            raise ValueError(f"modelInfo['covariateExtra'] must hold {len(bX)} series of length {len(ti)}")
        extra_mu = pd.Series(bX @ X, index=ti.index)
        mut = mut + extra_mu

    # Calculate the amplitudes for each harmonic and the covariate
    amp_annual = np.sqrt(b1**2 + b2**2)      # First harmonic (annual cycle)
    amp_semiannual = np.sqrt(b3**2 + b4**2)  # Second harmonic (semiannual cycle)
    amp_third = np.sqrt(b5**2 + b6**2)       # Third harmonic (quarterly or 8π cycle)
    amp_nodal = np.sqrt(bN1**2 + bN2**2)     # Nodal component
    amp_perigean = np.sqrt(bP1**2 + bP2**2)  # Perigean component
    amp_covariate = 0.5 * (np.max(bCI * CI + extra_mu) - np.min(bCI * CI + extra_mu)) # peak-to-peak, all covariates
    amp_trend = 0.5*(b0 * np.exp(bLT * modelInfo['t'][-1]) - b0*np.exp(bLT * modelInfo['t'][0]))  # Trend amplitude

    delta_trend = b0 * np.exp(bLT * modelInfo['t'][-1]) - b0*np.exp(bLT * modelInfo['t'][0])
    # trend_rate = delta_trend / (modelInfo['t'][-1] - modelInfo['t'][0])  # Trend rate in cm/year
    
    amp_trend = 0.5 * delta_trend  # Trend amplitude
    amp_seasonal = np.sqrt(amp_annual**2 + amp_semiannual**2 + amp_third**2)
    
    # Calculate the total amplitude
    amp = np.sqrt(amp_seasonal**2 + amp_nodal**2 + amp_perigean**2 + amp_covariate**2 + amp_trend**2)

    # Subtract the datum offset
    mut = mut - modelInfo['STNDtoMHHW']

    if component:
        mut_demeaned = mut - np.mean(mut)
    else:
        mut_demeaned = mut
    
    # add zero line for reference in gray
    plt.axhline(y=offset, color='gray', linestyle='-.', alpha=0.5)

    # Plot the result
    plt.plot(ti+modelInfo['year0'], mut_demeaned + offset, label=label + ' (' + str(round(amp*100, 2)) + ' cm)') 
    return amp


def make_component_figure(w, modelInfo, model, time):
    """
    Make a figure showing location parameter components.
    
    Args:
        w: Model parameters array
        modelInfo: Model information dictionary
        model: xarray Dataset with model results
        time: Time series
    
    Returns:
        fig: Figure object
        amps: Dictionary of amplitudes
        ax: Axes object
    """
    fig, ax = plt.subplots(1, 1, figsize=(10, 10))
    returnYear = 10

    # Add returnYear-year return level to the plot
    plt.plot(model['Year']+0.5, 
            model['ReturnLevel'].sel(ReturnPeriod=returnYear)-modelInfo['STNDtoMHHW'], 
            label=f'{returnYear}-year Return Level', color='black', linewidth=2) 

    # add error bars as shaded area from model['RL_low'] to model['RL_high']
    plt.fill_between(model['Year']+0.5, 
                    model['RL_high'].sel(ReturnPeriod=returnYear)-modelInfo['STNDtoMHHW'], 
                    model['RL_low'].sel(ReturnPeriod=returnYear)-modelInfo['STNDtoMHHW'],
                    color='gray', alpha=0.2)

    # Add monthly maxima, centered
    mm = np.array(modelInfo['monthlyMax']) - modelInfo['STNDtoMHHW']
    plt.scatter(time, mm, color='gray', label='Monthly Maxima', s=5)
    amp_full = plot_location(w, modelInfo, label='Full μ(t)', offset=0, component=False)

    # First plot: Covariate contribution
    wnew = np.zeros(len(w))
    if len(w) > 10:
        wnew[10] = w[10]  # Only use the covariate component
    offset1 = -0.2  # Offset for the plot
    amp_CI = plot_location(wnew, modelInfo, label=modelInfo['covariateName'] , offset=offset1)

    # Second plot: Seasonal components
    wnew = np.zeros(len(w))
    wnew[1:9] = w[1:9]  # Seasonal components
    offset1 -= 0.2  # Increment offset correctly
    amp_S = plot_location(wnew, modelInfo, label='Seasonal', offset=offset1)

    # Third plot: Long-term trend
    wnew = np.zeros(len(w))
    if len(w) > 9:
        wnew[9] = w[9]  # Long-term trend component
    wnew[0] = w[0]  # Plus base value
    offset1 -= 0.2  # Increment offset correctly
    amp_LT = plot_location(wnew, modelInfo, label='Long-term trend', offset=offset1)

    # Fourth plot: Nodal component
    wnew = np.zeros(len(w))
    if len(w) > 13:
        wnew[12:14] = w[12:14]  # Nodal components
    elif len(w) > 12:
        wnew[12] = w[12]  # Partial nodal component
    offset1 -= 0.2  # Increment offset correctly
    amp_N = plot_location(wnew, modelInfo, label='Nodal', offset=offset1)

    # Fifth plot: Perigean component
    wnew = np.zeros(len(w))
    if len(w) > 15:
        wnew[14:16] = w[14:16]  # Perigean components
    elif len(w) > 14:
        wnew[14] = w[14]  # Partial perigean component
    offset1 -= 0.2  # Increment offset correctly
    amp_P = plot_location(wnew, modelInfo, label='Perigean', offset=offset1)

    plt.title('Location Parameter Components: ' + model.attrs['station_name'] + ' (' + str(modelInfo.get('stationID', modelInfo.get('recordID', ''))) + ')')
    plt.xlim(modelInfo['t'][0] + modelInfo['year0'], modelInfo['t'][-1] + modelInfo['year0'])
    plt.ylabel('Height above MHHW (m)')

    # Add legend to the outside of the plot
    plt.legend(loc='upper left', bbox_to_anchor=(1, 1))
    plt.subplots_adjust(right=0.85)

    # add a second y-axis on the right side to label components
    ax2 = ax.twinx()
    ax2.set_ylim(ax.get_ylim())
    ax2.set_yticks(np.arange(0, offset1-0.2, -0.2))
    ax2.set_yticklabels([' Full μ(t)', ' ' +
                      modelInfo['covariateName'] + ' μ_CI(t)' , 
                      ' Seasonal μ_S(t)', 
                      ' Long-term trend μ_LT(t)', 
                      ' Nodal μ_N(t)' ,' Perigean μ_P(t)'])
    
    amps = [amp_full, amp_CI, amp_S, amp_LT, amp_N, amp_P]
    amp_names = ['Full', 'Covariate', 'Seasonal', 'Long-term trend', 'Nodal', 'Perigean']

    # Get the default color cycle
    color_cycle = plt.rcParams['axes.prop_cycle'].by_key()['color']
    x_line_position = 0.86
    y_ticks = ax2.get_yticks()
    
    # Draw vertical lines on the figure using figure-relative coordinates
    for i, amp in enumerate(amps):
        ymin_fig = ax2.transData.transform((0, y_ticks[i] - amp))[1]  # Bottom of the line
        ymax_fig = ax2.transData.transform((0, y_ticks[i] + amp))[1]  # Top of the line
        ymin_norm = fig.transFigure.inverted().transform((0, ymin_fig))[1]  # Convert to figure normalized
        ymax_norm = fig.transFigure.inverted().transform((0, ymax_fig))[1]  # Convert to figure normalized
        
        # Plot vertical line in figure coordinates
        fig.lines.append(plt.Line2D([x_line_position, x_line_position], [ymin_norm, ymax_norm],
                                    transform=fig.transFigure, solid_capstyle='round',
                                    color = color_cycle[i],linestyle='-', linewidth=3))

    amps = dict(zip(amp_names, amps))
    return fig, amps, ax


def create_location_components_plot(model_output_dir, station_id, output_dir):
    """
    Create the location parameter components plot using the best GEV model.
    
    Args:
        model_output_dir (Path): Base model output directory
        station_id (int): Station ID 
        output_dir (Path): Output directory for plots
        
    Returns:
        tuple: (plot_path, amps) or (None, None) if failed
    """
    import json
    
    # Paths to model files
    station_dir = Path(model_output_dir) / str(station_id)
    
    # Load the best model parameters
    best_params_path = station_dir / 'best_params.json'
    if not best_params_path.exists():
        print(f"Best model parameters not found for station {station_id}")
        return None, None
    
    with open(best_params_path, 'r') as f:
        output = json.load(f)
        modelInfo = output['modelInfo']
        params = output['w']
        x = output['x']
    
    # Load the best model NetCDF file
    best_model_path = station_dir / 'RL_best.nc'
    if not best_model_path.exists():
        print(f"Best model NetCDF not found for station {station_id}")
        return None, None
    
    model = xr.open_dataset(best_model_path)
    
    # Prepare time series and parameters
    time = modelInfo['year0'] + pd.Series(modelInfo['t'])
    w = adjust_w_for_plotting(x, params)
    
    # Create the components figure
    fig, amps, ax = make_component_figure(w, modelInfo, model, time)

    # Save the figure
    station_name = modelInfo['station_name'].replace(' ', '_').replace(',', '')
    plot_filename = f'LocationComponents_{station_name}_{station_id}_MMA.png'
    plot_path = Path(output_dir) / plot_filename
    
    fig.savefig(plot_path, bbox_inches='tight', dpi=300)
    print(f"Location components plot saved to: {plot_path}")
    
    # Save amplitudes to JSON
    amps_json_path = station_dir / 'location_param_component_amps_MMA.json'
    with open(amps_json_path, 'w') as f:
        json.dump(amps, f, indent=2)
    print(f"Component amplitudes saved to: {amps_json_path}")
    
    model.close()

    
    return plot_path, amps, fig