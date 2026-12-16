# -*- coding: utf-8 -*-
"""
Created on Wed Jan 28 20:30:03 2026

@author: b471282
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import string
from mpl_toolkits.axes_grid1 import make_axes_locatable
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import geopandas as gp
from pathlib import Path
from shapely.geometry import box
import matplotlib.patches as mpatches
import matplotlib.lines as mlines

FIG_DIR = Path('figures')

plt.rcParams.update({
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 9,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    'svg.fonttype': 'none'
})
data_file = './output/peat_hydraulic_database.csv'
ptf_file = './output/lit_peat_bd_ks_ptfs.csv'

# Loading sample points
df = pd.read_csv('./output/peat_hydraulic_database.csv')
print(f"Number of samples in database: {len(df)}")
print(f"Number of sources in database: {len(df.Source.unique())}")
print(f"Number of sites in database: {len(df['Site'].unique())}")
ks_methods = ['3_mod_cube', '5_permeameter', '6_Ksat_instrument']
sub = df.loc[df['Ks method'].isin(ks_methods)]
sub = sub.dropna(subset=['Bulk density (g/cm3)'])
print(f"Number of samples within the specified methods and with a bulk density: {len(sub)}")

# For geographic plot, convert to geodataframe
gdf = gp.GeoDataFrame(
    df, geometry=gp.points_from_xy(df.Lon, df.Lat), crs="EPSG:4326")
world = gp.read_file("https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_110m_admin_0_countries.geojson")

# Literautre PTF table load 
tab = pd.read_csv('./output/lit_peat_bd_ks_ptfs.csv', sep=';')
tab.rename({'PTF for python': 'PTF'}, inplace=True, axis=1)
tab.sort_values(by='Shortname', inplace=True)
tab.index = tab.Shortname

# %%  Method dependent scatter plots against BD, von Post, depth and macroporosity
ks_methods = ['2_piezo', '3_mod_cube','4_multi-step_outflow', '5_permeameter', '6_Ksat_instrument']
ks_labels = ['Piezometer\nLog₁₀ Ks (m/s)', 'Mod. cube\nLog₁₀ Ks (m/s)', 'Multi-step outflow\nLog₁₀ Ks (m/s)', 'Permeameter\nLog₁₀ Ks (m/s)', 'Ksat instrument\nLog₁₀ Ks (m/s)']*10
var = ['log10 Bulk density (g/cm3)',
       'log10 Depth (m)',
       'von Post',  'Macroporosity (%)']
       
df['log10 Bulk density (g/cm3)'] = np.log10(df['Bulk density (g/cm3)'])
df['log10 Depth (m)'] = np.log10(df['Depth (m)'])
colors = ['C'+str(i) for i in range(10)]
fig, ax = plt.subplots(
    len(ks_methods)+1,
    len(var),
    sharex='col',
    sharey=True,
    figsize=(7, 10))

# Precompute category order per variable (important for consistent x-axis)
category_orders = {}
for v in var:
    if 'ordered' in v:
        category_orders[v] = sorted(df[v].dropna().unique())

for k, method in enumerate(ks_methods):

    ax[k, 0].set_ylabel(ks_labels[k])

    for i, v in enumerate(var):
        if v == 'log10 Depth (m)':
            filt = df.loc[
                (df['Ks method'] == method) &
                (df[v].notna()) & (df['Disturbance'] == 'natural')].dropna(subset=['log10 Ks (m/s)', v])
        else:
            filt = df.loc[
                (df['Ks method'] == method) &
                df[v].notna()].dropna(subset=['log10 Ks (m/s)', v])
        n_obs = len(filt)
        x = filt[v].values.reshape(-1, 1)
        y = filt['log10 Ks (m/s)'].values

        # Scatter plot
        ax[k, i].scatter(x, y, s=1, color='k')
            
        if n_obs > 1:
            model = LinearRegression()
            model.fit(x, y)
        
            y_pred = model.predict(x)
        
            r2 = r2_score(y, y_pred)
        
            # Sort for clean regression line
            sort_idx = np.argsort(x[:, 0])
            ax[k, i].plot(
                x[sort_idx],
                y_pred[sort_idx],
                linewidth=1, color=colors[k])
            # regression line in last row
            ax[len(ks_methods), i].plot(
                x[sort_idx],
                y_pred[sort_idx],
                linewidth=1, color=colors[k])
        
            r2_text = f'$R^2$ = {r2:.2f}'
        else:
            r2_text = '$R^2$ = NA'
        ax[k, i].set_xlabel('')
        # ---- Add n text ----
        
        text_string = f'n = {n_obs}'
        if r2_text:
            text_string += f'\n{r2_text}'

        ax[k, i].text(
            0.03, 1-0.78,
            text_string,
            transform=ax[k, i].transAxes,
            # fontsize=8,
            verticalalignment='top')
for i, axes in enumerate(ax.flat):
    axes.text(
        0.02, 0.98,
        f"{string.ascii_lowercase[i]})",
        transform=axes.transAxes,
        va="top",
        ha="left",
        fontweight="bold"
    )

# Only bottom row gets x-label
k = len(ks_methods)
ax[k, 0].set_ylabel('log₁₀ Ks (m/s)')
for i, v in enumerate(var):
    clean_v = v.replace('log10', 'log₁₀').replace('(g/cm3)', '(g/cm³)')
    ax[k, i].set_xlabel(clean_v)

# Remove automatic pandas super-title
plt.suptitle('')
plt.tight_layout()
plt.savefig(FIG_DIR/'3_Method_dependent_Ks_eval.png', dpi=300, bbox_inches='tight')

# %% Geographic plot samples counts with histogram
fig, ax_map = plt.subplots(figsize=(7, 7))

# attach axes to the map axis
divider = make_axes_locatable(ax_map)
ax_hist_lat = divider.append_axes("right", size="12%", pad=0.1, sharey=ax_map)
ax_hist_lon = divider.append_axes("bottom", size="20%", pad=0.1, sharex=ax_map)

# main map
world.plot(ax=ax_map, color="lightgrey")

counts = (gdf.groupby(["Lat","Lon"]).size().reset_index(name="sample_count"))

sc = ax_map.scatter(counts["Lon"], counts["Lat"],  c=counts["sample_count"],
                    vmax=20, s=10, edgecolor="k", linewidth=0.1)

ax_map.set_xlim(-155,150)
ax_map.set_ylim(-40,80)

# histograms
ax_hist_lon.hist(counts["Lon"], bins=100, weights=counts["sample_count"])

ax_hist_lat.hist(counts["Lat"], bins=50, orientation="horizontal", 
                 weights=counts["sample_count"])

# remove redundant ticks
ax_hist_lat.tick_params(axis="y", labelleft=False)
ax_map.tick_params(axis="x", labelbottom=False)

# ax_hist_lon.margins(x=10)
# ax_hist_lat.margins(y=10)

ax_hist_lon.set_xlabel("Longitude")
ax_hist_lon.set_ylabel("Count")
ax_map.set_ylabel("Latitude")
ax_hist_lat.set_xlabel("Count")

# create inset colorbar axis inside map (width height relative to map axis)
ax_cbar = inset_axes(ax_map, width="20%", height="2%", loc="lower left",
                     borderpad=2)

cbar = fig.colorbar(sc, cax=ax_cbar, orientation="horizontal")
cbar.ax.tick_params(labelsize=8, length=2)
cbar.outline.set_linewidth(0.6)
cbar.set_label("Number of samples", fontsize=8, loc='center')
cbar.ax.xaxis.set_label_position("top")

# Saving 
plt.savefig(FIG_DIR / '1_Geographic_dist_Ks.png', dpi=300, bbox_inches='tight')

# %% Number of context variables in dataset (Reviewer 2 comment 4)
df = pd.read_csv('./output/peat_hydraulic_database.csv')
ks_methods = ['3_mod_cube', '5_permeameter', '6_Ksat_instrument']
sub = df.loc[df['Ks method'].isin(ks_methods)]
sub['Context n'] = sub['Peat substrate'].notna().astype(int) + sub['Peatland type'].notna().astype(int) + sub['Tree cover'].notna().astype(int) + sub['Climate zone'].notna().astype(int) + + sub['Disturbance'].notna().astype(int) 
ax = sub['Context n'].plot(kind='hist', bins=[0.5, 1.5, 2.5, 3.5, 4.5, 5.5], width=0.5)
plt.xlabel('Number of context described')
# %% Confounding effects within the open vs forest group (Reviewer 2 comment 1a)
df = pd.read_csv('./output/peat_hydraulic_database.csv')
ks_methods = ['3_mod_cube', '5_permeameter', '6_Ksat_instrument']
df = df.loc[df['Ks method'].isin(ks_methods)]
wetland_trans = {'moderate fen': 'fen', 'raised bog': 'bog', 'blanket': 'bog', 'poor fen': 'fen', 'rich fen': 'fen'}
disturbance_trans = {'marginal drainage': np.nan, 'natural': 'pristine',
                    'burnt': np.nan, 'drained': 'drained',
                    'water treatment': np.nan, 'unspecified': np.nan,
                    'natural ': 'pristine', 'rewetted': 'drained', 'compound disturbance': 'drained'}
df['Peatland type'] = df['Peatland type'].replace(wetland_trans)
df['Disturbance'] = df['Disturbance'].replace(disturbance_trans)
df['Peat substrate'] = df['Peat substrate'].str.lower()

subsets = {
    "Bog":        df.loc[df["Peatland type"].isin(
                      ["bog", "raised bog", "blanket"])],
    "Fen":        df.loc[df["Peatland type"].isin(
                      ["moderate fen", "poor fen", "rich fen", "fen"])],
    "Sedge":      df.loc[(df["Peat substrate"] == "sedge") &
                           (df["Disturbance"] == "pristine")],
    "Sphagnum":   df.loc[(df["Peat substrate"] == "sphagnum") &
                           (df["Disturbance"] == "pristine")],
    "Woody":      df.loc[(df["Peat substrate"] == "woody") &
                           (df["Disturbance"] == "pristine")],
    "Disturbed":  df.loc[df["Disturbance"] == 'drained'],
    "Pristine":   df.loc[df["Disturbance"] == "pristine"],
    "Forest":     df.loc[df["Tree cover"] == "forest"],
    "Open":       df.loc[df["Tree cover"] == "open"],
    "Tropic":     df.loc[df["Climate zone"] == "tropical"],
    "Northern":   df.loc[df["Climate zone"] == "northern"],
    "Permafrost": df.loc[df["Climate zone"] == "permafrost"],
    "Generic":    df,
}

fig, ax = plt.subplots(2,3, figsize=(8, 8))
ax = ax.ravel()
settings = ["Peatland type", "Disturbance", "Peat substrate", "Climate zone", 'Ks method']

for i, setting in enumerate(settings):
    counts = pd.DataFrame({
        'Open': subsets['Open'].groupby(setting)['Site'].count(),
        'Forest': subsets['Forest'].groupby(setting)['Site'].count()
    })
    
    counts.plot(kind='bar', ax=ax[i], width=0.8)
    
    ax[i].set_xlabel(setting)
    ax[i].set_ylabel('Number of sites')
    ax[i].legend(title='Tree cover')
plt.xticks(rotation=90)
plt.tight_layout()
plt.show()

# %% Depth distribution for each measurement type (Reviewer 1 comment 3)
fig, ax = plt.subplots(1,2 )
v = 'log10 Depth (m)'

subplots = ['Only pristine', 'All samples']
for i, title in enumerate(subplots):
    data = []
    labels = []
    for k, method in enumerate(ks_methods):
        if i == 1:
            filt = df.loc[
                (df['Ks method'] == method) &
                df[v].notna()
            ].dropna(subset=['log10 Ks (m/s)', v])
        else:
            filt = df.loc[
                (df['Ks method'] == method) &
                (df[v].notna()) & (df['Disturbance'] == 'natural')].dropna(subset=['log10 Ks (m/s)', v])
    
        data.append(filt[v].values)
        labels.append(ks_labels[k])
    
    ax[i].boxplot(data, tick_labels=labels)
    
    ax[i].set_ylabel(v)
    ax[i].set_xlabel('Ks method')
    ax[i].set_title(title)
    ax[i].tick_params(axis='x', labelrotation=90)
    
plt.tight_layout()
plt.show()

# %% Plot literature pedotranfer functions with data density # 2
depth = 0.1
koivar = 0
mask = df['Bulk density (g/cm3)'].notna()
tab.index = np.arange(len(tab))
fig, ax = plt.subplots(6, 5, sharex=True, sharey=True, figsize=(10, 10))
ax = ax.ravel()
for i in tab.index.values:
    interval = tab.loc[i, 'Range of BD'].split('-')
    BD = np.linspace(float(interval[0]), float(interval[1]))
    KS = eval(tab.loc[i, 'PTF'])
    h = ax[i].hist2d(df.loc[mask, 'Bulk density (g/cm3)'], df.loc[mask, 'log10 Ks (m/s)'], range=[[0, 0.4], [-9, -1]], bins=[30, 30], cmin=1)
    ax[i].plot(BD, KS, c='r')
    # ax[i].scatter(df.loc[mask, 'Bulk density (g/cm3)'],
    #             df.loc[mask, 'log10 Ks (m/s)'])
    ax[i].set_title(tab.loc[i, 'Shortname'])
    # ax[i].grid()

fig.supylabel('Log10 Ks (m/s)')
fig.supxlabel('Bulk density (g/cm3)')
plt.xlim(-0.01, 0.41)
plt.ylim(-9, -1)
plt.tight_layout()
cax = fig.add_axes([0.27, -0.05, 0.5, 0.02])
fig.colorbar(h[3], cax=cax, orientation='horizontal', label='Observation count')
tab.index = tab.Shortname

# %% Plot literature pedotranfer functions categorized according to context # 3

def return_subsets(filt, values=False):
 #    cols = ['Bulk density (g/cm3)', 'log10 Ks (m/s)']
    df_bog = filt.loc[(filt['Peatland type'].isin(['bog', 'raised bog', 'blanket']))]
    df_fen = filt.loc[(filt['Peatland type'].isin(['moderate fen', 'poor fen', 'rich fen', 'fen']))]
    df_sedge = filt.loc[(filt['Peat substrate'] =='Sedge') & (filt['Disturbance'] == 'natural')]
    df_sphag = filt.loc[(filt['Peat substrate'] =='Sphagnum') & (filt['Disturbance'] == 'natural')]
    df_wood = filt.loc[filt['Peat substrate'] =='Woody']
    df_dist = filt.loc[filt['Disturbance'].isin(['marginal drainage', 'burnt', 'drained',
           'compound disturbance', 'extraction site',
           'rewetted'])]
    df_prist = filt.loc[filt['Disturbance'].isin(['natural'])]
    df_forest = filt.loc[filt['Tree cover'].isin(['forest'])]
    df_open = filt.loc[filt['Tree cover'].isin(['open'])]
    df_trop = filt.loc[filt['Climate zone'].isin(['tropical'])]
    df_north = filt.loc[filt['Climate zone'].isin(['northern'])]
    df_perm = filt.loc[filt['Climate zone'].isin(['permafrost'])]
    data_subsets = [[df_fen, df_bog],
                    [df_prist, df_dist],
                    [df_sphag, df_sedge, df_wood],
                    [df_forest, df_open],
                    [df_trop, df_north, df_perm]]
    return data_subsets

titles = ['Peatland type', 'Disturbance', 'Peat substrate', 'Tree cover', 'Climate zone']
ds_labels = [['Fen', 'Bog'], ['Pristine', 'Disturbed'], ['Sphagnum', 'Sedge', 'Woody'], ['Forest', 'Open'], ['Tropic', 'Northern', 'Permafrost']]
data_subsets = return_subsets(df)

# Flatten subsets and append the full dataset
dfs = [x for xs in data_subsets for x in xs] + [df]
names = [x for xs in ds_labels for x in xs] + ['Generic']

# Plot settings
fig, ax = plt.subplots(
    2, 3,
    sharex=True,
    sharey=True,
    figsize=(7, 6)
)
ax = ax.ravel()

plot_titles = titles + ['Generic']

# Linestyles and -widths to distinguish PTFs
linestyles = ['-', '--', '-.', ':']
linewidths = [1, 2, 2.5]

for i, category in enumerate(plot_titles):
    letter = f"{string.ascii_lowercase[i]}"
    ax[i].set_title(f"{letter}) {category}", loc="left", fontweight="bold")
    ax[i].grid(alpha=0.3)

    # Select relevant subsets
    if category == 'Generic':
        subset_names = ['Generic']
    else:
        subset_names = ds_labels[i]

    # Restart colormap for each panel
    cmap = plt.get_cmap('tab10')
    colors = {
        name: cmap(j) for j, name in enumerate(subset_names)
    }
    # Plot observations
    for name in subset_names:

        subset_idx = names.index(name)
        subset_df = dfs[subset_idx]

        ax[i].scatter(
            subset_df['Bulk density (g/cm3)'],
            subset_df['log10 Ks (m/s)'],
            s=0.5,# edgecolor='k', linewidth=0.1,
            color=colors[name],
            alpha=0.5, zorder=0,
            label=name)

    # Plot PTFs
    for name in subset_names:

        idx = tab.loc[
            tab['Context'].str.capitalize() == name
        ].index

        for j, k in enumerate(idx):
            interval = tab.loc[k, 'Range of BD'].split('-')
            BD = np.linspace(float(interval[0]),float(interval[1]))
            KS = eval(tab.loc[k, 'PTF'])

            ax[i].plot(
                BD,KS,
                color=colors[name],
                linestyle=linestyles[j % len(linestyles)],
                linewidth=linewidths[(j // len(linestyles)) % len(linewidths)],
                label=tab.loc[k, 'Shortname'])

    ax[i].legend(loc='upper center', bbox_to_anchor=(0.5, -0.15),
                 ncol=2, frameon=True, fontsize=8)

# Axis labels and limits
fig.supylabel('log₁₀ Ks (m/s)')
fig.supxlabel('Bulk density (g/cm³)')

plt.xlim(-0.01, 0.41)
plt.ylim(-9, -1)

fig.subplots_adjust(
    hspace=0.55,  # Vertical spacing between panels
    wspace=0.2,   # Horizontal spacing
    bottom=0.08)

plt.tight_layout()
plt.savefig(FIG_DIR/'2_Literature_PTFs_categorized.png', dpi=300, bbox_inches='tight')

# %%

gdf = gp.GeoDataFrame(df, geometry=gp.points_from_xy(df.Lon, df.Lat), crs="EPSG:4326")
df.loc[df['Source'] == 'Branham & Strack 2014']
blab = gdf.loc[df['Source'] == 'Branham & Strack 2014'].total_bounds
blab = gdf.loc[df['Source'] == 'Bourgault et al. 2018'].total_bounds
blab = gdf.loc[df['metastudy'] == 'Qi et al. 2025'].total_bounds
world = gp.read_file("https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_110m_admin_0_countries.geojson")

# %% Geographical extent
fig, ax = plt.subplots(figsize=(10, 10))
mask = tab['Geographic extent'].notna()
already_plotted = []
for i in tab.loc[mask].index.values:
# i = 1
    ge = tab.loc[i, 'Geographic extent']
    if isinstance(ge, str):
        if ge not in already_plotted:

            if len(ge) > 25:
                # [float(g) for g in ge.replace('(', '').replace(')', '').split(',')]
                blab = box(*[float(g) for g in ge.replace('(', '').replace(')', '').split(',')])
                plt.plot(*blab.exterior.xy, label=tab.loc[i, 'Shortname'])
                already_plotted.append(ge)
            else:
                blab = [float(g) for g in ge.replace('(', '').replace(')', '').split(',')]
                plt.scatter(blab[1], blab[0], label=tab.loc[i, 'Shortname'])
                already_plotted.append(ge)


world.plot(ax=ax, color='lightgrey', edgecolor='black', zorder=0)
plt.legend()

# %% OBS vs PREDICTED 

def subplot_label(n):
    """0 -> a, 1 -> b, ..., 25 -> z, 26 -> aa, 27 -> ab, ..."""
    label = ""
    while True:
        n, remainder = divmod(n, 26)
        label = chr(97 + remainder) + label
        if n == 0:
            return label
        n -= 1

def get_subset(filt: pd.DataFrame, label: str, bd_range: str='0-2') -> pd.DataFrame:
    """Return the data rows corresponding to a subgroup label."""
    bd_col = "Bulk density (g/cm3)"
    ks_col = "log10 Ks (m/s)"
    subsets = {
        "Bog":        filt.loc[filt["Peatland type"].isin(
                          ["bog", "raised bog", "blanket"])],
        "Fen":        filt.loc[filt["Peatland type"].isin(
                          ["moderate fen", "poor fen", "rich fen", "fen"])],
        "Sedge":      filt.loc[(filt["Peat substrate"] == "sedge")], # &
                               # (filt["Disturbance"] == "pristine")],
        "Sphagnum":   filt.loc[(filt["Peat substrate"] == "sphagnum")],  #&
                               # (filt["Disturbance"] == "pristine")],
        "Woody":      filt.loc[(filt["Peat substrate"] == "woody")], # &
                           #    (filt["Disturbance"] == "pristine")],
        "Disturbed":  filt.loc[filt["Disturbance"] == 'drained'],
        "Drained":  filt.loc[filt["Disturbance"] == 'drained'],
        "Pristine":   filt.loc[filt["Disturbance"] == "pristine"],
        "Burnt":      filt.loc[filt["Disturbance"] == "burnt"],
        'Rewetted':   filt.loc[filt["Disturbance"] == "rewetted"],
        "Forest":     filt.loc[filt["Tree cover"] == "forest"],
        "Open":       filt.loc[filt["Tree cover"] == "open"],
        "Tropic":     filt.loc[filt["Climate zone"] == "tropical"],
        "Northern":   filt.loc[filt["Climate zone"] == "northern"],
        "Permafrost": filt.loc[filt["Climate zone"] == "permafrost"],
        "Generic":    filt,
    }
    df_filt = subsets.get(label, pd.DataFrame(columns=[bd_col, ks_col]))
    
    # apply interval
    bd_lo, bd_hi = [float(x) for x in bd_range.split("-")]
    df_filt = df_filt.loc[df_filt[bd_col].between(bd_lo, bd_hi)]

    return df_filt


def eval_ptf(ptf_expr: str, bd_range: np.ndarray,
             depth: float = 0.1) -> np.ndarray:
    """
    Evaluate a PTF expression string over a BD array.
    Mirrors the original: BD is the x variable, depth
    are available as in the original plotting code.
    """
    BD   = bd_range          # necesary for ptf string to work in eval!
    try:
        return np.array(eval(ptf_expr), dtype=float)
    except Exception:
        return np.full_like(bd_range, np.nan)


def calc_R2(filt: pd.DataFrame, label: str, ptf_expr: str, bd_range: str = '0-2') -> float:
    bd_col = "Bulk density (g/cm3)"
    ks_col = "log10 Ks (m/s)"
    df_filt = get_subset(filt, label, bd_range)
    y = df_filt[ks_col]
    y_pred=eval_ptf(ptf_expr, df_filt[bd_col],
                    depth=df_filt['Depth (m)'])
    mask = np.isnan(y_pred)
    R2 = r2_score(y[~mask], y_pred[~mask])
    return R2


def plot_obs_vs_pred(
    tab: pd.DataFrame,
    filt: pd.DataFrame,
    methods: list = None,
    bd_col: str = "Bulk density (g/cm3)",
    ks_col: str = "log10 Ks (m/s)",
    depth_col: str = "Depth (m)",
    lims: list = None,
    n_cols: int = 5,
    figsize: tuple = (7, 14),
    perf_stat: str = 'rmse'
) -> plt.Figure:
    """
    Observed vs predicted log10(Ks) scatter, one subplot per PTF in `tab`.

    Points are coloured by whether they fall within the PTF's intended
    context group (in-context) or outside it (out-of-context).
    Generic PTFs have no specific context so all points share one colour.

    Parameters
    ----------
    tab        : literature PTF table (Shortname, Type, Range of BD, PTF)
    filt       : measured data DataFrame
    methods    : list of Ks method strings to filter filt on (None = all)
    bd_col     : BD column name
    ks_col     : observed log10(Ks) column name
    depth_col  : depth column name (used by some PTFs, e.g. M22)
    lims       : [min, max] axis limits for both axes (default auto from data)
    n_cols     : number of subplot columns
    figsize    : figure size
    """
    tab = tab.copy()
    tab.index = np.arange(len(tab))

    n_ptfs = len(tab)
    n_rows = int(np.ceil(n_ptfs / n_cols))

    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=figsize,
        sharey=True, sharex=True,
        constrained_layout=True,
    )
    axes_flat = axes.ravel()


    df = filt.copy()

    # Axis limits: derive from data if not supplied
    if lims is None:
        obs_valid = df[ks_col].dropna()
        lims = [np.floor(obs_valid.min()), np.ceil(obs_valid.max())]

    # Colours: in-context, out-of-context, generic (no context)
    COLOR_IN      = 'k'# "#1D9E75"   # teal  — within context
    COLOR_OUT     = "royalblue"  # grey  — outside context
    COLOR_ALL = 'tomato'  # purple — generic PTF (no split)
    ALPHA = 0.45
    SIZE  = 3

    for i, row in tab.iterrows():
        ax        = axes_flat[i]
        ptf_type  = row["Application case"]
        shortname = row["Shortname"].split(',')[0]
        bd_range = row['Range of BD']

        if df.empty:
            ax.set_title(shortname, fontsize=8)
            ax.text(0.5, 0.5, "no data", ha="center", va="center",
                    transform=ax.transAxes, fontsize=8, color="grey")
            continue

        # Evaluate PTF
        BD     = df[bd_col].values
        depth  = df[depth_col].values

        try:
            pred = np.array(eval(row["PTF"]), dtype=float)
        except Exception:
            pred = np.full(len(df), np.nan)
        df["pred Ks"] = pred

        # Split into in-context and out-of-context
        in_idx = get_subset(df, ptf_type, bd_range).index  # subset filter and range filter
        out_idx = get_subset(df, 'Generic', '0-0.2').index
        out_idx = [i for i in out_idx if i not in in_idx]
        all_idx = df.index.difference(in_idx).difference(out_idx)

        # Out-of-context first (drawn underneath)
        if len(all_idx):
            sub_out = df.loc[all_idx].dropna(subset=["pred Ks"])
            ax.scatter(
                sub_out[ks_col], sub_out["pred Ks"],
                s=SIZE, color=COLOR_ALL, alpha=ALPHA,
                linewidths=0, label="Remaining", zorder=0)
        
        if len(out_idx):
            sub_out = df.loc[out_idx].dropna(subset=["pred Ks"])
            ax.scatter(
                sub_out[ks_col], sub_out["pred Ks"],
                s=SIZE, color=COLOR_OUT, alpha=ALPHA,
                linewidths=0, label="Out of context", zorder=1)

        # In-context on top
        if len(in_idx):
            sub_in = df.loc[in_idx].dropna(subset=["pred Ks"])
            ax.scatter(
                sub_in[ks_col], sub_in["pred Ks"],
                s=SIZE, color=COLOR_IN, alpha=ALPHA,
                linewidths=0, label="In context", zorder=100)

        # 1:1 line
        ax.plot(lims, lims, "k-", linewidth=0.8, alpha=0.6, zorder=5)

        # Shaded data range rectangle
        obs_min = df[ks_col].min()
        obs_max = df[ks_col].max()
        ax.add_patch(plt.Rectangle(
            (obs_min, obs_min), obs_max - obs_min, obs_max - obs_min,
            ls="none", lw=0, fc="gainsboro", zorder=0, alpha=0.5))

        # # RMSE annotation (in-context and overall)
        if perf_stat == 'rmse':
            rmse_all = row['rmse_all']
            rmse_in = row['rmse_in']
            rmse_out = row['rmse_out']
            rmse_str = f'RMSE\nin={rmse_in:0.2f}\nout={rmse_out:0.2f}\nall={rmse_all:.2f}'
    
            ax.text(0.04, 0.97, rmse_str,
                    transform=ax.transAxes, fontsize=6.5,
                    va="top", ha="left", color="#333",
                    bbox=dict(boxstyle="round,pad=0.2", fc="white",
                              ec="none", alpha=0.7))
        # R2 annotation (in-context and overall)
        if perf_stat == 'R2':
            r2_all = '{:0.2f}'.format(row['R2_all']) if row['R2_all'] > 0 else '<0'
            r2_in = '{:0.2f}'.format(row['R2_in']) if row['R2_in'] > 0 else '<0'
            r2_02 = '{:0.2f}'.format(row['R2_02']) if row['R2_02'] > 0 else '<0'
            # r2_out = '{:0.2f}'.format(row['r2_out']) if row['r2_out'] > 0 else '<0'
            # r2_str = 'r2\nin='+r2_in+'\nout='+r2_out+'\nall='+r2_all
            r2_str = '$R^2$\nin='+r2_in+'\nout='+r2_02+'\nall='+r2_all
    
            ax.text(0.04, 0.97, r2_str,
                    transform=ax.transAxes, fontsize=6.5,
                    va="top", ha="left", color="#333",
                    bbox=dict(boxstyle="round,pad=0.2", fc="white",
                              ec="none", alpha=0.7))

        # Context label in title
        ctx_str = f" [{ptf_type}]" if ptf_type != "Generic" else " [Generic]"
        ax.set_title(shortname + ctx_str)
        ax.text(
            0.06, 0.01,
            f"{subplot_label(i)})",
            transform=ax.transAxes,
            va="bottom",
            ha="left",
            fontweight="bold")
        ax.set_xlabel(None)
        ax.set_ylabel(None)

    # Hide unused subplots
    for j in range(n_ptfs, len(axes_flat)):
        axes_flat[j].set_visible(False)

    # Shared legend in the last visible unused cell or below last PTF panel
    legend_ax = axes_flat[n_ptfs] if n_ptfs < len(axes_flat) else axes_flat[-1]
    legend_ax.set_visible(True)
    legend_ax.axis("off")
    # handles = [
    #     mpatches.Patch(color=COLOR_IN,  label="BD-in / Ctx-in"),
    #     mpatches.Patch(color=COLOR_OUT, label="BD-in / Ctx-out"),
    #     mpatches.Patch(color=COLOR_ALL, label="BD-out / Ctx-out"),
    #     mlines.Line2D([], [], color="black", linewidth=0.8, label="1:1"),
    # ]
    handles = [
        mpatches.Patch(color=COLOR_IN,  label="BD range ✔  \n  Context ✔"),
        mpatches.Patch(color=COLOR_OUT, label="BD range ✔  \n  Context ✗"),
        mpatches.Patch(color=COLOR_ALL, label="BD range ✗  \n  Context ✗"),
        mlines.Line2D([], [], color="black", linewidth=0.8, label="1:1"),
        ]
    legend_ax.legend(
        handles=handles, loc="center", #fontsize=9,
        frameon=True, title="Point colour", #title_fontsize=9,
    )

    # Axis limits
    for ax in axes_flat[:n_ptfs]:
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_aspect("equal")

    fig.supxlabel("Observed log₁₀ Ks (m/s)")
    fig.supylabel("Predicted log₁₀ Ks (m/s)")
    
    fig.subplots_adjust(
    left=0.10,
    right=0.98,
    top=0.95,
    bottom=0.18,
    hspace=0.1,
    wspace=0.1,)

    return fig

#  ── Entry point for obs_vs_pred ─────────────────────────────────────────
if __name__ == "__main__":
    # PTFS
    tab = pd.read_csv(ptf_file, sep=';')
    tab.rename({'PTF for python': 'PTF', 'Context': 'Application case'}, inplace=True, axis=1)
    tab.sort_values(by='Shortname', inplace=True)
    tab.index = tab.Shortname
    tab['Application case'] = tab['Application case'].str.capitalize()
    
    # DATA
    df = pd.read_csv(data_file)
    df = df.dropna(subset=['Ks (m/s)', 'Bulk density (g/cm3)', 'Ks method'])
    print(f'PTFs evaluated on up to {len(df)} samples depending on context')
    df = df.loc[df['Ks method'].isin(ks_methods)]
    df['Peatland type'] = df['Peatland type'].replace(wetland_trans)
    df['Disturbance'] = df['Disturbance'].replace(disturbance_trans)
    df['Peat substrate'] = df['Peat substrate'].str.lower()
    # Calculate R2
    for i, row in tab.iterrows():
        tab.loc[i, 'R2_in'] = calc_R2(df, row['Application case'], row['PTF'], row['Range of BD'])  # inside context, inside range
        tab.loc[i, 'R2_out'] = calc_R2(df, 'Generic', row['PTF'], row['Range of BD'])  # outside context, inside range
        tab.loc[i, 'R2_all'] = calc_R2(df, 'Generic', row['PTF'], '0-2')  # outside context, outside range
        tab.loc[i, 'R2_02'] = calc_R2(df, 'Generic', row['PTF'], '0-0.2')  # outside context, outside range
    print(f"Positive Rin: {len(tab.loc[tab['R2_in']>0])} of 29")
    print(f"Positive Rout: {len(tab.loc[tab['R2_out']>0])} of 29")
    print(f"Positive Rall: {len(tab.loc[tab['R2_all']>0])} of 29")
    r2_cols = [col for col in tab.columns if 'R2' in col]
    # tab.loc[:, r2_cols] = tab.loc[:, r2_cols].clip(lower=0)
    tab['context_gain'] = tab['R2_in']-tab['R2_all']
    tab['range_gain'] = tab['R2_02']-tab['R2_all']
    tab['both_gain'] = tab['R2_in']-tab['R2_out']
    fig = plot_obs_vs_pred(tab, df, lims=[-10, 0], perf_stat='R2',
                           n_cols=5, figsize=(7, 9))
    fig.savefig(FIG_DIR / "4_ptf_obs_vs_pred.png", dpi=300, bbox_inches="tight")