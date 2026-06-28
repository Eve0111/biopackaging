import os
from pathlib import Path
import copy
import gc

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from model_v3_3 import load_model, X_COLS
from plot_utils import Bunch, inverse_density_scale


ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / 'data' / 'processed' / 'grade_v3_3'


mpl.rcParams['font.size'] = 16
mpl.rcParams['font.family'] = 'Arial'
mpl.rcParams['mathtext.default'] = 'it'

try:
    if torch.get_num_interop_threads() > 1:
        torch.set_num_interop_threads(1)
    if torch.get_num_threads() > 4:
        torch.set_num_threads(4)
except:
    pass


all_feas_csv = sorted([f for f in DATA_DIR.glob('*.csv') if os.path.basename(f).startswith('aTB-F') or os.path.basename(f).startswith('aTB-D')])

dfs = []
for f in all_feas_csv:
    dfs.append(pd.read_csv(f))
all_feas_df = pd.concat(dfs, ignore_index=True).groupby('SampleID').mean().reset_index()
all_feas_df['DBOpt1'] = all_feas_df.SampleID.str.startswith('aTS-D1')
all_feas_df['DBOpt2'] = all_feas_df.SampleID.str.startswith('aTS-D2')
all_feas_df['DBOpt3'] = False


GROUPS = [
    {
        'name': 'Structural Nanomaterials',
        'materials': ['LAP', 'MMT', 'CMC', 'CNF', 'SLK'],
        'color': 'tab:red'
    },
    {
        'name': 'Group 3',
        'materials': ['GLY', 'XYL', 'SRB', 'PHA', 'LAC', 'LEV', 'SUA',],
        'color': 'tab:red'
    },
    {
        'name': 'Biopolymers',
        'materials': ['GEL', 'CHS', 'AGR', 'ALG', 'PUL', 'CAR', 'STA', 'FFA', 'PEC', 'ZIN', 'GLU'],
        'color': 'tab:green'
    },
]
COLOR_GROUPS = [g['materials'] for g in GROUPS]
COLORS = [np.array(mpl.colors.to_rgb(g)) for g in ['tab:red', 'tab:green', 'tab:blue', ]]
# COLORS = np.identity(3)
BLEND_COLORS = np.ones((3, 3)) * 0.0
# BLEND_COLORS = np.ones((3, 3)) * 0.7

BLEND_COLORS = np.ones((3, 3)) * 0.80 + np.identity(3) * 0.20


def comp_to_colors(comp, color_groups=COLOR_GROUPS, method='argmax', max_value=0.8):
    if method == 'sum':
        colors = np.array([comp[cols].sum(axis=1) for cols in color_groups]).T
    elif method == 'argmax':
        tmp = np.array([comp[cols].sum(axis=1) for cols in color_groups]).T
        colors = np.zeros_like(tmp)
        colors[np.arange(len(tmp)), tmp.argmax(axis=1)] = max_value
        colors = colors.dot(np.array(COLORS))
    elif method == 'max':
        tmp = np.array([comp[cols].sum(axis=1) for cols in color_groups]).T
        colors = np.zeros_like(tmp)
        blend = np.zeros_like(tmp)
        blend[np.arange(len(tmp)), tmp.argmax(axis=1)] = 1.0
        colors[np.arange(len(tmp)), tmp.argmax(axis=1)] = tmp.max(axis=1)
        colors = colors.dot(np.array(COLORS)) + (blend - colors).dot(np.array(BLEND_COLORS))
    else:
        raise ValueError(method)
    return np.clip(colors, 0, 1) # Clip ranges within [0, 1] in case of any rounding errors


def plot_model(model, save_name, job, figsize=(8, 9), plot_heatmap=True, with_title=True, grid_resolution=2000, db_opt_key='DBOpt', df=all_feas_df):
    enc_layers = list(model.models['encoder'].layers.keys())
    norm_enc_layer = enc_layers[-2]
    last_enc_layer = enc_layers[-1]
    coloring_method = getattr(job, 'coloring_method', 'binary')
    comp_color_kw = getattr(job, 'comp_color_kw', dict())

    X_values = df[X_COLS].values

    if job.stop_at == 'norm':
        with torch.no_grad():
            X_embedded = model.models['encoder'].forward(
                torch.as_tensor(X_values), return_after=norm_enc_layer).numpy()
    else:
        with torch.no_grad():
            X_embedded = model.models['encoder'].forward(
                torch.as_tensor(X_values)).numpy()

    fig, ax = plt.subplots(1, 1, figsize=figsize)
    ax_scaled = ax._make_twin_axes()
    ax_scaled.xaxis.set_visible(False)
    ax_scaled.yaxis.set_visible(False)
    ax_scaled.patch.set_visible(False)

    ############################# plot scatters #############################
    scs = []
    scatter_legends = []

    masks = [
        ((~df[db_opt_key] & ((df.Detachability + df.FlatnessUni) < 1.9)), 's', 'Failed', dict(s=35, facecolors=(0.6, 0.0, 0.0, 1.0), edgecolors='w', linewidth=0.5)),
        ((~df[db_opt_key] & ((df.Detachability + df.FlatnessUni) > 1.9)), 'o', 'Feasible', dict(s=35, facecolors=(0.0, 0.0, 0.6, 1.0), edgecolors='w', linewidth=0.5)),
        ((df[db_opt_key] & ((df.Detachability + df.FlatnessUni) < 1.9)), 's', 'Failed', dict(s=50, facecolors=(0.6, 0.0, 0.0, 1.0),
                                                                                             edgecolors='yellow', linewidth=1.5, zorder=999)),
        ((df[db_opt_key] & ((df.Detachability + df.FlatnessUni) > 1.9)), 'o', 'Feasible', dict(s=50, facecolors=(0.0, 0.0, 0.6, 1.0),
                                                                                               edgecolors='yellow', linewidth=1.5, zorder=999)),
    ]

    for mask, marker, tag, style in masks:
        sub_values = X_embedded[mask]
        sub_df = df[mask]
        if len(sub_df) == 0: continue
        sub_style = copy.deepcopy(style)
        if coloring_method.startswith('comp'):
            # print(f'{comp_color_kw = }')
            if tag == 'Failed':
                sub_style['edgecolors'] = comp_to_colors(sub_df, **comp_color_kw)
                sub_style['linewidth'] = 1
                sub_style['facecolors'] = (0.0, 0.0, 0.0, 0.0)
                sub_style['s'] = 40
                marker = 'o'
            else:
                sub_style['facecolors'] = comp_to_colors(sub_df, **comp_color_kw)
                sub_style['edgecolors'] = (1.0, 1.0, 1.0, 0.5)
                sub_style['linewidth'] = 1.0
                sub_style['s'] = 60


        scs.append(ax.scatter(*sub_values.T, marker=marker, **sub_style))
        scatter_legends.append(ax.scatter([], [], color='k', marker=marker, label=tag))

    scale_funcs = inverse_density_scale(scs, ax, n_bins=201, smooth_coeff=0.0001, apply=True, on='xy')
    ax.set_xticks([], [])
    ax.set_yticks([], [])

    ############################# plot heatmap #############################
    margin = 0.1

    if plot_heatmap:
        x0_min, x0_max = X_embedded[:,0].min(), X_embedded[:,0].max()
        x1_min, x1_max = X_embedded[:,1].min(), X_embedded[:,1].max()

        xx0, xx1 = np.meshgrid(
            np.linspace(x0_min - margin, x0_max + margin, grid_resolution),
            np.linspace(x1_min - margin, x1_max + margin, grid_resolution),
        )

        xx_input = np.array([
            scale_funcs['x'][1](xx0.flatten()),
            scale_funcs['y'][1](xx1.flatten()),
        ]).T

        if job.stop_at == 'norm':
            with torch.no_grad():
                xx_enc = model.models['encoder'].layers[last_enc_layer](torch.as_tensor(xx_input))
                xx_pred = (model.models['grade'](xx_enc).numpy().min(axis=1).reshape(xx0.shape))
        else:
            with torch.no_grad():
                xx_pred = (model.models['grade'](torch.as_tensor(xx_input)).numpy().min(axis=1).reshape(xx0.shape))
        # colors = [(1, 0, 0), (0, 1, 0)]

        zone_alpha = 0.15
        cmap = plt.get_cmap('bwr_r')

        ax_scaled.pcolormesh(xx0, xx1, xx_pred,
                             antialiased=False, rasterized=True,
                             edgecolors='none', shading='gouraud',
                             vmin=0, vmax=1, cmap=cmap, linewidth=0,
                             alpha=zone_alpha, zorder=0)


    ax_scaled.set_xlim(*scale_funcs['x'][0](ax.get_xlim()))
    ax_scaled.set_ylim(*scale_funcs['y'][0](ax.get_ylim()))

    ax.set_xlabel('First Latent Dimension')
    ax.set_ylabel('Second Latent Dimension')
    if with_title:
        ax.set_title(f'model={job.job_model_tag.split(".")[-1]}, step={job.job_model_cp:8d}, total_step={job.job_total_cp:8d}\n'
                     f'base_model={job.base_model.split(".")[-1]}\ncont_model={job.model.split(".")[-1]}\n'
                     f'log={job.nn_scale}, seed={job.nn_seed}', fontfamily='Menlo'
                    )
    fig.savefig(save_name, dpi=900, bbox_inches='tight', transparent=True)
    plt.close(fig)
    gc.collect()


job = Bunch(
    job_model_tag='pt_db.20240303_t33a_B128xN393216_g1000.EHUBZ4GEX35DX5HM',
    job_model_cp=200000,
    job_total_cp=400000,
    job_group_i=60,
    base_model='pt_db.20240214_ActFix_t33a_B128xN393216_g1000.AIPWUDKBTV6UKQVB:200000',
    model='pt_db.20240303_t33a_B128xN393216_g1000.EHUBZ4GEX35DX5HM',
    group_name='AIPW-2-EHUB',
    nn_scale='log_1.025',
    nn_seed=2222,
    stop_at='norm',
    tag='PDW2_4-AIPW_2-EHUB_2--v2_model__v3_data',
    data_base='v2',
    data_hl='DBOpt3',
    with_heatmap=False,
    coloring_method='comp-max',
    comp_color_kw=dict(method='max'),
)

model = load_model(job.job_model_tag, checkpoint=job.job_model_cp)
model.eval()
plot_model(model, ROOT_DIR / 'DB_plot.png', job, figsize=(8, 8), plot_heatmap=job.with_heatmap, with_title=False, grid_resolution=1000,
           db_opt_key=job.data_hl, df=all_feas_df)
