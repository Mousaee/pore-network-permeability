#!/usr/bin/env python3
"""比较各子体积在尺度换算及残差校正前后的预测比值。"""
import argparse
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedFormatter, FixedLocator, LogFormatterMathtext, LogLocator, NullLocator
import numpy as np

from results import correction_rows

HERE = Path(__file__).resolve().parent
WIDTH, HEIGHT = 170, 157
INK, AXIS = '#18252b', '#67747b'
BEFORE, AFTER, BAND = '#a85325', '#167b79', '#e8eee9'
DATASETS = (
    (('APS', 'SLS'), ('direct', 'scale')),
    (('NaBr', 'DRP-122'), ('scale', 'corrected')),
    (('Zhang Sample 1', 'Zhang Sample 2'), ('scale', 'corrected')),
)
Y_LIMITS, Y_TICKS = (.43, 3.42), (.5, 1, 2, 3)


def comparison(ax, rows, methods, name, panel):
    ref = np.array([r['ref'] for r in rows])
    before, after = (np.array([r[m] for r in rows]) / ref for m in methods)
    ax.set_xscale('log')
    ax.margins(x=.07)
    ax.axhspan(.8, 1.25, color=BAND, lw=0, zorder=0)
    ax.axhline(1, lw=1, dashes=(3, 2), color=AXIS, zorder=1)
    ax.vlines(ref, before, after, color='#a4abaf', lw=1, alpha=.66, zorder=2)
    ax.scatter(ref, before, s=18, facecolors='white', edgecolors=BEFORE,
               marker='o', linewidths=1, alpha=.92, zorder=3)
    ax.scatter(ref, after, s=17, color=AFTER, edgecolors='white',
               marker='D', linewidths=.6, alpha=.9, zorder=4)
    ax.set_title(f'{panel}   {name}', loc='left', weight='bold', size=9.5, pad=4)
    ax.set_title(f'$n = {len(rows)}$', loc='right', size=8.5, pad=4)
    ax.xaxis.set_major_locator(LogLocator(base=10, numticks=9))
    ax.xaxis.set_major_formatter(LogFormatterMathtext(base=10))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.tick_params(axis='both', direction='out', length=3, width=1, pad=3)


def step_key(fig, y, heading, before, after):
    fig.text(.112, y / HEIGHT, heading, weight='bold', size=9.3, va='center')
    handles = [Line2D([], [], ls='', marker='o', mfc='white', mec=BEFORE, mew=1, ms=4.8, label=before),
               Line2D([], [], ls='', marker='D', mfc=AFTER, mec='white', mew=.5, ms=5, label=after)]
    fig.legend(handles=handles, loc='center right', bbox_to_anchor=(.986, y / HEIGHT),
               borderaxespad=0, frameon=False, ncol=2, handlelength=1.1, handletextpad=.55,
               columnspacing=1.1, fontsize=8.3)


def plot(rows, path):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8.5,
                         'mathtext.fontset': 'dejavusans', 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.edgecolor': AXIS, 'axes.linewidth': 1,
                         'text.color': INK, 'pdf.fonttype': 42, 'pdf.compression': 9,
                         'savefig.facecolor': 'white'})
    fig = plt.figure(figsize=(WIDTH / 25.4, HEIGHT / 25.4))
    shared = None
    for i, ((names, methods), bottom) in enumerate(zip(DATASETS, (114.5, 64, 21), strict=True)):
        for j, name in enumerate(names):
            ax = fig.add_axes(((.112, .589)[j], bottom / HEIGHT, .394, 29 / HEIGHT), sharey=shared)
            if shared is None:
                shared = ax
                shared.set(yscale='log', ylim=Y_LIMITS)
                shared.yaxis.set_major_locator(FixedLocator(Y_TICKS))
                shared.yaxis.set_major_formatter(FixedFormatter([f'{v:g}' for v in Y_TICKS]))
                shared.yaxis.set_minor_locator(NullLocator())
            comparison(ax, correction_rows(rows, name), methods, name, 'abcdef'[i * 2 + j])
    step_key(fig, 152, 'Scale transfer (a, b)', 'NaBr calibration only', 'After scale transfer')
    step_key(fig, 103.8, 'Residual correction (c–f)', 'After scale transfer', 'After residual correction')
    fig.supylabel(r'$K_{\mathrm{pred}}/K_{\mathrm{LBM}}$', x=.027, y=.54, size=10.5)
    fig.supxlabel(r'LBM permeability $K_{\mathrm{LBM}}$ ($\mu\mathrm{m}^2$)', x=.55, y=.061, size=9.5)
    fig.legend(handles=[Patch(facecolor=BAND, label='1.25-fold tolerance (0.80–1.25)')],
               loc='lower center', bbox_to_anchor=(.55, .008), frameon=False, handlelength=1.5)
    if path.suffix.lower() != '.pdf':
        fig.savefig(path, dpi=420)
    fig.savefig(path.with_suffix('.pdf'), metadata={'Title': 'Scale transfer and residual correction'})
    plt.close(fig)


def main():
    local = HERE / 'validation.json'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=local if local.is_file() else HERE.parent / 'data/validation.json')
    parser.add_argument('--out', type=Path, default=Path(os.environ.get('FIGURE_OUT', 'corrections.pdf')))
    args = parser.parse_args()
    plot(json.loads(args.data.read_bytes())['rows'], args.out)


if __name__ == '__main__':
    main()
