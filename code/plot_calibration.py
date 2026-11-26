#!/usr/bin/env python3
"""绘制 NaBr 校准散点和同位置重采样后的残差变化。"""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from permeability import fit

HERE = Path(__file__).resolve().parent
INK, AXIS = '#18252b', '#67747b'
POINT, FIT, MEAN = '#167b79', '#1c5964', '#a85325'


def plot_power(ax, original, model):
    base, ref = np.array([(row['base'], row['ref']) for row in original]).T
    x, y = np.log10((base, ref))
    r2 = 1 - np.sum((y - model.a - model.b * x)**2) / np.sum((y - y.mean())**2)
    fitted_range = np.geomspace(base.min(), base.max(), 150)
    ax.set(xscale='log', yscale='log', xlim=(1, 4000), ylim=(1, 4000), aspect='equal',
           xlabel=r'Voxel-network estimate $K_0$ ($\mu\mathrm{m}^2$)',
           ylabel=r'LBM permeability $K_{\mathrm{LBM}}$ ($\mu\mathrm{m}^2$)')
    ax.plot(fitted_range, 10**(y - x).mean() * fitted_range,
            color=AXIS, lw=1, dashes=(3.6, 2.6), label='Unit-slope fit ($b=1$)')
    ax.plot(fitted_range, 10**model.a * fitted_range**model.b,
            color=FIT, lw=1.5, label=f'Power-law fit ($b={model.b:.4f}$)')
    ax.scatter(base, ref, s=19, color=POINT, alpha=.75,
               edgecolors='white', linewidths=.35, zorder=3)
    ax.legend(loc='upper left', frameon=False, fontsize=8.2, borderaxespad=.35,
              handlelength=2.1, handletextpad=.75, reverse=True)
    ax.text(.95, .055, rf'$n={len(x)}$   $R^2={r2:.4f}$', ha='right', va='bottom',
            transform=ax.transAxes)
    ax.set_title('a   NaBr calibration', loc='left', fontsize=9.5, weight='bold', pad=8)


def plot_resampling(ax, data, model):
    fine_error = {r['id']: np.log10(model.predict(r['base'], model.pitch_um)['scale'] / r['ref'])
                  for r in data['original']}
    differences = defaultdict(list)
    for row in data['resampled']:
        pitch = row['pitch_um']
        k_scale = model.predict(row['base'], pitch)['scale']
        differences[pitch].append(np.log10(k_scale / row['ref']) - fine_error[row['id']])
    pitches = sorted(differences)
    ax.set(xlim=(22.6, 39.35), ylim=(-.035, .415),
           xlabel=r'Resampled voxel size ($\mu\mathrm{m}$)', ylabel='Change in signed log error (dex)',
           xticks=pitches, xticklabels=[f'{d:g}' for d in pitches],
           yticks=[0, .1, .2, .3, .4])
    ax.axhline(0, color=AXIS, lw=1, dashes=(3.6, 2.6), zorder=0)
    jitter = np.random.default_rng(29)
    for pitch in pitches:
        change = np.asarray(differences[pitch])
        ax.scatter(pitch + jitter.uniform(-.63, .63, change.size), change,
                   s=13, color=POINT, alpha=.36, edgecolors='none', zorder=2)
        lower, upper = np.quantile(change, [.25, .75])
        ax.vlines(pitch, lower, upper, color=MEAN, lw=1.2, zorder=4)
    series = np.linspace(pitches[0], pitches[-1], 160)
    ax.plot(series, model.c * np.log10(series / model.pitch_um)**2, color=FIT, lw=1.5,
            label=f'Quadratic fit ($c={model.c:.4f}$)', zorder=3)
    ax.scatter(pitches, [np.mean(differences[d]) for d in pitches], s=35, marker='D',
               facecolors='white', edgecolors=MEAN, linewidths=1.15, label='Mean', zorder=5)
    ax.legend(loc='upper left', frameon=False, fontsize=8.2, borderaxespad=.35,
              handlelength=2.1, handletextpad=.75)
    ax.set_title('b   Paired resampling residuals', loc='left', fontsize=9.5, weight='bold', pad=8)


def main():
    local = HERE / 'calibration.json'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=local if local.is_file() else HERE.parent / 'data/calibration.json')
    parser.add_argument('--out', type=Path, default=Path(os.environ.get('FIGURE_OUT', 'calibration.pdf')))
    args = parser.parse_args()
    data = json.loads(args.data.read_bytes())
    model = fit(data)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8.5,
                         'mathtext.fontset': 'dejavusans', 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.edgecolor': AXIS, 'axes.linewidth': 1,
                         'text.color': INK, 'pdf.fonttype': 42, 'pdf.compression': 9,
                         'savefig.facecolor': 'white'})
    fig = plt.figure(figsize=(170 / 25.4, 86 / 25.4))
    ax_a = fig.add_axes((.095, .174, .383, .757))
    ax_b = fig.add_axes((.584, .174, .401, .757))
    for ax in (ax_a, ax_b):
        ax.tick_params(axis='both', which='major', direction='out', length=3, width=1, pad=3)
        ax.tick_params(axis='both', which='minor', bottom=False, left=False)
    plot_power(ax_a, data['original'], model)
    plot_resampling(ax_b, data, model)
    if args.out.suffix.lower() != '.pdf':
        fig.savefig(args.out, dpi=420)
    fig.savefig(args.out.with_suffix('.pdf'), metadata={'Title': 'NaBr calibration and resampling residuals'})
    plt.close(fig)


if __name__ == '__main__':
    main()
