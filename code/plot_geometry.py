#!/usr/bin/env python3
"""用已验证的 CT 分割绘制取样位置、局部切片和三维贯通气相。"""
import argparse
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
import numpy as np
import pyvista as pv

from permeability import spanning_gas

HERE = Path(__file__).resolve().parent
WIDTH, HEIGHT = 170, 136
COLUMNS = (3.7, 60.2, 116.7)
PANEL = 49.6
INK, GAS, ZOOM, EDGE = '#18252b', '#167b79', '#efaa34', '#67747b'
SAMPLES = (
    ('aps', 'A', 'Fine-voxel native CT', (200, 50), ('200 μm', '50 μm')),
    ('drp122', 'B', 'Coarse-voxel native CT', (2000, 500), ('2 mm', '0.5 mm')),
)


def position(x, y, w, h):
    return (x / WIDTH, y / HEIGHT, w / WIDTH, h / HEIGHT)


def text(fig, x, y, label, **kwargs):
    return fig.text(x / WIDTH, y / HEIGHT, label, va='center', **kwargs)


def scale_bar(ax, count, pitch, length, label):
    length_px = length / pitch
    end, bottom = count * .938, count * .067
    start = end - length_px
    ax.add_patch(Rectangle((start - .032 * count, bottom - .034 * count),
                           length_px + .064 * count, .187 * count,
                           color='white', lw=0, zorder=3))
    ax.plot([start, end], [bottom, bottom], color=INK, lw=1.45, solid_capstyle='butt', zorder=4)
    ax.text((start + end) / 2, bottom + .028 * count, label,
            ha='center', va='bottom', fontsize=8, zorder=4)


def slice_panel(fig, x, y, image, gray_limits, pitch, bar, bar_label):
    ax = fig.add_axes(position(x, y, PANEL, PANEL))
    n = image.shape[0]
    ax.imshow(image, cmap='gray', vmin=gray_limits[0], vmax=gray_limits[1], origin='lower',
              interpolation='nearest', extent=(0, n, 0, n))
    ax.set(xticks=[], yticks=[], xlim=(0, n), ylim=(0, n))
    for spine in ax.spines.values():
        spine.set(color=EDGE, linewidth=1)
    scale_bar(ax, n, pitch, bar, bar_label)
    return ax


def gas_surface(gas):
    n = gas.shape[0]
    grid = pv.ImageData(dimensions=(n + 1,) * 3, spacing=(1 / n,) * 3)
    grid.cell_data['gas'] = gas.astype('u1').ravel(order='C')
    surface = grid.threshold(.5, scalars='gas').extract_surface(algorithm='dataset_surface')
    plotter = pv.Plotter(off_screen=True, window_size=(1080, 1080))
    try:
        plotter.set_background('white')
        plotter.enable_anti_aliasing('ssaa')
        plotter.add_mesh(surface, color=GAS, ambient=.49, diffuse=.64, specular=.04,
                         smooth_shading=False, show_scalar_bar=False)
        plotter.add_mesh(grid.outline(), color='#777f83', line_width=4, opacity=.83,
                         lighting=False)
        plotter.camera_position = [(2.95, -2.62, 2.28), (.5, .5, .5), (0, 0, 1)]
        plotter.enable_parallel_projection()
        plotter.camera.parallel_scale = .93
        return plotter.screenshot(transparent_background=True, return_img=True)
    finally:
        plotter.close()


def arrow(fig, a, b, color, size=10):
    patch = FancyArrowPatch((a[0] / WIDTH, a[1] / HEIGHT), (b[0] / WIDTH, b[1] / HEIGHT),
                            transform=fig.transFigure, arrowstyle='-|>', mutation_scale=size,
                            linewidth=1.1, shrinkA=0, shrinkB=0, color=color)
    fig.add_artist(patch)


def plot(info, arrays, path):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8.5,
                         'text.color': INK, 'pdf.fonttype': 42, 'pdf.compression': 9,
                         'savefig.facecolor': 'white'})
    fig = plt.figure(figsize=(WIDTH / 25.4, HEIGHT / 25.4))
    column_titles = ('Native CT slice', 'Subvolume slice', '3D spanning gas')
    for x, title in zip(COLUMNS, column_titles, strict=True):
        text(fig, x + PANEL / 2, 132.1, title, ha='center', size=9.2, weight='bold')
    for i, (key, row_label, description, bars, bar_labels) in enumerate(SAMPLES):
        meta = info[key]
        pitch = meta['pitch_um']
        overview, labels = arrays[f'{key}_gray'], arrays[f'{key}_labels']
        z, _, x = meta['origin_zyx']
        zo, xo = meta['overview_origin_zx']
        n = labels.shape[0]
        dz, dx = z - zo, x - xo
        zoom = overview[dz:dz + n, dx:dx + n]
        gas = spanning_gas(labels == meta['gas_label'])
        if zoom.shape != (n, n) or gas.sum() != meta['spanning_voxels']:
            raise ValueError(f"{meta['dataset']} 取样框或贯通气相与记录不符")
        gray_limits = np.percentile(overview, [1, 99])
        y = 70 - 62 * i
        text(fig, COLUMNS[0], y + PANEL + 6.4,
             f"{row_label}   {description}: {meta['dataset']} ({pitch:g} μm)",
             weight='bold', size=9.5)
        ax = slice_panel(fig, COLUMNS[0], y, overview, gray_limits, pitch, bars[0], bar_labels[0])
        ax.add_patch(Rectangle((dx, dz), n, n, fill=False, lw=2.5, edgecolor=INK, zorder=4))
        ax.add_patch(Rectangle((dx, dz), n, n, fill=False, lw=1.15, edgecolor=ZOOM, zorder=5))
        slice_panel(fig, COLUMNS[1], y, zoom, gray_limits, pitch, bars[1], bar_labels[1])
        surface = fig.add_axes(position(COLUMNS[2] - .7, y - 1.6, PANEL + 1, PANEL + 1))
        surface.imshow(gas_surface(gas))
        surface.set_axis_off()
        for j, left in enumerate(COLUMNS):
            text(fig, left + 2.0, y + PANEL - 3.6, 'abcdef'[i * 3 + j], weight='bold', size=9,
                 bbox={'facecolor': 'white', 'edgecolor': 'none', 'pad': 1.5})
        arrow(fig, (54.8, y + PANEL / 2), (58.7, y + PANEL / 2), EDGE, size=8)
        arrow(fig, (164.2, y + 20.6), (164.2, y + 36.2), INK)
        text(fig, 164.2, y + 17.5, 'Flow', ha='center', size=7.5)
    if path.suffix.lower() != '.pdf':
        fig.savefig(path, dpi=420)
    fig.savefig(path.with_suffix('.pdf'), dpi=420, metadata={'Title': 'Native CT and spanning gas in APS and DRP-122'})
    fig.savefig(path.with_suffix('.tiff'), dpi=420, pil_kwargs={'compression': 'tiff_lzw'})
    plt.close(fig)


def main():
    local = HERE / 'geometry.npz'
    defaults = HERE if local.is_file() else HERE.parent / 'data'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=defaults)
    parser.add_argument('--out', type=Path, default=Path(os.environ.get('FIGURE_OUT', 'geometry.pdf')))
    args = parser.parse_args()
    meta = json.loads((args.data_dir / 'geometry.json').read_bytes())
    with np.load(args.data_dir / 'geometry.npz', allow_pickle=False) as arrays:
        plot(meta, arrays, args.out)


if __name__ == '__main__':
    main()
