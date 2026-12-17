"""Render signed NS2D fields and their temporal change from an exported NetCDF file."""

import argparse
from pathlib import Path
import warnings

import matplotlib as mpl

mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.font_manager import FontProperties, fontManager
from netCDF4 import Dataset
import numpy as np


VARIABLES = ('u', 'v', 'vorticity')
TITLES = ('u  东西向速度', 'v  南北向速度', 'ω  涡量')
BLUE_RED = 'RdBu_r'
INK = '#17263b'
MUTED = '#53657a'


def configure_font(font_path):
    if font_path:
        fontManager.addfont(font_path)
        family = FontProperties(fname=font_path).get_name()
    else:
        candidates = ('Microsoft YaHei', 'Noto Sans CJK SC', 'Droid Sans Fallback', 'PingFang SC')
        installed = {entry.name for entry in fontManager.ttflist}
        family = next((name for name in candidates if name in installed), 'DejaVu Sans')
    mpl.rcParams.update({'font.family': ['DejaVu Sans', family], 'font.size': 10,
                         'pdf.fonttype': 42, 'svg.fonttype': 'none',
                         'axes.unicode_minus': True, 'axes.linewidth': 0.55,
                         'axes.edgecolor': '#96a3b1', 'axes.labelcolor': MUTED,
                         'xtick.color': MUTED, 'ytick.color': MUTED})


def spatial_extent(data):
    x, y = (np.asarray(data[axis][:])/1000 for axis in ('x', 'y'))
    dx, dy = x[1] - x[0], y[1] - y[0]
    return (x[0] - dx/2, x[-1] + dx/2, y[0] - dy/2, y[-1] + dy/2)


def scan_fields(fields):
    first = [np.asarray(field[0]) for field in fields]
    last = [np.asarray(field[-1]) for field in fields]
    limits, deltas, rms_changes = [], [], []
    for field, baseline, final in zip(fields, first, last):
        absolute_peak = difference_peak = 0.0
        for index in range(field.shape[0]):
            values = np.asarray(field[index])
            if not np.isfinite(values).all():
                raise ValueError(f'{field.name} contains invalid values at frame {index + 1}')
            absolute_peak = max(absolute_peak, float(np.max(np.abs(values))))
            difference_peak = max(difference_peak, float(np.max(np.abs(values - baseline))))
        limits.append(max(0.001, np.ceil(absolute_peak*1000)/1000))
        deltas.append(max(0.001, np.ceil(difference_peak*1000)/1000))
        rms_changes.append(100*(1 - np.linalg.norm(final)/np.linalg.norm(baseline)))
    # The two velocity components use the same scale.
    limits[:2] = [max(limits[:2])]*2
    deltas[:2] = [max(deltas[:2])]*2
    return first, last, limits, deltas, rms_changes


def draw_field_grid(first, last, extent, normal_limits, delta_limits, times, reynolds,
                    rms_changes, animate=False, hourly=False, case_label='Taylor–Green 涡'):
    fig = plt.figure(figsize=(11, 7.5) if animate else (11, 10.5), facecolor='white')
    row_names = ('原始场', '相对首帧变化') if animate else ('首帧', '末帧', '末帧减首帧')
    plot_rows = [0, 2] if animate else [0, 2, 4]
    heights = [1, 0.045]*len(plot_rows)
    grid = fig.add_gridspec(len(heights), 3, height_ratios=heights,
                           left=0.158, right=0.969, top=0.811 if animate else 0.846,
                           bottom=0.104 if animate else 0.095, hspace=0.31, wspace=0.20)
    fig.text(0.045, 0.958 if animate else 0.965, '二维 Navier–Stokes 场演化',
             color=INK, fontsize=22, weight='bold', va='top')
    cadence = '  /  每小时一帧（对比时间）' if hourly else ''
    fig.text(0.047, 0.904 if animate else 0.925,
             f'{case_label}  /  {reynolds}  /  512 × 512 网格  /  {len(times)} 帧{cadence}',
             color=MUTED, fontsize=10.8, va='top')
    time_label = fig.text(0.963, 0.951 if animate else 0.958, '', ha='right', va='top',
                          color=INK, fontsize=12, weight='bold')
    if not animate:
        time_label.set_text(f'第 {times[0]:g} 至 {times[-1]:g} 小时' if hourly
                            else f't = {times[0]:.2f} → {times[-1]:.2f}')

    matrices = (first, [np.zeros_like(a) for a in first]) if animate else (
        first, last, [end - start for start, end in zip(first, last)])
    axes_rows, images = [], []
    for row, grid_row in enumerate(plot_rows):
        axes_row, image_row = [], []
        for col, (title, normal, delta) in enumerate(zip(TITLES, normal_limits, delta_limits)):
            ax = fig.add_subplot(grid[grid_row, col])
            limit = delta if row == len(plot_rows) - 1 else normal
            image = ax.imshow(matrices[row][col], origin='lower', extent=extent,
                              interpolation='nearest', cmap=BLUE_RED, vmin=-limit, vmax=limit)
            if row == 0:
                ax.set_title(title, fontsize=13, color=INK, loc='left', pad=8)
            ax.set_xticks([-200, 0, 200], labels=['−200', '0', '200'] if row == len(plot_rows) - 1 else [])
            ax.set_yticks([-200, 0, 200], labels=['−200', '0', '200'] if col == 0 else [])
            ax.tick_params(length=2.5, labelsize=8.4, pad=2)
            axes_row.append(ax)
            image_row.append(image)
        axes_rows.append(axes_row)
        images.append(image_row)

    color_axes = []
    for row, (color_row, values) in enumerate(zip((plot_rows[-2] + 1, plot_rows[-1] + 1),
                                                 (normal_limits, delta_limits))):
        for col, limit in enumerate(values):
            cax = fig.add_subplot(grid[color_row, col])
            image = images[0 if row == 0 else -1][col]
            colorbar = fig.colorbar(image, cax=cax, orientation='horizontal', ticks=[-limit, 0, limit])
            colorbar.ax.set_xticklabels([f'−{limit:g}', '0', f'+{limit:g}'])
            colorbar.ax.tick_params(length=2.5, labelsize=8.6, pad=1.5)
            color_axes.append(cax)

    fig.canvas.draw()
    for index, cax in enumerate(color_axes):
        panel = axes_rows[0][index % 3].get_position()
        bar = cax.get_position()
        cax.set_position((panel.x0, bar.y0, panel.width, bar.height))
    for row, (label, axes_row) in enumerate(zip(row_names, axes_rows)):
        bounds = axes_row[0].get_position()
        center = (bounds.y0 + bounds.y1)/2
        fig.text(0.039, center + (0.012 if not animate and row < 2 else 0), label,
                 color=INK, fontsize=10.5, weight='bold', va='center')
        if not animate and row < 2:
            time = times[0 if row == 0 else -1]
            fig.text(0.039, center - 0.013, f'第 {time:g} 小时' if hourly else f't = {time:.2f}',
                     color=MUTED, fontsize=9.6, va='center')

    if not animate:
        stat = f'首末帧 RMS 降幅  u {rms_changes[0]:.2f}%  /  v {rms_changes[1]:.2f}%  /  ω {rms_changes[2]:.2f}%'
        fig.text(0.047, 0.049, stat, color=INK, fontsize=10.5, va='bottom')
    fig.text(0.047, 0.026 if animate else 0.020,
             '红色为正，蓝色为负，白色接近零。横轴东向，纵轴北向（ENU km）。场值为模型单位。',
             fontsize=9.1, color=MUTED, va='bottom')
    return fig, images, time_label, color_axes


def audit_figure(fig, color_axes, directory, name):
    from audit_panel_alignment import require_matplotlib_panel_alignment

    fig.canvas.draw()
    require_matplotlib_panel_alignment(fig, exclude_axes=color_axes, strict=True,
                                       json_out=directory / f'{name}.alignment.json')
    fig.savefig(directory / f'{name}.pdf', dpi=220)


def render(input_nc, output_dir, font, fps, qa_dir, animation_only):
    output_dir.mkdir(parents=True, exist_ok=True)
    if qa_dir:
        qa_dir.mkdir(parents=True, exist_ok=True)
    configure_font(font)
    warnings.filterwarnings('error', message=r'Glyph .* missing from font')
    with Dataset(input_nc, 'r') as data:
        time_coord = data['time']
        times = np.asarray(time_coord[:])
        hourly = time_coord.units == 'hours'
        if hourly:
            np.testing.assert_array_equal(times, np.arange(200))
        if 'flow_parameter_label' in data.ncattrs():
            reynolds = data.flow_parameter_label
        else:
            reynolds = f'Re = {data.reynolds_number:g}'
        case_label = getattr(data, 'case_label', 'Taylor–Green 涡')
        fields = [data[name] for name in VARIABLES]
        for field in fields:
            field.set_auto_mask(False)
            if field.shape != (len(times), 512, 512):
                raise ValueError(f'Unexpected shape for {field.name}: {field.shape}')
        first, last, limits, deltas, rms_changes = scan_fields(fields)
        extent = spatial_extent(data)
        print(f'From {input_nc.name}: {len(times)} frames at 512 × 512 per field', flush=True)
        print('RMS drops (%):', ', '.join(f'{name} {value:.6f}' for name, value in zip(VARIABLES, rms_changes)), flush=True)

        args = first, last, extent, limits, deltas, times, reynolds, rms_changes
        if not animation_only:
            fig, _, _, color_axes = draw_field_grid(*args, hourly=hourly, case_label=case_label)
            if qa_dir:
                audit_figure(fig, color_axes, qa_dir, 'ns2d_comparison')
            fig.savefig(output_dir / 'ns2d_comparison.png', dpi=175)
            plt.close(fig)

        fig, images, time_label, color_axes = draw_field_grid(*args, animate=True, hourly=hourly,
                                                           case_label=case_label)

        def draw_frame(index):
            for column, (field, baseline) in enumerate(zip(fields, first)):
                values = np.asarray(field[index])
                images[0][column].set_data(values)
                images[1][column].set_data(values - baseline)
            time = f'第 {times[index]:g} 小时' if hourly else f't = {times[index]:.2f}'
            time_label.set_text(f'{time}   ·   {index + 1:03d}/{len(times)}')
            return [*images[0], *images[1], time_label]

        if qa_dir:
            for index, label in ((0, 'first'), (len(times) - 1, 'last')):
                draw_frame(index)
                audit_figure(fig, color_axes, qa_dir, f'ns2d_animation_{label}')
        filename = 'ns2d_evolution_hourly.gif' if hourly else 'ns2d_evolution.gif'
        animation = FuncAnimation(fig, draw_frame, frames=len(times), blit=False, cache_frame_data=False)
        animation.save(output_dir / filename, writer=PillowWriter(fps=fps), dpi=100)
        plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input_nc', type=Path, help='NS2D_enu.nc')
    parser.add_argument('output_dir', type=Path)
    parser.add_argument('--font', type=Path, help='Optional path to a Chinese font file')
    parser.add_argument('--fps', type=int, default=20)
    parser.add_argument('--animation-only', action='store_true', help='Export the GIF only')
    parser.add_argument('--qa-dir', type=Path, help='Optional alignment audit and PDF folder')
    config = parser.parse_args()
    if config.fps < 1:
        parser.error('--fps must be positive')
    render(config.input_nc, config.output_dir, config.font, config.fps, config.qa_dir,
           config.animation_only)
