"""Validate a completed OU trajectory, render it, and publish the result."""
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from netCDF4 import Dataset
import numpy as np
from PIL import Image


def checksum(path):
    digest = sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(8*1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def check(path):
    with Dataset(path) as data:
        np.testing.assert_array_equal(data['step'][:], np.arange(25100, 55001, 100))
        np.testing.assert_allclose(data['time'][:], 25 + 0.1*np.arange(1, 301), atol=1e-12, rtol=0)
        if data.reynolds_number != 5000 or not np.isclose(data.kinematic_viscosity_model_units, 0.0002):
            raise ValueError('Unexpected Reynolds-number reference or viscosity')
        for name in ('u', 'v', 'vorticity'):
            field = data[name]
            assert field.shape == (300, 512, 512) and field.dtype == np.dtype('f4'), name
            for start in range(0, 300, 10):
                batch = field[start:start + 10]
                if np.ma.getmaskarray(batch).any() or not np.isfinite(batch).all():
                    raise ValueError(f'{name} contains missing or non-finite values at frame {start+1}')
        all_times = data['diagnostic_time'][:]
        np.testing.assert_allclose(all_times, 0.1*np.arange(1, 551), rtol=0, atol=1e-12)
        energy = np.asarray(data['kinetic_energy'][:])
        speed = np.asarray(data['velocity_rms'][:])
        forcing = np.asarray(data['forcing_rms'][:])
        cfl = float(data['maximum_cfl'][:].max())
        div = float(np.max(abs(data['divergence_rms'][:])))
        circulation = float(np.max(abs(data['mean_vorticity'][:])))
        assert cfl < 0.5 and div < 1e-10 and circulation < 1e-10
        np.testing.assert_allclose(data['energy_spectrum'][:].sum(axis=1), energy, rtol=1e-9, atol=1e-12)
        valid = all_times > 25
        means = [float(np.mean(energy[(all_times > start) & (all_times <= start+5)]))
                 for start in range(25, 55, 5)]
        return {'frames': 300, 'grid': [512, 512], 'time_range': [25.1, 55.0], 'seed': int(data.seed),
                'velocity_rms_after_spinup': float(np.sqrt(np.mean(speed[valid]**2))),
                'forcing_rms_after_spinup': float(np.sqrt(np.mean(forcing[valid]**2))),
                'energy_means_for_5_unit_windows_after_t25': means, 'maximum_CFL': cfl,
                'maximum_divergence_rms': div, 'maximum_absolute_mean_vorticity': circulation}


def plot_diagnostics(dataset, image):
    with Dataset(dataset) as data:
        time = data['diagnostic_time'][:]
        energy = data['kinetic_energy'][:]
        k = np.asarray(data['wavenumber'][:])
        spectrum = np.asarray(data['energy_spectrum'][time > 25]).mean(axis=0)
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout='constrained')
    axes[0].plot(time, energy, color='#245e94', linewidth=1.4)
    axes[0].axvspan(0, 25, color='#dde7ef', alpha=0.8, label='Spin-up')
    axes[0].set(xlabel='Model time', ylabel='Mean kinetic energy', xlim=(0, 55))
    axes[0].legend(frameon=False)
    valid = (k > 0) & (spectrum > 0)
    axes[1].loglog(k[valid], spectrum[valid], color='#245e94', linewidth=1.3)
    axes[1].axvspan(6, 12, color='#f0d9d2', alpha=0.7, label='OU forcing band')
    axes[1].set(xlabel='Radial wavenumber', ylabel='Mean shell energy after spin-up')
    axes[1].legend(frameon=False)
    for axis in axes:
        axis.spines[['top', 'right']].set_visible(False)
    figure.savefig(image, dpi=180)
    plt.close(figure)


def publish(run, output):
    source = run / 'NS2D_ThreeVortices_OU_Re5000.nc'
    report = check(source)
    print('VALIDATED', json.dumps(report, ensure_ascii=False), flush=True)
    plots = run / 'figures'
    code = Path(__file__).resolve().parent
    subprocess.run([sys.executable, str(code / 'plot_re5000.py'), str(source), str(plots),
                    '--font', '/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf',
                    '--qa-dir', str(run / 'figure_qa')], check=True)
    plot_diagnostics(source, plots / 'energy_diagnostics.png')
    with Image.open(plots / 'ns2d_evolution.gif') as animation:
        if animation.n_frames != 300:
            raise ValueError(f'Expected a 300-frame GIF, found {animation.n_frames}')
        animation.seek(299)
        animation.load()

    target = output / 'ThreeVortices_OU'
    if target.exists() or target.is_symlink():
        raise FileExistsError(target)
    with TemporaryDirectory(prefix='.re5000-', dir=output) as stage:
        prepared = Path(stage) / target.name
        prepared.mkdir()
        checksums = {}
        for file in (source, *sorted(plots.iterdir())):
            destination = prepared / file.name
            shutil.copyfile(file, destination)
            checksums[file.name] = checksum(file)
            if checksum(destination) != checksums[file.name]:
                raise IOError(f'Checksum mismatch after copying {file.name}')
        report['sha256'] = checksums
        (prepared / 'diagnostics.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
        if target.exists() or target.is_symlink():
            raise FileExistsError(target)
        prepared.rename(target)
    print(f'PUBLISHED {target}', flush=True)


if __name__ == '__main__':
    publish(Path(sys.argv[1]), Path(sys.argv[2]))
