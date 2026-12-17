"""Run the approved 300-frame experiment from the Re=5000 code directory."""
import argparse
from pathlib import Path
import os
import subprocess


CODE = Path(__file__).resolve().parent
REPO = CODE.parent / 'Re=1000'
DEFAULT_DATA = Path('/data/261212_ICLR稀疏重建数/261317_N-S方程(Re=5000)')
BIN = Path('/data2/user/ll/miniconda3/envs/spectraldns-ns2d/bin')
PLOT_PYTHON = '/data2/user/ll/miniconda3/envs/ocean/bin/python'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--ranks', type=int, default=16)
    parser.add_argument('--first-core', type=int, default=80)
    parser.add_argument('--finish-only', action='store_true')
    args = parser.parse_args()
    run = args.run.resolve(strict=True)
    input_nc = run / 'NS2D_ThreeVortices_OU_Re5000.nc'
    env = dict(os.environ, PYTHONPATH=f'{REPO}:{REPO / "ns2d_source_300"}', PYTHONUTF8='1',
               PYTHONDONTWRITEBYTECODE='1', UCX_TLS='self,sm,tcp', OMP_NUM_THREADS='1',
               OPENBLAS_NUM_THREADS='1', PATH=str(BIN)+':'+os.environ['PATH'])
    if not args.finish_only:
        subprocess.run([str(BIN / 'mpiexec'), '-n', str(args.ranks), str(BIN / 'python'), '-u',
                        str(CODE / 'ns2d_re5000.py'), str(REPO), str(input_nc),
                        '--first-core', str(args.first_core)], cwd=run, env=env, check=True)
    subprocess.run([PLOT_PYTHON, '-u', str(CODE / 'finish_re5000.py'), str(run), str(args.output_dir)],
                   cwd=run, env=dict(env, MPLCONFIGDIR=str(run / 'mpl')), check=True)


if __name__ == '__main__':
    main()
