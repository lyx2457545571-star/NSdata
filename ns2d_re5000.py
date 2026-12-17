"""Generate a ThreeVortices trajectory with spectrally band-limited OU forcing."""
import argparse
from pathlib import Path

from mpi4py import MPI
from netCDF4 import Dataset
import numpy as np
from shenfun import Array
from spectralDNS import config, get_solver, solve

from run_ns2d_source import REVISION, upstream_case


SIZE = 512
DT = 0.001
STRIDE = 100
NU = 0.0002
TAU = 1.2
SIGMA = 0.25
ALPHA = 0.08
K_MIN, K_MAX = 6, 12
LENGTH = 2*np.pi
EAST = (-265020.831666, 265020.831666)
NORTH = (-276512.495395, 276748.386641)


class OUForcing:
    def __init__(self, context, comm, seed):
        self.modes = [(kx, ky) for ky in range(K_MAX + 1) for kx in range(-K_MAX, K_MAX + 1)
                      if (ky > 0 or kx > 0) and K_MIN**2 <= kx*kx + ky*ky <= K_MAX**2]
        index = {mode: i for i, mode in enumerate(self.modes)}
        kx, ky = np.broadcast_arrays(*context.K)
        active = (context.K2 >= K_MIN**2) & (context.K2 <= K_MAX**2)
        self.local = np.where(active)
        x, y = kx[active].astype(int), ky[active].astype(int)
        self.conjugate = (y == 0) & (x < 0)
        self.indices = np.array([index[(-a, -b) if flip else (a, b)]
                                 for a, b, flip in zip(x, y, self.conjugate)], dtype=int)
        self.polarization = 1j*np.asarray([y, -x])/np.sqrt(x*x + y*y)
        self.source = context.Source
        self.rng = np.random.default_rng(seed)
        self.decay = np.exp(-DT/TAU)
        self.stage = 0

        # Measure the Fourier convention once with all independent coefficients set to one.
        self.set_source(np.ones(len(self.modes), dtype=complex))
        real = self.source.backward(Array(context.VT))
        measured = np.sqrt(comm.allreduce(float(np.sum(real**2)))/SIZE**2)
        if not np.isfinite(measured) or measured <= 0:
            raise ValueError('Unable to normalize the forcing with the distributed FFT')
        self.noise_scale = SIGMA*np.sqrt(-np.expm1(-2*DT/TAU))/(np.sqrt(2)*measured)
        self.physical_scale = measured/np.sqrt(2*len(self.modes))
        self.current = np.zeros(len(self.modes), dtype=complex)
        self.next = self.transition(self.current)

    def set_source(self, state):
        local = state[self.indices]
        local[self.conjugate] = local[self.conjugate].conj()
        self.source[:, self.local[0], self.local[1]] = self.polarization*local

    def transition(self, state):
        samples = self.rng.standard_normal((2, len(self.modes)))
        return self.decay*state + self.noise_scale*(samples[0] + 1j*samples[1])

    def step_complete(self):
        if self.stage != 4:
            raise RuntimeError(f'Expected four RK4 stages, received {self.stage}')
        self.stage = 0
        self.current = self.next
        self.next = self.transition(self.current)

    def wrap_rhs(self, original):
        def rhs_with_drag(rhs, velocity_hat, solver, **context):
            weight = (0.0, 0.5, 0.5, 1.0)[self.stage]
            self.set_source((1-weight)*self.current + weight*self.next)
            self.stage += 1
            result = original(rhs, velocity_hat, solver, **context)
            result -= ALPHA*velocity_hat
            return result
        return rhs_with_drag


class Trajectory:
    def __init__(self, filename, context, solver, forcing, spinup_steps, frames, seed):
        self.comm = solver.comm
        self.solver = solver
        self.forcing = forcing
        self.spinup_steps = spinup_steps
        self.frames = frames
        self.real_slice = context.T.local_slice(False)
        self.file = None
        self.rows = 0
        self.kx, self.ky = np.broadcast_arrays(*context.K)
        self.radial_bin = np.rint(np.sqrt(context.K2)).astype(int).ravel()
        self.shells = int(np.ceil(np.sqrt(2)*SIZE/2)) + 1
        self.fft_weights = np.where((self.ky == 0) | (abs(self.ky) == SIZE//2), 1.0, 2.0)
        if self.comm.rank == 0:
            self.file = Dataset(filename, 'w', format='NETCDF4')
            self.define(seed)

    def define(self, seed):
        data = self.file
        for axis, bounds in (('x', EAST), ('y', NORTH)):
            data.createDimension(axis, SIZE)
            coordinate = data.createVariable(axis, 'f8', (axis,))
            coordinate[:] = bounds[0] + (np.arange(SIZE)+0.5)*(bounds[1]-bounds[0])/SIZE
            coordinate.units = 'm'
            coordinate.long_name = 'Mapped ENU cell centers'
            model = data.createVariable(f'{axis}_model', 'f8', (axis,))
            model[:] = np.arange(SIZE)*LENGTH/SIZE
            model.units = '1'
        data.createDimension('time', self.frames)
        data.createDimension('diagnostic_time', None)
        data.createDimension('forcing_mode', len(self.forcing.modes))
        data.createDimension('wavenumber', self.shells)
        data.createVariable('wavenumber', 'i4', ('wavenumber',))[:] = np.arange(self.shells)
        data.createVariable('time', 'f8', ('time',)).units = '1'
        data.createVariable('step', 'i4', ('time',))
        data.createVariable('diagnostic_time', 'f8', ('diagnostic_time',)).units = '1'
        for name in ('kinetic_energy', 'velocity_rms', 'maximum_cfl', 'mean_vorticity', 'divergence_rms', 'forcing_rms'):
            data.createVariable(name, 'f8', ('diagnostic_time',))
        data.createVariable('energy_spectrum', 'f8', ('diagnostic_time', 'wavenumber'), zlib=True)
        for name in ('u', 'v', 'vorticity'):
            field = data.createVariable(name, 'f4', ('time', 'y', 'x'), zlib=True, complevel=1,
                                        chunksizes=(1, SIZE, SIZE))
            field.units = '1'
        for axis, column in (('kx', 0), ('ky', 1)):
            data.createVariable(f'forcing_{axis}', 'i4', ('forcing_mode',))[:] = [
                mode[column] for mode in self.forcing.modes]
        for name in ('forcing_real', 'forcing_imag'):
            data.createVariable(name, 'f8', ('time', 'forcing_mode'))
        data.case_label = '三涡初值和 OU 随机强迫'
        data.flow_parameter_label = '名义 Re = 5000'
        data.source = f'spectralDNS NS2D and ThreeVortices initialization at {REVISION}'
        data.reynolds_number = 5000
        data.reynolds_definition = 'Nominal Re=1/nu (reference velocity and length both one)'
        data.kinematic_viscosity_model_units = NU
        data.integration_dt_model_units = DT
        data.model_output_interval = STRIDE*DT
        data.spinup_time = self.spinup_steps*DT
        data.ou_correlation_time = TAU
        data.ou_stationary_acceleration_rms = SIGMA
        data.linear_drag = ALPHA
        data.forcing_radial_wavenumber_range = np.array([K_MIN, K_MAX], dtype='i4')
        data.forcing_coefficients = ('Independent normalized Fourier coefficients a(k) of the OU acceleration; '
                                     'f_hat=i*(ky,-kx)*a(k)/|k|. Negative modes are Hermitian conjugates.')
        data.seed = seed
        data.dealiasing = '2/3-rule'
        data.spatial_mapping = 'Original [0,2pi)^2 periodic domain, mapped onto ENU coordinates for display'

    def update(self, params, **context):
        step = params.tstep
        if step % STRIDE != 0:
            return
        velocity = self.solver.get_velocity(**context)
        omega = self.solver.get_curl(**context)
        finite = bool(np.isfinite(velocity).all() and np.isfinite(omega).all())
        if not self.comm.allreduce(finite, op=MPI.LAND):
            raise FloatingPointError(f'Non-finite flow at step {step}')
        spectral = context['U_hat']
        cfl = self.comm.allreduce(float(np.max(np.abs(velocity[0])+np.abs(velocity[1])))*DT/(LENGTH/SIZE), op=MPI.MAX)
        energy = self.comm.allreduce(float(np.sum(velocity**2)))/(2*SIZE**2)
        circulation = self.comm.allreduce(float(np.sum(omega)))/SIZE**2
        mode_div = self.kx*spectral[0] + self.ky*spectral[1]
        divergence = np.sqrt(self.comm.allreduce(float(np.sum(self.fft_weights*np.abs(mode_div)**2))))*self.forcing.physical_scale
        if cfl >= 0.5 or abs(circulation) > 1e-10 or divergence > 1e-10:
            raise ValueError(f'At t={params.t:g}: CFL={cfl:g}, mean vorticity={circulation:g}, divergence={divergence:g}')
        local_density = 0.5*self.fft_weights*np.sum(np.abs(spectral)**2, axis=0)*self.forcing.physical_scale**2
        local_spectrum = np.bincount(self.radial_bin, weights=local_density.ravel(), minlength=self.shells)
        spectrum = np.empty_like(local_spectrum) if self.comm.rank == 0 else None
        self.comm.Reduce(local_spectrum, spectrum)
        if self.file is not None:
            diagnostics = {'diagnostic_time': params.t, 'kinetic_energy': energy, 'velocity_rms': np.sqrt(2*energy),
                           'maximum_cfl': cfl, 'mean_vorticity': circulation, 'divergence_rms': divergence,
                           'forcing_rms': self.forcing.physical_scale*np.sqrt(2*np.sum(abs(self.forcing.current)**2)),
                           'energy_spectrum': spectrum}
            np.testing.assert_allclose(spectrum.sum(), energy, rtol=1e-9, atol=1e-12)
            for name, value in diagnostics.items():
                self.file[name][self.rows] = value
            self.rows += 1
            if step == 40000 and self.spinup_steps == 25000:
                times = self.file['diagnostic_time'][:]
                energies = self.file['kinetic_energy'][:]
                first = float(np.mean(energies[(times > 25) & (times <= 30)]))
                last = float(np.mean(energies[times > 35]))
                print(f'T40_CHECK mean E(25,30]={first:.7g}; mean E(35,40]={last:.7g}; '
                      f'post-spinup u_rms={np.sqrt(2*np.mean(energies[times > 25])):.7g}', flush=True)
        if step > self.spinup_steps:
            parts = self.comm.gather((self.real_slice, np.asarray(velocity, dtype='f4'),
                                      np.asarray(omega, dtype='f4')))
            if self.file is not None:
                index = (step-self.spinup_steps)//STRIDE-1
                self.file['time'][index] = params.t
                self.file['step'][index] = step
                coeff = self.forcing.current*self.forcing.physical_scale
                self.file['forcing_real'][index] = coeff.real
                self.file['forcing_imag'][index] = coeff.imag
                for (x, y), uv, curl in parts:
                    self.file['u'][index, y, x] = uv[0].T
                    self.file['v'][index, y, x] = uv[1].T
                    self.file['vorticity'][index, y, x] = curl.T
        if self.file is not None and (step % 1000 == 0 or step == self.spinup_steps + STRIDE*self.frames):
            self.file.sync()
            print(f't={params.t:.3f}; saved={max(0, (step-self.spinup_steps)//STRIDE)}/{self.frames}; '
                  f'E={energy:.6f}; u_rms={np.sqrt(2*energy):.6f}; CFL={cfl:.4f}', flush=True)

    def close(self):
        if self.file is not None:
            self.file.close()


def run(args):
    if args.output.exists() or args.output.is_symlink():
        raise FileExistsError(args.output)
    count = args.spinup_steps + STRIDE*args.frames
    config.update({'nu': NU, 'dt': DT, 'T': count*DT, 'M': [9, 9], 'write_result': STRIDE,
                   'dealias': '2/3-rule', 'integrator': 'RK4',
                   'planner_effort': {'fft': 'FFTW_ESTIMATE'}}, 'doublyperiodic')

    def update(_context):
        config.params.t = config.params.tstep*DT
        forcing.step_complete()

    solver = get_solver(update=update, mesh='doublyperiodic', parse_args=['NS2D'])
    if args.first_core is not None:
        import os
        os.sched_setaffinity(0, {args.first_core + solver.rank})
    context = solver.get_context()
    _, _, _, upstream = upstream_case(args.repo, 'ThreeVortices')
    upstream['initialize'](**context)
    forcing = OUForcing(context, solver.comm, args.seed)
    solver.ComputeRHS = forcing.wrap_rhs(solver.ComputeRHS)
    context.hdf5file = Trajectory(args.output, context, solver, forcing, args.spinup_steps, args.frames, args.seed)
    solve(solver, context)
    if config.params.tstep != count:
        raise RuntimeError(f'Expected {count} steps, got {config.params.tstep}')
    if MPI.COMM_WORLD.rank == 0:
        print('SOLVER_DONE', args.output, flush=True)


if __name__ == '__main__':
    import traceback

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('repo', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--frames', type=int, default=300)
    parser.add_argument('--spinup-steps', type=int, default=25000)
    parser.add_argument('--seed', type=int, default=20261217)
    parser.add_argument('--first-core', type=int)
    opts = parser.parse_args()
    if opts.frames <= 0 or opts.spinup_steps < 0 or opts.spinup_steps % STRIDE:
        parser.error('Require a positive frame count and a nonnegative spin-up divisible by 100 steps')
    try:
        run(opts)
    except Exception:
        traceback.print_exc()
        MPI.COMM_WORLD.Abort(1)
