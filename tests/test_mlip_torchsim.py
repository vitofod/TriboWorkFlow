# Author: Vito Foderà
# Created: 2026-12-09

"""Check the batch contract with atombatch, ASE EMT and simulated model failures."""

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from ase.calculators.emt import EMT
from ase.io import read
from ase.units import GPa

from mlip_ase_helpers import CUEQ_VERSIONS, FAKE_DEVICE, mace_network, run, slab
from triboworkflow.core.settings.schema import MlipDispersion, MlipParams
from triboworkflow.core.store import fingerprint
from triboworkflow.core.structures import extxyz_text, read_structure
from triboworkflow.engines.mlip import ase_job, ase_run, torchsim_engine, torchsim_job


MODEL_PATH = '/models/omat.model'
OBSERVED = {'dtype': 'torch.float64', 'versions': {'atombatch': '0.2.3',
                                                  'torch-sim-atomistic': '0.7.0-test'}}
MOVE_MASK = [[0, 0, 0]] * 4 + [[0, 0, 1]] * 4 + [[1, 1, 1]] * 4


@pytest.fixture
def runner(monkeypatch):
    pytest.importorskip('atombatch', reason='run with the atombatch 0.2.3 test overlay')
    from triboworkflow.engines.mlip import torchsim_run

    monkeypatch.setattr(torchsim_run.ase_run, 'cueq_versions', lambda: dict(CUEQ_VERSIONS))
    return torchsim_run


def converted_model(heads=('Default',)):
    return SimpleNamespace(model=mace_network(heads), dtype='torch.float64',
                           _enable_cueq=True, _enable_oeq=False, device=object())


def model(**kwargs):
    return MlipParams('MACE', MODEL_PATH, {'default_dtype': 'float64'}, **kwargs)


@pytest.fixture
def checkpoint(tmp_path, monkeypatch):
    path = tmp_path / 'omat.model'
    path.write_bytes(b'MACE test checkpoint')
    monkeypatch.setattr(sys.modules[__name__], 'MODEL_PATH', str(path))
    return path


def make_job(directory, structure, calculation='scf', max_seconds=None, record_forces=False,
             **settings):
    directory.mkdir()
    (directory / ase_run.STRUCTURE_FILE).write_text(extxyz_text(structure), encoding='utf-8')
    job = torchsim_job.job_of(calculation, model(**settings), max_seconds)
    if record_forces:
        job['record_forces'] = True
    return torchsim_job.write_job(directory, job)


def make_batch(directory, paths, **limits):
    batch = torchsim_job.batch_of(model(), paths, **limits)
    return torchsim_job.write_batch(directory / torchsim_job.BATCH_FILE, batch)


def test_job_and_batch_files_keep_one_model_for_multiple_calculations(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    jobs = [make_job(Path('fixed'), slab()),
            make_job(Path('relax'), slab(), 'relax', max_seconds=90, fmax=0.05, maxsteps=100)]
    batch_path = make_batch(tmp_path, iter(jobs), max_active=2, max_atoms=24)

    batch = json.loads(batch_path.read_text())
    assert batch == {'model': {'factory': 'torch_sim.models.mace:MaceModel', 'args': [],
                               'kwargs': {'model': MODEL_PATH, 'dtype': 'float64',
                                          'device': 'cuda', 'enable_cueq': True, 'compute_forces': True,
                                          'compute_stress': True}},
                     'model_path': MODEL_PATH, 'dispersion': None,
                     'max_active': 2, 'max_atoms': 24,
                     'jobs': [str(path.absolute()) for path in jobs]}
    assert json.loads(jobs[1].read_text()) == {
        'calculation': 'relax', 'package': 'mace-torch', 'model_path': MODEL_PATH,
        'fmax': 0.05, 'maxsteps': 100, 'max_seconds': 90,
    }
    assert json.loads(jobs[0].read_text())['max_seconds'] is None
    assert torchsim_job.BATCH_EXECUTOR_PATH.is_file()


@pytest.mark.parametrize('bad_calculation', ['vc-relax', 'md'])
def test_job_refuses_unsupported_calculation(bad_calculation):
    with pytest.raises(ValueError, match='only scf and relax'):
        torchsim_job.job_of(bad_calculation, model())


def test_d3_is_part_of_the_batch_and_the_energy_fingerprint(tmp_path):
    parameters = str(tmp_path / 'tables.pt')
    plain = model(version='0.3.17')
    corrected = model(version='0.3.17', dispersion=MlipDispersion(parameters))
    old_model = {'backend': 'torchsim', 'type': 'MACE', 'path': MODEL_PATH,
                 'kwargs': {'default_dtype': 'float64'}, 'version': '0.3.17'}
    base = torchsim_engine.energy_model(SimpleNamespace(mlip=plain))
    with_d3 = torchsim_engine.energy_model(SimpleNamespace(mlip=corrected))
    dispersion = with_d3.pop('dispersion')
    assert base == with_d3 == dict(old_model, cueq_method='uniform_1d',
                                   kwargs={'default_dtype': 'float64', 'enable_cueq': True})
    assert plain.kwargs == {'default_dtype': 'float64'}
    explicit = model(version='0.3.17')
    explicit.kwargs['enable_cueq'] = True
    assert torchsim_engine.energy_model(SimpleNamespace(mlip=explicit)) == base
    with_d3['dispersion'] = dispersion
    assert dispersion['factory'] == 'torch_sim.models.dispersion:D3DispersionModel'
    assert dispersion['parameters'] == parameters
    assert dispersion['kwargs'] == {'s6': 1.0, 'a1': 0.4289, 's8': 0.7875, 'a2': 4.4407,
                                    'cutoff': pytest.approx(50.271835035785)}
    assert torchsim_job.batch_of(corrected, [])['dispersion'] == dispersion
    job = torchsim_job.job_of('scf', plain)
    structure = extxyz_text(slab())
    assert fingerprint(torchsim_engine.fingerprint_data('pes_scf', job, structure, base)) != (
        fingerprint(torchsim_engine.fingerprint_data('pes_scf', job, structure, old_model)))
    assert fingerprint(torchsim_engine.fingerprint_data('pes_scf', job, structure, base)) != (
        fingerprint(torchsim_engine.fingerprint_data('pes_scf', job, structure, with_d3)))


@pytest.mark.parametrize(('heads', 'requested', 'chosen'), [
    (['single'], None, 'single'),
    (['pbe', 'r2scan'], 'pbe', 'pbe'),
    (['pbe', 'r2scan'], None, None),
    (['pbe', 'r2scan'], 'unknown', None),
])
def test_torchsim_observes_and_validates_the_checkpoint_heads(
        runner, monkeypatch, checkpoint, heads, requested, chosen):
    mlip = model()
    if requested is not None:
        mlip.kwargs['head'] = requested
    batch = torchsim_job.batch_of(mlip, [])
    fake = converted_model(heads)
    monkeypatch.setattr(runner, 'load_model', lambda call: fake)
    if chosen is None:
        with pytest.raises(ValueError, match='pbe, r2scan'):
            runner.prepare_model(batch)
    else:
        loaded, observed = runner.prepare_model(batch)
        assert loaded is fake
        assert observed['head'] == chosen and observed['heads'] == heads
        assert observed['model_sha256'] == hashlib.sha256(checkpoint.read_bytes()).hexdigest()


def test_torchsim_sums_d3_with_the_mace_device_and_precision(
        tmp_path, runner, monkeypatch, checkpoint):
    path = tmp_path / 'tables.pt'
    path.write_bytes(b'D3 test tables')
    mlip = model(dispersion=MlipDispersion(str(path)))
    batch = torchsim_job.batch_of(mlip, [])
    fake = converted_model(['pbe'])
    tables = {'rcov': object(), 'r4r2': object(), 'c6ab': object(), 'cn_ref': object()}
    d3 = object()

    def read_tables(filename, *, map_location, weights_only):
        assert (filename, map_location, weights_only) == (str(path), 'cpu', True)

        def place(value, device):
            assert device is fake.device
            return value

        return {key: SimpleNamespace(to=lambda device, value=value: place(value, device))
                for key, value in tables.items()}

    def make_d3(*, d3_params, device, dtype, **kwargs):
        assert d3_params == tables
        assert device is fake.device and dtype is fake.dtype
        assert kwargs['cutoff'] == pytest.approx(50.271835035785)
        return d3

    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(load=read_tables))
    monkeypatch.setitem(sys.modules, 'nvalchemiops.torch.interactions.dispersion',
                        SimpleNamespace(D3Parameters=dict))
    monkeypatch.setitem(sys.modules, 'torch_sim.models.interface',
                        SimpleNamespace(SumModel=lambda *models: models))
    monkeypatch.setitem(sys.modules, 'torch_sim.models.dispersion',
                        SimpleNamespace(D3DispersionModel=make_d3))
    monkeypatch.setattr(runner, 'load_model', lambda call: fake)
    combined, observed = runner.prepare_model(batch)
    assert combined == (fake, d3)
    assert observed['head'] == 'pbe'
    assert observed['dispersion_path'] == str(path)
    assert observed['dispersion_sha256'] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert observed['model_sha256'] == hashlib.sha256(checkpoint.read_bytes()).hexdigest()


def emt_backend():
    from atombatch import SequentialBackend

    return SequentialBackend(EMT())


def run_jobs(runner, paths, backend, max_active=None, started=None):
    started = time.monotonic() if started is None else started
    scheduler, results = runner.run_batch(paths, backend, max_active, started,
                                          FAKE_DEVICE, OBSERVED)
    assert [result.name for result in results] == [str(path) for path in paths]
    assert all(result.ok for result in results)
    return scheduler, [ase_job.read_result(path.parent) for path in paths]


def test_single_points_keep_results_and_raw_forces_per_calculation(tmp_path, runner):
    structures = [slab(if_pos=MOVE_MASK, seed=seed) for seed in (2, 5, 9)]
    paths = [make_job(tmp_path / str(index), structure, record_forces=True)
             for index, structure in enumerate(structures)]
    scheduler, results = run_jobs(runner, paths, emt_backend())
    assert list(scheduler.batch_log) == [(runner.MODEL_NAME, 3, 36)]
    assert len({result['energy'] for result in results}) == 3

    for path, structure, result in zip(paths, structures, results):
        reference = read(path.parent / ase_run.STRUCTURE_FILE)
        reference.calc = EMT()
        assert np.linalg.norm(reference.get_forces()[:4]) == 0
        assert np.linalg.norm(reference.get_forces(apply_constraint=False)[:4]) > 0.1
        status = ase_job.ase_status(path.parent)
        assert (status.process, status.scf, status.geometry, status.stop_reason) == (
            'ended', 'n/a', 'n/a', 'completed')
        parsed = ase_job.parse_result(path.parent, 'scf', structure)
        assert parsed.parsing == 'ok'
        output = parsed.results['output']
        assert output['energy'] == pytest.approx(reference.get_potential_energy(), abs=1e-10)
        np.testing.assert_allclose(output['forces'], reference.get_forces(apply_constraint=False),
                                   atol=1e-10)
        np.testing.assert_allclose(output['stress'], -reference.get_stress(voigt=False) * 10 / GPa,
                                   atol=1e-9)
        assert result['observed']['dtype'] == OBSERVED['dtype']
        for package, version in OBSERVED['versions'].items():
            assert result['observed']['versions'][package] == version


@pytest.mark.parametrize('failed_line_search', [False, True])
def test_constrained_relaxations_match_separate_ase_jobs(tmp_path, runner, monkeypatch,
                                                        failed_line_search):
    monkeypatch.setattr(ase_run, 'check_cuda', lambda: FAKE_DEVICE)
    if failed_line_search:
        class FailingLineSearch(ase_run.BFGSLineSearch):
            def step(self, *args, **kwargs):
                if self.nsteps == 1:
                    raise RuntimeError('LineSearch failed!')
                return super().step(*args, **kwargs)

        monkeypatch.setattr(ase_run, 'BFGSLineSearch', FailingLineSearch)
        monkeypatch.setattr(runner.ase_run, 'BFGSLineSearch', FailingLineSearch)

    structures = [slab(if_pos=MOVE_MASK, seed=seed) for seed in (1, 2)]
    paths = [make_job(tmp_path / f'batch-{index}', structure, 'relax', fmax=0.05)
             for index, structure in enumerate(structures)]
    scheduler, results = run_jobs(runner, paths, emt_backend())
    assert any(size == 2 for _, size, _ in scheduler.batch_log)

    for index, (path, structure, result) in enumerate(zip(paths, structures, results)):
        reference = run(tmp_path / f'ase-{index}', structure, fmax=0.05, maxsteps=500)
        for key in ('geometry', 'stop_reason', 'steps', 'fallback'):
            assert result[key] == reference[key]
        assert result['geometry'] == 'converged'
        if failed_line_search:
            assert result['fallback'] == 'line_search_failed' and result['steps']['FIRE2'] > 0
        np.testing.assert_allclose(result['positions'], reference['positions'], atol=1e-8, rtol=0)
        positions = np.asarray(result['positions'])
        fixed = np.asarray(MOVE_MASK) == 0
        np.testing.assert_allclose(positions[fixed], structure.cart_coords[fixed], atol=1e-7,
                                   rtol=0)
        assert abs(positions[4:8, 2] - structure.cart_coords[4:8, 2]).max() > 1e-3
        last = read_structure(path.parent / ase_run.LAST_STRUCTURE_FILE, format='extxyz')
        assert last.site_properties['if_pos'] == MOVE_MASK


@pytest.mark.usefixtures('checkpoint')
def test_model_load_failure_replaces_stale_results_and_reports_every_job(tmp_path, runner,
                                                                       monkeypatch):
    paths = [make_job(tmp_path / name, slab()) for name in ('one', 'two')]
    batch = make_batch(tmp_path, paths)
    for path in paths:
        (path.parent / ase_run.RESULT_FILE).write_text('{"ok": true}')

    def load_fails(call):
        raise ValueError('bad checkpoint')

    monkeypatch.setattr(runner.ase_run, 'check_cuda', lambda: FAKE_DEVICE)
    monkeypatch.setattr(runner, 'load_model', load_fails)
    assert runner.main([str(batch)]) == 0
    for path in paths:
        status = ase_job.ase_status(path.parent)
        assert status.process == 'crashed' and 'bad checkpoint' in status.error


@pytest.mark.parametrize('cause, message', [('hybrid', 'OpenEquivariance'),
                                            ('off', 'did not enable cuEquivariance'),
                                            ('missing', 'cuEquivariance conversion failed'),
                                            ('precision', 'float64')])
def test_unverified_cueq_fails_the_whole_batch(tmp_path, runner, checkpoint, monkeypatch,
                                               cause, message):
    paths = [make_job(tmp_path / name, slab()) for name in ('one', 'two')]
    batch = make_batch(tmp_path, paths)

    def load(call):
        assert call['kwargs']['enable_cueq'] is True
        if cause == 'missing':
            raise ImportError('missing ops')
        loaded = converted_model()
        loaded._enable_oeq = cause == 'hybrid'
        loaded._enable_cueq = cause != 'off'
        if cause == 'precision':
            next(loaded.model.parameters()).dtype = 'torch.float32'
        return loaded

    monkeypatch.setattr(runner.ase_run, 'check_cuda', lambda: FAKE_DEVICE)
    monkeypatch.setattr(runner, 'load_model', load)
    assert runner.main([str(batch)]) == 0
    for path in paths:
        result = ase_job.read_result(path.parent)
        assert not result['ok'] and message in result['error']


@pytest.mark.parametrize('write_fails', [False, True])
def test_main_keeps_a_healthy_job_when_another_task_fails(tmp_path, runner, monkeypatch,
                                                         checkpoint, write_fails):
    valid = make_job(tmp_path / 'valid', slab())
    invalid = make_job(tmp_path / 'invalid', slab())
    (invalid.parent / ase_run.STRUCTURE_FILE).unlink()
    batch = make_batch(tmp_path, [invalid, valid])
    load_calls = []

    def load(call):
        load_calls.append(call)
        return converted_model()

    if write_fails:
        write_result = runner.ase_run.write_result

        def selective_write(path, result):
            if path.parent == invalid.parent:
                raise OSError('cannot write result')
            write_result(path, result)

        monkeypatch.setattr(runner.ase_run, 'write_result', selective_write)

    monkeypatch.setattr(runner.ase_run, 'check_cuda', lambda: FAKE_DEVICE)
    monkeypatch.setattr(runner, 'load_model', load)
    monkeypatch.setattr(runner, 'TorchSimBackend', lambda model: emt_backend())
    assert runner.main([str(batch)]) == int(write_fails)
    assert len(load_calls) == 1
    assert ase_job.ase_status(valid.parent).process == 'ended'
    observed = ase_job.read_result(valid.parent)['observed']
    assert observed['enable_cueq'] is True and observed['cueq_method'] == 'uniform_1d'
    assert CUEQ_VERSIONS.items() <= observed['versions'].items()
    assert observed['model_sha256'] == hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    assert observed['head'] == 'Default' and observed['heads'] == ['Default']
    assert {'nvalchemi-toolkit-ops', 'warp-lang'} <= observed['versions'].keys()
    invalid_status = ase_job.ase_status(invalid.parent)
    if write_fails:
        assert invalid_status.stop_reason == 'truncated'
    else:
        assert invalid_status.error.startswith('FileNotFoundError:')


class SimulatedGPUOOM(RuntimeError):
    pass


@pytest.mark.parametrize('singleton_fails', [False, True])
def test_oom_reduces_the_limit_and_honors_the_backend_error_boundary(
        tmp_path, runner, monkeypatch, singleton_fails):
    from atombatch import FunctionBackend

    paths = [make_job(tmp_path / str(seed), slab(seed=seed), record_forces=True)
             for seed in (1, 2)]
    reference = emt_backend()
    released = []
    call_sizes = []

    def evaluate(structures, props):
        call_sizes.append(len(structures))
        if len(structures) > 1 or (singleton_fails and len(call_sizes) == 3):
            raise SimulatedGPUOOM('simulated CUDA OOM')
        return reference.evaluate(structures, props)

    monkeypatch.setattr(runner, 'is_out_of_memory', lambda e: isinstance(e, SimulatedGPUOOM))
    monkeypatch.setattr(runner, 'free_gpu_memory', lambda: released.append(True))
    backend = runner.HalvingBackend(FunctionBackend(evaluate), max_atoms=25)
    _, results = run_jobs(runner, paths, backend)
    assert call_sizes == [2, 1, 1] and released == [True] and backend.max_atoms == 12
    if singleton_fails:
        assert results == [{'ok': False, 'error': 'SimulatedGPUOOM: simulated CUDA OOM'}] * 2
    else:
        structures = [read(path.parent / ase_run.STRUCTURE_FILE) for path in paths]
        expected = reference.evaluate(structures, ('energy', 'forces', 'stress'))
        for result, ref in zip(results, expected):
            assert result['ok'] and result['energy'] == pytest.approx(ref['energy'])
            np.testing.assert_allclose(result['forces'], ref['forces'], atol=1e-10)


def test_queued_relaxations_share_the_batch_clock(tmp_path, runner):
    paths = [make_job(tmp_path / str(seed), slab(seed=seed), 'relax', max_seconds=1)
             for seed in (1, 2)]
    _, results = run_jobs(runner, paths, emt_backend(), max_active=1,
                          started=time.monotonic() - 10)
    for path, result in zip(paths, results):
        assert (result['geometry'], result['stop_reason']) == ('not_converged', 'max_seconds')
        assert result['steps']['total'] == 0
        assert (path.parent / ase_run.LAST_STRUCTURE_FILE).is_file()


@pytest.mark.usefixtures('checkpoint')
def test_isolated_process_preserves_completed_results_and_last_structure(tmp_path, runner):
    import atombatch

    complete = make_job(tmp_path / 'complete', slab())
    interrupted = make_job(tmp_path / 'interrupted', slab(if_pos=MOVE_MASK), 'relax')
    batch = make_batch(tmp_path, [complete, interrupted], max_active=1)
    checkpoint = interrupted.parent / ase_run.LAST_STRUCTURE_FILE
    script = """
import os
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, sys.argv[1])
from ase.calculators.emt import EMT
from atombatch import FunctionBackend, SequentialBackend

runtime = runpy.run_path(sys.argv[2])
main = runtime['main']
runtime['ase_run'].check_cuda = lambda: {'torch': 'test', 'device': 'test'}
runtime['ase_run'].load_mace = lambda call, loader: (SimpleNamespace(dtype='torch.float64'),
                                                     {'versions': {}})
reference = SequentialBackend(EMT())
checkpoint = Path(sys.argv[4])

def evaluate(structures, properties):
    assert {'triboworkflow', 'pymatgen', 'torch'}.isdisjoint(sys.modules)
    if checkpoint.exists():
        os._exit(73)
    return reference.evaluate(structures, properties)

main.__globals__['TorchSimBackend'] = lambda model: FunctionBackend(evaluate)
sys.exit(main([sys.argv[3]]))
"""
    completed = subprocess.run(
        [sys.executable, '-I', '-c', script, str(Path(atombatch.__file__).resolve().parents[1]),
         str(torchsim_job.BATCH_EXECUTOR_PATH), str(batch), str(checkpoint)],
        capture_output=True, text=True, timeout=30, cwd=tmp_path,
    )
    assert completed.returncode == 73, completed.stdout + completed.stderr
    assert ase_job.ase_status(complete.parent).process == 'ended'
    assert ase_job.ase_status(interrupted.parent).stop_reason == 'truncated'
    assert read_structure(checkpoint, format='extxyz').site_properties['if_pos'] == MOVE_MASK
