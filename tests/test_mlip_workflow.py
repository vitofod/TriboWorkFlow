# Author: Vito Foderà
# Created: 2026-12-10

"""Interface workflow with TorchSim's executor replaced by ASE's EMT."""

import dataclasses
import json
import shlex
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from ase.calculators.emt import EMT

from cli_helpers import SYSTEM, fake_slurm  # noqa: F401
from test_pes import edit_config, pes_run
from test_reconcile import Registry, registry_job
from test_settings import DELETE, MLIP, WORKFLOW, edited
from test_store import full_attempt, make_record
from triboworkflow.cli.check import CLICommand
from triboworkflow.cli.run import build_orchestrator, load_run
from triboworkflow.core.settings import SettingsError, settings_from_dict
from triboworkflow.core.store import (Engine, Record, Status, StoreError, can_reuse,
                                      check_energy_model, fingerprint, read_record, read_system,
                                      write_record)
from triboworkflow.core.structures import read_extxyz_text
from triboworkflow.engines.mlip import ase_run
from triboworkflow.execution import batch, layout, preparation
from triboworkflow.execution.archive import archive_attempt
from triboworkflow.execution.jobs import Launch, Manifest, read_manifest, write_job
from triboworkflow.execution.parsing import parse_mlip_calculation
from triboworkflow.execution.policy import LaunchSetup, decide
from triboworkflow.execution.reconcile import Reconciler
from triboworkflow.execution.scheduler import JobScheduler
from triboworkflow.execution.worker import Worker
from triboworkflow.workflows.interface.adhesion import AdhesionStep
from triboworkflow.workflows.interface.match import MatchStep
from triboworkflow.workflows.interface.pes import RelaxedPesStep, StaticPesStep
from triboworkflow.workflows.interface.ppes import PpesStep

ENGINE = 'mlip-torchsim'
MODEL = dict(MLIP, version='0.3.17', kwargs={'default_dtype': 'float64'})
MODEL_TOML = '''
[mlip]
type = "MACE"
path = "/models/mace-omat-0-medium.model"
version = "0.3.17"
kwargs = { default_dtype = "float64" }
'''
COMMAND = '/fake/mlip/bin/python'
SETUP = LaunchSetup(COMMAND, None)


@pytest.mark.parametrize(('changes', 'path', 'message'), [
    ({'interface.steps': ['match', 'charge']}, 'interface.steps[1]', 'electron density'),
    ({'interface.engines': {'pes': 'qe'}}, 'interface.engines', 'one engine'),
    ({'interface.engine': 'mlip-ase'}, 'interface.engine', 'not allowed'),
    ({'mlip': DELETE}, 'mlip', 'required with engine'),
    ({'mlip.version': DELETE}, 'mlip.version', 'required with engine'),
    ({'mlip.kwargs': {}}, 'mlip.kwargs', 'requires default_dtype'),
    ({'mlip.kwargs': {'default_dtype': 'float64', 'enable_cueq': False}},
     'mlip.kwargs', 'enable_cueq'),
    ({'mlip.kwargs': {'default_dtype': 'float64', 'enable_oeq': True}},
     'mlip.kwargs', 'enable_oeq'),
    ({'mlip.type': 'MACE_MP'}, 'mlip.type', 'not available with the backend'),
    ({'mlip.type': 'DP'}, 'mlip.type', 'not available with the backend'),
    ({'execution.engines': {ENGINE: {'max_active': True}}},
     'execution.engines.mlip-torchsim.max_active', 'integer >= 1'),
    ({'execution.engines': {ENGINE: {'max_atoms': 0}}},
     'execution.engines.mlip-torchsim.max_atoms', 'integer >= 1'),
])
def test_invalid_mlip_configuration(changes, path, message):
    data = edited(WORKFLOW, {'interface.engine': ENGINE, 'interface.steps': ['match', 'pes'],
                             'mlip': MODEL})
    with pytest.raises(SettingsError, match=message) as error:
        settings_from_dict(edited(data, changes))
    assert error.value.path == path


def use_mlip(run_dir, maxsteps=500):
    config = run_dir / 'config.toml'
    edit_config(run_dir, 'engine = "qe"', f'engine = "{ENGINE}"')
    config.write_text(config.read_text(encoding='utf-8') + MODEL_TOML + f'maxsteps = {maxsteps}\n',
                      encoding='utf-8')


@pytest.fixture(scope='module')
def matched_run(tmp_path_factory):
    run = pes_run(tmp_path_factory.mktemp('mlip-match'),
                  steps=('match', 'pes', 'pes_scf', 'adhesion', 'ppes'))
    MatchStep().analyse(run, SYSTEM, [])
    return run


@pytest.fixture
def run(matched_run, tmp_path):
    target = tmp_path / 'run'
    shutil.copytree(matched_run, target)
    return target


def test_check_with_qe_sections_on_an_mlip_run(run, capsys, caplog):
    use_mlip(run)
    edit_config(run, 'run_command = "mpirun -np 32 pw.x -nk 4"', f'run_command = "{COMMAND}"')
    edit_config(run, 'pseudopotential = "Cu.UPF"', 'pseudopotential = "auto"')
    edit_config(run, '# pp_command =', 'pp_command =')
    settings = load_run(run)
    assert settings.atomic_species[0].pseudopotential == 'auto'
    assert settings.species_read == []
    CLICommand().run(None, run, None)
    output = capsys.readouterr().out
    assert all(value in output for value in (ENGINE, 'jobscript.sh', COMMAND))
    (note,) = [item.message for item in caplog.records if 'given but not used' in item.message]
    assert set(note.partition(': ')[2].split(', ')) == {
        'namelists', 'qe', 'atomic_species', 'k_points', 'execution.pp_command'}


@pytest.mark.parametrize('step', [RelaxedPesStep(), StaticPesStep()], ids=['relax', 'static'])
def test_qe_tables_do_not_change_mlip_inputs(run, step):
    qe = step.calculations(run, SYSTEM)
    step.prepare(run, SYSTEM)
    use_mlip(run)
    with_qe_tables = step.calculations(run, SYSTEM)
    check = preparation.check_calculations(run, SYSTEM, with_qe_tables)
    assert check and {item.kind for item in check} == {'changed'}

    config = run / 'config.toml'
    text = config.read_text(encoding='utf-8')
    start = text.index('\n[namelists.CONTROL]\n')
    stop = text.index('\n[execution]\n', start)
    config.write_text(text[:start] + text[stop:], encoding='utf-8')
    omitted = load_run(run)
    assert not omitted.atomic_species and omitted.k_points is None
    without_qe_tables = step.calculations(run, SYSTEM)
    assert with_qe_tables and len(qe) == len(with_qe_tables) == len(without_qe_tables)
    for qe_calc, full, minimal in zip(qe, with_qe_tables, without_qe_tables):
        assert qe_calc.calc_id == full.calc_id == minimal.calc_id
        assert qe_calc.structure_text == full.structure_text == minimal.structure_text
        assert full.record.fingerprint == minimal.record.fingerprint != qe_calc.record.fingerprint


def test_legacy_qe_record_and_manifest_remain_usable():
    qe = make_record(attempts=(full_attempt(),))
    old = qe.to_dict()
    old['schema_version'] = 6
    del old['attempts'][0]['steps'], old['attempts'][0]['fallback']
    restored = Record.from_dict(old)
    assert restored == qe and can_reuse(restored, qe.fingerprint)
    manifest = Manifest('group', 'slurm', 'pw.x', 3600, 60,
                        (Launch.initial(qe.system, qe.calc_id),))
    old = manifest.to_dict()
    old['schema_version'] = 4
    del old['engine'], old['resources']
    assert Manifest.from_dict(old) == manifest


def group(run, step, launches, number=1):
    manifest = Manifest(f'{SYSTEM}.{step}.{number}', 'slurm', COMMAND, 3600, 60,
                        tuple(launches), engine=ENGINE, resources={'max_active': 3, 'max_atoms': 1200})
    return write_job(run, manifest, run / 'jobscript.sh') / 'manifest.json'


def calc_path(run, calc_id):
    return layout.calc_dir(run, SYSTEM, calc_id)


def record(run, calc_id):
    return read_record(layout.system_dir(run, SYSTEM), calc_id)


def executor(monkeypatch, *, stop_after=None, error=None, version=MODEL['version']):
    launches = []

    def fake_run(command, *, shell, cwd, executable):
        assert shell and executable == '/bin/bash'
        python, script, batch_file, *_ = shlex.split(command)
        assert python == COMMAND and Path(script).name == 'torchsim_run.py'
        spec = json.loads((cwd / batch_file).read_text(encoding='utf-8'))
        jobs = [Path(path) for path in spec['jobs']]
        launches.append((cwd, spec, jobs))
        assert len({json.loads(job.read_text())['max_seconds'] for job in jobs}) == 1
        for job_path in jobs[:stop_after]:
            assert (job_path.parent / 'claim').is_file()
            if error is None:
                result = ase_run.run_job(job_path, calculator=EMT(),
                                         device={'torch': 'test', 'device': 'cpu'})
                result['observed']['versions']['mace-torch'] = version
                result['observed'].update(enable_cueq=True, cueq_method='uniform_1d')
            else:
                result = {'ok': False, 'error': error}
            ase_run.write_result(job_path.parent / 'result.json', result)
        return SimpleNamespace(returncode=137 if stop_after is not None else 0)

    monkeypatch.setattr(batch, 'subprocess', SimpleNamespace(run=fake_run))
    return launches


def initial_launches(calc_ids):
    return [Launch.initial(SYSTEM, calc_id) for calc_id in calc_ids]


def reconcile(run, state, active):
    jobs = {'77': registry_job(state, active)}
    scheduler = JobScheduler('slurm')
    scheduler.get_restart_count = lambda job_id: 0
    return Reconciler(run, Registry(scheduler, jobs), 60)


def worker(manifest, job='77'):
    return Worker(manifest, environ={'SLURM_JOB_ID': job})


def test_submission_uses_the_mlip_engine_and_resources_from_toml(run, fake_slurm):
    use_mlip(run)
    edit_config(run, 'run_command = "mpirun -np 32 pw.x -nk 4"', f'run_command = "{COMMAND}"')
    config = run / 'config.toml'
    config.write_text(config.read_text(encoding='utf-8') +
                      f'\n[execution.engines.{ENGINE}]\nmax_active = 6\nmax_atoms = 800\n',
                      encoding='utf-8')
    orchestrator = build_orchestrator(run, groups=2)
    orchestrator.run_pass()
    manifests = list((run / 'jobs').glob('*/manifest.json'))
    assert manifests and fake_slurm.states
    for path in manifests:
        value, run_dir = read_manifest(path)
        assert run_dir == run and value.engine == ENGINE and value.run_command == COMMAND
        assert value.resources == {'max_active': 6, 'max_atoms': 800}


@pytest.mark.parametrize('with_d3', [False, True], ids=['legacy-record', 'd3-record'])
def test_worker_uses_the_prepared_record_to_select_dispersion(run, monkeypatch, with_d3):
    use_mlip(run)
    config = run / 'config.toml'
    plain = config.read_text(encoding='utf-8')
    if with_d3:
        config.write_text(plain + '\n[mlip.dispersion]\nparameters = "/models/tables.pt"\n',
                          encoding='utf-8')
    launches = executor(monkeypatch)
    calc_id = StaticPesStep().prepare(run, SYSTEM)[0]
    model = record(run, calc_id).energy_model
    if with_d3:
        assert model['dispersion']['parameters'] == '/models/tables.pt'
    else:
        assert 'dispersion' not in model
    manifest = group(run, 'pes_scf', initial_launches([calc_id]))
    config.write_text(plain + '\n[mlip.dispersion]\nparameters = "/models/current-tables.pt"\n',
                      encoding='utf-8')
    assert worker(manifest).run() == [(SYSTEM, calc_id, 'ran')]
    assert len(launches) == 1
    _, payload, _ = launches[0]
    assert payload['model']['kwargs']['enable_cueq'] is True
    assert model['kwargs']['enable_cueq'] is True and model['cueq_method'] == 'uniform_1d'
    assert payload['dispersion'] == model.get('dispersion')
    assert record(run, calc_id).is_complete


def test_legacy_batch_cannot_run_with_a_different_accelerator(run, monkeypatch):
    use_mlip(run)
    calc_id, *_ = StaticPesStep().prepare(run, SYSTEM)
    item = record(run, calc_id)
    previous = dict(item.energy_model)
    del previous['cueq_method']
    write_record(layout.system_dir(run, SYSTEM), dataclasses.replace(item, energy_model=previous))
    launches = executor(monkeypatch)
    manifest = group(run, 'pes_scf', initial_launches([calc_id]))
    assert worker(manifest).run() == [(SYSTEM, calc_id, 'error')]
    assert not launches and not (calc_path(run, calc_id) / 'claim').exists()
    assert not record(run, calc_id).attempts


def test_reconciliation_requires_the_convolution_in_the_record(run, monkeypatch):
    use_mlip(run)
    calc_id, *_ = StaticPesStep().prepare(run, SYSTEM)
    executor(monkeypatch)
    worker(group(run, 'pes_scf', initial_launches([calc_id]))).run()
    item = record(run, calc_id)
    assert item.observed['enable_cueq'] is True
    directory = calc_path(run, calc_id)
    result = json.loads((directory / 'result.json').read_text())
    del result['observed']['cueq_method']
    ase_run.write_result(directory / 'result.json', result)
    parsed, _ = parse_mlip_calculation(directory, item.energy_model)
    assert parsed.parsing == 'failed' and 'cuEquivariance' in parsed.reason
    previous = dict(item.energy_model)
    del previous['cueq_method']
    del result['observed']['enable_cueq']
    ase_run.write_result(directory / 'result.json', result)
    assert parse_mlip_calculation(directory, previous)[0].parsing == 'ok'


def test_mlip_chain_and_report(run, monkeypatch):
    from hpc.interface_check import make_report

    use_mlip(run)
    edit_config(run, 'pes = "pes"', 'pes = "pes_scf"')
    launches = executor(monkeypatch)
    first_static = None
    for index, step in enumerate((RelaxedPesStep(), StaticPesStep(), AdhesionStep(), PpesStep()), 1):
        calc_ids = step.prepare(run, SYSTEM)
        manifest = group(run, step.name, initial_launches(calc_ids))
        assert [outcome for _, _, outcome in worker(manifest, str(100 + index)).run()] == [
            'ran'] * len(calc_ids)
        assert len(launches) == index
        _, spec, jobs = launches[-1]
        assert (spec['max_active'], spec['max_atoms']) == (3, 1200)
        assert jobs == [calc_path(run, calc_id) / 'job.json' for calc_id in calc_ids]
        for calc_id in calc_ids:
            item = record(run, calc_id)
            assert item.is_complete and item.status.scf == 'n/a' and len(item.attempts) == 1
            assert item.engine.version == MODEL['version'] and can_reuse(item, item.fingerprint)
        step.analyse(run, SYSTEM, calc_ids)
        assert step.done(run, SYSTEM)
        if step.name == 'pes_scf':
            first_static = calc_ids[0]

    document = read_system(layout.system_dir(run, SYSTEM))
    for step, source_step in ((AdhesionStep(), 'pes_scf'), (PpesStep(), 'adhesion')):
        provenance = step.provenance(run, SYSTEM)
        assert provenance.upstream
        for source in provenance.upstream.values():
            origin = record(run, source['calc_id'])
            assert source == {'step': source_step, 'calc_id': origin.calc_id,
                              'engine': {'name': ENGINE, 'program': origin.engine.program},
                              'energy_model': fingerprint(origin.energy_model)}
            assert source in [entry for row in document.to_dict()['provenance']
                              for entry in row['upstream'].values()]

    findings = make_report(run).findings.items
    assert not [(subject, detail) for verdict, subject, detail in findings if verdict == 'PROBLEM']
    assert {subject for verdict, subject, _ in findings if verdict == 'not observed'} >= {
        'spin', 'magnetization'}
    result_path = calc_path(run, first_static) / 'result.json'
    result = json.loads(result_path.read_text(encoding='utf-8'))
    result['energy'] += 1.0
    ase_run.write_result(result_path, result)
    assert any(verdict == 'PROBLEM' and subject == 'pes_scf'
               for verdict, subject, _ in make_report(run).findings.items)


def test_worker_excludes_owned_calculation_and_rejects_a_mixed_group(run, monkeypatch):
    use_mlip(run)
    first, owned, wrong, *_ = StaticPesStep().prepare(run, SYSTEM)
    claim = calc_path(run, owned) / 'claim'
    claim.write_text('other worker', encoding='utf-8')
    other_engine = dataclasses.replace(record(run, wrong), engine=Engine('qe', 'pw.x'))
    write_record(layout.system_dir(run, SYSTEM), other_engine)
    launches = executor(monkeypatch)
    manifest = group(run, 'pes_scf', initial_launches([first, owned, wrong]))
    assert [outcome for _, _, outcome in worker(manifest).run()] == ['ran', 'taken', 'error']
    assert len(launches) == 1 and launches[0][2] == [calc_path(run, first) / 'job.json']
    assert claim.read_text(encoding='utf-8') == 'other worker'
    assert not (calc_path(run, wrong) / 'claim').exists()
    assert not record(run, wrong).attempts and not record(run, owned).attempts


def test_energies_from_different_mlip_models_or_engines_are_incompatible():
    qe = make_record()
    model = {'backend': 'torchsim', 'type': MODEL['type'], 'path': MODEL['path'],
             'kwargs': MODEL['kwargs'], 'version': MODEL['version']}
    mlip = dataclasses.replace(qe, engine=Engine(ENGINE, 'torchsim_run.py', MODEL['version']),
                               status=Status('ended', 'n/a', 'n/a', 'ok'), energy_model=model,
                               observed={'version': MODEL['version']})
    check_energy_model([mlip, mlip])
    accelerated = dict(model, cueq_method='uniform_1d', kwargs=dict(model['kwargs'], enable_cueq=True))
    for other in (qe, dataclasses.replace(mlip, energy_model=accelerated),
                  dataclasses.replace(mlip, energy_model=dict(model, path='/models/other.model')),
                  dataclasses.replace(mlip, energy_model=dict(model, kwargs={'default_dtype': 'float32'}))):
        with pytest.raises(StoreError, match='energy model'):
            check_energy_model([mlip, other])


def test_partial_results_are_reconciled_after_job_ends(run, monkeypatch):
    use_mlip(run)
    done, stopped, *_ = StaticPesStep().prepare(run, SYSTEM)
    ids = [(SYSTEM, calc_id) for calc_id in (done, stopped)]
    manifest = group(run, 'pes_scf', initial_launches([done, stopped]))
    executor(monkeypatch, stop_after=1)

    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(batch, 'finish_attempt', interrupt)
        with pytest.raises(KeyboardInterrupt):
            worker(manifest).run()
    for scheduler_state, active in [('RUNNING', True), (None, None)]:
        states = reconcile(run, scheduler_state, active).reconcile(ids)
        assert [state.state for state in states] == [
            'running' if active else 'uncertain'] * len(ids)
        assert all(record(run, calc_id).status.process == 'running' for _, calc_id in ids)
    states = reconcile(run, 'TIMEOUT', False).reconcile(ids)
    assert [state.state for state in states] == ['completed', 'unchanged']
    assert record(run, done).is_complete and record(run, stopped).status.process == 'killed'
    assert decide(run, states[0], SETUP).action == 'done'
    retry = decide(run, states[1], SETUP)
    assert retry.action == 'launch' and retry.doublings == 1 and retry.launch.n == 2


def test_relaxation_retries_keep_checkpoint_constraints_and_stop_after_two(run, monkeypatch):
    use_mlip(run, maxsteps=1)
    calc_id, *_ = RelaxedPesStep().prepare(run, SYSTEM)
    path = calc_path(run, calc_id)
    initial = (path / 'structure_in.extxyz').read_text(encoding='utf-8')
    launch, = initial_launches([calc_id])
    executor(monkeypatch)
    for number in range(1, 4):
        manifest = group(run, 'pes', [launch], number)
        worker(manifest).run()
        attempt = record(run, calc_id).attempts[-1]
        assert attempt.n == number and attempt.stop_reason == 'max_steps'
        assert attempt.steps['total'] == sum(attempt.steps[key] for key in ('BFGSLineSearch', 'FIRE2'))
        assert attempt.fallback == 'max_steps'
        if number > 1:
            start = read_extxyz_text((path / 'structure_start.extxyz').read_text())
            old = read_extxyz_text((path / 'attempts' / str(number - 1) /
                                    'structure_last.extxyz').read_text())
            np.testing.assert_allclose(start.cart_coords, old.cart_coords, atol=1e-7, rtol=0)
            np.testing.assert_array_equal(start.site_properties['if_pos'],
                                          read_extxyz_text(initial).site_properties['if_pos'])
        state = reconcile(run, 'COMPLETED', False).calculation(SYSTEM, calc_id)
        decision = decide(run, state, SETUP)
        assert decision.action == ('launch' if number < 3 else 'manual')
        if number < 3:
            assert decision.launch.restart and decision.doublings == 0
            assert archive_attempt(run, SYSTEM, calc_id) == number
            if number > 1:
                assert (path / 'attempts' / str(number) / 'structure_start.extxyz').is_file()
            launch = decision.launch
    assert (path / 'structure_in.extxyz').read_text(encoding='utf-8') == initial


@pytest.mark.parametrize('version', [None, '0.3.16'])
def test_results_with_missing_or_different_observed_version_are_not_reused(run, monkeypatch, version):
    use_mlip(run)
    calc_id, *_ = StaticPesStep().prepare(run, SYSTEM)
    executor(monkeypatch, version=version)
    worker(group(run, 'pes_scf', initial_launches([calc_id]))).run()
    item = record(run, calc_id)
    assert item.status.parsing == 'ok'
    assert not can_reuse(item, item.fingerprint)
    with pytest.raises(StoreError, match='version'):
        check_energy_model([item])


def test_failed_executor_requires_manual_action(run, monkeypatch):
    use_mlip(run)
    calc_id, *_ = StaticPesStep().prepare(run, SYSTEM)
    executor(monkeypatch, error='test CUDA failure')
    worker(group(run, 'pes_scf', initial_launches([calc_id]))).run()
    item = record(run, calc_id)
    assert item.attempts[-1].exit_code == 0 and item.status.process == 'crashed'
    state = reconcile(run, 'COMPLETED', False).calculation(SYSTEM, calc_id)
    assert state.state == 'manual' and 'test CUDA failure' in state.reason


def test_command_not_found_requires_manual_action(run, monkeypatch):
    use_mlip(run)
    calc_id, *_ = StaticPesStep().prepare(run, SYSTEM)
    manifest = group(run, 'pes_scf', initial_launches([calc_id]))
    monkeypatch.setattr(batch, 'subprocess', SimpleNamespace(
        run=lambda *args, **kwargs: SimpleNamespace(returncode=127)))
    worker(manifest).run()
    assert record(run, calc_id).attempts[-1].exit_code == 127
    state = reconcile(run, 'COMPLETED', False).calculation(SYSTEM, calc_id)
    assert state.state == 'manual', state.reason
    assert decide(run, state, SETUP).action == 'manual'


def test_interrupted_attempt_recovers_even_before_job_json_exists(run, monkeypatch):
    use_mlip(run)
    calc_id, *_ = StaticPesStep().prepare(run, SYSTEM)
    manifest = group(run, 'pes_scf', initial_launches([calc_id]))
    path = calc_path(run, calc_id) / 'job.json'
    write_text = Path.write_text

    def interrupt(target, *args, **kwargs):
        if target == path:
            raise KeyboardInterrupt
        return write_text(target, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, 'write_text', interrupt)
        with pytest.raises(KeyboardInterrupt):
            worker(manifest).run()
    assert not path.exists() and record(run, calc_id).status.process == 'running'
    state = reconcile(run, 'TIMEOUT', False).calculation(SYSTEM, calc_id)
    assert state.state == 'unchanged', state.reason
    assert record(run, calc_id).status.process == 'killed'
    assert decide(run, state, SETUP).action == 'launch'
