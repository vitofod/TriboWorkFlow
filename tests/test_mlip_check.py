# Author: Vito Foderà
# Created: 2026-12-10

"""Exercise the two comparison paths of the HPC check with synthetic files."""

import copy
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

import pwo_helpers
from hpc import mlip_benchmark
from hpc import mlip_check as check
from mlip_ase_helpers import CUEQ_VERSIONS, FAKE_DEVICE, mace_network
from test_interface_check import tree
from test_mlip_workflow import SYSTEM, matched_run, use_mlip  # noqa: F401
from triboworkflow.core.structures import extxyz_text, read_structure
from triboworkflow.engines.mlip import ase_run
from triboworkflow.workflows.interface.pes import RelaxedPesStep, StaticPesStep

MODEL_SHA256 = 'a' * 64
D3_SHA256 = 'b' * 64


def dump(path, values):
    path.write_text(json.dumps(values), encoding='utf-8')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


@pytest.fixture(scope='module')
def prepared_run(matched_run, tmp_path_factory):
    run = tmp_path_factory.mktemp('mlip-check') / 'run'
    shutil.copytree(matched_run, run)
    use_mlip(run)
    StaticPesStep().prepare(run, SYSTEM)
    RelaxedPesStep().prepare(run, SYSTEM)
    return run


@pytest.fixture
def prepared_check(prepared_run, tmp_path):
    out = tmp_path / 'check'
    assert check.main(['prepare', str(prepared_run), str(out), '--copies', '2',
                       '--fallback-maxsteps', '3', '--oom-repeat', '2', '--oom-copies', '3']) == 0
    return out, read(out / 'mlip_check.json')


def test_prepare_uses_identical_inputs_and_one_variable_per_case(prepared_run, tmp_path):
    before = tree(prepared_run)
    out = tmp_path / 'check'
    args = ['prepare', str(prepared_run), str(out), '--copies', '2', '--fallback-maxsteps', '3',
            '--oom-repeat', '2', '--oom-copies', '3']
    assert check.main(args) == 0
    assert tree(prepared_run) == before
    plan = read(out / 'mlip_check.json')
    cases = plan['cases']
    assert cases['sp_ase'] == cases['sp_batch'] == cases['sp_sequence']
    assert cases['relax_batch'] == cases['relax_sequence']
    first = cases['sp_ase'][0]
    source = prepared_run / 'systems' / SYSTEM / 'pes_scf' / first.rsplit('__', 1)[0]
    for case in ('sp_ase', 'sp_batch', 'sp_sequence'):
        assert (out / case / first / 'structure_in.extxyz').read_bytes() == (
            source / 'structure_in.extxyz').read_bytes()
    ase = read(out / 'sp_ase' / first / 'job.json')
    assert ase['calculation'] == 'scf' and ase['model']['factory'].endswith(':MACECalculator')
    batch = read(out / 'sp_batch' / 'batch.json')
    sequential = read(out / 'sp_sequence' / 'batch.json')
    assert ase['model_path'] == batch['model']['kwargs']['model']
    assert ase['model']['kwargs']['enable_cueq'] is batch['model']['kwargs']['enable_cueq'] is True
    assert ase['model']['kwargs']['default_dtype'] == batch['model']['kwargs']['dtype'] == 'float64'
    assert batch['max_active'] is None and sequential['max_active'] == 1
    for launch, case in ((batch, 'sp_batch'), (sequential, 'sp_sequence')):
        assert launch['jobs'] == [str(out / case / name / 'job.json') for name in cases[case]]
    fallback = plan['fallback']['name']
    for case in ['relax_batch', 'relax_sequence']:
        job = read(out / case / fallback / 'job.json')
        assert job['calculation'] == 'relax' and job['maxsteps'] == 3
    original = read_structure(source / 'structure_in.extxyz')
    repeated = read_structure(out / 'oom' / cases['oom'][0] / 'structure_in.extxyz')
    assert len(cases['oom']) == 3
    assert len(repeated) == 4 * len(original) and plan['oom']['atoms'] == 3 * len(repeated)
    np.testing.assert_allclose(repeated.lattice.matrix,
                               np.diag([2, 2, 1]) @ original.lattice.matrix)
    assert 'nvidia-smi' in (out / 'run.sh').read_text(encoding='utf-8')
    before = tree(out)
    assert check.main(args) == 1
    assert tree(out) == before


@pytest.fixture
def prepared_d3_run(prepared_run, tmp_path):
    run = tmp_path / 'run'
    shutil.copytree(prepared_run, run)
    config = run / 'config.toml'
    config.write_text(config.read_text(encoding='utf-8') +
                      '\n[mlip.dispersion]\nparameters = "/models/tables.pt"\n', encoding='utf-8')
    return run


def test_prepare_adds_d3_to_the_same_single_points_only(prepared_d3_run, tmp_path):
    out = tmp_path / 'check'
    assert check.main(['prepare', str(prepared_d3_run), str(out),
                       '--oom-repeat', '2', '--oom-copies', '2']) == 0
    plan = read(out / 'mlip_check.json')
    assert plan['mlip']['dispersion'] == '/models/tables.pt'
    for d3_case, plain_case, max_active in (
            ('d3_batch', 'sp_batch', None), ('d3_sequence', 'sp_sequence', 1)):
        batch = read(out / d3_case / 'batch.json')
        plain = read(out / plain_case / 'batch.json')
        assert batch['max_active'] == plain['max_active'] == max_active
        assert batch['model'] == plain['model']
        assert batch['dispersion']['parameters'] == '/models/tables.pt'
        assert plan['cases'][d3_case] == plan['cases'][plain_case]
        for name in plan['cases'][d3_case]:
            assert (out / d3_case / name / 'structure_in.extxyz').read_bytes() == (
                out / plain_case / name / 'structure_in.extxyz').read_bytes()
    for case in ('sp_batch', 'sp_sequence', 'relax_batch', 'relax_sequence', 'oom'):
        assert read(out / case / 'batch.json')['dispersion'] is None


@pytest.fixture
def observed_check(prepared_check):
    out, plan = prepared_check
    for case, names in plan['cases'].items():
        (out / case / 'wall.txt').write_text('2.0 6.0\n', encoding='utf-8')
        for name in names:
            folder = out / case / name
            structure = read_structure(folder / 'structure_in.extxyz')
            relaxation = case in ('relax_batch', 'relax_sequence')
            fallback = name == plan['fallback']['name']
            versions = dict(python='3.12.13', ase='3.26.0', torch='2.5.0')
            versions['mace-torch'] = plan['mlip']['version']
            versions.update(CUEQ_VERSIONS)
            observed = {'versions': versions, 'device': 'cuda:0 synthetic', 'enable_cueq': True,
                        'cueq_method': 'uniform_1d', 'dtype': 'torch.float64',
                        'model_path': plan['mlip']['path'], 'model_sha256': MODEL_SHA256,
                        'heads': ['pbe'], 'head': 'pbe'}
            if case != 'sp_ase':
                versions.update({'torch-sim-atomistic': '0.7.0', 'atombatch': '0.2.3'})
            dump(folder / 'result.json', {
                'ok': True, 'calculation': 'relax' if relaxation else 'scf', 'energy': 0.0,
                'forces': np.zeros((len(structure), 3)).tolist(), 'stress': np.zeros((3, 3)).tolist(),
                'positions': structure.cart_coords.tolist(), 'elapsed': 1.0, 'observed': observed,
                'geometry': 'converged' if relaxation else 'n/a', 'stop_reason': 'completed',
                'steps': {'BFGSLineSearch': 3, 'FIRE2': 2 if fallback else 0,
                          'total': 5 if fallback else 3} if relaxation else None,
                'fallback': 'max_steps' if fallback else None,
            })
    (out / 'gpu_usage.csv').write_text(
        'timestamp, index, name, utilization.gpu [%], memory.used [MiB], memory.total [MiB]\n'
        '2026/12/10 10:00:00.0, 0, Synthetic GPU, 75 %, 2500 MiB, 40960 MiB\n', encoding='utf-8')
    (out / 'oom' / 'run.log').write_text(
        'out of GPU memory on 3 structures, 30 atoms: two halves; max_atoms = 15\n', encoding='utf-8')
    return out, plan


def first_result(out, plan, case):
    return out / case / plan['cases'][case][0] / 'result.json'


def test_new_report_rejects_missing_kernel_evidence_but_can_read_old_checks(observed_check):
    out, plan = observed_check
    path = first_result(out, plan, 'sp_ase')
    original = read(path)
    for key in ('enable_cueq', 'cueq_method', 'cuequivariance-ops-torch-cu12'):
        result = copy.deepcopy(original)
        obs = result['observed']
        del (obs if key in obs else obs['versions'])[key]
        dump(path, result)
        assert check.outcome(check.make_report(out).findings)[0] == 'FAIL'
    del plan['cueq_method']
    dump(out / 'mlip_check.json', plan)
    assert check.outcome(check.make_report(out).findings)[0] == 'PASS'


def test_benchmark_prepares_paired_inputs_and_validates_actual_results(
        prepared_d3_run, tmp_path, monkeypatch, capsys):
    """Run all six cases against synthetic calculators, including the timing loop."""
    out = tmp_path / 'benchmark'
    original = tree(prepared_d3_run)
    assert check.main(['benchmark', str(prepared_d3_run), str(out), '--repeats', '3',
                       '--batch-size', '32']) == 0
    assert tree(prepared_d3_run) == original
    plan = read(out / 'mlip_check.json')
    assert set(plan['cases']) == {f'{b}_{m}' for b in ('ase', 'torchsim', 'large')
                                  for m in ('e3nn', 'cueq')}
    assert len(plan['cases']['large_cueq']) == 32
    assert plan['cases']['ase_cueq'] == plan['cases']['torchsim_cueq']
    assert 'dispersion' not in plan['mlip']
    for backend in ('ase', 'torchsim', 'large'):
        reference = plan['calls'][f'{backend}_e3nn']
        current = plan['calls'][f'{backend}_cueq']
        assert reference['kwargs']['enable_cueq'] is False
        assert current == dict(reference, kwargs=dict(reference['kwargs'], enable_cueq=True))
    subprocess.run(['bash', '-n', str(out / 'run.sh')], check=True)
    checkpoint = tmp_path / 'mace.model'
    checkpoint.write_bytes(b'fake checkpoint')
    evaluated, synchronized = [], []

    class TensorProduct:
        pass

    class Backend:
        def __init__(self, loaded):
            self.loaded = loaded

        def evaluate(self, structures, properties):
            assert properties == ('energy', 'forces', 'stress')
            evaluated.append((self.loaded._enable_cueq, len(structures)))
            return [dict(energy=0., forces=np.zeros((len(atoms), 3)), stress=np.zeros(6))
                    for atoms in structures]

    def load(call):
        enabled = call['kwargs']['enable_cueq']
        network = mace_network()
        if not enabled:
            network.interactions = [SimpleNamespace(conv_tp=TensorProduct())]
        model = SimpleNamespace(_enable_cueq=enabled, _enable_oeq=False)
        if call['factory'].endswith(':MACECalculator'):
            model.models, model.available_heads = [network], ['default']
        else:
            model.model = network
        return model

    runner = dict(ase_run=ase_run, load_model=load, model_heads=lambda m: m.model.heads,
                  BATCH_PACKAGES=('torch-sim-atomistic', 'atombatch'))
    versions = {'mace-torch': '0.3.17', 'atombatch': '0.2.3', 'torch-sim-atomistic': '0.7.0'}
    monkeypatch.setattr(mlip_benchmark.runpy, 'run_path', lambda path: runner)
    monkeypatch.setattr(ase_run, 'check_cuda', lambda: FAKE_DEVICE)
    monkeypatch.setattr(ase_run, 'cueq_versions', lambda: dict(CUEQ_VERSIONS))
    monkeypatch.setattr(ase_run, 'version_of', versions.get)
    monkeypatch.setattr(ase_run, 'load_calculator', load)
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(
        cuda=SimpleNamespace(synchronize=lambda: synchronized.append(1))))
    monkeypatch.setitem(sys.modules, 'e3nn', SimpleNamespace(
        o3=SimpleNamespace(TensorProduct=TensorProduct)))
    monkeypatch.setitem(sys.modules, 'atombatch', SimpleNamespace(
        SequentialBackend=Backend, TorchSimBackend=Backend))
    for case, call in plan['calls'].items():
        call['kwargs']['model_path' if case.startswith('ase_') else 'model'] = str(checkpoint)
    dump(out / 'mlip_check.json', plan)
    (out / 'gpu_usage.csv').write_text('time, 0, Test, 85, 2700, 64000\n')
    for case in plan['cases']:
        monkeypatch.chdir(out / case)
        mlip_benchmark.run('executor', case)
        (out / case / 'wall.txt').write_text('0 10 0\n')
    assert len(evaluated) == 6 * (2 + 3) and len(synchronized) == 6 * (1 + 3)
    assert evaluated.count((False, 32)) == evaluated.count((True, 32)) == 5
    assert check.main(['report', str(out)]) == 0
    assert capsys.readouterr().out.count('speedup x') == 3
    path = first_result(out, plan, 'large_cueq')
    baseline = read(path)
    for field, value in [('energy', 1.01e-6), ('stress', None), ('input_sha256', 'wrong'),
                         ('forces', [[0.] * 3]), ('batch_seconds', [0., 0., 0.])]:
        dump(path, dict(baseline, **{field: value}))
        assert check.main(['report', str(out)]) == 1
    dump(path, dict(baseline, energy=1e-6))
    assert check.main(['report', str(out)]) == 0
    (out / 'large_e3nn' / 'wall.txt').unlink()
    assert check.main(['report', str(out)]) == 2


@pytest.fixture
def observed_d3_check(observed_check):
    out, plan = observed_check
    plan['mlip']['dispersion'] = '/models/tables.pt'
    for plain, corrected in [('sp_batch', 'd3_batch'), ('sp_sequence', 'd3_sequence')]:
        shutil.copytree(out / plain, out / corrected)
        plan['cases'][corrected] = list(plan['cases'][plain])
        for index, name in enumerate(plan['cases'][corrected]):
            path = out / corrected / name / 'result.json'
            result = read(path)
            result['energy'] -= 0.2 + 0.01 * index
            result['observed']['dispersion_sha256'] = D3_SHA256
            dump(path, result)
    dump(out / 'mlip_check.json', plan)
    return out, plan


@pytest.mark.parametrize(('quantity', 'limit'), [('energy', 1e-4), ('forces', 1e-4),
                                                  ('stress', 1e-6)])
def test_d3_batch_sequence_tolerances(observed_d3_check, quantity, limit):
    out, plan = observed_d3_check
    path = first_result(out, plan, 'd3_sequence')
    original = read(path)
    for factor, expected in [(0.5, 'ok'), (2.0, 'PROBLEM')]:
        result = copy.deepcopy(original)
        if quantity == 'energy':
            result[quantity] += factor * limit
        else:
            result[quantity][0][0] += factor * limit
        dump(path, result)
        rep = check.make_report(out)
        assert [verdict for verdict, subject, _ in rep.findings.items
                if subject == 'd3 batch/sequence'] == [expected]
        assert check.outcome(rep.findings)[0] == ('PASS' if expected == 'ok' else 'FAIL')


@pytest.mark.parametrize(('case', 'key', 'value', 'subject'), [
    ('sp_ase', 'model_sha256', 'c' * 64, 'environment'),
    ('sp_ase', 'head', 'r2scan', 'environment'),
    ('d3_sequence', 'dispersion_sha256', 'c' * 64, 'environment'),
    ('d3_batch', 'dispersion_sha256', None, 'd3'),
    ('sp_batch', 'dispersion_sha256', D3_SHA256, 'd3'),
    ('d3_batch', 'energy', 0.01, 'd3'),
    ('d3_batch', 'energy', float('nan'), 'd3'),
])
def test_d3_report_detects_inconsistent_results(observed_d3_check, case, key, value, subject):
    out, plan = observed_d3_check
    path = first_result(out, plan, case)
    result = read(path)
    if key == 'energy':
        result[key] = value
    elif value is None:
        del result['observed'][key]
    else:
        result['observed'][key] = value
    dump(path, result)
    rep = check.make_report(out)
    assert any(v == 'PROBLEM' and s == subject for v, s, _ in rep.findings.items)
    assert check.outcome(rep.findings)[0] == 'FAIL'


def test_report_requires_the_d3_cases_to_have_run(observed_d3_check):
    out, plan = observed_d3_check
    for case in ('d3_batch', 'd3_sequence'):
        (out / case / 'wall.txt').unlink()
        for name in plan['cases'][case]:
            (out / case / name / 'result.json').unlink()
    assert check.outcome(check.make_report(out).findings)[1] == 2


def test_report_rejects_an_observed_head_different_from_the_requested_head(observed_check):
    out, plan = observed_check
    plan['mlip']['kwargs']['head'] = 'r2scan'
    dump(out / 'mlip_check.json', plan)
    rep = check.make_report(out)
    assert any(v == 'PROBLEM' and s == 'environment' and 'head' in detail
               for v, s, detail in rep.findings.items)
    assert check.outcome(rep.findings)[1] == 1


def test_report_preserves_the_head_mismatch_if_another_observation_is_missing(observed_check):
    out, plan = observed_check
    plan['mlip']['kwargs']['head'] = 'pbe'
    dump(out / 'mlip_check.json', plan)
    wrong = first_result(out, plan, 'sp_ase')
    missing = first_result(out, plan, 'sp_sequence')
    result = read(wrong)
    result['observed']['head'] = 'r2scan'
    dump(wrong, result)
    result = read(missing)
    del result['observed']['head']
    dump(missing, result)

    rep = check.make_report(out)
    assert any(v == 'PROBLEM' and s == 'environment' and 'r2scan' in detail
               for v, s, detail in rep.findings.items)
    assert check.outcome(rep.findings)[1] == 1


def test_run_sh_puts_the_earlier_attempt_aside_and_writes_the_exit_status(prepared_check, tmp_path):
    out, plan = prepared_check
    fake = tmp_path / 'python'
    fake.write_text('#!/bin/bash\n[ -n "${FAKE_FAIL:-}" ] && exit 3\n'
                    'for d in */; do [ "$d" = previous/ ] || echo "{}" > "$d/result.json"; done\n')
    fake.chmod(0o755)
    case, names = out / 'sp_batch', plan['cases']['sp_batch']

    def run_sh(**environment):
        subprocess.run(['bash', str(out / 'run.sh'), str(fake), 'sp_batch'], check=True,
                       capture_output=True, env={**os.environ, **environment})

    run_sh()
    assert (case / 'wall.txt').read_text().split()[2] == '0'
    assert all((case / name / 'result.json').is_file() for name in names)
    run_sh(FAKE_FAIL='1')
    assert (case / 'wall.txt').read_text().split()[2] == '3'
    # Nothing of the first attempt is left where the report reads: it is in previous/.
    assert not any((case / name / 'result.json').exists() for name in names)
    (earlier,) = (case / 'previous').iterdir()
    assert all((earlier / name / 'result.json').is_file() for name in names)
    assert (earlier / 'wall.txt').is_file()


@pytest.mark.parametrize('status, outcome', [('0', ('PASS', 0)), ('3', ('FAIL', 1))])
def test_report_fails_when_a_command_of_run_sh_ended_with_an_error(observed_check, status, outcome):
    out, _ = observed_check
    (out / 'sp_batch' / 'wall.txt').write_text(f'2.0 6.0 {status}\n', encoding='utf-8')
    rep = check.make_report(out)
    assert check.outcome(rep.findings) == outcome
    assert any(verdict == 'PROBLEM' and 'status 3' in detail
               for verdict, _, detail in rep.findings.items) == (status == '3')


def test_report_reads_the_evidence_without_changing_it(observed_check, capsys):
    out, _ = observed_check
    before = tree(out)
    assert check.main(['report', str(out)]) == 0
    report = capsys.readouterr().out
    assert 'Synthetic GPU: utilization up to 75 %' in report
    assert 'FIRE2 ran after BFGSLineSearch' in report
    assert '1 calls halved' in report
    assert 'sp TorchSim/ASE' in report and 'sp batch/sequence' in report
    assert tree(out) == before


@pytest.mark.parametrize(('quantity', 'limit'), [('energy', 1e-6), ('forces', 1e-5), ('stress', 1e-6)])
def test_single_point_limits_use_absolute_differences_in_ase_units(observed_check, quantity, limit):
    out, plan = observed_check
    path = first_result(out, plan, 'sp_batch')
    result = read(path)
    for value, expected in ((limit, 'ok'), (1.01 * limit, 'PROBLEM')):
        if quantity == 'energy':
            result[quantity] = value
        else:
            result[quantity][0][0] = value
        dump(path, result)
        findings = check.make_report(out).findings.items
        assert {verdict for verdict, subject, _ in findings
                if subject in {'sp TorchSim/ASE', 'sp batch/sequence'}} == {expected}


def test_report_detects_motion_of_a_fixed_component(observed_check):
    out, plan = observed_check
    path = first_result(out, plan, 'relax_batch')
    result = read(path)
    flags = read_structure(path.with_name('structure_in.extxyz')).site_properties['if_pos']
    atom, axis = np.argwhere(np.asarray(flags) == 0)[0]
    result['positions'][atom][axis] += 2e-6
    dump(path, result)
    assert any(verdict == 'PROBLEM' and subject == 'relax' and 'fixed components moved' in text
               for verdict, subject, text in check.make_report(out).findings.items)


@pytest.mark.parametrize(('quantity', 'limit'), [('energy', 1e-4), ('positions', 1e-3)])
def test_relaxation_limits_and_step_counts(observed_check, quantity, limit):
    out, plan = observed_check
    path = first_result(out, plan, 'relax_batch')
    result = read(path)
    result['steps']['BFGSLineSearch'] += 1
    result['steps']['total'] += 1
    flags = read_structure(path.with_name('structure_in.extxyz')).site_properties['if_pos']
    atom, axis = np.argwhere(np.asarray(flags) == 1)[0]
    original = result['positions'][atom][axis]
    for difference, expected in ((0.99 * limit, 'ok'), (1.01 * limit, 'PROBLEM')):
        if quantity == 'energy':
            result['energy'] = difference
        else:
            result['positions'][atom][axis] = original + difference
        dump(path, result)
        findings = check.make_report(out).findings.items
        assert any(verdict == 'note' and subject == 'relax' and 'steps' in text
                   for verdict, subject, text in findings)
        assert [verdict for verdict, subject, text in findings
                if subject == 'relax' and 'max |dE|' in text] == [expected]


def test_report_rejects_wrong_observed_precision_for_the_float64_protocol(observed_check):
    out, plan = observed_check
    path = first_result(out, plan, 'sp_batch')
    result = read(path)
    result['observed']['dtype'] = 'torch.float32'
    dump(path, result)
    assert any(verdict == 'PROBLEM' and subject == 'environment' and 'dtype' in text
               for verdict, subject, text in check.make_report(out).findings.items)


def test_report_does_not_certify_an_unobserved_stress_difference(observed_check):
    out, plan = observed_check
    for name in plan['cases']['sp_batch']:
        path = out / 'sp_batch' / name / 'result.json'
        result = read(path)
        result['stress'] = None
        dump(path, result)
    assert not any(verdict == 'ok' and subject == 'sp TorchSim/ASE'
                   for verdict, subject, _ in check.make_report(out).findings.items)


def interface_document(symbol='Ni', zero_first_ppes=False):
    # The lower slab at z=-1 is stored in its periodic image at z=19.
    structure = Structure(Lattice.orthorhombic(4, 4, 20), [symbol, symbol],
                          [[0, 0, 19], [0, 0, 1]], coords_are_cartesian=True,
                          site_properties={'interface_region': ['bot_slab', 'top_slab']}).as_dict()
    shifts = np.array([-0.5, 0, 0.3, 0.8, 1.5, 2.5]) if zero_first_ppes else np.linspace(0, 3, 7)
    scaled = shifts / 0.5
    energies = -3.0 * (1 + scaled) * np.exp(-scaled)
    # Area of the 4 Å × 4 Å interface and the SI definition of an eV.
    to_jm2 = 1.602176634e-19 / (16 * 1e-20)
    curve = {'ppes_ev': np.column_stack((shifts, energies)).tolist(),
             'ppes_jm2': np.column_stack((shifts, energies * to_jm2)).tolist(),
             'uber': {'g': 3.0, 'l': 0.5}}
    labels = ['a', 'b', 'c']
    levels = [-200.0, -199.0, -198.0]
    return {'structure': {'init': {'interface': structure},
                          'opt': {'regular': {'interface_min': structure}}},
            'highsym': {'inter_all': {site: [[i, 0], [i, 2]] for i, site in enumerate(labels)}},
            'pes_scf': {'data': {site: {'output': {'energy': energy, 'forces': None}}
                                 for site, energy in zip(labels, levels)},
                        'energy': {'min_site': 'a', 'max_site': 'c',
                                   'grid': {'hs_unique_jm2': [[site, i, 0, energy * to_jm2]
                                                             for i, (site, energy) in
                                                             enumerate(zip(labels, levels))]}}},
            'adhesion': {'regular': {'min_site': {'adhesion_energy_jm2': -4.0},
                                     'max_site': {'adhesion_energy_jm2': -2.0}}},
            'ppes': {'regular': {'energy': {'min_site': curve}}},
            'shearstr': {'along_x': {'shear_strength_GPa': 5.0}}}


def write_run(root, engine, document, config=''):
    system = root / 'systems' / 'sample'
    system.mkdir(parents=True)
    (root / 'config.toml').write_text(f'[interface]\nengine = "{engine}"\n{config}',
                                      encoding='utf-8')
    dump(system / 'system.json', {'document': document})
    return str(root)


def compare_runs(tmp_path, qe, mlip, mlip_config=''):
    return check.main(['compare', write_run(tmp_path / 'qe', 'qe', qe),
                       write_run(tmp_path / 'mlip', 'mlip-torchsim', mlip, mlip_config)])


@pytest.mark.parametrize('bad_adhesion', [False, True])
def test_compare_verdict_depends_on_energy_differences_and_ignores_force_residuals(
        tmp_path, capsys, bad_adhesion):
    qe = interface_document()
    mlip = copy.deepcopy(qe)
    mlip['highsym']['inter_all']['a'].reverse()
    for item in mlip['pes_scf']['data'].values():
        item['output']['energy'] -= 100
        item['output']['forces'] = [[0.0, 0.0, 10.0]] * 2
    for row in mlip['pes_scf']['energy']['grid']['hs_unique_jm2']:
        row[3] -= 100.0
    if bad_adhesion:
        mlip['adhesion']['regular']['min_site']['adhesion_energy_jm2'] = -5.0
    assert compare_runs(tmp_path, qe, mlip) == 0
    lines = capsys.readouterr().out.splitlines()
    adhesion = next(line for line in lines if line.lstrip().startswith('adhesion regular min_site'))
    assert adhesion.split()[-1] == ('no' if bad_adhesion else 'yes')
    result = lines[-1]
    if bad_adhesion:
        assert result.endswith('no, outside: adhesion regular min_site (J/m^2)')
    else:
        assert result.endswith(': yes')


def test_compare_fits_a_ppes_written_without_the_fit(tmp_path, capsys):
    # fit = "none" in the settings of a run: the entry has the energies and no 'uber'.
    qe = interface_document()
    mlip = copy.deepcopy(qe)
    del mlip['ppes']['regular']['energy']['min_site']['uber']
    assert check.ppes_minimum(mlip, 'regular', 'min_site') == pytest.approx(
        check.ppes_minimum(qe, 'regular', 'min_site'), rel=1e-4)
    assert compare_runs(tmp_path, qe, mlip) == 0
    out = capsys.readouterr().out
    assert out.splitlines()[-1].endswith(': yes')


def test_compare_does_not_certify_a_ppes_without_its_energies(tmp_path, capsys):
    qe = interface_document()
    mlip = copy.deepcopy(qe)
    del mlip['ppes']['regular']['energy']['min_site']['uber']
    del mlip['ppes']['regular']['energy']['min_site']['ppes_ev']
    assert compare_runs(tmp_path, qe, mlip) == 2
    assert 'incomplete, missing: ppes' in capsys.readouterr().out


def test_compare_does_not_certify_a_ppes_with_fewer_than_three_points_to_fit(tmp_path, capsys):
    # The UBER fit has three parameters: two points at a shift of zero or more cannot give it.
    qe = interface_document()
    mlip = copy.deepcopy(qe)
    mlip['ppes']['regular']['energy']['min_site']['ppes_ev'] = [[-0.5, -1.0], [0.0, -2.0],
                                                               [0.3, -1.5]]
    assert check.ppes_minimum(mlip, 'regular', 'min_site') is None
    assert compare_runs(tmp_path, qe, mlip) == 2
    assert 'incomplete, missing: ppes' in capsys.readouterr().out


def test_compare_does_not_certify_a_shear_string_that_stopped_at_nstepmax(tmp_path, capsys):
    # The entry of a string that stopped at nstepmax is written like a converged one: only its
    # tol, above the one the run asked (1e-8 unless written), tells.
    qe = interface_document()
    mlip = copy.deepcopy(qe)
    mlip['shearstr']['along_x'].update(nstep=99998, tol=3e-6)
    assert compare_runs(tmp_path, qe, mlip) == 2
    last = capsys.readouterr().out.splitlines()[-1]
    assert 'incomplete, missing: shear strength along_x (GPa), string not converged in MLIP' in last


def test_compare_reads_the_tol_that_the_run_asked_for_the_string(tmp_path, capsys):
    qe = interface_document()
    mlip = copy.deepcopy(qe)
    mlip['shearstr']['along_x'].update(nstep=99998, tol=3e-6)
    assert compare_runs(tmp_path, qe, mlip, '[interface.shear.mep]\ntol = 1e-5\n') == 0
    assert capsys.readouterr().out.splitlines()[-1].endswith(': yes')


def test_a_value_outside_its_tolerance_comes_before_a_string_that_did_not_converge(
        tmp_path, capsys):
    qe = interface_document()
    mlip = copy.deepcopy(qe)
    mlip['shearstr']['along_x'].update(nstep=99998, tol=3e-6)
    mlip['adhesion']['regular']['min_site']['adhesion_energy_jm2'] = -5.0
    assert compare_runs(tmp_path, qe, mlip) == 0
    last = capsys.readouterr().out.splitlines()[-1]
    assert 'no, outside: adhesion regular min_site (J/m^2); missing: shear strength along_x' in last


@pytest.mark.parametrize('topic', ['adhesion', 'ppes', 'shearstr'])
def test_compare_is_incomplete_when_neither_side_has_a_required_topic(tmp_path, capsys, topic):
    qe = interface_document()
    del qe[topic]
    status = compare_runs(tmp_path, qe, copy.deepcopy(qe))
    assert status == 2, capsys.readouterr().out


def pwo_text(total, absolute):
    s = pwo_helpers.structure()
    text = pwo_helpers.pw_output(s, job_done=False) + '     Self-consistent Calculation\n\n'
    text += '\n'.join(pwo_helpers.scf_cycle(len(s), -31.1))
    text += (f'\n     total magnetization       =   {total:.2f} Bohr mag/cell\n'
             f'     absolute magnetization    =   {absolute:.2f} Bohr mag/cell\n')
    return text + '\n'.join(pwo_helpers.JOB_DONE) + '\n'


def compare_with_calculations(tmp_path, calculations):
    """``compare`` of a run of pw.x with records and outputs under its system, and the output.

    ``calculations`` maps ``(step, label)`` to ``(output of the results, text of the output)``.
    """
    qe = interface_document()
    qe_run = write_run(tmp_path / 'qe', 'qe', qe)
    for (step, label), (output, text) in calculations.items():
        folder = Path(qe_run) / 'systems' / 'sample' / step / label
        folder.mkdir(parents=True)
        dump(folder / 'record.json', {'results': {'output': output}})
        if text is not None:
            (folder / 'output.pwo').write_text(text, encoding='utf-8')
    mlip_run = write_run(tmp_path / 'mlip', 'mlip-torchsim', copy.deepcopy(qe))
    return check.main(['compare', qe_run, mlip_run])


def test_compare_tells_when_the_magnetizations_of_pwx_disagree(tmp_path, capsys):
    # Written in the records, or read from the output for a record written before them; the
    # sign of the total does not count. The verdict is not decided by it.
    status = compare_with_calculations(tmp_path, {
        ('pes_scf', 'a'): ({'total_magnetization': 10.0, 'absolute_magnetization': 70.0}, None),
        ('pes_scf', 'b'): ({}, pwo_text(-74.0, 78.0)),
        ('pes_scf', 'c'): ({'total_magnetization': 74.5, 'absolute_magnetization': 77.0}, None),
        ('pes', 'a'): ({'total_magnetization': 74.0, 'absolute_magnetization': 78.0}, None),
        ('pes', 'b'): ({'total_magnetization': -74.2, 'absolute_magnetization': 78.2}, None)})
    out = capsys.readouterr().out
    assert status == 0 and out.splitlines()[-1].endswith(': yes')
    notes = [line for line in out.splitlines() if line.startswith(('  pes_scf: ', '  pes: '))]
    assert len(notes) == 2 and all(line.startswith('  pes_scf: ') for line in notes)
    assert '|total| magnetization from 10.00 (a) to 74.50 (c)' in notes[0]
    assert 'absolute magnetization from 70.00 (a) to 78.00 (b)' in notes[1]
    assert 'Magnetization of the pw.x calculations' in out and 'not part of this verdict' in out


def test_compare_tells_the_magnetization_of_the_interfaces_of_the_adhesion(tmp_path, capsys):
    def output(total):
        return {'total_magnetization': total, 'absolute_magnetization': abs(total) + 4.0}, None

    compare_with_calculations(tmp_path, {
        ('adhesion', 'interface_min'): output(74.0), ('adhesion', 'interface_max'): output(40.0),
        ('adhesion', 'bot_slab'): output(60.0), ('adhesion', 'top_slab'): output(14.0)})
    out = capsys.readouterr().out
    assert '  adhesion: |total| magnetization from 40.00 (interface_max) to 74.00 (interface_min)' in out


def test_compare_says_nothing_about_magnetizations_that_agree_or_are_not_there(tmp_path, capsys):
    compare_with_calculations(tmp_path, {
        ('pes_scf', 'a'): ({'total_magnetization': 74.0, 'absolute_magnetization': 78.0}, None),
        ('pes_scf', 'b'): ({'total_magnetization': -74.2, 'absolute_magnetization': 78.1}, None),
        ('pes', 'a'): ({}, None), ('pes', 'b'): ({}, None)})
    assert 'Magnetization of the pw.x' not in capsys.readouterr().out


def test_compare_rejects_different_interfaces_with_the_same_cell(tmp_path, capsys):
    assert compare_runs(tmp_path, interface_document('Ni'), interface_document('Fe')) == 1
    assert 'comparable' in capsys.readouterr().err


@pytest.mark.parametrize(('positions', 'reason'), [
    pytest.param(None, 'highsym.inter_all missing', id='missing-grid'),
    pytest.param([[0, 0]], '6 and 5 positions', id='missing-position'),
    pytest.param([[0, 0], [0, 2.1]], 'positions of a up to', id='shifted-position'),
])
def test_compare_rejects_missing_or_different_highsym_positions(tmp_path, capsys, positions, reason):
    qe = interface_document()
    mlip = copy.deepcopy(qe)
    if positions is None:
        del mlip['highsym']['inter_all']
    else:
        mlip['highsym']['inter_all']['a'] = positions
    assert compare_runs(tmp_path, qe, mlip) == 1
    captured = capsys.readouterr()
    assert reason in captured.err
    assert 'RESULT:' not in captured.out


def test_compare_accepts_periodic_images_but_checks_positions_and_slab_assignment():
    qe = interface_document()
    mlip = copy.deepcopy(qe)
    match = mlip['structure']['init']
    interface = Structure.from_dict(match['interface'])
    interface.translate_sites([0], [0, 0, 20], frac_coords=False, to_unit_cell=False)
    match['interface'] = interface.as_dict()
    assert check.interface_mismatch(qe, mlip) is None
    interface.translate_sites([0], [0, 0, 2e-4], frac_coords=False, to_unit_cell=False)
    match['interface'] = interface.as_dict()
    assert 'positions' in check.interface_mismatch(qe, mlip)
    interface.translate_sites([0], [0, 0, -2e-4], frac_coords=False, to_unit_cell=False)
    interface.add_site_property('interface_region', ['top_slab', 'bot_slab'])
    match['interface'] = interface.as_dict()
    assert 'slabs' in check.interface_mismatch(qe, mlip)


def test_reported_profiles_use_relative_energies_without_a_new_gate():
    qe = interface_document()
    mlip = copy.deepcopy(qe)
    grid = mlip['pes_scf']['energy']['grid']['hs_unique_jm2']
    for row in grid:
        row[3] += 100.0
    grid[1][3] += 0.3
    ppes = mlip['ppes']['regular']['energy']['min_site']
    for row in ppes['ppes_ev']:
        row[1] += 3.0
    for row in ppes['ppes_jm2']:
        row[1] += 3.00408118875
    rows = check.indicators(qe, mlip)
    (middle,) = [row for row in rows if row[0] == 'pes_scf b - lowest (J/m^2)']
    assert middle[3] == pytest.approx(0.3) and middle[-1] is None
    profile = [row for row in rows if row[0].startswith('ppes ') and row[5] == 'reported']
    assert profile and all(row[1] == pytest.approx(row[2]) for row in profile)
    assert check.verdict(rows) == ('yes', 0)


def test_identical_flat_surfaces_do_not_fail_a_relative_corrugation_limit():
    doc = interface_document()
    for row in doc['pes_scf']['energy']['grid']['hs_unique_jm2']:
        row[-1] = -200.0
    (corrugation,) = [row for row in check.indicators(doc, doc) if 'corrugation' in row[0]]
    assert corrugation[1:3] == (0.0, 0.0) and corrugation[-1] is not False


@pytest.mark.parametrize('zero_first_ppes', [False, True])
def test_ppes_minimum_and_depth_do_not_depend_on_the_first_tabulated_energy(zero_first_ppes):
    doc = interface_document(zero_first_ppes=zero_first_ppes)
    result = check.ppes_minimum(doc, 'regular', 'min_site')
    assert result == pytest.approx((2.0, 3.00408118875))


@pytest.fixture
def qe_source(prepared_run, tmp_path):
    _, document, prepared_system = check.read_run(prepared_run)
    qe = write_run(tmp_path / 'qe', 'qe', document)
    _, _, system = check.read_run(qe)
    source = next((prepared_system / 'pes').glob('*/structure_in.extxyz'))
    original = read_structure(source)
    final = original.copy()
    final.translate_sites([0], [0, 0, 0.04], frac_coords=False, to_unit_cell=False)
    cases = [('pes', 'site_a', final, 'converged'),
             ('adhesion', 'interface_min', final, 'converged'),
             ('adhesion', 'interface_max', final, 'max_steps'),
             ('adhesion', 'bot_slab', final, 'converged')]
    for step, label, structure, state in cases:
        path = system / step / label
        path.mkdir(parents=True)
        (path / 'structure_out.extxyz').write_text(extxyz_text(structure), encoding='utf-8')
        dump(path / 'record.json', {
            'calc_id': f'{step}/{label}', 'engine': {'name': 'qe', 'program': 'pw.x'},
            'status': {'parsing': 'ok', 'geometry': state},
            'results': {'input': {'structure': original.as_dict()},
                        'output': {'structure': structure.as_dict(),
                                   'forces': [[100.0, -100.0, 0.02]] * len(structure)}},
        })
    return qe, system, document


@pytest.fixture
def optional_diagnostic(observed_check, prepared_run, qe_source, tmp_path):
    qe, system, _ = qe_source
    original = tree(system)
    diagnostic = tmp_path / 'diagnostic'
    assert check.main(['prepare', str(prepared_run), str(diagnostic), '--qe-run', qe,
                       '--oom-repeat', '1', '--oom-copies', '1']) == 0
    assert tree(system) == original
    names = read(diagnostic / 'mlip_check.json')['cases']['qe_geometries']
    out, plan = observed_check
    plan['cases']['qe_geometries'] = names
    dump(out / 'mlip_check.json', plan)
    case = out / 'qe_geometries'
    shutil.copytree(diagnostic / case.name, case)
    for name in names:
        folder = case / name
        reference = read(folder / 'qe_reference.json')
        structure = read_structure(folder / 'structure_in.extxyz')
        result = read(first_result(out, plan, 'sp_batch'))
        result.update(symbols=reference['symbols'], positions=reference['positions'],
                      cell=structure.lattice.matrix.tolist(),
                      forces=[[400.0, -400.0, 2.0]] * len(structure))
        dump(folder / 'result.json', result)
    return out, case, system, names


def test_f1_uses_the_configured_dispersion_on_qe_geometries(prepared_d3_run, qe_source, tmp_path):
    qe, _, _ = qe_source
    out = tmp_path / 'diagnostic'
    assert check.main(['prepare', str(prepared_d3_run), str(out), '--qe-run', str(qe),
                       '--oom-repeat', '1', '--oom-copies', '1']) == 0
    diagnostic = read(out / 'qe_geometries' / 'batch.json')
    d3 = read(out / 'd3_batch' / 'batch.json')
    assert diagnostic['dispersion'] == d3['dispersion']


def test_f1_copies_final_structures_and_compares_only_free_components(optional_diagnostic, capsys):
    out, case, system, names = optional_diagnostic
    assert set(names) == {'pes__site_a', 'adhesion__interface_min', 'adhesion__interface_max'}
    for name in names:
        step, label = name.split('__')
        folder = case / name
        source = system / step / label
        assert (folder / 'structure_in.extxyz').read_bytes() == (
            source / 'structure_out.extxyz').read_bytes()
        assert read(folder / 'job.json')['calculation'] == 'scf'
        reference = read(folder / 'qe_reference.json')
        assert reference['step'] == step and reference['label'] == label
        assert all(flags == [0, 0, 1] for flags in reference['if_pos'])
    (case / 'wall.txt').write_text('2.0 6.0\n', encoding='utf-8')
    assert check.main(['report', str(out)]) == 0
    report = capsys.readouterr().out
    (pes,) = [line for line in report.splitlines() if 'pes__site_a (' in line]
    (maximum,) = [line for line in report.splitlines() if 'adhesion__interface_max (' in line]
    assert 'z only' in pes and 'MLIP max |F| 2.0000' in pes and '1.9800' in pes
    assert 'no difference with pw.x' in maximum and 'max_steps' in maximum
    assert report.splitlines()[-1] == 'CHECK OF THE ENGINE: PASS'


@pytest.mark.parametrize('condition', ['failed', 'missing', 'wrong_dtype'])
def test_optional_f1_data_cannot_fail_an_otherwise_passing_engine_check(
        optional_diagnostic, capsys, condition):
    out, case, _, names = optional_diagnostic
    path = case / names[0] / 'result.json'
    (case / 'wall.txt').write_text('2.0 6.0\n', encoding='utf-8')
    if condition == 'failed':
        dump(path, {'ok': False, 'error': 'synthetic diagnostic failure'})
    elif condition == 'missing':
        path.unlink()
    else:
        result = read(path)
        result['observed']['dtype'] = 'torch.float32'
        dump(path, result)
    status = check.main(['report', str(out)])
    report = capsys.readouterr().out
    assert status == 0, report
    assert report.splitlines()[-1] == 'CHECK OF THE ENGINE: PASS'


def test_f1_reports_d3_forces_as_a_diagnostic(optional_diagnostic):
    out, case, _, names = optional_diagnostic
    (case / 'wall.txt').write_text('2.0 6.0\n', encoding='utf-8')
    path = case / names[0] / 'result.json'
    result = read(path)
    result['observed']['dispersion_sha256'] = D3_SHA256
    dump(path, result)

    rep = check.make_report(out)
    assert any(v == 'note' and s == check.QE_SUBJECT and 'MLIP + D3 max |F|' in detail
               for v, s, detail in rep.findings.items)
    assert check.outcome(rep.findings) == ('PASS', 0)


def test_f1_does_not_pair_qe_forces_with_a_different_final_structure(qe_source):
    qe, system, document = qe_source
    path = system / 'pes' / 'site_a' / 'structure_out.extxyz'
    structure = read_structure(path)
    structure.translate_sites([0], [0, 0, 0.1], frac_coords=False, to_unit_cell=False)
    path.write_text(extxyz_text(structure), encoding='utf-8')
    try:
        _, references, _ = check.qe_geometry_calcs(qe, document, {'calculation': 'scf'})
    except check.RunError:
        return
    assert references.get('pes__site_a', {}).get('forces') is None


def test_the_forces_of_pwx_come_from_its_output_when_the_record_does_not_keep_them(tmp_path):
    from triboworkflow.engines.qe.results import BOHR_TO_ANGSTROM, RY_TO_EV

    forces = ((0.001, -0.002, 0.003), (-0.001, 0.002, -0.003))
    s = pwo_helpers.structure()
    (tmp_path / 'output.pwo').write_text(pwo_helpers.pw_output(s, 'scf', forces=forces),
                                         encoding='utf-8')
    record = {'results': {'output': {}}}
    assert np.allclose(check.pwx_forces(tmp_path, record),
                       np.asarray(forces) * (RY_TO_EV / BOHR_TO_ANGSTROM), rtol=1e-12)
    # A record written before the package stopped keeping them has them: they are used.
    record['results']['output']['forces'] = [[1.0, 2.0, 3.0]] * 2
    assert check.pwx_forces(tmp_path, record) == [[1.0, 2.0, 3.0]] * 2
    # pw.x did not print them (no tprnfor), or there is no output.
    (tmp_path / 'output.pwo').write_text(pwo_helpers.pw_output(s, 'scf'), encoding='utf-8')
    assert check.pwx_forces(tmp_path, {'results': {'output': {}}}) is None
    (tmp_path / 'output.pwo').unlink()
    assert check.pwx_forces(tmp_path, {'results': {'output': {}}}) is None


def test_f1_does_not_compare_forces_from_a_different_periodic_cell(optional_diagnostic, capsys):
    out, case, _, _ = optional_diagnostic
    (case / 'wall.txt').write_text('2.0 6.0\n', encoding='utf-8')
    result_path = case / 'pes__site_a' / 'result.json'
    result = read(result_path)
    result['cell'][0][0] += 0.2
    dump(result_path, result)
    assert check.main(['report', str(out)]) == 0
    lines = [line for line in capsys.readouterr().out.splitlines() if 'pes__site_a' in line]
    assert lines and all('F MLIP - F pw.x' not in line for line in lines), lines
