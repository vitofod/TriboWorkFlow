# Author: Vito Foderà
# Created: 2026-12-10

"""Checks of the MLIP engine on one GPU: TorchSim in batches against ASE, and against QE.

The interface workflow runs every MLIP calculation with TorchSim, in batches on one GPU
(``docs/mlip_torchsim.md``). This script checks that path on the machine of the jobs, with
the calculations of a run of the workflow:

    python mlip_check.py prepare RUN OUT [options]   # login node, venv of the package
    python mlip_check.py benchmark RUN OUT [options] # separate cuEquivariance comparison
    bash OUT/run.sh PYTHON [CASE ...]                # in a job with one GPU
    python mlip_check.py report OUT                  # anywhere, on a copy of OUT
    python mlip_check.py compare QE_RUN MLIP_RUN     # anywhere, on copies of two runs

``benchmark`` uses the prepared single points only. It compares MACE with cuEquivariance
to an isolated e3nn reference in double precision for ASE, TorchSim and a large batch.
Run and report it like the functional check, in its own folder.

``prepare`` reads the calculations of ``RUN``, a run of the workflow with
``[interface] engine = "mlip-torchsim"`` whose steps ``pes`` and ``pes_scf`` are prepared,
and writes in ``OUT`` (a new folder) the cases below, each calculation in a folder of its own
with its ``job.json`` and ``structure_in.extxyz``, as the executors read them. ``PYTHON`` is
the Python of the environment of the MLIP. Nothing of ``RUN`` is changed.

``sp_ase``
    The single points of ``pes_scf``, each run by ``ase_run.py`` with the ASE calculator of
    the model (``MACECalculator`` for MACE), one after the other: the reference.
``sp_batch``, ``sp_sequence``
    The same single points in one batch of ``torchsim_run.py``, with every calculation
    running at once (``max_active`` null) and one at a time (``max_active = 1``).
``relax_batch``, ``relax_sequence``
    The relaxations of ``pes`` (z only), in one batch and one at a time; plus one copy of the
    first with ``maxsteps`` so small that ``FIRE2`` runs after ``BFGSLineSearch``.
``oom``
    Copies of the first structure of ``pes_scf``, repeated in the plane, in one batch without
    ``max_atoms``: more atoms than the GPU holds, so that the executor halves the calls.
``d3_batch``, ``d3_sequence`` (only for a run with ``[mlip.dispersion]``)
    The single points of ``sp_batch`` with the model plus DFT-D3, every calculation at once and
    one at a time. The cases above run the model without D3, which ASE has not: D3 is checked
    against the same model without it, not against another implementation of D3. The
    diagnostic ``qe_geometries`` runs the model of the run, D3 included.
``qe_geometries`` (only with ``--qe-run QE_RUN``)
    A diagnostic: single points of the MLIP, in one batch, on the geometries that pw.x relaxed
    in ``QE_RUN``, a run of the same interface: the calculations of ``pes`` and the interfaces
    of ``adhesion``. Each folder also holds ``qe_reference.json``: the atoms, the positions, the
    components free in the relaxation of pw.x and, when they act on that same geometry (the
    relaxation converged), the forces of pw.x.

``--copies N`` repeats each single point and relaxation N times, to time more calculations.
``run.sh`` runs the cases asked (all by default), writes the time of each and the exit status of
its commands in ``wall.txt`` and the output of the executors in ``run.log``, and samples the GPU
with ``nvidia-smi`` in ``gpu_usage.csv``. A case run again first puts the results, the log and
the time of its earlier attempt in ``previous/<date>/``: the report reads only the last attempt.

``report`` reads ``OUT`` and gives a verdict per topic, as ``qe_check.py report`` does:
``ok``, ``note``, ``not observed`` or ``PROBLEM``. Topics: the environment (versions, device,
precision, one model file with one SHA-256, one head, one file of the tables of D3), the GPU,
the single points of TorchSim against ASE and in a batch against one at a time
(``TOLERANCES``), the times, the relaxations in a batch against one at a time (state,
fallback, energy, positions, constraints), the batch beyond the memory of the GPU, D3 (in a
batch against one at a time, within the tolerances of its kernel in single precision; its
contribution, the single points with D3 minus those without, finite and negative on every
structure, with its spread over the structures reported) and, as notes, the forces of the MLIP
on the geometries of pw.x. The last line is ``PASS``
(exit status 0), ``INCOMPLETE`` when a topic of the check was not observed (2) or ``FAIL``
with a ``PROBLEM`` (1); the diagnostic does not decide it.

``compare`` reads the entries of two runs of one interface, one with pw.x and one with the
MLIP, both analysed with the same version of the package: it refuses two runs whose initial
interfaces differ, or whose high-symmetry positions of the interface (``highsym.inter_all``)
differ, as for a run analysed with an older version of the package, to be analysed again
(``match`` and the steps after it). It prints the indicators of the interface with their
differences and the tolerances of ``QE_TOLERANCES``: site of the minimum and of the maximum of
the static PES, corrugation of the static PES per area, adhesion
energies, position and depth of the minimum of the PPES, shear strength along each path. Every
difference of energies is taken within one engine, from the entries its own analysis wrote.
It also reports, without a tolerance, the order of the sites, the energy of each site of the
PES and of each shift of the PPES with respect to the lowest of its curve: the shape. The
tolerances say when the model is sufficient for the interface; a value outside them is a
result, not an error (exit status 0). An indicator missing on one side makes the comparison
incomplete (exit status 2). A PPES written without its fit (``fit = "none"``) is fitted from
its energies, as the step fits them. A note tells where the magnetizations of the calculations
of pw.x that an indicator combines disagree: a diagnostic, not part of the verdict. The
protocol is in ``docs/hpc_check.md``.
"""

import argparse
import csv
import dataclasses
import datetime
import json
import math
import re
import shlex
import sys
import tomllib
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from qe_check import VERDICTS, Findings  # noqa: E402

from triboworkflow.cli.run import RunError, load_run, system_name  # noqa: E402
from triboworkflow.core.structures import extxyz_text, read_extxyz_text  # noqa: E402
from triboworkflow.core.structures.model import IF_POS  # noqa: E402
from triboworkflow.engines.mlip import ase_job, torchsim_job  # noqa: E402
from triboworkflow.engines.mlip.ase_run import (CUEQ_METHOD, RESULT_FILE, STRUCTURE_FILE,
                                               cueq_packages, file_sha256)  # noqa: E402
from triboworkflow.execution.layout import system_dir  # noqa: E402

ENGINE = 'mlip-torchsim'
INPUT_FILE = 'input.json'
PLAN_FILE = 'mlip_check.json'
RUN_SCRIPT = 'run.sh'
LOG_FILE = 'run.log'
WALL_FILE = 'wall.txt'
GPU_FILE = 'gpu_usage.csv'
SP_CASES = ('sp_ase', 'sp_batch', 'sp_sequence')
RELAX_CASES = ('relax_batch', 'relax_sequence')
CASES = (*SP_CASES, *RELAX_CASES, 'oom')
BENCHMARKS = ('ase', 'torchsim', 'large')
# The single points with D3, prepared for a run with [mlip.dispersion].
D3_CASES = ('d3_batch', 'd3_sequence')
FALLBACK_SUFFIX = '__fallback'
# The diagnostic on the geometries relaxed by pw.x: its folder and the reference of each one.
QE_CASE = 'qe_geometries'
QE_REFERENCE = 'qe_reference.json'
QE_SUBJECT = 'qe geometries'
# The steps whose relaxed geometries the diagnostic takes, and their labels (None: all).
QE_STEPS = (('pes', None), ('adhesion', ('interface_min', 'interface_max')))

# Tolerances fixed before the runs, for float64 (energy in eV, forces in eV/angstrom, stress in
# eV/angstrom^3, positions in angstrom). Single points: the same model on the same structure
# differs only by the rounding of the GPU. Relaxations: the rounding can change the path of the
# optimizer, so the number of steps is only reported.
# Single points with D3: its kernel computes in single precision (relative rounding near 1e-7
# of an energy of D3 of some eV), so a batch and one calculation at a time agree less closely.
TOLERANCES = {'sp_energy': 1e-6, 'sp_forces': 1e-5, 'sp_stress': 1e-6,
              'relax_energy': 1e-4, 'relax_positions': 1e-3,
              'fixed_positions': 1e-6,
              'd3_energy': 1e-4, 'd3_forces': 1e-4, 'd3_stress': 1e-6}
# Tolerances of the comparison with pw.x: relative differences, but the position of the
# minimum of the PPES, in angstrom. The sites of the minimum and of the maximum must be the
# same.
QE_TOLERANCES = {'corrugation': 0.30, 'adhesion': 0.20, 'ppes_position': 0.2,
                 'ppes_depth': 0.20, 'shear_strength': 0.30}
# Rows of the comparison with no tolerance: shown, never part of the verdict.
REPORTED = 'reported'
# Two runs are of one interface when their initial interfaces have the same cell, the same
# atoms in the same order and slabs, and the same positions, within this distance (angstrom).
SAME_INTERFACE = 1e-4
# Two runs have the same high-symmetry positions of the interface within this distance, per
# coordinate (angstrom).
SAME_HIGHSYM = 1e-6
# Forces of two calculations are compared only on one periodic geometry: the same cell, atoms
# and positions within this distance (angstrom).
SAME_GEOMETRY = 1e-6
# Versions of the environment of the MLIP the engine was written for: '==' exact, '>=' at least.
PINNED = {'python': '>=3.12', 'ase': '==3.26.0', 'mace-torch': '>=0.3.16',
          'torch-sim-atomistic': '==0.7.0', 'atombatch': '==0.2.3'}
# Versions recorded and shown, not pinned: the kernels of D3, installed with TorchSim.
UNPINNED = ('nvalchemi-toolkit-ops', 'warp-lang')
# The check is in double precision: TorchSim (observed) and the ASE calculator (its kwargs).
EXPECTED_DTYPE = 'torch.float64'
EXPECTED_ASE_DTYPE = 'float64'

_OUT_OF_MEMORY = re.compile(r'out of GPU memory on (\d+) structures, (\d+) atoms: .*max_atoms = (\d+)')
_MODEL_CALLS = re.compile(r'^model calls: (.*)$', re.MULTILINE)


# --- prepare -------------------------------------------------------------------------------

def run_calculations(sdir, step, calculation):
    """``(label, input.json, structure_in.extxyz)`` of the calculations of a step of a run.

    Raises
    ------
    ValueError
        If the step has no prepared calculation, or one is not a ``calculation``.
    """
    found = []
    for directory in sorted(path for path in (sdir / step).glob('*') if path.is_dir()):
        input_path = directory / INPUT_FILE
        if not input_path.is_file():
            continue
        job = json.loads(input_path.read_text(encoding='utf-8'))
        if job['calculation'] != calculation:
            raise ValueError(f'{input_path}: a {job["calculation"]!r} calculation, not '
                             f'{calculation!r}')
        found.append((directory.name, job,
                      (directory / STRUCTURE_FILE).read_text(encoding='utf-8')))
    if not found:
        raise ValueError(f'{sdir / step}: no calculation with {INPUT_FILE}: prepare the step '
                         'first')
    return found


def write_case(out, case, calcs, mlip, max_active=None, batch=True):
    """Write the calculations of a case, and its ``batch.json`` for TorchSim.

    Parameters
    ----------
    calcs : list of (str, dict, str)
        Name of the folder, ``job.json`` and text of ``structure_in.extxyz``.
    """
    paths = []
    for name, job, structure_text in calcs:
        directory = out / case / name
        directory.mkdir(parents=True)
        (directory / STRUCTURE_FILE).write_text(structure_text, encoding='utf-8')
        paths.append(ase_job.write_job(directory, job))
    if batch:
        torchsim_job.write_batch(out / case / torchsim_job.BATCH_FILE,
                                 torchsim_job.batch_of(mlip, paths, max_active=max_active))
    return [name for name, _, _ in calcs]


def batch_job(job, maxsteps=None):
    """``job.json`` of TorchSim from ``input.json``: no time limit, ``maxsteps`` if given, the
    forces recorded (the checks compare them; the workflow does not keep them)."""
    job = dict(job, max_seconds=None, record_forces=True)
    if maxsteps is not None:
        job['maxsteps'] = maxsteps
    return job


def pwx_forces(calculation, record):
    """Forces of pw.x of the last SCF cycle of a calculation, in eV/angstrom, or None.

    From the record when it has them (written before the package stopped keeping them),
    else from ``output.pwo``.
    """
    from triboworkflow.engines.qe.results import BOHR_TO_ANGSTROM, RY_TO_EV, read_pw_values

    forces = record['results']['output'].get('forces')
    if forces is None and (calculation / 'output.pwo').is_file():
        found = read_pw_values(calculation / 'output.pwo', 'scf').forces
        forces = None if found is None else (np.asarray(found)
                                             * (RY_TO_EV / BOHR_TO_ANGSTROM)).tolist()
    return forces


def qe_geometry_calcs(qe_run, mlip_document, job):
    """Single points of the MLIP on the geometries relaxed by pw.x in a run of the same interface.

    Parameters
    ----------
    qe_run : str or Path
        A run of the interface with ``engine = "qe"``; only its files are read.
    mlip_document : dict
        The document of the system of the run with the MLIP, to check the interface.
    job : dict
        The ``job.json`` of a single point of the MLIP, used for every geometry.

    Returns
    -------
    calcs : list of (str, dict, str)
        ``<step>__<label>``, the job and the text of ``structure_out.extxyz`` of pw.x.
    references : dict
        ``qe_reference.json`` of each calculation, by name.
    skipped : list of str
        The calculations of pw.x not taken, with the reason.

    Raises
    ------
    RunError
        If ``qe_run`` is not a run of pw.x of the same interface.
    """
    from pymatgen.core import Structure

    engine, qe_document, sdir = read_run(qe_run)
    if engine != 'qe':
        raise RunError(f'{qe_run}: [interface] engine = {engine!r}, not "qe"')
    mismatch = interface_mismatch(qe_document, mlip_document)
    if mismatch:
        raise RunError(f'{qe_run}: not the interface of the run ({mismatch})')
    calcs, references, skipped = [], {}, []
    for step, labels in QE_STEPS:
        for directory in sorted(path for path in (sdir / step).glob('*') if path.is_dir()):
            if labels is not None and directory.name not in labels:
                continue
            name = f'{step}__{directory.name}'
            record_path, final_path = directory / 'record.json', directory / 'structure_out.extxyz'
            if not record_path.is_file() or not final_path.is_file():
                skipped.append(f'{name}: no record.json or structure_out.extxyz')
                continue
            record = json.loads(record_path.read_text(encoding='utf-8'))
            if record['status']['parsing'] != 'ok':
                skipped.append(f'{name}: parsing {record["status"]["parsing"]}')
                continue
            text = final_path.read_text(encoding='utf-8')
            final = read_extxyz_text(text)
            # The forces of the record act on the final structure of the record: the file
            # must be that structure, else the pair is not known.
            recorded = Structure.from_dict(record['results']['output']['structure'])
            mismatch = geometry_mismatch(geometry_of(final), geometry_of(recorded),
                                         SAME_GEOMETRY)
            flags = final.site_properties.get(IF_POS) or [[1, 1, 1]] * len(final)
            recorded_flags = recorded.site_properties.get(IF_POS)
            if mismatch is None and recorded_flags is not None and \
                    np.any(np.asarray(recorded_flags, dtype=int) != np.asarray(flags, dtype=int)):
                mismatch = 'other constraints'
            if mismatch:
                skipped.append(f'{name}: structure_out.extxyz is not the final structure of '
                               f'record.json ({mismatch})')
                continue
            symbols = geometry_of(final)[1]
            forces = pwx_forces(directory, record)
            geometry = record['status']['geometry']
            # pw.x prints the forces of its last SCF: on the final geometry only when the
            # optimizer converged there, else on the geometry before the last step.
            if forces is None:
                note = 'pw.x gave no forces'
            elif geometry != 'converged':
                note = f'geometry {geometry}: the forces of pw.x are not on this geometry'
                forces = None
            elif len(forces) != len(final):
                raise RunError(f'{directory}: {len(forces)} forces for {len(final)} atoms')
            else:
                note = None
            calcs.append((name, batch_job(job), text))
            references[name] = {'qe_run': str(Path(qe_run).resolve()), 'step': step,
                                'label': directory.name, 'geometry': geometry,
                                'cell': final.lattice.matrix.tolist(),
                                'symbols': symbols, 'positions': final.cart_coords.tolist(),
                                'if_pos': [[int(x) for x in f] for f in flags],
                                'forces': forces, 'forces_note': note}
    if not calcs:
        raise RunError(f'{qe_run}: no relaxed geometry of pw.x in pes or adhesion')
    return calcs, references, skipped


def run_script(cases):
    """Text of ``run.sh``: runs the cases on one GPU, timing each and sampling the GPU."""
    ase_run, torchsim_run = (shlex.quote(str(path)) for path in
                             (ase_job.EXECUTOR_PATH, torchsim_job.BATCH_EXECUTOR_PATH))
    benchmark = shlex.quote(str(HERE / 'mlip_benchmark.py'))
    return f'''#!/bin/bash
# Written by mlip_check.py prepare. Runs the cases of the check of the MLIP engine on one GPU.
# usage: bash run.sh PYTHON [CASE ...]   (PYTHON: the Python of the environment of the MLIP;
# all the cases by default: {' '.join(cases)})
set -u
PY=$1; shift
HERE=$(cd "$(dirname "$0")" && pwd)
CASES=("$@"); [ ${{#CASES[@]}} -eq 0 ] && CASES=({' '.join(cases)})
SAMPLER=
if command -v nvidia-smi > /dev/null; then
    nvidia-smi --query-gpu=timestamp,index,name,utilization.gpu,memory.used,memory.total \\
        --format=csv -l 1 >> "$HERE/{GPU_FILE}" &
    SAMPLER=$!
fi
for case in "${{CASES[@]}}"; do
    cd "$HERE/$case" || exit 1
    # What an earlier attempt of the case left (results, log, time) is put aside: the report
    # reads only what this attempt writes, so a command that fails cannot pass on old results.
    earlier=previous/$(date +%Y%m%dT%H%M%S)
    for file in {LOG_FILE} {WALL_FILE} */{RESULT_FILE}; do
        if [ -f "$file" ]; then
            mkdir -p "$earlier/$(dirname "$file")" && mv "$file" "$earlier/$file"
        fi
    done
    start=$(date +%s.%N)
    status=0
    if [[ "$case" = *_cueq || "$case" = *_e3nn ]]; then
        "$PY" -I {benchmark} {torchsim_run} "$case" >> {LOG_FILE} 2>&1 || status=$?
    elif [ "$case" = sp_ase ]; then
        for job in */job.json; do
            (cd "$(dirname "$job")" && $PY -I {ase_run} job.json) >> {LOG_FILE} 2>&1 || status=$?
        done
    else
        $PY -I {torchsim_run} {torchsim_job.BATCH_FILE} >> {LOG_FILE} 2>&1 || status=$?
    fi
    echo "$start $(date +%s.%N) $status" > {WALL_FILE}
done
[ -n "$SAMPLER" ] && kill "$SAMPLER"
exit 0
'''


def benchmark(args):
    """Prepare separate, matched e3nn and cuEquivariance single points, without D3."""
    run_dir, out = Path(args.run).resolve(), Path(args.out).resolve()
    settings = load_run(run_dir)
    if settings.interface.engine != ENGINE or settings.mlip.kwargs['default_dtype'] != 'float64':
        raise RunError('the benchmark needs mlip-torchsim with default_dtype = "float64"')
    single = run_calculations(system_dir(run_dir, system_name(settings)), args.sp_step, 'scf')
    if args.repeats < 1 or args.batch_size <= len(single):
        raise ValueError(f'use at least one repeat and a batch size larger than {len(single)}')
    mlip = dataclasses.replace(settings.mlip, dispersion=None)
    ase_call = ase_job.job_of('scf', mlip)['model']
    batch_call = torchsim_job.batch_of(mlip, [])['model']
    large = [(f'copy_{i:04d}', single[i % len(single)][2]) for i in range(args.batch_size)]
    out.mkdir(parents=True)
    cases, calls = {}, {}
    for backend in BENCHMARKS:
        structures = large if backend == 'large' else [(name, text) for name, _, text in single]
        call = ase_call if backend == 'ase' else batch_call
        for mode in ('e3nn', 'cueq'):
            case = f'{backend}_{mode}'
            cases[case] = [name for name, _ in structures]
            calls[case] = call if mode == 'cueq' else dict(
                call, kwargs=dict(call['kwargs'], enable_cueq=False))
            for name, text in structures:
                directory = out / case / name
                directory.mkdir(parents=True)
                (directory / STRUCTURE_FILE).write_text(text, encoding='utf-8')
    plan = {'run': str(run_dir), 'system': system_name(settings),
            'mlip': {'type': mlip.type, 'path': mlip.path, 'kwargs': mlip.kwargs,
                     'version': mlip.version}, 'cueq_method': CUEQ_METHOD,
            'repeats': args.repeats, 'calls': calls, 'cases': cases, 'tolerances': TOLERANCES}
    (out / PLAN_FILE).write_text(json.dumps(plan, indent=2) + '\n', encoding='utf-8')
    (out / RUN_SCRIPT).write_text(run_script(list(cases)), encoding='utf-8')
    print(f'In a job with one GPU: bash {out / RUN_SCRIPT} <python of the MLIP>')
    return 0


def prepare(args):
    """Command ``prepare``: write the cases of the check from the calculations of a run."""
    run_dir, out = Path(args.run).resolve(), Path(args.out).resolve()
    settings = load_run(run_dir)
    if settings.interface.engine != ENGINE:
        raise RunError(f'{run_dir}: [interface] engine = {settings.interface.engine!r}: the '
                       f'check needs a run with {ENGINE!r}')
    # The cases of the protocol run the model without D3, which the ASE reference has not; the
    # cases of D3 and the diagnostic on the geometries of pw.x run the model of the run, D3
    # included.
    mlip = dataclasses.replace(settings.mlip, dispersion=None)
    sdir = system_dir(run_dir, system_name(settings))
    single = run_calculations(sdir, args.sp_step, 'scf')
    relax = run_calculations(sdir, args.relax_step, 'relax')
    if args.qe_run:
        qe_calcs, qe_references, skipped = qe_geometry_calcs(args.qe_run, read_run(run_dir)[1],
                                                             single[0][1])
    out.mkdir(parents=True)  # a new folder: the results of an earlier check stay apart

    def copies(calcs, maxsteps=None):
        return [(f'{label}__{k:02d}', batch_job(job, maxsteps), text)
                for label, job, text in calcs for k in range(args.copies)]

    names = {}
    ase_reference = dict(ase_job.job_of('scf', mlip), record_forces=True)
    names['sp_ase'] = write_case(out, 'sp_ase', [(name, dict(ase_reference), text)
                                                 for name, _, text in copies(single)],
                                 mlip, batch=False)
    names['sp_batch'] = write_case(out, 'sp_batch', copies(single), mlip)
    names['sp_sequence'] = write_case(out, 'sp_sequence', copies(single), mlip, max_active=1)
    label, job, text = relax[0]
    fallback = (f'{label}{FALLBACK_SUFFIX}', batch_job(job, args.fallback_maxsteps), text)
    names['relax_batch'] = write_case(out, 'relax_batch', copies(relax) + [fallback], mlip)
    names['relax_sequence'] = write_case(out, 'relax_sequence', copies(relax) + [fallback],
                                         mlip, max_active=1)
    dispersion = settings.mlip.dispersion
    if dispersion is not None:
        names['d3_batch'] = write_case(out, 'd3_batch', copies(single), settings.mlip)
        names['d3_sequence'] = write_case(out, 'd3_sequence', copies(single), settings.mlip,
                                          max_active=1)
    if args.qe_run:
        names[QE_CASE] = write_case(out, QE_CASE, qe_calcs, settings.mlip)
        for name, reference in qe_references.items():
            (out / QE_CASE / name / QE_REFERENCE).write_text(json.dumps(reference) + '\n',
                                                             encoding='utf-8')
        for reason in skipped:
            print(f'Not taken from {args.qe_run}: {reason}')
    big = read_extxyz_text(single[0][2])
    big.make_supercell([args.oom_repeat, args.oom_repeat, 1])
    big_text = extxyz_text(big)
    names['oom'] = write_case(out, 'oom', [(f'copy_{k:04d}', batch_job(single[0][1]), big_text)
                                           for k in range(args.oom_copies)], mlip)
    (out / RUN_SCRIPT).write_text(run_script(list(names)), encoding='utf-8')
    plan = {'written': datetime.datetime.now().astimezone().isoformat(timespec='seconds'),
            'run': str(run_dir), 'system': system_name(settings),
            'qe_run': str(Path(args.qe_run).resolve()) if args.qe_run else None,
            'mlip': {'type': mlip.type, 'path': mlip.path, 'kwargs': mlip.kwargs,
                     'version': mlip.version, 'fmax': mlip.fmax, 'maxsteps': mlip.maxsteps,
                     'dispersion': None if dispersion is None else dispersion.parameters},
            'sp_step': args.sp_step, 'relax_step': args.relax_step, 'copies': args.copies,
            'fallback': {'name': fallback[0], 'maxsteps': args.fallback_maxsteps},
            'oom': {'source': single[0][0], 'repeat': args.oom_repeat,
                    'copies': args.oom_copies, 'atoms_per_copy': len(big),
                    'atoms': len(big) * args.oom_copies},
            'tolerances': TOLERANCES, 'cases': names, 'cueq_method': CUEQ_METHOD}
    (out / PLAN_FILE).write_text(json.dumps(plan, indent=2) + '\n', encoding='utf-8')
    print(f'Written {out}: ' + ', '.join(f'{case} {len(n)}' for case, n in names.items())
          + f' calculations; the batch of oom has {plan["oom"]["atoms"]} atoms.')
    print(f'In a job with one GPU: bash {out / RUN_SCRIPT} <python of the MLIP> [CASE ...]')
    return 0


# --- report --------------------------------------------------------------------------------

class CheckReport:
    """What the report reads of the folder of a check, and its verdicts."""

    def __init__(self, out):
        self.out = Path(out).resolve()
        self.plan = json.loads((self.out / PLAN_FILE).read_text(encoding='utf-8'))
        self.findings = Findings()
        self.results = {case: {name: self._result(case, name) for name in names}
                        for case, names in self.plan['cases'].items()}

    def _result(self, case, name):
        path = self.out / case / name / RESULT_FILE
        return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else None

    def ran(self, case):
        """Whether ``run.sh`` ran the case (its ``wall.txt``)."""
        return (self.out / case / WALL_FILE).is_file()

    def log(self, case):
        path = self.out / case / LOG_FILE
        return path.read_text(encoding='utf-8', errors='replace') if path.is_file() else ''

    def wall(self, case):
        """Seconds of the case, from ``wall.txt``, or None."""
        path = self.out / case / WALL_FILE
        if not path.is_file():
            return None
        start, end = (float(x) for x in path.read_text().split()[:2])
        return end - start

    def exit_status(self, case):
        """Exit status of the commands of the case, from ``wall.txt``; None if the file has
        none (written by an earlier version of ``run.sh``)."""
        path = self.out / case / WALL_FILE
        fields = path.read_text().split() if path.is_file() else []
        return int(fields[2]) if len(fields) > 2 else None

    def good(self, case):
        """The results of the calculations of a case that ended well."""
        return {name: result for name, result in self.results[case].items()
                if result is not None and result['ok']}


def _version_tuple(text):
    return tuple(int(part) for part in re.findall(r'\d+', text)[:3])


def _pinned_ok(found, rule):
    wanted = _version_tuple(rule[2:])
    have = _version_tuple(found)
    return have == wanted if rule.startswith('==') else have >= wanted


def check_failures(rep):
    """Every calculation of every case run has a ``result.json`` that says it ended well."""
    for case, results in rep.results.items():
        if case == QE_CASE:  # the diagnostic, read by check_qe_geometries only
            continue
        if not rep.ran(case):
            rep.findings.add('not observed', case, 'not run (no wall.txt)')
            continue
        if rep.exit_status(case):
            rep.findings.add('PROBLEM', case, f'a command of run.sh ended with status '
                             f'{rep.exit_status(case)} (see {LOG_FILE})')
        missing = [name for name, result in results.items() if result is None]
        failed = {name: result['error'] for name, result in results.items()
                  if result is not None and not result['ok']}
        if missing:
            rep.findings.add('PROBLEM', case, f'{len(missing)} calculations without '
                             f'{RESULT_FILE}: {", ".join(missing[:5])}')
        for error in sorted(set(failed.values())):
            names = [name for name, e in failed.items() if e == error]
            # A traceback (of TorchScript, for one) ends with the line that says what failed.
            last_line = error.strip().splitlines()[-1]
            rep.findings.add('PROBLEM', case, f'{len(names)} calculations failed: {last_line} '
                             f'({", ".join(names[:3])})')
        if not missing and not failed:
            rep.findings.add('ok', case, f'{len(results)} calculations ended well')


def check_environment(rep):
    """Versions as pinned, the device, the precision and one model file for every case but the
    diagnostic."""
    observed = [result['observed'] for case in rep.results if case != QE_CASE
                for result in rep.good(case).values()]
    if not observed:
        rep.findings.add('not observed', 'environment', 'no calculation ended well')
        return
    for package, rule in PINNED.items():
        found = sorted({o['versions'].get(package) for o in observed} - {None})
        if not found:
            rep.findings.add('not observed', 'environment', f'{package}: no version observed')
        elif all(_pinned_ok(version, rule) for version in found):
            rep.findings.add('ok', 'environment', f'{package} {", ".join(found)} ({rule})')
        else:
            rep.findings.add('PROBLEM', 'environment', f'{package} {", ".join(found)}, '
                             f'expected {rule}')
    versions = {package: sorted({o['versions'].get(package) for o in observed} - {None})
                for package in ('torch', *UNPINNED)}
    devices = sorted({o['device'] for o in observed})
    verdict = 'ok' if all(d.startswith('cuda') for d in devices) else 'PROBLEM'
    rep.findings.add(verdict, 'environment', '; '.join(
        f'{package} {", ".join(found) or "not observed"}' for package, found in versions.items())
        + f'; device {"; ".join(devices)}')
    dtypes = sorted({o['dtype'] for o in observed if 'dtype' in o})
    ase_dtype = (rep.plan['mlip']['kwargs'] or {}).get('default_dtype')
    source = 'MACE' if 'cueq_method' in rep.plan else 'TorchSim'
    text = (f'dtype of {source} {", ".join(dtypes) or "not observed"} (expected '
            f'{EXPECTED_DTYPE}); default_dtype of ASE {ase_dtype} (expected {EXPECTED_ASE_DTYPE})')
    if not dtypes:
        rep.findings.add('not observed', 'environment', text)
    else:
        # The tolerances hold for double precision only: another one is not this check.
        rep.findings.add('ok' if dtypes == [EXPECTED_DTYPE] and ase_dtype == EXPECTED_ASE_DTYPE
                         else 'PROBLEM', 'environment', text)
    paths = sorted({o['model_path'] for o in observed})
    rep.findings.add('ok' if len(paths) == 1 else 'PROBLEM', 'environment',
                     f'model file {"; ".join(paths)}')
    # One file for every calculation, ASE and TorchSim: the SHA-256 the executors observed.
    files = [('model_sha256', 'SHA-256 of the model file', observed)]
    if rep.plan['mlip'].get('dispersion') is not None:
        d3 = [result['observed'] for case in D3_CASES for result in rep.good(case).values()]
        files.append(('dispersion_sha256', 'SHA-256 of the tables of D3', d3))
    for key, what, found in files:
        values = sorted({o.get(key) for o in found} - {None})
        missing = sum(1 for o in found if o.get(key) is None)
        verdict = 'PROBLEM' if len(values) > 1 else 'not observed' if missing or not found \
            else 'ok'
        rep.findings.add(verdict, 'environment', f'{what}: {", ".join(values) or "none"} '
                         f'({len(found) - missing} of {len(found)} calculations)')
    # The head is never chosen for the user: the executors check it, ASE and TorchSim must have
    # used the same one, and it is the one written in kwargs when one is written.
    requested = (rep.plan['mlip']['kwargs'] or {}).get('head')
    used = sorted({o['head'] for o in observed if o.get('head') is not None})
    heads = sorted({json.dumps(o['heads']) for o in observed if o.get('heads') is not None})
    missing = sum(1 for o in observed if o.get('head') is None)
    text = (f'head {", ".join(used) or "none"} of the heads {", ".join(heads) or "none"} '
            f'({len(observed) - missing} of {len(observed)} calculations); head written in '
            f'[mlip] kwargs: {requested if requested is not None else "none"}')
    wrong = requested is not None and used not in ([], [requested])
    verdict = 'PROBLEM' if len(used) > 1 or len(heads) > 1 or wrong \
        else 'not observed' if missing else 'ok'
    rep.findings.add(verdict, 'environment', text)


def check_acceleration(rep):
    """Require the observed kernels and packages in checks prepared for cuEquivariance."""
    if 'cueq_method' not in rep.plan:
        return  # Historical reports have no observations of the accelerator.
    versions = set()
    for case in rep.results:
        if case == QE_CASE:
            continue
        expected = not case.endswith('_e3nn')
        for name, result in rep.good(case).items():
            obs = result['observed']
            if obs.get('enable_cueq') is not expected or obs.get('dtype') != EXPECTED_DTYPE:
                raise ValueError(f'{case}/{name}: wrong accelerator or precision')
            if not expected:
                continue
            if obs.get('cueq_method') != CUEQ_METHOD:
                raise ValueError(f'{case}/{name}: expected cuEquivariance {CUEQ_METHOD}')
            packages = {key: value for key, value in obs['versions'].items()
                        if key.startswith('cuequivariance')}
            if not any(all(packages.get(key) for key in cueq_packages(cuda)) for cuda in (12, 13)):
                raise ValueError(f'{case}/{name}: missing cuEquivariance CUDA versions')
            versions.add(json.dumps(packages, sort_keys=True))
    if versions:
        rep.findings.add('ok' if len(versions) == 1 else 'PROBLEM', 'cuEquivariance',
                         f'{CUEQ_METHOD}, ' + ', '.join(sorted(versions)))


def check_gpu(rep):
    """The GPU of the job, from the samples of ``nvidia-smi``: used, and only one."""
    path = rep.out / GPU_FILE
    if not path.is_file():
        rep.findings.add('not observed', 'gpu', f'no {GPU_FILE} (nvidia-smi not found)')
        return
    rows = [row for row in csv.reader(path.read_text(encoding='utf-8').splitlines())
            if len(row) == 6 and not row[0].startswith('timestamp')]
    if not rows:
        rep.findings.add('not observed', 'gpu', f'{GPU_FILE} has no sample')
        return
    indices = sorted({row[1].strip() for row in rows})
    names = sorted({row[2].strip() for row in rows})
    use = max(float(row[3].split()[0]) for row in rows)
    memory = max(float(row[4].split()[0]) for row in rows)
    total = max(float(row[5].split()[0]) for row in rows)
    text = (f'{len(rows)} samples of {", ".join(names)}: utilization up to {use:.0f} %, '
            f'memory up to {memory:.0f} of {total:.0f} MiB')
    rep.findings.add('ok' if use > 0 else 'PROBLEM', 'gpu', text)
    if len(indices) > 1:
        rep.findings.add('note', 'gpu', f'the job sees {len(indices)} GPUs ({", ".join(indices)}): '
                         'one per job is the path checked')


def _array(result, key):
    return None if result[key] is None else np.asarray(result[key], dtype=float)


def compare_single_points(rep, case, reference, subject, tolerance='sp_'):
    """Energy, forces and stress of the single points of two cases, against the tolerances.

    ``tolerance`` is the prefix of the keys of ``TOLERANCES``: ``'sp_'``, or ``'d3_'`` for
    the single points with D3.
    """
    first, second = rep.good(case), rep.good(reference)
    names = sorted(set(first) & set(second))
    if not names:
        rep.findings.add('not observed', subject, f'no calculation ended well in both {case} '
                         f'and {reference}')
        return
    worst, without_stress = {}, []
    for name in names:
        a, b = first[name], second[name]
        differences = {'energy': abs(a['energy'] - b['energy']),
                       'forces': np.abs(_array(a, 'forces') - _array(b, 'forces')).max()}
        if a['stress'] is None or b['stress'] is None:
            without_stress.append(name)
        else:
            differences['stress'] = np.abs(_array(a, 'stress') - _array(b, 'stress')).max()
        for key, value in differences.items():
            if key not in worst or value > worst[key][0]:
                worst[key] = (float(value), name)
    text = '; '.join(f'max |d{key}| {value:.2e} (tol {TOLERANCES[tolerance + key]:.0e}, {name})'
                     for key, (value, name) in worst.items())
    if without_stress:
        text += (f'; stress not compared for {len(without_stress)} of {len(names)} (missing in '
                 f'{case} or {reference}: {", ".join(without_stress[:3])})')
    within = all(value <= TOLERANCES[tolerance + key] for key, (value, _) in worst.items())
    # A stress not compared is not a stress within the tolerance.
    verdict = 'PROBLEM' if not within else 'not observed' if without_stress else 'ok'
    rep.findings.add(verdict, subject, f'{len(names)} single points: {text}')


def check_benchmark(rep):
    """Compare the same inputs and report median synchronized times, including slowdowns."""
    environments = set()
    for backend in BENCHMARKS:
        reference, accelerated = f'{backend}_e3nn', f'{backend}_cueq'
        first, second = rep.good(reference), rep.good(accelerated)
        if not first or not second:
            rep.findings.add('not observed', backend, 'missing benchmark results')
            continue
        if first.keys() != second.keys():
            raise ValueError(f'{backend}: unmatched structures')
        for name in first:
            a, b = first[name], second[name]
            path = rep.out / reference / name / STRUCTURE_FILE
            if not (a['input_sha256'] == b['input_sha256'] == file_sha256(path)
                    == file_sha256(rep.out / accelerated / name / STRUCTURE_FILE)):
                raise ValueError(f'{backend}/{name}: different input structures')
            atoms = len(read_extxyz_text(path.read_text(encoding='utf-8')))
            for result in (a, b):
                obs = result['observed']
                versions = obs['versions']
                environments.add((obs['device'], versions['torch'], versions['mace-torch'],
                                  versions['torch-sim-atomistic'], versions['atombatch']))
                for key, shape in (('energy', ()), ('forces', (atoms, 3)), ('stress', (3, 3))):
                    values = _array(result, key)
                    if values is None or values.shape != shape or not np.isfinite(values).all():
                        raise ValueError(f'{backend}/{name}: invalid {key}')
        if len(environments) != 1:
            raise ValueError('the benchmark requires the same device and software versions')
        compare_single_points(rep, accelerated, reference, f'{backend} cuEq/e3nn')
        times = []
        for case, results in ((reference, first), (accelerated, second)):
            samples = np.asarray(next(iter(results.values()))['batch_seconds'])
            if (samples.shape != (rep.plan['repeats'],) or not np.isfinite(samples).all()
                    or np.any(samples <= 0)):
                raise ValueError(f'{case}: invalid times')
            times.append(float(np.median(samples)))
        rep.findings.add('note', 'times', f'{backend}, {len(first)} structures, median '
                         f'e3nn {times[0]:.6g} s, cuEq {times[1]:.6g} s, '
                         f'speedup x{times[0] / times[1]:.3f}, '
                         f'wall {rep.wall(reference)} / {rep.wall(accelerated)} s')


def _model_calls(rep, case):
    found = _MODEL_CALLS.findall(rep.log(case))
    return found[-1] if found else 'not printed'


def check_times(rep):
    """Time of each case run, and the gain of the batch over one calculation at a time."""
    for batch, sequence in (('sp_batch', 'sp_sequence'), ('relax_batch', 'relax_sequence')):
        t_batch, t_sequence = rep.wall(batch), rep.wall(sequence)
        if t_batch is None or t_sequence is None:
            rep.findings.add('not observed', 'times', f'{batch} or {sequence} not run')
            continue
        n = len(rep.plan['cases'][batch])
        rep.findings.add('ok', 'times', f'{n} calculations: {batch} {t_batch:.1f} s, {sequence} '
                         f'{t_sequence:.1f} s (x{t_sequence / t_batch:.2f}); model calls of '
                         f'{batch} {_model_calls(rep, batch)}')
    t_ase = rep.wall('sp_ase')
    if t_ase is not None:
        elapsed = [r['elapsed'] for r in rep.good('sp_ase').values()]
        mean = f', {np.mean(elapsed):.1f} s per calculation with the loading of the model' \
            if elapsed else ''
        rep.findings.add('ok', 'times', f'sp_ase {t_ase:.1f} s{mean}')


def _fixed_moved(result, structure):
    """Fixed cartesian components and their largest displacement, in angstrom."""
    flags = structure.site_properties.get(IF_POS)
    if flags is None:
        return 0, 0.0
    fixed = np.asarray(flags, dtype=int) == 0
    moved = np.abs(np.asarray(result['positions']) - structure.cart_coords)
    return int(fixed.sum()), float(moved[fixed].max()) if fixed.any() else 0.0


def check_relaxations(rep):
    """Relaxations in a batch against one at a time; constraints; the fallback on ``FIRE2``."""
    batch, sequence = rep.good('relax_batch'), rep.good('relax_sequence')
    names = sorted(set(batch) & set(sequence))
    if not names:
        rep.findings.add('not observed', 'relax', 'no relaxation ended well in both cases')
        return
    states, steps, d_energy, d_positions = [], [], (0.0, '-'), (0.0, '-')
    for name in names:
        a, b = batch[name], sequence[name]
        if (a['geometry'], a['stop_reason'], a['fallback']) != \
                (b['geometry'], b['stop_reason'], b['fallback']):
            states.append(f'{name}: {a["geometry"]}/{a["fallback"]} against '
                          f'{b["geometry"]}/{b["fallback"]}')
        if a['steps'] != b['steps']:
            steps.append(f'{name} {a["steps"]["total"]}/{b["steps"]["total"]}')
        energy = abs(a['energy'] - b['energy'])
        positions = float(np.abs(np.asarray(a['positions']) - np.asarray(b['positions'])).max())
        d_energy = max(d_energy, (energy, name), key=lambda x: x[0])
        d_positions = max(d_positions, (positions, name), key=lambda x: x[0])
    for state in states:
        rep.findings.add('PROBLEM', 'relax', f'other state in a batch: {state}')
    within = d_energy[0] <= TOLERANCES['relax_energy'] and \
        d_positions[0] <= TOLERANCES['relax_positions']
    converged = sum(1 for name in names if batch[name]['geometry'] == 'converged')
    rep.findings.add('ok' if within else 'PROBLEM', 'relax',
                     f'{len(names)} relaxations ({converged} converged): max |dE| '
                     f'{d_energy[0]:.2e} eV ({d_energy[1]}, tol {TOLERANCES["relax_energy"]:.0e}),'
                     f' max |dposition| {d_positions[0]:.2e} angstrom ({d_positions[1]}, tol '
                     f'{TOLERANCES["relax_positions"]:.0e})')
    if steps:
        rep.findings.add('note', 'relax', f'steps (batch/one at a time) differ for {len(steps)}: '
                         f'{", ".join(steps[:5])}')
    moved, fixed = [], 0
    for case, results in (('relax_batch', batch), ('relax_sequence', sequence)):
        for name, result in results.items():
            structure = read_extxyz_text((rep.out / case / name / STRUCTURE_FILE).read_text())
            count, shift = _fixed_moved(result, structure)
            fixed += count
            if shift > TOLERANCES['fixed_positions']:
                moved.append(f'{case}/{name} {shift:.1e} angstrom')
    if moved:
        rep.findings.add('PROBLEM', 'relax', 'fixed components moved: ' + ', '.join(moved[:5]))
    else:
        rep.findings.add('ok' if fixed else 'not observed', 'relax',
                         f'none of {fixed} fixed cartesian components moved (tol '
                         f'{TOLERANCES["fixed_positions"]:.0e} angstrom)')
    # The fallback is observed only when FIRE2 made steps: a copy whose BFGSLineSearch
    # converges exactly at maxsteps has no fallback.
    name = rep.plan['fallback']['name']
    found = {case: rep.good(case).get(name) or {} for case in RELAX_CASES}
    text = '; '.join(f'{case}: fallback {result.get("fallback")}, steps {result.get("steps")}'
                     for case, result in found.items())
    if all(result.get('fallback') and result['steps']['FIRE2'] > 0 for result in found.values()):
        rep.findings.add('ok', 'relax', f'{name}: FIRE2 ran after BFGSLineSearch ({text})')
    else:
        rep.findings.add('not observed', 'relax', f'{name}: no fallback on FIRE2 ({text}): '
                         'prepare again with a smaller --fallback-maxsteps (e.g. 1)')


def check_memory(rep):
    """The batch beyond the memory of the GPU: halved calls, no calculation failed out of
    memory, and copies with one energy."""
    if not rep.ran('oom'):
        rep.findings.add('not observed', 'oom', 'not run')
        return
    halvings = _OUT_OF_MEMORY.findall(rep.log('oom'))
    atoms = rep.plan['oom']['atoms']
    unfinished = [result for result in rep.results['oom'].values()
                  if result is None or not result['ok']]
    out_of_memory = sum(1 for result in unfinished
                        if result is not None and 'out of memory' in result['error'])
    if halvings and not out_of_memory:
        rep.findings.add('ok', 'oom', f'{len(halvings)} calls halved; the first on '
                         f'{halvings[0][1]} atoms, max_atoms learned {halvings[-1][2]}')
    elif halvings:
        rep.findings.add('PROBLEM', 'oom', f'{len(halvings)} calls halved, max_atoms learned '
                         f'{halvings[-1][2]}, but {out_of_memory} calculations still failed out '
                         'of memory')
    elif out_of_memory:
        rep.findings.add('PROBLEM', 'oom', f'the GPU ran out of memory with {atoms} atoms but no '
                         f'call was halved: the error was not recognised ({out_of_memory} '
                         'calculations failed out of memory)')
    elif unfinished:
        rep.findings.add('not observed', 'oom', f'no call ran out of memory with {atoms} atoms; '
                         f'{len(unfinished)} calculations did not end well, for other reasons')
    else:
        rep.findings.add('not observed', 'oom', f'no call ran out of memory with {atoms} '
                         'atoms: prepare again with more --oom-copies')
    energies = [r['energy'] for r in rep.good('oom').values()]
    if energies:
        spread = max(energies) - min(energies)
        rep.findings.add('ok' if spread <= TOLERANCES['sp_energy'] else 'PROBLEM', 'oom',
                         f'{len(energies)} copies of one structure: energies within '
                         f'{spread:.2e} eV (tol {TOLERANCES["sp_energy"]:.0e})')


def check_dispersion(rep):
    """D3: in a batch against one at a time, and its contribution to the single points.

    The contribution of D3 to a structure is its single point with D3 (``d3_batch``) minus the
    one without (``sp_batch``), the same model in the same batch otherwise. D3 attracts: the
    contribution is finite and negative on every structure. Its spread over the structures is
    how much D3 changes the relative energies of the PES; it is reported, with no tolerance.
    """
    if 'd3_batch' not in rep.plan['cases']:
        return
    compare_single_points(rep, 'd3_batch', 'd3_sequence', 'd3 batch/sequence', tolerance='d3_')
    with_d3, without = rep.good('d3_batch'), rep.good('sp_batch')
    names = sorted(set(with_d3) & set(without))
    if not names:
        rep.findings.add('not observed', 'd3', 'no single point ended well in both d3_batch and '
                         'sp_batch')
        return
    applied = [name for name in names if 'dispersion_sha256' in with_d3[name]['observed']
               and 'dispersion_sha256' not in without[name]['observed']]
    if len(applied) < len(names):
        rep.findings.add('PROBLEM', 'd3', f'D3 observed in {len(applied)} of {len(names)} '
                         'single points of d3_batch, or also in sp_batch')
    energy = np.array([with_d3[name]['energy'] - without[name]['energy'] for name in names])
    forces = max(float(np.abs(_array(with_d3[name], 'forces') - _array(without[name], 'forces'))
                       .max()) for name in names)
    bad = [name for name, value in zip(names, energy) if not (math.isfinite(value) and value < 0)]
    text = (f'{len(names)} single points: contribution of D3 from {energy.min():.4f} to '
            f'{energy.max():.4f} eV (spread {energy.max() - energy.min():.4f} eV over the '
            f'structures); max |dF| {forces:.4f} eV/angstrom')
    if bad:
        rep.findings.add('PROBLEM', 'd3', f'{text}; not finite or not negative: '
                         f'{", ".join(bad[:5])}')
    else:
        rep.findings.add('ok', 'd3', text)


def check_qe_geometries(rep):
    """Diagnostic: the forces of the MLIP on the geometries relaxed by pw.x, as notes.

    On a geometry that pw.x relaxed, its forces on the free components are below its threshold:
    the forces of the MLIP on the same components tell whether the model still sees a slope
    there. Only the components free in the relaxation of pw.x count (z only for the PES). The
    difference with the forces of pw.x is given only when they act on that same geometry.
    Every finding is a ``note``, failures included: the diagnostic is not part of the check.
    """
    if QE_CASE not in rep.plan['cases']:
        return
    if not rep.ran(QE_CASE):
        rep.findings.add('note', QE_SUBJECT, f'{QE_CASE} not run (no wall.txt)')
        return
    for name, result in rep.results[QE_CASE].items():
        if result is None:
            rep.findings.add('note', QE_SUBJECT, f'{name}: no {RESULT_FILE}')
            continue
        if not result['ok']:
            rep.findings.add('note', QE_SUBJECT, f'{name}: failed: {result.get("error")}')
            continue
        reference = json.loads((rep.out / QE_CASE / name / QE_REFERENCE).read_text(
            encoding='utf-8'))
        mismatch = geometry_mismatch((result['cell'], result['symbols'], result['positions']),
                                     (reference['cell'], reference['symbols'],
                                      reference['positions']), SAME_GEOMETRY)
        if mismatch:
            rep.findings.add('note', QE_SUBJECT, f'{name}: not compared, the MLIP did not '
                             f'compute the geometry of pw.x ({mismatch})')
            continue
        free = np.asarray(reference['if_pos'], dtype=int) == 1
        if not free.any():
            rep.findings.add('note', QE_SUBJECT, f'{name}: no component free in pw.x')
            continue
        axes = 'z only' if not free[:, :2].any() else 'x, y, z'
        mlip = np.asarray(result['forces'])[free]
        model = 'MLIP + D3' if 'dispersion_sha256' in result['observed'] else 'MLIP'
        text = (f'{name} ({reference["geometry"]} in pw.x), {free.sum()} free components '
                f'({axes}): {model} max |F| {np.abs(mlip).max():.4f} eV/angstrom')
        if reference['forces'] is None:
            text += f'; no difference with pw.x: {reference["forces_note"]}'
        else:
            qe = np.asarray(reference['forces'])[free]
            text += (f', pw.x max |F| {np.abs(qe).max():.4f}, max |F MLIP - F pw.x| '
                     f'{np.abs(mlip - qe).max():.4f}')
        dtype = result['observed'].get('dtype')
        if dtype != EXPECTED_DTYPE:
            text += f'; dtype {dtype}, not {EXPECTED_DTYPE}'
        rep.findings.add('note', QE_SUBJECT, text)


def outcome(findings):
    """``PASS``, ``INCOMPLETE`` or ``FAIL`` of the check, and its exit status.

    A ``PROBLEM`` fails it; a topic of the check not observed leaves it incomplete. The
    findings of the diagnostic on the geometries of pw.x never decide it.
    """
    items = [item for item in findings.items if item[1] != QE_SUBJECT]
    if any(verdict == 'PROBLEM' for verdict, _, _ in items):
        return 'FAIL', 1
    missing = sorted({subject for verdict, subject, _ in items if verdict == 'not observed'})
    if missing:
        return f'INCOMPLETE (not observed: {", ".join(missing)})', 2
    return 'PASS', 0


def make_report(out):
    """The checks of the folder of a check, without printing."""
    rep = CheckReport(out)
    common = (('cases', check_failures, ()), ('environment', check_environment, ()),
              ('gpu', check_gpu, ()), ('cuEquivariance', check_acceleration, ()))
    protocol = (('sp TorchSim/ASE', compare_single_points,
                 ('sp_batch', 'sp_ase', 'sp TorchSim/ASE')),
                ('sp batch/sequence', compare_single_points,
                 ('sp_batch', 'sp_sequence', 'sp batch/sequence')),
                ('times', check_times, ()),
                ('relax', check_relaxations, ()),
                ('oom', check_memory, ()),
                ('d3', check_dispersion, ()),
                (QE_SUBJECT, check_qe_geometries, ()))
    if 'calls' in rep.plan:
        protocol = (('benchmark', check_benchmark, ()),)
    for subject, check, args in common + protocol:
        try:
            check(rep, *args)
        except Exception as error:  # a malformed file: reported, not hidden
            rep.findings.add('note' if subject == QE_SUBJECT else 'PROBLEM', subject,
                             f'the check stopped on a malformed file: '
                             f'{type(error).__name__}: {error}')
    return rep


def report(args):
    """Command ``report``: what the files of a check tell, with verdicts. Read only."""
    rep = make_report(args.out)
    dispersion = rep.plan['mlip'].get('dispersion')
    print(f'Check {rep.out}: run {rep.plan["run"]}, system {rep.plan["system"]}, model '
          f'{rep.plan["mlip"]["type"]} {rep.plan["mlip"]["path"]}'
          + (f', D3 tables {dispersion}' if dispersion else ''))
    print('\nVerdicts:')
    width = max((len(subject) for _, subject, _ in rep.findings.items), default=0)
    for verdict, subject, text in rep.findings.items:
        print(f'  {verdict:<12} {subject:<{width}}  {text}')
    counts = {v: sum(1 for item in rep.findings.items if item[0] == v) for v in VERDICTS}
    print('RESULT: ' + ', '.join(f'{n} {v}' for v, n in counts.items()))
    text, status = outcome(rep.findings)
    print(f'CHECK OF THE ENGINE: {text}')
    return status


# --- compare -------------------------------------------------------------------------------

def read_run(run):
    """Engine, document of the system and folder of the system of a run.

    The settings and ``system.json`` are read as plain files: a run of pw.x made with an
    earlier version of the package may have keys that this version refuses.
    """
    run_dir = Path(run).resolve()
    with open(run_dir / 'config.toml', 'rb') as stream:
        engine = tomllib.load(stream).get('interface', {}).get('engine', 'qe')
    found = sorted(run_dir.glob('systems/*/system.json'))
    if len(found) != 1:
        raise RunError(f'{run_dir}: {len(found)} systems/*/system.json, one expected')
    document = json.loads(found[0].read_text(encoding='utf-8'))['document'] or {}
    return engine, document, found[0].parent


def shear_tolerance(run):
    """``tol`` of the string method of a run (``[interface.shear.mep]``), the default if unset."""
    from triboworkflow.core.settings.schema import SHEAR_MEP

    with open(Path(run).resolve() / 'config.toml', 'rb') as stream:
        mep = tomllib.load(stream).get('interface', {}).get('shear', {}).get('mep', {})
    return float(mep.get('tol', SHEAR_MEP['tol']))


def interface_mismatch(first, second):
    """Why the initial interfaces of two documents are not one, or None when they are.

    One interface has the same cell, the same species in the same order, each atom in the
    same slab (``interface_region``, when both have it) and the same positions, periodic
    images allowed, within ``SAME_INTERFACE`` angstrom.
    """
    from pymatgen.core import Structure

    found = [_get(document, 'structure', 'init', 'interface') for document in (first, second)]
    if None in found:
        return 'structure.init.interface missing'
    a, b = (Structure.from_dict(entry) for entry in found)
    mismatch = geometry_mismatch(geometry_of(a), geometry_of(b), SAME_INTERFACE)
    if mismatch:
        return mismatch
    regions = [s.site_properties.get('interface_region') for s in (a, b)]
    if None not in regions and regions[0] != regions[1]:
        return 'atoms in other slabs'
    return None


def _sorted_positions(positions):
    # Sorted on rounded coordinates: positions that differ only by the rounding of the machine
    # (0 and 4e-16) keep the same order in both runs.
    return np.array(sorted(positions, key=lambda p: [round(x, 6) for x in p]), dtype=float)


def highsym_mismatch(first, second):
    """Why two documents do not have the same high-symmetry positions of the interface, or None
    when they have.

    The PES, and the shear strength taken from it, are interpolated on the positions of
    ``highsym.inter_all`` (site -> positions ``[x, y]`` replicated in the cell, angstrom): two
    runs with other positions give other indicators on the same energies. The same positions
    are the same sites, the same number of positions per site, and the same positions in any
    order, within ``SAME_HIGHSYM``.
    """
    found = [_get(document, 'highsym', 'inter_all') for document in (first, second)]
    if None in found:
        return 'highsym.inter_all missing'
    counts = [{site: len(positions) for site, positions in entry.items()} for entry in found]
    if counts[0] != counts[1]:
        totals = [sum(count.values()) for count in counts]
        if totals[0] != totals[1]:
            return f'highsym.inter_all: {totals[0]} and {totals[1]} positions'
        return f'highsym.inter_all: positions per site {counts[0]} and {counts[1]}'
    for site in sorted(found[0]):
        shift = float(np.abs(_sorted_positions(found[0][site])
                             - _sorted_positions(found[1][site])).max())
        if shift > SAME_HIGHSYM:
            return f'highsym.inter_all: positions of {site} up to {shift:.1e} angstrom apart'
    return None


def geometry_of(structure):
    """``(cell, symbols, cartesian positions)`` of a pymatgen structure, in angstrom."""
    return (structure.lattice.matrix, [site.specie.symbol for site in structure],
            structure.cart_coords)


def geometry_mismatch(first, second, tolerance):
    """Why two periodic geometries are not one, or None when they are.

    Each geometry is ``(cell, symbols, cartesian positions)``, in angstrom. One geometry has
    the same atoms in the same order, the same cell and the same positions, periodic images
    allowed, all within ``tolerance``.
    """
    (cell_a, symbols_a, positions_a), (cell_b, symbols_b, positions_b) = first, second
    if list(symbols_a) != list(symbols_b):
        return 'other atoms, or in another order'
    cell_a, cell_b = np.asarray(cell_a, dtype=float), np.asarray(cell_b, dtype=float)
    if np.abs(cell_a - cell_b).max() > tolerance:
        return 'other cells'
    delta = (np.asarray(positions_a, dtype=float) - np.asarray(positions_b, dtype=float)) \
        @ np.linalg.inv(cell_a)
    delta -= np.round(delta)
    shift = float(np.linalg.norm(delta @ cell_a, axis=1).max())
    if shift > tolerance:
        return f'positions up to {shift:.1e} angstrom apart'
    return None


def _relative(found, reference):
    """``|found - reference| / |reference|``: 0 when both are 0, infinite when only the
    reference is."""
    if reference == 0:
        return 0.0 if found == 0 else math.inf
    return abs(found - reference) / abs(reference)


def _get(document, *keys):
    for key in keys:
        if not isinstance(document, dict) or key not in document:
            return None
        document = document[key]
    return document


def corrugation(document):
    """Corrugation of the static PES per area, J/m^2: highest minus lowest site, or None."""
    rows = _get(document, 'pes_scf', 'energy', 'grid', 'hs_unique_jm2')
    if not rows:
        return None
    energies = [row[3] for row in rows]
    return max(energies) - min(energies)


def relative_to_lowest(pairs):
    """``{key: energy - lowest energy}`` of ``(key, energy)`` pairs, or None without pairs."""
    if not pairs:
        return None
    lowest = min(energy for _, energy in pairs)
    return {key: energy - lowest for key, energy in pairs}


def pes_shape(document):
    """Energy of each site of the static PES with respect to the lowest one, J/m^2, or None."""
    rows = _get(document, 'pes_scf', 'energy', 'grid', 'hs_unique_jm2')
    return relative_to_lowest([(row[0], row[3]) for row in rows or []])


def ppes_shape(document, kind, site):
    """Energy per area of each shift of the PPES with respect to the lowest one, J/m^2, by the
    shift rounded to 1e-6 angstrom, or None."""
    rows = _get(document, 'ppes', kind, 'energy', site, 'ppes_jm2')
    return relative_to_lowest([(round(shift, 6), energy) for shift, energy in rows or []])


def interface_distance(document, kind, site):
    """Distance between the slabs of the interface a PPES starts from (angstrom), or None."""
    from triboworkflow.workflows.interface.outputs import slab_distance
    from triboworkflow.workflows.interface.ppes import interface_entry

    interface = _get(document, *interface_entry(kind, site))
    return None if interface is None else slab_distance(interface)


def ppes_minimum(document, kind, site):
    """Distance between the slabs at the minimum of the fitted PPES (angstrom) and its depth
    (J/m^2), or None without the energies of the PPES.

    The fit is the one of the entry (``uber``). A PPES written without it (``fit = "none"``)
    is fitted here, on the same energies and as the step fits them, so that both runs of a
    comparison are read in the same way."""
    from pymatgen.core import Structure

    from triboworkflow.vendored.physics.base.solidstate import get_cell_info
    from triboworkflow.vendored.physics.base.units import Converter
    from triboworkflow.vendored.physics.tribology.ppes import PPES
    from triboworkflow.workflows.interface.outputs import slab_distance
    from triboworkflow.workflows.interface.ppes import interface_entry

    values = _get(document, 'ppes', kind, 'energy', site)
    interface = _get(document, *interface_entry(kind, site))
    if values is None or 'ppes_ev' not in values or interface is None:
        return None
    # The entries keep g and l of the UBER fit, not s0, the shift of its minimum: the same
    # data are fitted again as the step fits them (shifts >= 0, same starting point). The step
    # checks that g and l come back to 1e-9; another machine gives them a few 1e-9 apart, so
    # here g is the one written, if there is one, and only s0 is taken from the fit.
    data = np.array(values['ppes_ev'], dtype=float)
    data = data[data[:, 0] >= 0.0, :]
    if len(data) < 3:  # the UBER fit has three parameters: the indicator is missing
        return None
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        popt, _ = PPES(data).fit(method='uber', p0=[-min(data[:, 1]), 0.75, 0])
    distance = slab_distance(interface)
    # g is in eV per cell: per area of the interface as the step converts its energies.
    area, _ = get_cell_info(Structure.from_dict(interface).lattice.matrix)
    g = values['uber']['g'] if 'uber' in values else float(popt[0])
    return (None if distance is None else distance + float(popt[2])), \
        Converter.eV_to_Jm2(g, area * 1e-20)


def indicators(qe, mlip, shear_tols=(None, None)):
    """Rows of the comparison of two documents of one interface.

    Each row is ``(indicator, pw.x, MLIP, |difference|, relative difference, tolerance,
    within)``. ``within`` is True or False, or None when a value is missing; the rows whose
    tolerance is ``REPORTED`` are shown only and have no ``within``. Every key of either
    document (kind, site, path) gives a row, so that one missing on a side is seen.

    ``shear_tols`` are the ``tol`` of the string method that each run asked (pw.x, MLIP). The
    shear strength along a path whose string stopped at ``nstepmax`` without reaching it is
    shown but has no ``within``: the entry is written like a converged one (see the notes of the
    step ``shear``), so a verdict of ``yes`` would rest on a path that is not a minimum one.
    """
    rows = []

    def number(name, a, b, tolerance, absolute=False):
        shown = f'{tolerance:g} A' if absolute else f'{tolerance:.0%}'
        if a is None or b is None:
            rows.append((name, a, b, None, None, shown, None))
            return
        relative = None if absolute else _relative(b, a)
        # A Python bool, also for values from numpy: verdict and _show test for one.
        within = bool(abs(b - a) <= tolerance if absolute else relative <= tolerance)
        rows.append((name, a, b, abs(b - a), relative, shown, within))

    def reported(name, a, b):
        both = isinstance(a, float) and isinstance(b, float)
        rows.append((name, a, b, abs(b - a) if both else None, None, REPORTED, None))

    def keys(*path):
        return sorted(set(_get(qe, *path) or {}) | set(_get(mlip, *path) or {}))

    for key in ('min_site', 'max_site'):
        a, b = _get(qe, 'pes_scf', 'energy', key), _get(mlip, 'pes_scf', 'energy', key)
        rows.append((f'pes_scf {key}', a, b, None, None, 'same',
                     None if a is None or b is None else a == b))
    number('pes_scf corrugation (J/m^2)', corrugation(qe), corrugation(mlip),
           QE_TOLERANCES['corrugation'])
    # Each family of indicators is required: one missing in both runs is a row with no values.
    kinds = keys('adhesion')
    for kind in kinds:
        for site in ('min_site', 'max_site'):
            number(f'adhesion {kind} {site} (J/m^2)',
                   _get(qe, 'adhesion', kind, site, 'adhesion_energy_jm2'),
                   _get(mlip, 'adhesion', kind, site, 'adhesion_energy_jm2'),
                   QE_TOLERANCES['adhesion'])
    if not kinds:
        number('adhesion (J/m^2)', None, None, QE_TOLERANCES['adhesion'])
    curves = [(kind, site) for kind in keys('ppes') for site in keys('ppes', kind, 'energy')]
    for kind, site in curves:
        a, b = ppes_minimum(qe, kind, site), ppes_minimum(mlip, kind, site)
        number(f'ppes {kind} {site} minimum (angstrom)', a and a[0], b and b[0],
               QE_TOLERANCES['ppes_position'], absolute=True)
        number(f'ppes {kind} {site} depth (J/m^2)', a and a[1], b and b[1],
               QE_TOLERANCES['ppes_depth'])
    if not curves:
        number('ppes minimum (angstrom)', None, None, QE_TOLERANCES['ppes_position'],
               absolute=True)
        number('ppes depth (J/m^2)', None, None, QE_TOLERANCES['ppes_depth'])
    paths = keys('shearstr')
    for path in paths:
        number(f'shear strength {path} (GPa)',
               _get(qe, 'shearstr', path, 'shear_strength_GPa'),
               _get(mlip, 'shearstr', path, 'shear_strength_GPa'),
               QE_TOLERANCES['shear_strength'])
        stopped = [side for side, document, asked in (('pw.x', qe, shear_tols[0]),
                                                       ('MLIP', mlip, shear_tols[1]))
                   if asked is not None and (_get(document, 'shearstr', path, 'tol') or 0) > asked]
        if stopped:
            name, *shown, _ = rows[-1]
            rows[-1] = (f'{name}, string not converged in {" and ".join(stopped)}', *shown, None)
    if not paths:
        number('shear strength (GPa)', None, None, QE_TOLERANCES['shear_strength'])
    # The shape, without a tolerance: each engine with respect to the lowest of its own curve.
    order = []
    for document in (qe, mlip):
        data = _get(document, 'pes_scf', 'data') or {}
        order.append(' < '.join(sorted(data, key=lambda s: data[s]['output']['energy'])))
    reported('pes_scf order of the sites', order[0], order[1])
    shapes = [pes_shape(document) or {} for document in (qe, mlip)]
    for site in sorted(set(shapes[0]) | set(shapes[1])):
        reported(f'pes_scf {site} - lowest (J/m^2)', shapes[0].get(site), shapes[1].get(site))
    for kind, site in curves:
        # A shift moves the slab on top from the interface that each engine relaxed: the
        # same shift is at another distance when those interfaces differ.
        reported(f'ppes {kind} {site} distance between the slabs at shift 0 (angstrom)',
                 *(interface_distance(document, kind, site) for document in (qe, mlip)))
        shapes = [ppes_shape(document, kind, site) or {} for document in (qe, mlip)]
        for shift in sorted(set(shapes[0]) | set(shapes[1])):
            reported(f'ppes {kind} {site} {shift:+g} A - lowest (J/m^2)',
                     shapes[0].get(shift), shapes[1].get(shift))
    return rows


def verdict(rows):
    """The last line of ``compare`` and its exit status: 0 with a verdict, 2 when incomplete."""
    outside = [row[0] for row in rows if row[-1] is False]
    missing = [row[0] for row in rows if row[5] != REPORTED and row[-1] is None]
    if outside:
        return ('no, outside: ' + ', '.join(outside)
                + (f'; missing: {", ".join(missing)}' if missing else '')), 0
    if missing:
        return 'incomplete, missing: ' + ', '.join(missing), 2
    return 'yes', 0


def _show(value):
    if value is None:
        return '-'
    if isinstance(value, bool):
        return 'yes' if value else 'no'
    return f'{value:.4g}' if isinstance(value, float) else str(value)


def pwx_magnetization(calculation):
    """``(total, absolute)`` magnetization of a calculation of pw.x, in Bohr magnetons per cell.

    Read from its record or, for a record written before the package kept them, from the
    last SCF cycle of its output. ``(None, None)`` without spin polarization or output.
    """
    from triboworkflow.engines.qe.results import read_pw_values

    record = json.loads((calculation / 'record.json').read_text(encoding='utf-8'))
    output = (record.get('results') or {}).get('output') or {}
    if 'total_magnetization' in output:
        return output['total_magnetization'], output.get('absolute_magnetization')
    if not (calculation / 'output.pwo').is_file():
        return None, None
    values = read_pw_values(calculation / 'output.pwo', 'scf')
    return values.total_magnetization, values.absolute_magnetization


def magnetization_notes(system):
    """Lines that tell where the calculations of pw.x combined in an indicator disagree in
    magnetization, as the analyses of the package check it, or none.

    The static and the relaxed PES compare the lateral shifts of the interface, the adhesion
    the two interfaces with their slabs. Energies of calculations in different magnetic states
    are not comparable, so a disagreement here puts the indicators built on them in doubt.
    """
    from triboworkflow.workflows.interface.magnetization import interface_problems, spread_problems

    found = []
    for step in ('pes_scf', 'pes', 'adhesion'):
        moments = {path.parent.name: pwx_magnetization(path.parent)
                   for path in sorted((system / step).glob('*/record.json'))}
        if step == 'adhesion':
            labels = ('interface_min', 'interface_max', 'bot_slab', 'top_slab')
            problems = (interface_problems(moments, labels[:2])
                        if all(label in moments for label in labels) else [])
        else:
            problems = spread_problems(moments)
        found += [f'  {step}: {problem}' for problem in problems]
    if not found:
        return []
    return ['', 'Magnetization of the pw.x calculations combined by the indicators (Bohr '
            'magnetons per cell; the sign of the total is ignored):', *found,
            'Calculations in different magnetic states give energies that are not comparable: '
            'the indicators built on them may not describe one state. A diagnostic, not part of '
            'this verdict.']


def compare(args):
    """Command ``compare``: the indicators of one interface with pw.x and with the MLIP."""
    (engine_qe, qe, qe_system), (engine_mlip, mlip, _) = (read_run(args.qe_run),
                                                          read_run(args.mlip_run))
    if engine_qe != 'qe' or engine_mlip != ENGINE:
        raise RunError(f'engines {engine_qe!r} and {engine_mlip!r}: the first run must be of '
                       f'"qe", the second of {ENGINE!r}')
    mismatch = interface_mismatch(qe, mlip)
    if mismatch:
        raise RunError(f'the two runs do not have the same interface ({mismatch}): they are '
                       'not comparable')
    mismatch = highsym_mismatch(qe, mlip)
    if mismatch:
        raise RunError(f'the two runs do not have the same high-symmetry positions ({mismatch}): '
                       'analyse the older run again with this version of the package (match and '
                       'the steps after it)')
    rows = indicators(qe, mlip, (shear_tolerance(args.qe_run), shear_tolerance(args.mlip_run)))
    print(f'pw.x {Path(args.qe_run).resolve()}\nMLIP {Path(args.mlip_run).resolve()}\n')
    width = max(len(row[0]) for row in rows)
    print(f'  {"indicator":<{width}}  {"pw.x":>12}  {"MLIP":>12}  {"|difference|":>12}  '
          f'{"relative":>9}  {"tolerance":>9}  within')
    for name, a, b, absolute, relative, tolerance, within in rows:
        print(f'  {name:<{width}}  {_show(a):>12}  {_show(b):>12}  {_show(absolute):>12}  '
              f'{_show(relative):>9}  {tolerance:>9}  {_show(within)}')
    for line in magnetization_notes(qe_system):
        print(line)
    print('\nThe forces of the MLIP on the geometries of pw.x are in mlip_check.py report '
          f'(case {QE_CASE}): a diagnostic, not part of this verdict.')
    text, status = verdict(rows)
    print(f'RESULT: model sufficient for this interface: {text}')
    return status


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('prepare', help='write the cases of the check from the calculations of '
                       'a run with the MLIP (login node)')
    p.add_argument('run', help='folder of a run with [interface] engine = "mlip-torchsim", '
                   'its steps pes and pes_scf prepared')
    p.add_argument('out', help='new folder of the check')
    p.add_argument('--copies', type=int, default=1, help='copies of each single point and '
                   'relaxation (default 1)')
    p.add_argument('--sp-step', default='pes_scf', help='step of the single points')
    p.add_argument('--relax-step', default='pes', help='step of the relaxations')
    p.add_argument('--fallback-maxsteps', type=int, default=5, help='maxsteps of the copy that '
                   'falls back on FIRE2, fewer than the steps BFGSLineSearch needs to converge '
                   '(default 5)')
    p.add_argument('--oom-repeat', type=int, default=4, help='the structure of oom is repeated '
                   'N x N in the plane (default 4)')
    p.add_argument('--oom-copies', type=int, default=200, help='copies in the batch of oom '
                   '(default 200)')
    p.add_argument('--qe-run', help='a run of pw.x of the same interface: adds the case '
                   f'{QE_CASE}, the single points of the MLIP on its relaxed geometries')
    p = sub.add_parser('benchmark', help='prepare the cuEquivariance comparison on one GPU')
    p.add_argument('run', help='mlip-torchsim run with the single points prepared')
    p.add_argument('out', help='new folder of the comparison')
    p.add_argument('--sp-step', default='pes_scf')
    p.add_argument('--repeats', type=int, default=5, help='timed evaluations after warm-up')
    p.add_argument('--batch-size', type=int, default=64, help='structures in the large batch')
    p = sub.add_parser('report', help='what the files of a check tell, with verdicts')
    p.add_argument('out', help='folder of the check, after run.sh')
    p = sub.add_parser('compare', help='indicators of one interface with pw.x and with the '
                       'MLIP')
    p.add_argument('qe_run', help='folder of the run with pw.x')
    p.add_argument('mlip_run', help='folder of the run with the MLIP')
    args = parser.parse_args(argv)
    try:
        return {'prepare': prepare, 'benchmark': benchmark, 'report': report,
                'compare': compare}[args.command](args)
    except (OSError, ValueError, RunError) as error:  # settings, runs, files of the check
        print(f'Error: {error}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
