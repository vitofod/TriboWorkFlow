# Author: Vito Foderà
# Created: 2026-11-14

"""Executor of MLIP calculations with ASE: one structure, a single point or a relaxation.

A script, not a part of the workflow code. It runs in the Python environment of the MLIP
(``torch`` and the library of the model), which is not the one of the workflow, so it imports
only the standard library, ``ase`` (with ``numpy``) and the calculator named in the job. It
never imports ``triboworkflow``. The workflow starts it in the directory of a calculation::

    <python of the MLIP environment> ase_run.py job.json

and reads ``result.json`` when it ends. The executor of batches, ``torchsim_run.py``, runs the
calculations of a batch with ``run_job`` of this file and a calculator of its own. Calculations
run on GPU only: before the model is
loaded the executor checks that ``torch`` sees CUDA, and fails with a clear error if it does
not (DeePMD would otherwise fall back to the CPU without a warning).

Files, all in the directory of ``job.json``:

- ``job.json`` (input): see below;
- ``structure_in.extxyz`` (input): cell, positions and constraints (``move_mask``) of the atoms,
  or the file named by ``structure`` in ``job.json``;
- ``structure_last.extxyz`` (output): the structure after every step, replaced atomically; the
  last one is where a new attempt restarts from, however the execution ended;
- ``optimizer.log`` (output): log of the optimizers of ASE (relaxation only);
- ``result.json`` (output): written last; its presence says that the executor ended.

``job.json``:

``calculation`` : ``'scf'`` (single point) or ``'relax'``. ``model`` : the call that creates the
calculator, ``{'factory': 'module:function', 'args': [...], 'kwargs': {...}}`` (JSON types).
``package`` : the distribution of the model library, whose version is recorded. ``model_path``
: path of the model, recorded as resolved. ``fmax`` (eV/Å) and ``maxsteps`` : convergence
threshold and steps of each optimizer (relaxation only). ``max_seconds`` : time budget of the
whole execution, model loading included, or null; it is checked between two steps.
``structure`` (optional) : the extxyz the calculation starts from, in the directory of the job;
``structure_in.extxyz`` when not given. A new attempt of a relaxation starts from the last
structure of the previous one, with the constraints of ``structure_in.extxyz``.

``result.json``: ``{'ok': false, 'error': ...}`` if the execution failed, else ``ok`` true and

- ``geometry``: ``'converged'``, ``'max_steps'`` (the steps of every optimizer are used up),
  ``'not_converged'`` (stopped for time) or ``'n/a'`` (single point);
- ``stop_reason``: ``'completed'`` (converged, or a single point), ``'max_steps'`` or
  ``'max_seconds'``;
- ``steps``: steps of each optimizer and their sum, ``{'BFGSLineSearch': n, 'FIRE2': m,
  'total': n + m}``, null for a single point; ``fallback``: why ``FIRE2`` ran, ``'max_steps'``
  or ``'line_search_failed'``, null if it did not;
- ``energy`` (eV), ``max_force`` (eV/Å, the largest norm of the force on an atom with the
  constraints applied), ``stress`` (3x3, eV/Å³ with the sign of ASE, null if the calculator
  has none), ``positions`` (Å), all of the last structure; ``symbols`` and ``cell`` (Å) of the
  atoms, for the workflow to check them against its input. With ``record_forces`` true in
  ``job.json`` (the checks of ``tests/hpc`` only), also ``forces`` (eV/Å, on every atom,
  constraints not applied): the workflow does not need them;
- ``observed``: versions of the libraries, device, path of the model as resolved and the
  SHA-256 of its file (``model_sha256``); for a calculator with heads (MACE), the heads of
  the model (``heads``), the one used (``head``), precision and verified cuEquivariance method;
- ``elapsed``: seconds.

Heads: a model with more than one head (e.g. MACE-MH-1) gives the energies of a different
level of theory with each, so the head is never chosen for the user. With more than one head,
``head`` must be written in ``kwargs`` and be one of the heads of the model; otherwise the
execution fails, with the heads in the error. A model with one head needs no ``head``. The
check reads ``available_heads`` of the calculator, or of the MACE calculator inside a sum of
calculators (``calculator_heads``), and compares the value written, not the one the
calculator kept: MACE replaces an unknown head with its last one, with a warning only.

The relaxation keeps the cell fixed. It converges when the largest force on an atom, with the
constraints applied (the forces the optimizer sees), is below ``fmax``; ``max_force`` is that
largest force, and the forces recorded, if asked, are those of the model, without constraints.
Exit code 0 when ``result.json`` was written with
``ok`` true, 1 otherwise; a relaxation that did not converge is not an error.

Notes
-----
The relaxation follows Xsorb (``xsorb/optimization/unified_optimize.py:56-61`` and ``:93-101``,
CC BY 4.0): ``BFGSLineSearch(c1=0.1)`` and, if it does not converge, ``FIRE2``, each with
``maxsteps`` steps and the same ``fmax``. The calculators are created as SCS does
(``exploration/workflow/md/ase.py:322-335``, CC BY 4.0), from the call that
``registry.ase_calculator_call`` describes.

To remove: differences from Xsorb. No ``restart.json`` for either optimizer: ``FIRE2`` would
read the file of ``BFGSLineSearch`` and fail, and a file left by an earlier run would be read as
a restart (A101, DEV-50). A failed line search (``RuntimeError('LineSearch failed!')``) is a
lack of convergence, so ``FIRE2`` runs; any other error is not caught. The steps of each
optimizer are recorded, where the log of Xsorb reports those of ``FIRE2`` only (A107, DEV-54).
The time is checked between steps and CUDA before the model is loaded (A109, DEV-56).
"""

import hashlib
import importlib
import importlib.metadata
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

import ase
import numpy as np
from ase.io import read, write
from ase.optimize import FIRE2, BFGSLineSearch

STRUCTURE_FILE = 'structure_in.extxyz'
LAST_STRUCTURE_FILE = 'structure_last.extxyz'
LOG_FILE = 'optimizer.log'
RESULT_FILE = 'result.json'
CUEQ_METHOD = 'uniform_1d'

# Message of the error that BFGSLineSearch raises when its line search finds no step.
LINE_SEARCH_FAILED = 'LineSearch failed!'


def check_cuda():
    """Check that ``torch`` sees a CUDA device.

    Returns
    -------
    dict
        ``torch`` (version) and ``device`` (index and name of the current CUDA device).

    Raises
    ------
    RuntimeError
        If ``torch`` cannot be imported or CUDA is not available.
    """
    try:
        import torch
    except ImportError as error:
        raise RuntimeError('torch cannot be imported: MLIP calculations run on GPU only, in the '
                           'environment of the MLIP') from error
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is not available: MLIP calculations run on GPU only (ask for a '
                           'GPU in the jobscript)')
    index = torch.cuda.current_device()
    return {'torch': torch.__version__, 'device': f'cuda:{index} {torch.cuda.get_device_name(index)}'}


def load_calculator(call):
    """Create the ASE calculator described by a call.

    Parameters
    ----------
    call : dict
        ``{'factory': 'module:function', 'args': [...], 'kwargs': {...}}``.

    Returns
    -------
    ase.calculators.calculator.Calculator
    """
    module_name, function_name = call['factory'].split(':')
    factory = getattr(importlib.import_module(module_name), function_name)
    return factory(*call['args'], **call['kwargs'])


def cueq_packages(cuda):
    """Names of the cuEquivariance distributions for a CUDA major version."""
    return ('cuequivariance', 'cuequivariance-torch',
            f'cuequivariance-ops-cu{cuda}', f'cuequivariance-ops-torch-cu{cuda}')


def cueq_versions():
    """Import the CUDA extension before MACE can silently choose a slower implementation."""
    import torch

    cuda = torch.version.cuda.split('.')[0]
    versions = {name: version_of(name) for name in cueq_packages(cuda)}
    missing = [name for name, version in versions.items() if not version]
    if missing:
        raise ImportError(f'MACE requires cuEquivariance for CUDA {cuda}. Missing in the MLIP '
                          f'environment: {", ".join(missing)}')
    try:
        importlib.import_module('cuequivariance_ops_torch')
        importlib.import_module('cuequivariance_torch')
    except (ImportError, OSError, RuntimeError) as error:
        raise ImportError(f'Cannot load cuEquivariance for torch {torch.__version__} '
                          f'(CUDA {torch.version.cuda}). Check the CUDA wheels and cuBLAS: '
                          f'{error}') from error
    return versions


def load_mace(call, loader):
    """Load MACE and verify the actual CUDA convolutions before accepting any result.

    Parameters
    ----------
    call : dict
        Model call from the job or batch.
    loader : callable
        ASE calculator or TorchSim model loader.

    Returns
    -------
    object, dict
        Loaded calculator or model, and the observations shared by its calculations.
    """
    kwargs = call['kwargs']
    if kwargs.get('enable_cueq') is not True or kwargs.get('enable_oeq', False) is not False:
        raise ValueError('MACE requires cuEquivariance alone. Prepare the job again.')
    versions = cueq_versions()
    try:
        loaded = loader(call)
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        raise RuntimeError('MACE loading or cuEquivariance conversion failed. '
                           f'Hybrid fallback is disabled: {error}') from error

    # mace_mp with dispersion returns an ASE SumCalculator.
    parts = getattr(getattr(loaded, 'mixer', None), 'calcs', [loaded])
    candidates = [part for part in parts if hasattr(part, '_enable_cueq')]
    if len(candidates) != 1:
        raise RuntimeError('Cannot verify cuEquivariance on the loaded MACE calculator')
    mace = candidates[0]
    # MACE can leave _enable_cueq true and turn _enable_oeq on after a failed conversion.
    if getattr(mace, '_enable_oeq', None) is not False:
        raise RuntimeError('MACE cuEquivariance conversion failed: OpenEquivariance hybrid '
                           'fallback or unknown backend')
    if mace._enable_cueq is not True:
        raise RuntimeError('MACE did not enable cuEquivariance')
    models = mace.models if hasattr(mace, 'models') else [mace.model]
    if not models:
        raise RuntimeError('No MACE model to verify for cuEquivariance')
    dtype = kwargs.get('default_dtype', kwargs.get('dtype'))
    for model in models:
        parameter = next(model.parameters())
        if parameter.device.type != 'cuda' or str(parameter.dtype) != f'torch.{dtype}':
            raise RuntimeError(f'Expected cuEquivariance on CUDA with {dtype}, '
                               f'found {parameter.device} with {parameter.dtype}')
        # MACE 0.3.17 wraps each SegmentedPolynomial in CueqConvFusionWrapper.
        try:
            methods = {layer.conv_tp.conv_tp.method for layer in model.interactions}
        except AttributeError as error:
            raise RuntimeError('Cannot verify MACE cuEquivariance convolutions') from error
        if methods != {CUEQ_METHOD}:
            raise RuntimeError(f'MACE did not build cuEquivariance {CUEQ_METHOD} convolutions')
    return loaded, {'enable_cueq': True, 'cueq_method': CUEQ_METHOD, 'dtype': str(parameter.dtype),
                    'versions': versions}


def check_head(heads, head):
    """The head of a model that the calculations use, never chosen for the user.

    Parameters
    ----------
    heads : sequence of str
        Heads of the model, as the library lists them.
    head : str or None
        ``head`` as written in ``kwargs``; None if it is not written.

    Returns
    -------
    str
        ``head``, or the only head of a model with one.

    Raises
    ------
    ValueError
        If the model has more than one head and ``head`` is not written, or ``head`` is not a
        head of the model.
    """
    heads = [str(name) for name in heads]
    if head is None:
        if len(heads) > 1:
            raise ValueError(f'the model has {len(heads)} heads ({", ".join(heads)}): write the '
                             'one to use as head in the kwargs of [mlip]')
        return heads[0]
    if head not in heads:
        raise ValueError(f'head {head!r} is not a head of the model; its heads: '
                         f'{", ".join(heads)}')
    return head


def calculator_heads(calculator):
    """Heads of the model of an ASE calculator, or None for a calculator without heads.

    A MACE calculator lists them in ``available_heads``. A sum of calculators (``SumCalculator``
    of ASE, e.g. MACE plus D3 from ``mace_mp(dispersion=True)``) has no heads of its own: those
    of the one calculator it holds with heads are taken.

    Raises
    ------
    ValueError
        If a sum holds more than one calculator with heads.
    """
    heads = getattr(calculator, 'available_heads', None)
    if heads is not None:
        return heads
    inner = [getattr(calc, 'available_heads', None)
             for calc in getattr(getattr(calculator, 'mixer', None), 'calcs', ())]
    inner = [heads for heads in inner if heads is not None]
    if len(inner) > 1:
        raise ValueError(f'the calculator sums {len(inner)} models with heads: one only')
    return inner[0] if inner else None


def file_sha256(path):
    """SHA-256 of a file, as hexadecimal digits."""
    digest = hashlib.sha256()
    with open(path, 'rb') as file:
        for chunk in iter(lambda: file.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def save_last_structure(atoms, path):
    """Write the atoms as extxyz, replacing the file atomically.

    A process killed while writing leaves the previous structure, never half of one.
    """
    temporary = path.with_name(path.name + '.tmp')
    write(temporary, atoms, format='extxyz', write_results=False)
    os.replace(temporary, path)


def optimize(optimizer, fmax, maxsteps, deadline):
    """Run an optimizer step by step until it converges, runs out of steps or of time.

    Returns
    -------
    converged, timed_out : bool
        Both false when the steps are used up.
    """
    for converged in optimizer.irun(fmax=fmax, steps=maxsteps):
        if converged:
            return True, False
        if time.monotonic() >= deadline:
            return False, True
    return False, False


def relax(atoms, fmax, maxsteps, deadline, log, on_step):
    """Relax the atoms with ``BFGSLineSearch``, then ``FIRE2`` if it does not converge.

    Parameters
    ----------
    atoms : ase.Atoms
        With the calculator; relaxed in place.
    fmax : float
        Largest force on an atom, constraints applied, in eV/Å.
    maxsteps : int
        Steps of each optimizer.
    deadline : float
        ``time.monotonic()`` after which no step is started; ``math.inf`` for none.
    log : file object
        Log of the optimizers.
    on_step : callable
        Called with no argument on the structure of every step.

    Returns
    -------
    dict
        ``geometry``, ``stop_reason``, ``steps`` and ``fallback`` of ``result.json``.
    """
    fallback = None
    optimizer = BFGSLineSearch(atoms, restart=None, logfile=log, c1=0.1)
    optimizer.attach(on_step)
    try:
        converged, timed_out = optimize(optimizer, fmax, maxsteps, deadline)
    except RuntimeError as error:
        if str(error) != LINE_SEARCH_FAILED:
            raise
        converged, timed_out, fallback = False, False, 'line_search_failed'
    steps = {'BFGSLineSearch': optimizer.nsteps, 'FIRE2': 0}
    if not (converged or timed_out):
        fallback = fallback or 'max_steps'
        optimizer = FIRE2(atoms, restart=None, logfile=log)
        optimizer.attach(on_step)
        converged, timed_out = optimize(optimizer, fmax, maxsteps, deadline)
        steps['FIRE2'] = optimizer.nsteps
    steps['total'] = steps['BFGSLineSearch'] + steps['FIRE2']
    if converged:
        geometry, stop_reason = 'converged', 'completed'
    elif timed_out:
        geometry, stop_reason = 'not_converged', 'max_seconds'
    else:
        geometry, stop_reason = 'max_steps', 'max_steps'
    return {'geometry': geometry, 'stop_reason': stop_reason, 'steps': steps, 'fallback': fallback}


def final_values(atoms, record_forces=False):
    """Energy, largest force, stress and positions of the atoms, in the units of ASE.

    Parameters
    ----------
    atoms : ase.Atoms
        With a calculator.
    record_forces : bool, optional
        Also give the forces on every atom, constraints not applied (eV/Å). Off by default:
        the energy is what the workflow reads, and the forces of a large structure are most
        of a result.

    Returns
    -------
    dict
        ``energy``, ``max_force`` (largest norm of the force on an atom with the constraints
        applied, as the optimizers test it), ``stress`` (None if the calculator has none),
        ``positions`` and, with ``record_forces``, ``forces``.

    Raises
    ------
    ValueError
        If a value is not finite.
    """
    energy = atoms.get_potential_energy()
    forces = atoms.get_forces(apply_constraint=False)
    try:
        stress = atoms.get_stress(voigt=False)
    except NotImplementedError:
        stress = None
    values = {'energy': energy, 'forces': forces, 'stress': stress,
              'positions': atoms.get_positions()}
    for name, value in values.items():
        if value is not None and not np.isfinite(value).all():
            raise ValueError(f'non-finite {name}')
    result = {'energy': float(energy),
              'max_force': float(np.linalg.norm(atoms.get_forces(), axis=1).max()),
              'stress': None if stress is None else np.asarray(stress).tolist(),
              'positions': np.asarray(values['positions']).tolist()}
    if record_forces:
        result['forces'] = np.asarray(forces).tolist()
    return result


def version_of(package):
    """Installed version of a distribution, or None."""
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def run_job(job_path, calculator=None, started=None, device=None):
    """Run the calculation of a job.

    Parameters
    ----------
    job_path : str or pathlib.Path
        The ``job.json``; the other files are in its directory.
    calculator : ase.calculators.calculator.Calculator, optional
        Calculator of the atoms. By default the one that ``job['model']`` describes, with its
        head checked (``check_head``) and the SHA-256 of the model file in ``observed``; the
        executor of batches (``torchsim_run.py``) gives its own, checks the head and the file
        itself, once for the batch, and its jobs have no ``model``.
    started : float, optional
        ``time.monotonic()`` from which ``max_seconds`` and ``elapsed`` count; by default the
        call of this function. The executor of batches gives the start of its process, so
        that ``max_seconds`` includes the loading of the model, as here.
    device : dict, optional
        What ``check_cuda`` returned, when the caller has already checked CUDA; by default
        CUDA is checked here.

    Returns
    -------
    dict
        The content of ``result.json`` of a successful execution.

    Raises
    ------
    Exception
        Whatever the reading of the job, the check of CUDA, the reading of the model file, the
        loading of the model, the check of its head or the calculation raises.
    """
    started = time.monotonic() if started is None else started
    job_path = Path(job_path)
    directory = job_path.resolve().parent
    job = json.loads(job_path.read_text(encoding='utf-8'))
    calculation = job['calculation']
    if calculation not in ('scf', 'relax'):
        raise ValueError(f'calculation {calculation!r}: only "scf" and "relax"')
    deadline = math.inf if job['max_seconds'] is None else started + job['max_seconds']
    device = check_cuda() if device is None else device
    atoms = read(directory / job.get('structure', STRUCTURE_FILE), format='extxyz')
    model_observed = {}
    if calculator is None:
        model_observed['model_sha256'] = file_sha256(job['model_path'])
        if job['package'] == 'mace-torch' or job['model']['factory'].startswith('mace.'):
            calculator, observed = load_mace(job['model'], load_calculator)
            model_observed.update(observed)
        else:
            calculator = load_calculator(job['model'])
        heads = calculator_heads(calculator)
        if heads is not None:
            model_observed['head'] = check_head(heads, job['model']['kwargs'].get('head'))
            model_observed['heads'] = [str(name) for name in heads]
    atoms.calc = calculator
    last_structure = directory / LAST_STRUCTURE_FILE

    def on_step():
        save_last_structure(atoms, last_structure)

    result = {'ok': True, 'calculation': calculation}
    if calculation == 'scf':
        on_step()
        result.update(geometry='n/a', stop_reason='completed', steps=None, fallback=None)
    else:
        with open(directory / LOG_FILE, 'w', encoding='utf-8') as log:
            result.update(relax(atoms, job['fmax'], job['maxsteps'], deadline, log, on_step))
    result.update(final_values(atoms, job.get('record_forces', False)))
    result.update(symbols=atoms.get_chemical_symbols(), cell=atoms.cell[:].tolist())
    result['elapsed'] = time.monotonic() - started
    versions = {'python': sys.version.split()[0], 'ase': ase.__version__,
                job['package']: version_of(job['package']), 'torch': device['torch']}
    versions.update(model_observed.pop('versions', {}))
    result['observed'] = {'versions': versions, 'device': device['device'],
                          'model_path': os.path.realpath(job['model_path']), **model_observed}
    return result


def write_result(path, result):
    """Write ``result.json`` atomically (the file says that the executor ended)."""
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(result, allow_nan=False), encoding='utf-8')
    os.replace(temporary, path)


def main(argv=None):
    """Command line: ``ase_run.py job.json``. Returns the exit code."""
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print('usage: ase_run.py job.json', file=sys.stderr)
        return 2
    result_path = Path(argv[0]).resolve().parent / RESULT_FILE
    # A result left by an earlier execution must not stand for this one.
    result_path.unlink(missing_ok=True)
    try:
        result = run_job(argv[0])
    except Exception as error:  # the error is the result: the workflow reads result.json
        traceback.print_exc()
        result = {'ok': False, 'error': f'{type(error).__name__}: {error}'}
    write_result(result_path, result)
    print(f"{'done' if result['ok'] else 'failed'}: {result_path}")
    return 0 if result['ok'] else 1


if __name__ == '__main__':
    sys.exit(main())
