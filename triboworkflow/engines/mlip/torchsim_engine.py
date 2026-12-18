# Author: Vito Foderà
# Created: 2026-12-10

"""The engine ``mlip-torchsim``: the MLIP calculations of a workflow, in batches on one GPU.

Every calculation of the run uses the model of ``[mlip]``, evaluated by TorchSim; the
calculations of a group of jobs run in one process, the executor of batches
(``torchsim_run.py``), each in its own directory with its own files, states and results
(``torchsim_job.py``). This module is what the execution of the workflow needs of the engine,
and imports no MLIP library.

Files of a calculation:

- prepared: ``input.json``, the ``job.json`` of the executor without the time limit
  (``calculation``, ``package``, ``model_path``, ``fmax``, ``maxsteps``; ``torchsim_job.job_of``),
  and ``structure_in.extxyz``, the structure with its constraints as ``move_mask``;
- of an attempt: ``job.json`` (``input.json`` with ``max_seconds`` and, for a relaxation that
  starts again, ``structure``), ``structure_start.extxyz`` (that structure), and what the
  executor writes, ``structure_last.extxyz``, ``optimizer.log`` and ``result.json``;
  ``structure_out.extxyz`` once the result is read.

A relaxation stopped by its time limit or by its steps, or killed with its job, starts again
from the last structure it reached (``start_structure_text``), with the constraints of
``structure_in.extxyz``, which never changes.

Energy model (``energy_model``): ``backend`` (``'torchsim'``), and ``type``, ``path``,
``kwargs`` and ``version`` of ``[mlip]``, with mandatory cuEquivariance and its convolution
method. ``kwargs`` holds ``default_dtype`` and ``enable_cueq=True``. The model also includes
DFT-D3 when configured in ``[mlip.dispersion]``. The files of the model and of the
tables of D3 are not digested here: they are on the machine that runs the calculations. The
executor observes the version of the package of the model, written in ``observed`` with as
many components as the version expected (``observed_version``) and compared; the other values
it observes (path of the model as resolved, SHA-256 of the files of the model and of the
tables, heads, device, ``dtype``, versions of ``torch``, ``torch-sim-atomistic``, ``atombatch``,
``nvalchemi-toolkit-ops``, ``warp-lang``) are kept and never compared.

Fingerprint (``fingerprint_data``): engine and program, ``calc_type``, ``calculation``, the
structure as the executor reads it (cell, elements, cartesian positions, ``move_mask``), ``fmax``,
the optimizers (``OPTIMIZER``) and the energy model. Not in it: ``maxsteps``, the time limit,
``max_active``, ``max_atoms`` and the command, which change how a calculation runs, not its
result; ``maxsteps`` of ``input.json`` is kept as prepared, like the keys of the attempts of
pw.x.
"""

from __future__ import annotations

import copy
import io
import json
import shlex
from dataclasses import dataclass

import ase.io
from pymatgen.core.structure import Structure

from triboworkflow.core.store import Engine, Record
from triboworkflow.core.store.fingerprint import fingerprint
from triboworkflow.core.store.record import Status, split_calc_id
from triboworkflow.core.structures import (calc_type_if_pos, extxyz_text, read_extxyz_text,
                                           structure_differences, with_if_pos)
from triboworkflow.core.structures.model import IF_POS
from triboworkflow.engines.qe.prepare import InputDifference
from triboworkflow.engines.qe.pwi import calculation_for
from triboworkflow.engines.qe.results import Parsed, observed_version

from .ase_job import ase_status, parse_result
from .ase_run import CUEQ_METHOD, LAST_STRUCTURE_FILE, LOG_FILE, STRUCTURE_FILE
from .registry import torchsim_dispersion_call
from .torchsim_job import BATCH_EXECUTOR_PATH, BATCH_FILE, JOB_FILE, job_of

ENGINE, PROGRAM = 'mlip-torchsim', 'torchsim_run.py'
# Output and errors of the executor, next to batch.json.
BATCH_LOG_FILE = 'torchsim_run.log'
BACKEND = 'torchsim'
# The optimizers of a relaxation (ase_run.relax): they enter the fingerprint.
OPTIMIZER = 'BFGSLineSearch(c1=0.1), then FIRE2'

INPUT_FILE = 'input.json'
START_STRUCTURE_FILE = 'structure_start.extxyz'
# Files that an attempt writes besides its job.json and result.json, archived with them.
ATTEMPT_EXTRA_FILES = (START_STRUCTURE_FILE, LAST_STRUCTURE_FILE, LOG_FILE)
# Keys of input.json that a difference leaves to the attempts: outside the fingerprint.
ATTEMPT_KEYS = ('maxsteps',)
# Reasons of the stop after which a calculation runs again, from its last structure.
RELAUNCH_STOPS = ('max_steps', 'max_seconds')

__all__ = ['ATTEMPT_EXTRA_FILES', 'BATCH_LOG_FILE', 'ENGINE', 'INPUT_FILE', 'MlipCalculation',
           'PROGRAM',
           'RELAUNCH_STOPS', 'START_STRUCTURE_FILE', 'attempt_job', 'command', 'energy_model',
           'fingerprint_data', 'mlip_calculation', 'parse', 'start_structure_text', 'status']


def energy_model(settings):
    """Energy model of the calculations made from the settings.

    Returns
    -------
    dict
        Backend, model, effective options and required convolution method. With
        ``[mlip.dispersion]``, also ``dispersion``: the DFT-D3 as the executor creates it
        (``registry.torchsim_dispersion_call``: model, parameters, cutoff, file of the
        tables). Without it the key is absent.
    """
    mlip = settings.mlip
    # Older records could request cuEq and still run a hybrid model.
    model = {'backend': BACKEND, 'type': mlip.type, 'path': mlip.path,
             'kwargs': dict(copy.deepcopy(mlip.kwargs), enable_cueq=True),
             'cueq_method': CUEQ_METHOD, 'version': mlip.version}
    if mlip.dispersion is not None:
        model['dispersion'] = torchsim_dispersion_call(mlip.dispersion.parameters)
    return model


def _structure_data(structure_text):
    """Cell, elements, positions and ``move_mask`` of an extxyz, as read back."""
    structure = read_extxyz_text(structure_text)
    flags = structure.site_properties.get(IF_POS)
    return {'cell': structure.lattice.matrix.tolist(),
            'elements': [site.specie.symbol for site in structure],
            'positions': structure.cart_coords.tolist(),
            'move_mask': None if flags is None else [[int(x) for x in f] for f in flags]}


def fingerprint_data(calc_type, job, structure_text, model):
    """What the fingerprint of an MLIP calculation is computed from.

    Parameters
    ----------
    calc_type : str
    job : dict
        Content of ``input.json`` (``torchsim_job.job_of``).
    structure_text : str
        Text of ``structure_in.extxyz``.
    model : dict
        The energy model (``energy_model``).

    Returns
    -------
    dict
        ``engine``, ``program``, ``calc_type``, ``calculation``, ``structure``
        (``_structure_data``), ``fmax``, ``optimizer`` and ``energy_model``.
    """
    return {'engine': ENGINE, 'program': PROGRAM, 'calc_type': calc_type,
            'calculation': job['calculation'], 'structure': _structure_data(structure_text),
            'fmax': job['fmax'], 'optimizer': OPTIMIZER, 'energy_model': model}


def _input_text(job):
    return json.dumps(job, indent=2, allow_nan=False) + '\n'


def input_differences(kept, new):
    """How the ``input.json`` ``kept`` differs from ``new``.

    Returns
    -------
    triboworkflow.engines.qe.prepare.InputDifference
        ``'same'``; ``'attempt'`` when only keys of ``ATTEMPT_KEYS`` differ, listed as
        ``input.<key>`` with the values kept and requested; ``'other'`` otherwise (also for a
        text that is not JSON).
    """
    if kept == new:
        return InputDifference('same')
    try:
        kept_job, new_job = json.loads(kept), json.loads(new)
    except ValueError:
        return InputDifference('other')
    if not isinstance(kept_job, dict):
        return InputDifference('other')
    keys = [key for key in dict.fromkeys([*new_job, *kept_job])
            if kept_job.get(key) != new_job.get(key)]
    if not keys or any(key not in ATTEMPT_KEYS for key in keys):
        return InputDifference('other')
    return InputDifference('attempt', tuple(
        (f'input.{key}', None if key not in kept_job else json.dumps(kept_job[key]),
         None if key not in new_job else json.dumps(new_job[key])) for key in keys))


@dataclass(frozen=True)
class MlipCalculation:
    """An MLIP calculation as the settings give it now, nothing written.

    Attributes
    ----------
    calc_id : str
        ``<step>/<label>``.
    input_text : str
        Text of ``input.json``.
    structure_text : str
        Text of ``structure_in.extxyz``, the constraints of the calc_type as ``move_mask``.
    record : triboworkflow.core.store.Record
        Its record before any attempt.
    changes : tuple
        Always empty: the settings are not changed in the input.
    pp_input_text : None
        No post-processing.
    """

    calc_id: str
    input_text: str
    structure_text: str
    record: Record
    changes: tuple = ()
    pp_input_text: None = None

    def input_differences(self, kept):
        """``input_differences`` of an ``input.json`` on disk from this one."""
        return input_differences(kept, self.input_text)

    def structure_differences(self, kept):
        """``structure_differences`` of an extxyz on disk from this one."""
        return structure_differences(kept, self.structure_text)


def mlip_calculation(system, calc_id, calc_type, structure, settings):
    """An MLIP calculation of the workflows, from a structure of ``VaspInputSet``.

    Parameters
    ----------
    system, calc_id : str
        System and ``<step>/<label>`` of the calculation.
    calc_type : str
        One of ``pwi.CALC_TYPES``: it gives the calculation (``scf`` is a single point) and
        the constraints (``calc_type_if_pos``), as for pw.x.
    structure : pymatgen.core.structure.Structure
        Structure of the vendored ``VaspInputSet`` for ``calc_type``, with its
        ``selective_dynamics``.
    settings : triboworkflow.core.settings.Settings
        With ``[mlip]``.

    Returns
    -------
    MlipCalculation

    Raises
    ------
    triboworkflow.engines.qe.pwi.PwInputError
        If the calc_type is unknown.
    triboworkflow.engines.mlip.registry.ModelError
        If the model cannot run with TorchSim.
    StructureError
        If the structure cannot be written as extxyz.
    """
    job = job_of(calculation_for(calc_type), settings.mlip)
    del job['max_seconds']  # set by the worker for each attempt
    structure_text = extxyz_text(with_if_pos(structure, calc_type_if_pos(structure)))
    model = energy_model(settings)
    step, label = split_calc_id(calc_id)
    record = Record(system=system, step=step, label=label, calc_type=calc_type,
                    engine=Engine(ENGINE, PROGRAM), energy_model=model,
                    fingerprint=fingerprint(fingerprint_data(calc_type, job, structure_text,
                                                             model), 'MLIP input'))
    return MlipCalculation(calc_id, _input_text(job), structure_text, record)


def attempt_job(input_text, max_seconds, start_structure=False):
    """Content of the ``job.json`` of an attempt.

    Parameters
    ----------
    input_text : str
        Text of ``input.json``.
    max_seconds : int or float
        Time limit of the attempt, counted from the start of the executor of the batch.
    start_structure : bool, optional
        True when the attempt starts from ``START_STRUCTURE_FILE`` rather than from
        ``structure_in.extxyz``.

    Returns
    -------
    dict
    """
    job = json.loads(input_text)
    job['max_seconds'] = max_seconds
    if start_structure:
        job['structure'] = START_STRUCTURE_FILE
    return job


def start_structure_text(structure_in_text, last_text):
    """Text of the structure a relaxation starts again from.

    Parameters
    ----------
    structure_in_text : str
        Text of ``structure_in.extxyz``: cell, labels and constraints.
    last_text : str
        Text of the ``structure_last.extxyz`` of the previous attempt, written by the executor.

    Returns
    -------
    str
        ``structure_in.extxyz`` with the positions of the last structure.

    Raises
    ------
    ValueError
        If the two structures do not have the same elements in the same order, or the same
        cell.
    """
    first = read_extxyz_text(structure_in_text)
    last = ase.io.read(io.StringIO(last_text), format='extxyz')
    if last.get_chemical_symbols() != [site.specie.symbol for site in first]:
        raise ValueError(f'{LAST_STRUCTURE_FILE} has other elements than {STRUCTURE_FILE}')
    if abs(last.cell[:] - first.lattice.matrix).max() > 1E-6:
        raise ValueError(f'{LAST_STRUCTURE_FILE} has another cell than {STRUCTURE_FILE}')
    start = Structure(first.lattice, first.species, last.get_positions(),
                      coords_are_cartesian=True, labels=first.labels,
                      site_properties=first.site_properties)
    return extxyz_text(start)


def command(run_command):
    """Line that runs the executor on ``batch.json``, in the directory of the batch.

    The output and the errors of the executor go to ``BATCH_LOG_FILE``, next to
    ``batch.json``; the states and results of each calculation go to its ``result.json``.

    Parameters
    ----------
    run_command : str
        ``[execution] run_command``: the Python of the environment of the MLIP.
    """
    return (f'{run_command} {shlex.quote(str(BATCH_EXECUTOR_PATH))} {BATCH_FILE} '
            f'>> {BATCH_LOG_FILE} 2>&1')


def status(path):
    """States of an attempt from its ``result.json``.

    Returns
    -------
    status : triboworkflow.core.store.Status
        ``process`` ``'ended'`` with ``scf`` ``'n/a'`` and the geometry; ``'crashed'`` for an
        executor that failed; all None without ``result.json``.
    stop_reason : str or None
        ``'completed'``, ``'max_steps'``, ``'max_seconds'``, ``'error'``, or ``'truncated'``
        without ``result.json``.
    detail : AseStatus
        With the error, the steps and the fallback.

    Raises
    ------
    triboworkflow.engines.mlip.ase_job.AseResultError
        If ``result.json`` cannot be read.
    """
    found = ase_status(path)
    return (Status(process=found.process, scf=found.scf, geometry=found.geometry),
            found.stop_reason, found)


def parse(path, structure, energy_model):
    """Results of an attempt from its ``result.json`` (``ase_job.parse_result``).

    Parameters
    ----------
    path : pathlib.Path
        Directory of the calculation, with ``job.json`` and ``result.json``.
    structure : pymatgen.core.structure.Structure
        ``structure_in.extxyz``.
    energy_model : dict
        Of the record: ``observed`` gets ``version``, the version of the package of the
        model with as many components as the version expected.

    Returns
    -------
    parsed : triboworkflow.engines.qe.results.Parsed
        Nothing is written.
    version : str or None
        Version of the package of the model found by the executor, as found
        (``Engine.version``); None when the results are not read.
    """
    job = json.loads((path / JOB_FILE).read_text(encoding='utf-8'))
    parsed = parse_result(path, job['calculation'], structure)
    if parsed.parsing != 'ok':
        return parsed, None
    observed = dict(parsed.observed)
    if 'cueq_method' in energy_model:
        if (observed.get('enable_cueq') is not True
                or observed.get('cueq_method') != energy_model['cueq_method']):
            return Parsed('failed', reason='the result does not confirm the requested '
                          'cuEquivariance convolution method'), None
    printed = observed.get('versions', {}).get(job['package'])
    observed['version'] = (None if printed is None
                           else observed_version(printed, energy_model.get('version')))
    return (Parsed('ok', results=parsed.results, structure=parsed.structure, observed=observed),
            printed)
