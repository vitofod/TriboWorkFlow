# Author: Vito Foderà
# Created: 2026-12-09

"""Jobs of a batch of MLIP calculations with TorchSim, on the side of the workflow.

The calculations of a batch are run by the executor ``torchsim_run.py``, a script of the
Python environment of the MLIP that never imports the workflow: one process for the whole
batch, one GPU, each calculation in its own directory. This module is the workflow's half of
the exchange and imports no MLIP library:

- ``job_of`` and ``write_job`` make the ``job.json`` of a calculation. It has the keys of the
  ``job.json`` of ``ase_run.py`` but ``model``: the model is loaded once for the batch;
- ``batch_of`` and ``write_batch`` make ``batch.json``, with the call that creates the TorchSim
  model (``registry.torchsim_model_call``, which refuses a model without ``default_dtype``),
  the DFT-D3 added to it (the ``dispersion`` of the energy model of the calculations, when
  ``[mlip.dispersion]`` is given), the resources of the batch and the jobs;
- the states and the results of each calculation are read from its ``result.json``, which has
  the format of ``ase_run.py``, with ``ase_job.ase_status`` and ``ase_job.parse_result``.

The executor is started as::

    <python of the MLIP environment> BATCH_EXECUTOR_PATH batch.json

Its exit code is 0 when every calculation has its ``result.json``; the states are read
calculation by calculation, never from the exit code. ``max_active`` and ``max_atoms`` are
resources: they change how the calculations are grouped on the GPU, not the model, and are
not part of the energy model.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from triboworkflow.core.store.atomic import write_text

# The job.json of a calculation of a batch is written as that of ase_run.py.
from .ase_job import CALCULATIONS, JOB_FILE, write_job
from .registry import check_model, torchsim_dispersion_call, torchsim_model_call

BATCH_EXECUTOR_PATH = Path(__file__).with_name('torchsim_run.py')
BATCH_FILE = 'batch.json'

__all__ = ['BATCH_EXECUTOR_PATH', 'BATCH_FILE', 'JOB_FILE', 'batch_of', 'job_of', 'write_batch',
           'write_job']


def job_of(calculation, mlip, max_seconds=None):
    """Content of ``job.json`` for a calculation of a batch.

    Parameters
    ----------
    calculation : {'scf', 'relax'}
        ``'scf'`` is a single point.
    mlip : triboworkflow.core.settings.schema.MlipParams
        The ``[mlip]`` settings.
    max_seconds : float, optional
        Time budget of the calculation, counted from the start of the executor of the batch
        (the loading of the model included); None for none.

    Returns
    -------
    dict
        The keys that ``ase_run.run_job`` reads with a calculator given: ``calculation``,
        ``package``, ``model_path``, ``fmax``, ``maxsteps`` and ``max_seconds``.

    Raises
    ------
    ValueError
        If ``calculation`` is neither ``'scf'`` nor ``'relax'``.
    triboworkflow.engines.mlip.registry.ModelError
        If the model cannot be loaded with TorchSim (``check_model``): e.g. a type without a
        TorchSim model, or a model without ``default_dtype``.
    """
    if calculation not in CALCULATIONS:
        raise ValueError(f'calculation {calculation!r}: only {" and ".join(CALCULATIONS)}')
    model_type = check_model(mlip.type, mlip.path, mlip.kwargs, backend='torchsim')
    return {'calculation': calculation, 'package': model_type.package, 'model_path': mlip.path,
            'fmax': mlip.fmax, 'maxsteps': mlip.maxsteps, 'max_seconds': max_seconds}


def batch_of(mlip, job_paths, max_active=None, max_atoms=None):
    """Content of ``batch.json`` for the calculations of a batch.

    Parameters
    ----------
    mlip : triboworkflow.core.settings.schema.MlipParams
        The ``[mlip]`` settings: one model for the batch. Only ``type``, ``path``, ``kwargs``
        and ``dispersion`` are read.
    job_paths : iterable of path-like
        The ``job.json`` of the calculations, written as absolute paths.
    max_active : int, optional
        Most calculations running at once; None for all.
    max_atoms : int, optional
        Most atoms in one call of the model at the start; None for no bound. The executor
        lowers it when the GPU runs out of memory.

    Returns
    -------
    dict
        ``model`` (the call that creates the TorchSim model), ``model_path`` (the file of the
        model, whose SHA-256 the executor records), ``dispersion`` (the DFT-D3 added to the
        model, ``registry.torchsim_dispersion_call``, or None), ``max_active``,
        ``max_atoms`` and ``jobs``.

    Raises
    ------
    triboworkflow.engines.mlip.registry.ModelError
        As ``registry.torchsim_model_call``.
    """
    dispersion = (None if mlip.dispersion is None
                  else torchsim_dispersion_call(mlip.dispersion.parameters))
    return {'model': torchsim_model_call(mlip.type, mlip.path, mlip.kwargs),
            'model_path': mlip.path, 'dispersion': dispersion,
            'max_active': max_active, 'max_atoms': max_atoms,
            'jobs': [os.fspath(Path(path).absolute()) for path in job_paths]}


def write_batch(path, batch):
    """Write ``batch.json``.

    Parameters
    ----------
    path : path-like
        The file, e.g. ``<directory of the group>/batch.json``.
    batch : dict
        As ``batch_of`` returns.

    Returns
    -------
    pathlib.Path
        The file; the executor is started as ``<python of the MLIP> BATCH_EXECUTOR_PATH
        batch.json``.
    """
    path = Path(path)
    write_text(path, json.dumps(batch, indent=2, allow_nan=False) + '\n')
    return path
