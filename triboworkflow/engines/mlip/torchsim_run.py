# Author: Vito Foderà
# Created: 2026-12-09

"""Executor of a batch of MLIP calculations: TorchSim models evaluated in batches on one GPU.

A script, not a part of the workflow code. Like ``ase_run.py``, it runs in the Python
environment of the MLIP and never imports ``triboworkflow``; it imports the standard library,
``ase`` (with ``numpy``), ``atombatch``, and ``torch`` and the library of the model when it
loads the model. The workflow starts it once for a group of calculations::

    <python of the MLIP environment> torchsim_run.py batch.json

Each calculation of the batch is a job of ``ase_run.py``, run by ``ase_run.run_job`` in a
thread of its own: same input, same relaxation (``BFGSLineSearch``, then ``FIRE2``), same
constraints, same ``result.json``. The only difference is the calculator. Instead of a model
of its own, each calculation gets a calculator of atombatch, which sends the request of an
energy and forces to a scheduler and waits. When every running calculation is waiting, the
scheduler evaluates all the structures in one call of the TorchSim model on the GPU (or in
a few calls, see ``max_atoms``) and gives each calculation its own result. The optimizers,
the constraints and the stopping criteria are those of ASE; TorchSim only evaluates the model.

Files:

- ``batch.json`` (input): see below;
- in the directory of each job, the files of ``ase_run.py``: ``job.json`` (as for
  ``ase_run.py``, without ``model``), ``structure_in.extxyz``, ``structure_last.extxyz``,
  ``optimizer.log`` and ``result.json``.

``batch.json``:

``model`` : the call that creates the TorchSim model, ``{'factory': 'module:class', 'args':
[...], 'kwargs': {...}}`` (``registry.torchsim_model_call``); ``device`` and ``dtype`` are
strings, turned into the objects of ``torch`` here. ``model_path`` : the file of the model.
``dispersion`` : the DFT-D3 added to the model, ``{'factory': 'module:class', 'kwargs': {...},
'parameters': <file of the tables>}`` (``registry.torchsim_dispersion_call``), or null.
``max_active`` : most calculations running
at once, null for all. ``max_atoms`` : most atoms in one call of the model at the start, null
for no bound. ``jobs`` : paths of the ``job.json`` of the calculations, absolute or relative to
the directory of ``batch.json``.

``max_seconds`` of each job counts from the start of this process, the loading of the model
included, as in ``ase_run.py``; ``elapsed`` of each result too.

Before the calculations start, once for the batch:

- the SHA-256 of the file of the model, and of the file of the tables of D3, are computed;
- the head of the model is checked as in ``ase_run.check_head``: with more than one head,
  ``head`` must be written in the ``kwargs`` of the model and be one of its heads. TorchSim
  would otherwise take the head called ``default`` or, without one, the first head, with a
  warning only;
- with ``dispersion``, the D3 model is created on the device and with the ``dtype`` of the
  MLIP, with the tables of the file, and summed to it (``SumModel`` of TorchSim): the energy,
  the forces and the stress of every call are the sums of the two. The kernel of D3 computes
  in single precision whatever the ``dtype``.

``observed`` of each result adds, to that of ``ase_run.py``: the versions of
``BATCH_PACKAGES``, ``dtype`` of the model, ``heads`` of the model and ``head`` used,
``model_sha256`` and, with D3, ``dispersion_path`` (as resolved) and ``dispersion_sha256``.

Failures:

- an error of one calculation (e.g. a value that is not finite) goes in its ``result.json``,
  ``{'ok': false, 'error': ...}``, and the others go on;
- an error before the calculations start (CUDA, the files, the loading of the model or of
  D3, the head) goes in the ``result.json`` of every calculation of the batch;
- an error of the model on a call fails every calculation of that call, with the error in
  their ``result.json``; its traceback is printed once, and each calculation prints one line.
  When the GPU runs out of memory the call is split instead (``HalvingBackend``), also when
  TorchScript raises that error again as a ``RuntimeError`` (``is_out_of_memory``);
- a process that is killed leaves no ``result.json``, and ``structure_last.extxyz`` of each
  calculation that started.

Exit code 0 when every calculation has its ``result.json``, also with ``ok`` false; 1
otherwise. ``batch_totals`` of the scheduler (calls, structures and atoms of the model) are
printed at the end.

Notes
-----
The batches are made by atombatch (``github.com/deng-group/atombatch``, GPL-3.0-or-later), an
installed dependency of the MLIP environment, never copied here: ``Scheduler``,
``TaskContext.calculator`` and its ``TorchSimBackend``, which joins the structures in one
``SimState`` of TorchSim and splits the outputs back per structure. atombatch assigns an error
of the model to every request of the call (``Scheduler._serve``); ``HalvingBackend`` keeps
that error to the cases where splitting does not help.

The D3 model of TorchSim (``torch_sim.models.dispersion.D3DispersionModel``) runs the DFT-D3
kernel of nvalchemi-toolkit-ops (NVIDIA, Apache-2.0), which does not ship the reference
tables of D3: they come from a file made once by ``d3_tables.py``.
"""

import functools
import importlib
import importlib.util
import json
import os
import re
import sys
import time
import traceback
from pathlib import Path

from atombatch import Scheduler
from atombatch.backends import Backend, TorchSimBackend

# Name of the model in the scheduler: a batch has one model.
MODEL_NAME = 'model'

# Properties of every request. The model computes the stress at every call
# (``compute_stress = True``), so asking for it from the first step costs nothing and keeps all
# the requests of a round in one group: atombatch evaluates requests with and without the stress
# in separate calls.
PROPERTIES = ('energy', 'forces', 'stress')

# Distributions whose versions are recorded, besides those of ase_run: TorchSim, atombatch, and
# the kernels of D3 (nvalchemi-toolkit-ops, on NVIDIA Warp), installed with TorchSim.
BATCH_PACKAGES = ('torch-sim-atomistic', 'atombatch', 'nvalchemi-toolkit-ops', 'warp-lang')
# Tensors of the file of the reference tables of D3 (d3_tables.py).
D3_TABLES = ('rcov', 'r4r2', 'c6ab', 'cn_ref')

# Line of the message of the CUDA allocator when the GPU runs out of memory, alone or after
# ``RuntimeError: `` in the message of the error that TorchScript raises again.
OUT_OF_MEMORY = re.compile(r'^(?:RuntimeError: )?CUDA out of memory\.', re.MULTILINE)
# Attribute set on an error of the model once its traceback is printed: atombatch raises the
# same error in every calculation of the call, which then prints one line instead.
TRACEBACK_PRINTED = 'torchsim_run_traceback_printed'


def load_ase_run():
    """Module ``ase_run.py`` of this directory.

    The executor runs as a script with ``python -I``, which leaves its own directory out of
    ``sys.path``, so the module is loaded from its file.
    """
    spec = importlib.util.spec_from_file_location('ase_run', Path(__file__).with_name('ase_run.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ase_run = load_ase_run()


def load_model(call):
    """Create the TorchSim model described by a call.

    Parameters
    ----------
    call : dict
        ``{'factory': 'module:class', 'args': [...], 'kwargs': {...}}``, with ``device`` (e.g.
        ``'cuda'``) and ``dtype`` (e.g. ``'float64'``) as strings.

    Returns
    -------
    torch_sim.models.interface.ModelInterface
    """
    import torch

    module_name, class_name = call['factory'].split(':')
    factory = getattr(importlib.import_module(module_name), class_name)
    kwargs = dict(call['kwargs'])
    kwargs['device'] = torch.device(kwargs['device'])
    kwargs['dtype'] = getattr(torch, kwargs['dtype'])
    return factory(*call['args'], **kwargs)


def model_heads(model):
    """Heads of a TorchSim model of MACE, as ``MaceTorchSimModel`` reads them.

    ``['Default']`` for a model without heads.
    """
    return list(getattr(getattr(model, 'model', None), 'heads', ['Default']))


def add_dispersion(model, dispersion):
    """The model plus a DFT-D3 correction, on the same device and with the same ``dtype``.

    Parameters
    ----------
    model : torch_sim.models.interface.ModelInterface
        The MLIP.
    dispersion : dict
        ``{'factory': 'module:class', 'kwargs': {...}, 'parameters': <file>}``
        (``registry.torchsim_dispersion_call``); the file holds the tensors ``D3_TABLES``.

    Returns
    -------
    torch_sim.models.interface.SumModel
        Energies, forces and stresses of ``model`` and of D3 summed.
    """
    import torch
    from nvalchemiops.torch.interactions.dispersion import D3Parameters
    from torch_sim.models.interface import SumModel

    module_name, class_name = dispersion['factory'].split(':')
    factory = getattr(importlib.import_module(module_name), class_name)
    tables = torch.load(dispersion['parameters'], map_location='cpu', weights_only=True)
    d3_params = D3Parameters(**{name: tables[name].to(model.device) for name in D3_TABLES})
    # SumModel requires the same device and dtype in every model: those of the MLIP, as they are.
    d3 = factory(**dispersion['kwargs'], d3_params=d3_params, device=model.device,
                 dtype=model.dtype)
    return SumModel(model, d3)


def prepare_model(batch):
    """The model of a batch, ready for the calculations, and what was observed of it.

    Parameters
    ----------
    batch : dict
        The content of ``batch.json``.

    Returns
    -------
    model : torch_sim.models.interface.ModelInterface
        The MLIP, summed to D3 when ``batch['dispersion']`` is given.
    observed : dict
        ``dtype``, ``heads``, ``head``, ``model_sha256`` and, with D3, ``dispersion_path`` and
        ``dispersion_sha256``.

    Raises
    ------
    Exception
        Whatever the reading of the files, the loading of the models or the check of the head
        (``ase_run.check_head``) raises.
    """
    observed = {'model_sha256': ase_run.file_sha256(batch['model_path'])}
    dispersion = batch.get('dispersion')
    if dispersion is not None:
        observed['dispersion_path'] = os.path.realpath(dispersion['parameters'])
        observed['dispersion_sha256'] = ase_run.file_sha256(dispersion['parameters'])
    model, acceleration = ase_run.load_mace(batch['model'], load_model)
    observed.update(acceleration)
    heads = model_heads(model)
    observed.update(dtype=str(model.dtype), heads=[str(name) for name in heads],
                    head=ase_run.check_head(heads, batch['model']['kwargs'].get('head')))
    if dispersion is not None:
        model = add_dispersion(model, dispersion)
    return model, observed


def is_out_of_memory(error):
    """Whether an error is the GPU running out of memory.

    Either ``torch.cuda.OutOfMemoryError`` or a ``RuntimeError`` with a line of its message
    that starts with the message of the CUDA allocator (``OUT_OF_MEMORY``). The message is read
    because TorchScript, which runs the compiled parts of a model (e.g. of MACE), raises the
    error of the allocator again as a plain ``RuntimeError`` that keeps only its message.
    """
    import torch

    return (isinstance(error, torch.cuda.OutOfMemoryError)
            or (isinstance(error, RuntimeError) and OUT_OF_MEMORY.search(str(error)) is not None))


def free_gpu_memory():
    """Give the memory cached by ``torch`` back to the GPU."""
    import torch

    torch.cuda.empty_cache()


class HalvingBackend(Backend):
    """Backend that evaluates a call in two halves when the GPU runs out of memory.

    Parameters
    ----------
    backend : atombatch.backends.Backend
        The backend of the model, e.g. ``TorchSimBackend``.
    max_atoms : int or None, optional
        Most atoms in one call at the start; None for no bound.

    Notes
    -----
    On a call that runs out of memory (``is_out_of_memory``), the memory cached by ``torch`` is
    freed, ``max_atoms`` is lowered to half the atoms of that call, and the two halves of the
    structures are evaluated, each halved again if it runs out of memory too. The scheduler
    reads ``max_atoms`` at every round, so the later calls are already split, and the failed
    call is paid once. The results are those of the structures in the order given. Any other
    error, or one structure alone that does not fit, is raised: it fails the calculations of
    the call. Its traceback is printed here, once, and the error is marked
    (``TRACEBACK_PRINTED``) so that ``run_task`` does not print it again for each calculation.
    """

    def __init__(self, backend, max_atoms=None):
        self.backend = backend
        self.max_atoms = max_atoms

    def evaluate(self, structures, properties):
        atoms = sum(len(structure) for structure in structures)
        try:
            return self.backend.evaluate(structures, properties)
        except Exception as error:
            if len(structures) == 1 or not is_out_of_memory(error):
                print(f'call of the model failed on {len(structures)} structures, {atoms} atoms:',
                      file=sys.stderr, flush=True)
                traceback.print_exc()
                setattr(error, TRACEBACK_PRINTED, True)
                raise
        # Outside the except clause, so that the tensors of the failed call are released, and so
        # that the error of a half, already printed, goes up without being caught again here.
        free_gpu_memory()
        self.max_atoms = atoms // 2 if self.max_atoms is None else min(self.max_atoms, atoms // 2)
        print(f'out of GPU memory on {len(structures)} structures, {atoms} atoms: evaluated in '
              f'two halves; max_atoms = {self.max_atoms}', file=sys.stderr, flush=True)
        half = len(structures) // 2
        return (self.evaluate(structures[:half], properties)
                + self.evaluate(structures[half:], properties))


def run_task(context, job_path, started, device, observed):
    """Task of the scheduler: run one job with a batched calculator and write its result.

    Parameters
    ----------
    context : atombatch.TaskContext
        Given by the scheduler.
    job_path : pathlib.Path
        The ``job.json`` of the calculation.
    started : float
        ``time.monotonic()`` at the start of the process.
    device : dict
        What ``ase_run.check_cuda`` returned.
    observed : dict
        ``versions`` added to those of ``ase_run``; the other keys (those of
        ``prepare_model``) added to its ``observed``.

    Returns
    -------
    bool
        ``ok`` of the result.

    Notes
    -----
    An error goes in ``result.json`` and its traceback to stderr, after the path of the job;
    for an error of the model already printed by ``HalvingBackend``, one line only.
    """
    result_path = Path(job_path).resolve().parent / ase_run.RESULT_FILE
    try:
        result = ase_run.run_job(job_path, calculator=context.calculator(properties=PROPERTIES),
                                 started=started, device=device)
        result['observed']['versions'].update(observed['versions'])
        result['observed'].update((key, value) for key, value in observed.items()
                                  if key != 'versions')
    except Exception as error:  # the error is the result: the workflow reads result.json
        if getattr(error, TRACEBACK_PRINTED, False):
            print(f'{job_path}: failed with the error of its call of the model (traceback '
                  'above)', file=sys.stderr, flush=True)
        else:
            print(f'{job_path}:', file=sys.stderr)
            traceback.print_exc()
        result = {'ok': False, 'error': f'{type(error).__name__}: {error}'}
    ase_run.write_result(result_path, result)
    print(f"{'done' if result['ok'] else 'failed'}: {result_path}", flush=True)
    return result['ok']


def run_batch(job_paths, backend, max_active, started, device, observed):
    """Run the jobs of a batch with one model.

    Parameters
    ----------
    job_paths : list of pathlib.Path
    backend : atombatch.backends.Backend
        The model, e.g. ``HalvingBackend(TorchSimBackend(model))``.
    max_active : int or None
        Most calculations running at once; None for all.
    started, device, observed
        As ``run_task``.

    Returns
    -------
    scheduler : atombatch.Scheduler
    results : list of atombatch.TaskResult
        In the order of ``job_paths``; ``error`` is set only when a result could not be
        written.
    """
    scheduler = Scheduler(max_active=max_active)
    scheduler.add_model(MODEL_NAME, backend)
    for job_path in job_paths:
        task = functools.partial(run_task, job_path=job_path, started=started, device=device,
                                 observed=observed)
        scheduler.submit(task, MODEL_NAME, name=str(job_path))
    return scheduler, scheduler.run()


def main(argv=None):
    """Command line: ``torchsim_run.py batch.json``. Returns the exit code."""
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print('usage: torchsim_run.py batch.json', file=sys.stderr)
        return 2
    started = time.monotonic()
    batch_path = Path(argv[0]).resolve()
    batch = json.loads(batch_path.read_text(encoding='utf-8'))
    job_paths = [batch_path.parent / path for path in batch['jobs']]
    result_paths = [path.resolve().parent / ase_run.RESULT_FILE for path in job_paths]
    # A result left by an earlier execution must not stand for this one.
    for path in result_paths:
        path.unlink(missing_ok=True)
    try:
        device = ase_run.check_cuda()
        model, observed = prepare_model(batch)
    except Exception as error:  # every calculation of the batch gets the error
        traceback.print_exc()
        failed = {'ok': False, 'error': f'{type(error).__name__}: {error}'}
        for path in result_paths:
            ase_run.write_result(path, failed)
        print(f'failed: the {len(result_paths)} calculations of {batch_path}')
        return 0
    observed['versions'].update({name: ase_run.version_of(name) for name in BATCH_PACKAGES})
    backend = HalvingBackend(TorchSimBackend(model), max_atoms=batch['max_atoms'])
    scheduler, results = run_batch(job_paths, backend, batch['max_active'], started, device,
                                   observed)
    print(f'model calls: {json.dumps(scheduler.batch_totals)}')
    unwritten = [result for result in results if not result.ok]
    for result in unwritten:
        print(f'no result.json for {result.name}: {type(result.error).__name__}: '
              f'{result.error}', file=sys.stderr)
    return 1 if unwritten else 0


if __name__ == '__main__':
    sys.exit(main())
