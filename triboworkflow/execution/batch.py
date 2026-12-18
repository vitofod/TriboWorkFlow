# Author: Vito Foderà
# Created: 2026-12-10

"""Worker of a group of MLIP calculations run with one command (engine ``mlip-torchsim``).

The worker of a group whose manifest has ``engine = 'mlip-torchsim'`` (``Worker.run``) takes
all the calculations of the manifest that are free and runs them at once, with one command
of the executor of batches (``engines/mlip/torchsim_run.py``) on one GPU. Each calculation
keeps its own claim, attempt, files, states and results, as with pw.x:

1. in the order of the manifest, each calculation whose attempt ``n`` is the next one, with
   a record of the engine of the group (``Worker._next_attempt``), is claimed with
   ``O_EXCL`` as with pw.x; the record is read again, the files of an attempt not archived
   are refused, and the job of the attempt is made in memory. A check that fails removes the
   claim and leaves the calculation free; the calculations claimed by another worker are left
   out. All the claims are taken before anything runs; the records of a batch must share one
   energy model, the one the executor loads;
2. each calculation claimed gets attempt ``n`` in its record (process ``running``, time
   limit, command, digest of the jobscript, launch), then its ``job.json``: ``input.json``
   with ``max_seconds``, the same for all, counted from the start of the executor. A launch
   with ``restart`` continues a relaxation from the last structure of the previous attempt
   (``structure_last.extxyz``, archived in ``attempts/<n - 1>/``), written as
   ``structure_start.extxyz`` with the constraints of ``structure_in.extxyz``; without it the
   attempt starts from ``structure_in.extxyz``;
3. ``batch.json`` is written in a directory of this launch in the group,
   ``jobs/<group>/batch_<job>_<pid>/``, with the model of the energy model of the records,
   ``max_active`` and ``max_atoms`` of the manifest and the ``job.json`` of the calculations;
4. ``<run_command> torchsim_run.py batch.json >> torchsim_run.log 2>&1`` runs there, with
   bash;
5. each calculation gets the end of its attempt from its ``result.json``: the exit code of the
   executor, the digests of ``job.json`` and ``result.json``, the states (``scf`` ``'n/a'``),
   the reason of the stop, the steps of each optimizer and why ``FIRE2`` ran; when the
   executor ended and the geometry converged, the results, ``observed`` and
   ``structure_out.extxyz`` (``parsing.parse_mlip_calculation``). A calculation without
   ``result.json`` after the command ended has the process ``crashed`` and the stop
   ``'truncated'``.

The claims and the files stay in place until the archiving of the attempt. A worker killed
with its job leaves the attempts ``running``, with the ``result.json`` of the calculations
that the executor ended: the reconciliation reads them from the scheduler and the files.
"""

import dataclasses
import json
import logging
import math
import os
import subprocess
from types import SimpleNamespace

from triboworkflow.core.store import Attempt, AttemptFile, Status, file_digest, read_record, \
    write_record
from triboworkflow.engines.mlip import torchsim_engine as engine
from triboworkflow.engines.mlip.ase_job import AseResultError
from triboworkflow.engines.mlip.ase_run import LAST_STRUCTURE_FILE, RESULT_FILE
from triboworkflow.engines.mlip.torchsim_job import BATCH_FILE, JOB_FILE, batch_of, write_batch
from triboworkflow.engines.qe.results import Parsed

from .archive import ATTEMPT_FILES
from .layout import CLAIM_FILE, STRUCTURE_IN_FILE, attempt_dir, calc_dir, job_dir, system_dir
from .parsing import parse_mlip_calculation, with_parsed
# The worker imports this module only when it runs a batch.
from .worker import WorkerError, _now

logger = logging.getLogger(__name__)

# Exit codes of bash for a command that cannot start: running it again changes nothing, and
# the reconciliation leaves the calculations to the user.
NOT_STARTED_EXIT_CODES = {126: 'command not executable', 127: 'command not found'}


@dataclasses.dataclass
class _Claimed:
    """A calculation claimed for the batch, with its attempt to write."""

    launch: object
    path: object
    record: object
    job: dict
    start_text: str | None


def _attempt_job(launch, path, max_seconds):
    """``job.json`` and start structure of an attempt, nothing written."""
    if launch.values:
        raise WorkerError(f'attempt {launch.n} with {", ".join(launch.values)}: an MLIP has no '
                          'levels of remedies')
    for name in ATTEMPT_FILES[engine.ENGINE]:
        if (path / name).exists():
            raise WorkerError(f'{path / name} exists without a claim: a previous attempt was not '
                              'archived')
    input_text = (path / engine.INPUT_FILE).read_text(encoding='utf-8')
    start_text = None
    if launch.restart:
        last = attempt_dir(path, launch.n - 1) / LAST_STRUCTURE_FILE
        if last.is_file():
            start_text = engine.start_structure_text(
                (path / STRUCTURE_IN_FILE).read_text(encoding='utf-8'),
                last.read_text(encoding='utf-8'))
        else:
            logger.info('%s: no %s of attempt %d: attempt %d starts from %s', path,
                        LAST_STRUCTURE_FILE, launch.n - 1, launch.n, STRUCTURE_IN_FILE)
    job = engine.attempt_job(input_text, max_seconds, start_structure=start_text is not None)
    return job, start_text


def _claim(worker, launch, max_seconds, model):
    """Claim a calculation for the batch: ``(outcome, _Claimed or None)``.

    ``outcome`` is ``'claimed'``, ``'taken'``, ``'skipped'`` or ``'error'``, as for pw.x.
    """
    system, calc_id, n = launch.system, launch.calc_id, launch.n
    path = calc_dir(worker.run_dir, system, calc_id)
    claim = path / CLAIM_FILE
    try:
        if worker._next_attempt(launch) is None:
            logger.info('%s/%s: attempt %d already made: nothing to run', system, calc_id, n)
            return 'skipped', None
    except Exception as error:
        logger.error('%s/%s: not run: %s', system, calc_id, error)
        return 'error', None
    try:
        fd = os.open(claim, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
    except FileExistsError:
        logger.info('%s/%s: taken by another worker', system, calc_id)
        return 'taken', None
    try:
        record = worker._next_attempt(launch)
        if record is not None:
            if (record.energy_model.get('cueq_method') != engine.CUEQ_METHOD
                    or record.energy_model['kwargs'].get('enable_cueq') is not True):
                raise WorkerError('prepare the calculation again with mandatory cuEquivariance')
            if model is not None and record.energy_model != model:
                raise WorkerError('its energy model is not the one of the other calculations of '
                                  'the batch')
            job, start_text = _attempt_job(launch, path, max_seconds)
    except Exception as error:  # nothing was done: the calculation is left free
        os.close(fd)
        os.unlink(claim)
        logger.error('%s/%s: not run: %s', system, calc_id, error)
        return 'error', None
    if record is None:  # made and archived since the first look: free for a new group
        os.close(fd)
        os.unlink(claim)
        logger.info('%s/%s: attempt %d already made: nothing to run', system, calc_id, n)
        return 'skipped', None
    owner = {'n': n, 'job_id': worker.job_id, 'restart_count': worker.restart_count,
             'host': worker.host, 'pid': os.getpid(), 'since': _now()}
    with os.fdopen(fd, 'w', encoding='utf-8') as fh:
        fh.write(json.dumps(owner) + '\n')
        fh.flush()
        os.fsync(fh.fileno())
    return 'claimed', _Claimed(launch, path, record, job, start_text)


def _start(worker, item, max_seconds, command):
    """Attempt ``n`` in the record, then ``job.json`` and the start structure."""
    launch, path, record = item.launch, item.path, item.record
    attempt = Attempt(n=launch.n, job_id=worker.job_id, host=worker.host, started=_now(),
                      max_seconds=max_seconds, run_command=worker.manifest.run_command,
                      jobscript_digest=worker.manifest.jobscript_digest,
                      input=AttemptFile(JOB_FILE), output=AttemptFile(RESULT_FILE),
                      status=Status(process='running'), remedies=launch.remedies())
    record = dataclasses.replace(record, status=Status(process='running'), results=None,
                                 observed=None,
                                 engine=dataclasses.replace(record.engine, version=None),
                                 attempts=record.attempts + (attempt,))
    write_record(system_dir(worker.run_dir, launch.system), record)
    if item.start_text is not None:
        (path / engine.START_STRUCTURE_FILE).write_text(item.start_text, encoding='utf-8')
    (path / JOB_FILE).write_text(json.dumps(item.job, indent=2) + '\n', encoding='utf-8')
    logger.info('%s/%s: attempt %d, %s, max_seconds = %s: %s', launch.system, launch.calc_id,
                launch.n, f'from {engine.START_STRUCTURE_FILE}' if item.start_text is not None
                else f'from {STRUCTURE_IN_FILE}', max_seconds, command)


def finish_attempt(run_dir, system, calc_id, n, exit_code, ended, job_state=None,
                   process_without_result='crashed'):
    """Write the end of attempt ``n`` of an MLIP calculation from its ``result.json``.

    The worker calls it when the executor ended; the reconciliation when the job of a worker
    that did not see the executor end is over, with the state of the job.

    Parameters
    ----------
    run_dir : path-like
    system, calc_id : str
    n : int
        The attempt, the last of the record.
    exit_code : int or None
        Exit code of the executor; None when not known (e.g. a job killed).
    ended : str or None
        ISO 8601 time of the end.
    job_state : str or None, optional
        State of the job, as printed by the scheduler; None keeps the one recorded.
    process_without_result : str, optional
        ``process`` of an attempt without ``result.json``: ``'crashed'`` when the executor
        ended, ``'killed'`` when the scheduler stopped the job.

    Returns
    -------
    triboworkflow.core.store.Record
        As written.

    Raises
    ------
    WorkerError
        If the last attempt of the record is not ``n``.
    """
    sdir = system_dir(run_dir, system)
    path = calc_dir(run_dir, system, calc_id)
    record = read_record(sdir, calc_id)
    last = record.attempts[-1] if record.attempts else None
    if last is None or last.n != n:
        raise WorkerError(f'{system}/{calc_id}: the last attempt in the record is not {n}; the end '
                          f'of attempt {n} is not written')
    found = None
    try:
        status, stop_reason, found = engine.status(path)
    except AseResultError as error:
        logger.warning('%s/%s: %s', system, calc_id, error)
        status, stop_reason = Status(), None
    if status.process is None and found is not None:
        # No result.json: the executor did not reach the end of this calculation.
        status = Status(process=process_without_result)
    if found is not None and found.error is not None:
        logger.error('%s/%s: attempt %d failed: %s', system, calc_id, n, found.error)
    parsed, version = Parsed(None), None
    if status.summary == 'completed':
        parsed, version = parse_mlip_calculation(path, record.energy_model)
        if parsed.parsing == 'failed':
            logger.warning('%s/%s: result not read: %s', system, calc_id, parsed.reason)
    result, job = path / RESULT_FILE, path / JOB_FILE
    done = dataclasses.replace(
        last, ended=ended, exit_code=exit_code,
        job_state=job_state if job_state is not None else last.job_state,
        # A worker stopped between the record and job.json leaves no job.json: the file
        # recorded at the start stays, without digest, and the attempt ends all the same.
        input=AttemptFile(JOB_FILE, file_digest(job)) if job.is_file() else last.input,
        output=AttemptFile(RESULT_FILE, file_digest(result)) if result.is_file() else None,
        stop_reason=stop_reason, status=status,
        steps=found.steps if found is not None else None,
        fallback=found.fallback if found is not None else None)
    record = with_parsed(record, done, parsed, version)
    write_record(sdir, record)
    return record


def run_batch(worker):
    """Run the free calculations of the manifest of a worker with one command.

    Parameters
    ----------
    worker : triboworkflow.execution.worker.Worker
        With a manifest of the engine ``mlip-torchsim``.

    Returns
    -------
    list of (str, str, str)
        ``(system, calc_id, outcome)`` of each calculation of the manifest, as ``Worker.run``:
        ``'ran'`` for those of the batch.
    """
    manifest = worker.manifest
    max_seconds = math.floor(worker.time_left())
    if max_seconds <= 0:
        logger.info('No time left: no calculation of %s runs', manifest.name)
        return []
    outcomes, batch, model = [], [], None
    for launch in manifest.calculations:
        outcome, item = _claim(worker, launch, max_seconds, model)
        if item is not None:
            batch.append(item)
            model = item.record.energy_model
            outcome = 'ran'
        outcomes.append((launch.system, launch.calc_id, outcome))
    if not batch:
        return outcomes
    command = engine.command(manifest.run_command)
    for item in batch:
        _start(worker, item, max_seconds, command)
    launch_dir = job_dir(worker.run_dir, manifest.name) / \
        f'batch_{worker.job_id or "local"}_{os.getpid()}'
    launch_dir.mkdir(parents=True)
    # The executor takes the model as the energy model gives it: type, path, kwargs and the
    # tables of D3 (no D3 in the records written before it existed).
    dispersion = model.get('dispersion')
    mlip = SimpleNamespace(type=model['type'], path=model['path'], kwargs=model['kwargs'],
                           dispersion=None if dispersion is None
                           else SimpleNamespace(parameters=dispersion['parameters']))
    write_batch(launch_dir / BATCH_FILE,
                batch_of(mlip, [item.path / JOB_FILE for item in batch],
                         manifest.resources.get('max_active'), manifest.resources.get('max_atoms')))
    logger.info('%d calculations in %s: %s', len(batch), launch_dir, command)
    exit_code = subprocess.run(command, shell=True, cwd=launch_dir,
                               executable='/bin/bash').returncode
    logger.info('Executor of %s ended with exit code %d', launch_dir, exit_code)
    if exit_code in NOT_STARTED_EXIT_CODES:
        logger.error('The executor did not start (%s): check run_command of [execution]; '
                     'the error of bash is in %s', NOT_STARTED_EXIT_CODES[exit_code],
                     launch_dir / engine.BATCH_LOG_FILE)
    ended = _now()
    for item in batch:
        launch = item.launch
        try:
            record = finish_attempt(worker.run_dir, launch.system, launch.calc_id, launch.n,
                                    exit_code, ended)
        except Exception as error:  # the others are written all the same
            logger.error('%s/%s: end of attempt %d not written: %s', launch.system,
                         launch.calc_id, launch.n, error)
            continue
        logger.info('%s/%s: attempt %d %s', launch.system, launch.calc_id, launch.n,
                    record.status.summary)
    return outcomes
