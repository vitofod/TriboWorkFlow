# Author: Vito Foderà
# Created: 2026-10-29

"""Reconciliation of the calculations of a run with their claims, jobs and outputs.

Before anything new is submitted, each calculation is brought up to date
with what its record, its claim, the scheduler and its output tell, and is
classified (``CalcState``):

===============  =========================================================
``state``        Meaning
===============  =========================================================
``new``          no attempt, and no group of jobs for the first one
``pending``      a group of jobs for the next attempt is not over yet
``running``      an attempt runs, or the end of its job is awaited
``held``         the job of the claim is held in the queue: it is kept as it
                 is, never replaced nor released, and no attempt is used
``completed``    the last attempt ended with the SCF and the geometry
                 converged
``unchanged``    the last attempt crashed, was killed or stopped at
                 ``max_seconds``: it may run again with the input unchanged
``remedy``       the last attempt ended without convergence (SCF, or the
                 steps of a relaxation)
``manual``       no automatic relaunch: the user decides
``uncertain``    what happened cannot be established now; the claim is kept
``not_taken``    every group of jobs for the next attempt is over, none of
                 their workers took it, and the last of them made progress
===============  =========================================================

Whether ``unchanged``, ``remedy`` and ``not_taken`` run again, and how, is
decided by the policy of the relaunches; nothing is archived or submitted
here. The states of the jobs are those of the job manager, read after its
cycle; a job the manager does not follow (e.g. one of a submission whose
outcome was not known) is asked to the scheduler.

A group of jobs makes progress when a worker takes at least one of the
attempts it lists. When the last group for the next attempt of a
calculation ended without progress, the calculation is ``manual``, with the
jobs of the group and their states: what stopped them is not deduced. The
groups withdrawn and the launches retired by a replacement of calculations
(``replacement.py``) do not count for the calculation replaced, which starts
again from attempt 1; for the other calculations of a group the progress
recorded by the replacement counts.

An attempt recorded as ``running`` is fixed only when the run of the job
that wrote its claim is over:

- the job is in a final state confirmed by the last query;
- the job is in the queue again, to run (``JobScheduler.is_queued``, not
  held): the scheduler requeued it, since a claim is written only while the
  job runs;
- a Slurm job runs with more restarts (``sacct`` field ``Restarts``) than the
  ``restart_count`` of the claim, read as 0 when null, since Slurm sets
  ``SLURM_RESTART_COUNT`` only after a restart: the job was requeued and runs
  again;
- a Slurm job is ``PREEMPTED`` at a query at least ``polling_interval``
  seconds after the first one that reported it so, with the restarts of
  the claim or more: Slurm did not requeue the run that wrote the claim.

Without the restart count (a claim without it, another scheduler, restarts
that cannot be read) the run of a job that is still active is not told
apart from a later one: the attempt stays ``running`` until the job ends,
and a preempted job is ``uncertain``. A claim without a job id (a worker
started by hand, or a scheduler whose job id is not known) is
``uncertain``. A job that the scheduler no longer reports is ``uncertain``,
since its absence does not tell how it ended.

The fixed attempt gets the state of the job as printed (for a requeued job,
the state of its new run), the states read from the output with
``record_status``, with the job ``'killed'`` when the scheduler stopped it
(``KILLED_STATES``, or requeued it) and ``'finished'`` otherwise, the reason
of the stop and the clean stop read from the output, for an attempt that
continued the previous one what it read from its files (``restart.py``), and
the digests of ``run.pwi`` and ``output.pwo`` (with an MLIP, see below). The exit code and
the end time stay null:
the worker did not see the command end. An output that pw.x closed decides
the states whatever the job did. When those states say that the calculation
is over and converged, its results are read as the worker does
(``parsing.py``), with the version printed. A claim of an attempt that the record does
not have (the worker stopped between the claim and the record) gets the
attempt, with the launch of its group, once the run of its job is over.

A calculation that gives the charge density is still ``running`` after pw.x
while pp.x runs: its last attempt was parsed and the state ``density`` is
not known. Once the run of the job that wrote the claim is over, the state
is read from the files as the worker reads it (``parsing.density_problem``),
with the exit code null; an attempt whose worker stopped before pp.x ran, or
whose pw.x run is fixed here, gets ``density`` ``'failed'`` with the reason.
A charge density that failed is never run again automatically: the attempt
is ``completed`` by pw.x, and the orchestrator gives the calculation to the
user, since its results cannot be used (``reuse_problem``).

Outcome of an ended attempt (``attempt_outcome``):

- ``completed``: ``Status.summary`` is ``'completed'``;
- ``remedy``: process ``ended``, stopped with ``scf_not_converged`` or
  ``max_steps``;
- ``unchanged``: process ``ended``, stopped at ``max_seconds``; process
  ``crashed`` or ``killed`` without an error of pw.x, when the worker saw
  the command end (an output without a closing line, or none); when only the
  job tells it, a job requeued or ended in a state of ``RELAUNCH_STATES``;
- ``manual``: an attempt that did not run because the output directories of
  the previous attempts could not be removed (``Attempt.outdir_removal``
  ``'failed'``); the end of the process not known; an error of pw.x
  (``Error in routine``), reported with its routine, code and message read
  from the output, which is kept, and with an advice for the errors of
  ``status.ERROR_ADVICE`` (``c_bands``: a larger smearing and more bands):
  the user may run the attempt again; any
  other reason of the stop (``user_request``, ``optimizer_failed``, not
  recognized); a job ended in any other state (e.g. Slurm ``CANCELLED``,
  ``DEADLINE``, ``OUT_OF_MEMORY``, HTCondor removed).

MLIP calculations (engine ``mlip-torchsim``) run in batches, one claim and one
attempt each (``batch.py``). While the run of the job is not over, an attempt
without ``result.json`` is awaited as any other. Once it is over, each attempt
gets its end from its own ``result.json`` (``batch.finish_attempt``): the
calculations that the executor ended keep their states and results; those
without ``result.json`` are ``killed`` or ``crashed`` as the job tells, and
the outcome follows the rules above. An MLIP has no levels of remedies: an
attempt stopped at ``max_steps`` or ``max_seconds`` is ``unchanged``; a failed
executor (``ok`` false) is ``manual``, with its error read from ``result.json``;
so is a command that bash could not start (exit code 126 or 127), with the
``torchsim_run.log`` of its batch: running it again would change nothing.
"""

import dataclasses
import datetime
import json
import logging
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from triboworkflow.core.guard import hpc_only
from triboworkflow.core.store import (Attempt, AttemptFile, DensityRun, Status, file_digest,
                                      read_record, write_record)
from triboworkflow.engines.mlip.ase_run import RESULT_FILE
from triboworkflow.engines.mlip.torchsim_engine import BATCH_LOG_FILE
from triboworkflow.engines.qe.ppi import PROGRAM as PP_PROGRAM
from triboworkflow.engines.qe.results import Parsed
from triboworkflow.engines.qe.status import (PwOutputError, error_advice, read_pw_status,
                                             record_status, version_warning)

from .archive import ENGINE_FILES, RESTART_COUNT_KEY, read_claim, released_in_part
from .batch import NOT_STARTED_EXIT_CODES, finish_attempt
from .jobs import MANIFEST_FILE, is_withdrawn, read_manifest
from .layout import CLAIM_FILE, INPUT_FILE, JOBS_DIR, OUTPUT_FILE, calc_dir, job_dir, system_dir
from .manager import HOLD_MESSAGES
from .parsing import density_problem, parse_calculation, with_parsed
from .replacement import retired_launches
from .restart import previous_parallelization, restart_outcome, restart_warnings
from .scheduler import REVERSIBLE_STATES, JobSchedulerError
from .worker import WorkerError, density_files, read_input

logger = logging.getLogger(__name__)

STATES = ('new', 'pending', 'running', 'held', 'completed', 'unchanged', 'remedy', 'manual',
          'uncertain', 'not_taken')

# Reason of an attempt stopped by an error of pw.x, followed by its details.
PW_ERROR = 'pw.x error'

# Reason of an MLIP attempt whose executor failed (``result.json`` with ``ok`` false),
# followed by its error.
EXECUTOR_ERROR = 'executor error'

# Reason of an MLIP attempt whose command did not start (``NOT_STARTED_EXIT_CODES``),
# followed by the log of the executor.
EXECUTOR_NOT_STARTED = 'executor not started'

# Reasons of the stop of a run that pw.x closed without convergence.
REMEDY_STOPS = ('scf_not_converged', 'max_steps')
# Reasons of the stop of an MLIP attempt that runs again unchanged: an MLIP has no levels of
# remedies.
MLIP_UNCHANGED_STOPS = ('max_steps', 'max_seconds')

# Ended states of a job after which an attempt whose output does not tell the
# end may run again unchanged. Slurm: walltime, failure of a node or of its
# boot, preemption without requeue, end of the jobscript with or without an
# error. PBS, Torque and HTCondor: the end of the job, which says nothing more.
RELAUNCH_STATES = {
    'slurm': frozenset({'TIMEOUT', 'NODE_FAIL', 'BOOT_FAIL', 'PREEMPTED', 'COMPLETED',
                        'FAILED'}),
    'pbs': frozenset({'F'}),
    'torque': frozenset({'C'}),
    'htcondor': frozenset({'4'}),
    'condor': frozenset({'4'}),
}

# Ended states in which the scheduler stopped the job: an attempt with a
# truncated output was killed. After the other ended states it crashed.
KILLED_STATES = {
    'slurm': frozenset({'TIMEOUT', 'NODE_FAIL', 'BOOT_FAIL', 'PREEMPTED', 'DEADLINE',
                        'CANCELLED', 'OUT_OF_MEMORY'}),
    'htcondor': frozenset({'3'}),
    'condor': frozenset({'3'}),
}

_PROCESS_FROM_JOB = {'killed': 'killed', 'finished': 'crashed'}


@dataclass(frozen=True)
class CalcState:
    """Where a calculation stands after the reconciliation.

    Attributes
    ----------
    system, calc_id : str
        The calculation.
    state : str
        One of ``STATES`` (see the module docstring).
    attempts : int
        Attempts in the record.
    reason : str or None
        What decided ``unchanged``, ``remedy`` or ``manual`` (the reason of
        the stop with the details of an error of pw.x, the state of the job,
        or the evidence of a group without progress); what is not
        established for ``uncertain``; what is awaited for ``running`` and
        ``held``.
    released : bool
        True if the calculation has no claim: its last attempt, if any, was
        archived and the next one can be taken. False if the last attempt
        is still to be archived before a relaunch.
    groups : tuple of str
        Groups of jobs that list the next attempt.
    fixed : bool
        True if the reconciliation wrote the end of an attempt in the record.
    launch : triboworkflow.execution.jobs.Launch or None
        For a next attempt that every group listing it left untaken
        (``not_taken``, or ``manual`` without progress), the launch of the
        last of those groups; None otherwise.
    """

    system: str
    calc_id: str
    state: str
    attempts: int
    reason: str | None = None
    released: bool = False
    groups: tuple = ()
    fixed: bool = False
    launch: object = None


def attempt_outcome(attempt, scheduler, engine='qe'):
    """Outcome of an ended attempt and its reason (see the module docstring).

    Parameters
    ----------
    attempt : triboworkflow.core.store.Attempt
        Attempt whose process is not ``running``.
    scheduler : triboworkflow.execution.scheduler.JobScheduler
        Scheduler of the job, which reads ``attempt.job_state``.
    engine : str, optional
        Engine of the record. An MLIP has no levels of remedies: its attempts stopped at
        ``max_steps`` or ``max_seconds`` run again unchanged (``MLIP_UNCHANGED_STOPS``).

    Returns
    -------
    outcome : str
        ``'completed'``, ``'unchanged'``, ``'remedy'`` or ``'manual'``.
    reason : str or None
        The reason of the stop or the state of the job that decided it;
        ``PW_ERROR`` for an error of pw.x, whose details are in the output,
        ``EXECUTOR_ERROR`` for a failed MLIP executor, whose error is in
        ``result.json``, ``EXECUTOR_NOT_STARTED`` for an MLIP command that bash
        could not start (``Reconciler`` adds the details).

    Raises
    ------
    ValueError
        If the attempt is recorded as running.
    """
    status, stop = attempt.status, attempt.stop_reason
    if status.process == 'running':
        raise ValueError(f'attempt {attempt.n} is recorded as running')
    if attempt.outdir_removal == 'failed':
        return 'manual', (f'attempt {attempt.n} did not run: the output directories of the '
                          'previous attempts were not removed (see the log of its worker)')
    if status.summary == 'completed':
        return 'completed', None
    if status.process not in ('ended', 'crashed', 'killed'):
        return 'manual', 'end of the process not known'
    if status.process == 'ended':
        if engine != 'qe' and stop in MLIP_UNCHANGED_STOPS:
            return 'unchanged', stop
        if engine == 'qe' and stop in REMEDY_STOPS:
            return 'remedy', stop
        if stop == 'max_seconds':
            return 'unchanged', stop
        return 'manual', f'stop reason {stop}' if stop else 'stop reason not recognized'
    if stop == 'error':
        return 'manual', PW_ERROR if engine == 'qe' else EXECUTOR_ERROR
    if engine != 'qe' and attempt.exit_code in NOT_STARTED_EXIT_CODES:
        return 'manual', EXECUTOR_NOT_STARTED
    if attempt.job_state is None or stop not in (None, 'truncated'):
        return 'unchanged', 'crashed'
    if scheduler.is_active(attempt.job_state):
        return 'unchanged', f'job {attempt.job_state}: requeued'
    if scheduler.state_name(attempt.job_state) in RELAUNCH_STATES.get(scheduler.scheduler_name, ()):
        return 'unchanged', f'job {attempt.job_state}'
    return 'manual', f'job {attempt.job_state}'


def density_pending(record):
    """Whether the charge density of the last attempt of a record is still to be known.

    True for a calculation that gives it, whose last attempt was parsed
    (pw.x over and converged, results read) and has no ``density`` state.
    """
    last = record.attempts[-1] if record.attempts else None
    return (record.density and last is not None and last.status.parsing == 'ok'
            and last.status.density is None)


def with_density(record, run):
    """Record with the post-processing ``run`` of its last attempt and its state."""
    last = record.attempts[-1]
    status = dataclasses.replace(last.status, density='ok' if run.error is None else 'failed')
    done = dataclasses.replace(last, density=run, status=status)
    return dataclasses.replace(record, status=status, attempts=record.attempts[:-1] + (done,))


def read_groups(run_dir):
    """Manifests of the groups of jobs of a run, registered or not, but the withdrawn ones.

    A withdrawn group (``JobManager.withdraw``) never had a job: its launches
    count for no calculation.

    Returns
    -------
    dict
        Name → ``Manifest``, for every group with a manifest in
        ``<run>/jobs/`` and not withdrawn, in the order of the names.
    """
    groups = {}
    root = Path(run_dir) / JOBS_DIR
    if root.is_dir():
        for path in sorted(root.iterdir()):
            if (path / MANIFEST_FILE).is_file() and not is_withdrawn(path):
                manifest, _ = read_manifest(path / MANIFEST_FILE)
                groups[manifest.name] = manifest
    return groups


def launch_index(groups, retired=None):
    """Launches of groups of jobs by calculation and attempt.

    Parameters
    ----------
    groups : dict
        Name → ``Manifest`` (``read_groups``).
    retired : dict or None, optional
        ``{(system, calc_id): {group: progress}}`` (``retired_launches``):
        the launches of these groups no longer count for the calculation.

    Returns
    -------
    dict
        ``{(system, calc_id): {n: [(group name, Launch), ...]}}``.
    """
    retired = retired or {}
    index = defaultdict(lambda: defaultdict(list))
    for name, manifest in groups.items():
        for launch in manifest.calculations:
            if name not in retired.get(launch.calc, ()):
                index[launch.calc][launch.n].append((name, launch))
    return index


def run_launches(run_dir):
    """``launch_index`` of the groups of a run, without the launches retired by replacements."""
    return launch_index(read_groups(run_dir), retired_launches(run_dir))


def jobs_of_the_workers(run_dir, name, known=()):
    """Jobs whose workers took calculations of a group, as the claims and the records tell.

    For a submission of outcome not known: the worker of a job writes its id
    in the claim and in the attempt of each calculation it takes, so a job of
    the group that the registry lacks shows there. Only the attempts that the
    group lists are read. The job is not registered here: the user checks it
    (a worker started by hand in another job would write that job) and gives
    it to ``JobManager.resolve_submission``.

    Parameters
    ----------
    run_dir : path-like
        Directory of the run.
    name : str
        Name of the group.
    known : collection of str, optional
        Ids already registered, left out.

    Returns
    -------
    list of str
        The ids found, sorted; empty for a group without manifest (an
        analysis) or whose claims and records name no other job.
    """
    run_dir = Path(run_dir)
    path = job_dir(run_dir, name) / MANIFEST_FILE
    if not path.is_file():
        return []
    manifest, _ = read_manifest(path)
    found = set()
    for launch in manifest.calculations:
        claim_path = calc_dir(run_dir, launch.system, launch.calc_id) / CLAIM_FILE
        claim = read_claim(claim_path) if claim_path.is_file() else None
        if claim is not None and claim['n'] == launch.n and claim['job_id'] is not None:
            found.add(str(claim['job_id']))
        try:
            record = read_record(system_dir(run_dir, launch.system), launch.calc_id)
        except (OSError, ValueError):
            continue
        if len(record.attempts) >= launch.n and record.attempts[launch.n - 1].job_id is not None:
            found.add(str(record.attempts[launch.n - 1].job_id))
    return sorted(found - set(map(str, known)))


class LaunchError(ValueError):
    """The launch of an attempt that the manifests do not give for certain."""


def _only_launch(entries):
    """The launch listed by every ``(group, Launch)`` of ``entries`` if they agree, else None."""
    distinct = {json.dumps(launch.remedies(), sort_keys=True) for _, launch in entries}
    return entries[0][1] if len(distinct) == 1 else None


def launch_for(run_dir, system, calc_id, n, group=None):
    """Launch of attempt ``n`` of a calculation, from the manifests of the groups.

    Parameters
    ----------
    run_dir : path-like
        Directory of the run.
    system, calc_id : str
        The calculation.
    n : int
        Number of the attempt.
    group : str or None, optional
        Group whose launch is taken; by default the launch that every group
        listing the attempt gives (the same kind, level and values).

    Returns
    -------
    triboworkflow.execution.jobs.Launch

    Raises
    ------
    LaunchError
        If no group lists the attempt, ``group`` does not list it, or the
        groups that list it give different launches: the message lists them,
        with kind and level, to choose one.
    """
    entries = run_launches(run_dir).get((system, calc_id), {}).get(n, [])
    where = f'attempt {n} of {system}/{calc_id}'
    if not entries:
        raise LaunchError(f'no group lists {where}: its launch is not known')
    if group is not None:
        for name, launch in entries:
            if name == group:
                return launch
        raise LaunchError(f'group {group} does not list {where}; groups that list it: '
                          f'{", ".join(name for name, _ in entries)}')
    launch = _only_launch(entries)
    if launch is None:
        listed = ', '.join(f'{name} ({launch.kind}, level {launch.level})'
                           for name, launch in entries)
        raise LaunchError(f'the groups that list {where} give different launches: {listed}; '
                          'choose one with --from-group')
    return launch


class Reconciler:
    """Reconciliation of the calculations of a run.

    Parameters
    ----------
    run_dir : path-like
        Directory of the run.
    manager : triboworkflow.execution.manager.JobManager
        Job manager of the run, after its cycle.
    polling_interval : int
        Seconds between two queries that confirm a preemption
        (``polling_interval`` of ``[execution]``).
    """

    def __init__(self, run_dir, manager, polling_interval):
        self.run_dir = Path(run_dir)
        self.manager = manager
        self.scheduler = manager.scheduler
        self.polling_interval = polling_interval
        self.groups = read_groups(self.run_dir)
        self.retired = retired_launches(self.run_dir)
        self.launches = launch_index(self.groups, self.retired)

    def reconcile(self, calculations):
        """``CalcState`` of each ``(system, calc_id)``, in order."""
        return [self.calculation(system, calc_id) for system, calc_id in calculations]

    def calculation(self, system, calc_id):
        """Bring one calculation up to date and classify it.

        Returns
        -------
        CalcState
            A record that cannot be read gives ``uncertain`` with the error.
        """
        try:
            record = read_record(system_dir(self.run_dir, system), calc_id)
        except (OSError, ValueError) as error:
            return CalcState(system, calc_id, 'uncertain', 0, f'record not read: {error}')
        path = calc_dir(self.run_dir, system, calc_id)
        if (path / CLAIM_FILE).exists():
            return self._claimed(system, calc_id, path, record)

        k = len(record.attempts)
        state = _maker(system, calc_id, k, released=True)
        left = [name for name in ENGINE_FILES[record.engine.name] if (path / name).exists()]
        if left:
            return state('uncertain', f'{", ".join(left)} without a claim')
        if k and record.attempts[-1].status.process == 'running':
            return state('uncertain', f'attempt {k} recorded as running without a claim')
        groups = self._groups(system, calc_id, k + 1)
        if groups:
            if not all(self._group_over(name) for name in groups):
                return state('pending', groups=groups)
            last = max(groups, key=list(self.manager.groups).index)
            launch = next(launch for name, launch in self.launches[(system, calc_id)][k + 1]
                          if name == last)
            if not self._progress(last):
                return state('manual', self._no_progress(last), groups=groups, launch=launch)
            return state('not_taken', groups=groups, launch=launch)
        if not k:
            return state('new')
        return state(*self._outcome(path, record))

    # --- calculations with a claim ---------------------------------------------

    def _claimed(self, system, calc_id, path, record):
        k = len(record.attempts)
        state = _maker(system, calc_id, k, released=False)
        last = record.attempts[-1] if k else None
        claim = read_claim(path / CLAIM_FILE)
        if claim is None:
            return state('uncertain', 'empty claim: the worker stopped right after taking the '
                                      'calculation, or is taking it now')
        n = claim['n']
        if n == k + 1:
            return self._claim_without_attempt(system, calc_id, path, record, claim, state)
        if n != k:
            return state('uncertain', f'claim of attempt {n}, the record has {k} attempts')
        if released_in_part(claim, record) == 'record':
            return state('uncertain', f'empty claim released in part: attempt {n} is recorded, '
                                      'not archived yet; release the claim again')
        if last.status.process != 'running':
            if density_pending(record):
                return self._density_end(system, path, record, claim, state)
            return state(*self._outcome(path, record))
        if last.job_id is None:
            return state('uncertain', f'attempt {n} runs without a job id: a worker started by '
                                      'hand, or a scheduler that does not give the id')
        verdict, detail = self.run_over(last.job_id, claim)
        if verdict != 'over':
            return state(verdict, detail)
        if record.engine.name != 'qe':
            return self._mlip_end(system, calc_id, path, n, detail, state)
        try:
            status, stop, clean, parsed, pw = self._end_from_output(
                path, self._job_end(detail), record.energy_model)
        except (OSError, ValueError, WorkerError) as error:
            return state('uncertain', f'end of attempt {n} not read: {error}')
        version = pw.version if pw is not None else None
        note = version_warning(version) if version is not None else None
        if note is not None:
            logger.warning('%s/%s: %s', system, calc_id, note)
        if parsed.parsing == 'failed':
            logger.warning('%s/%s: output not parsed: %s', system, calc_id, parsed.reason)
        restart = None
        if pw is not None and last.remedies.get('restart') is True:
            restart = restart_outcome(pw, previous_parallelization(path, record))
            for note in restart_warnings(restart):
                logger.warning('%s/%s: attempt %d: %s', system, calc_id, n, note)
        run_input, output = ENGINE_FILES['qe']
        files = {name: (AttemptFile(name, file_digest(path / name)) if (path / name).is_file()
                        else getattr(last, role))
                 for name, role in ((run_input, 'input'), (output, 'output'))}
        done = dataclasses.replace(last, job_state=detail, status=status, stop_reason=stop,
                                   clean_stop=clean, input=files[run_input],
                                   output=files[output], restart=restart)
        fixed = with_parsed(record, done, parsed, version)
        if density_pending(fixed):  # pp.x runs only after the worker records the end of pw.x
            fixed = with_density(fixed, DensityRun(PP_PROGRAM, error=(
                f'pp.x did not run: the worker stopped before recording the end of pw.x (job '
                f'{detail})')))
        write_record(system_dir(self.run_dir, system), fixed)
        return dataclasses.replace(state(*self._outcome(path, fixed)), fixed=True)

    def _mlip_end(self, system, calc_id, path, n, detail, state):
        """End of a running MLIP attempt whose job is over, from its ``result.json``.

        The executor writes ``result.json`` of each calculation it ends: those of a batch
        stopped by its job keep their results, the others are killed or crashed as the job
        tells (``batch.finish_attempt``).
        """
        try:
            fixed = finish_attempt(self.run_dir, system, calc_id, n, None, None, job_state=detail,
                                   process_without_result=_PROCESS_FROM_JOB[self._job_end(detail)])
        except (OSError, ValueError, WorkerError) as error:
            return state('uncertain', f'end of attempt {n} not read: {error}')
        return dataclasses.replace(state(*self._outcome(path, fixed)), fixed=True)

    def _density_end(self, system, path, record, claim, state):
        """A parsed attempt whose charge density is not known: pp.x runs, or its worker stopped."""
        last = record.attempts[-1]
        n = last.n
        if last.job_id is None:
            return state('uncertain', f'charge density of attempt {n} not known, and the attempt '
                                      'has no job id')
        verdict, detail = self.run_over(last.job_id, claim)
        if verdict != 'over':
            return state(verdict, f'charge density of attempt {n} being written: {detail}')
        if last.density is None:
            run = DensityRun(PP_PROGRAM, error=f'pp.x did not run: the worker stopped after pw.x '
                                               f'(job {detail})')
        else:
            run = dataclasses.replace(last.density, error=density_problem(path),
                                      **density_files(path))
        fixed = with_density(record, run)
        write_record(system_dir(self.run_dir, system), fixed)
        if run.error is not None:
            logger.warning('%s/%s: charge density of attempt %d not usable: %s', system,
                           record.calc_id, n, run.error)
        return dataclasses.replace(state(*self._outcome(path, fixed)), fixed=True)

    def _claim_without_attempt(self, system, calc_id, path, record, claim, state):
        """A claim of attempt ``k + 1``: the worker stopped (or is) before writing it."""
        n = claim['n']
        if released_in_part(claim, record) == 'claim':
            return state('uncertain', f'empty claim released in part: attempt {n} is not in the '
                                      'record yet; release the claim again')
        if claim['job_id'] is None:
            return state('uncertain', f'claim of attempt {n} without a job id, not in the record')
        left = [name for name in ENGINE_FILES[record.engine.name] if (path / name).exists()]
        if left:
            return state('uncertain', f'{", ".join(left)} of attempt {n}, not in the record')
        verdict, detail = self.run_over(claim['job_id'], claim)
        if verdict != 'over':
            return state(verdict, detail)
        launch = self._launch(system, calc_id, n, claim['job_id'])
        status = Status(process=_PROCESS_FROM_JOB[self._job_end(detail)])
        attempt = Attempt(n=n, job_id=claim['job_id'], host=claim['host'],
                          started=claim['since'], job_state=detail, status=status,
                          remedies=launch.remedies() if launch is not None else {})
        self._write(system, record, record.attempts + (attempt,), status)
        return dataclasses.replace(
            state(*attempt_outcome(attempt, self.scheduler, record.engine.name)),
            attempts=n, fixed=True)

    def _write(self, system, record, attempts, status):
        write_record(system_dir(self.run_dir, system),
                     dataclasses.replace(record, status=status, attempts=attempts))

    def _outcome(self, path, record):
        """``attempt_outcome`` of the last attempt of a record, with the details of an error of
        pw.x read from its output, or the error of a failed MLIP executor."""
        attempt = record.attempts[-1]
        outcome, reason = attempt_outcome(attempt, self.scheduler, record.engine.name)
        if reason == EXECUTOR_NOT_STARTED:
            # The batches of the job of the attempt, in the groups that list it.
            logs = [str(log) for group in self._groups(record.system, record.calc_id, attempt.n)
                    for log in sorted(job_dir(self.run_dir, group).glob(
                        f'batch_{attempt.job_id or "local"}_*/{BATCH_LOG_FILE}'))]
            return outcome, (f'{EXECUTOR_NOT_STARTED}: exit code {attempt.exit_code} of bash, '
                             f'{NOT_STARTED_EXIT_CODES[attempt.exit_code]}; check run_command '
                             f'of [execution]; log: {", ".join(logs) or "not found"}')
        if reason == EXECUTOR_ERROR:
            result = path / (attempt.output.path if attempt.output is not None else RESULT_FILE)
            try:
                error = json.loads(result.read_text(encoding='utf-8'))['error']
            except (OSError, ValueError, KeyError, TypeError) as failure:
                return outcome, f'{EXECUTOR_ERROR}; details not read from {result}: {failure}'
            return outcome, f'{EXECUTOR_ERROR}: {error} (result: {result})'
        if reason != PW_ERROR:
            return outcome, reason
        output = path / (attempt.output.path if attempt.output is not None else OUTPUT_FILE)
        try:
            calculation, _ = read_input(path / INPUT_FILE)
            error = read_pw_status(output, calculation).error
        except (OSError, ValueError, WorkerError) as failure:
            return outcome, f'{PW_ERROR}; details not read from {output}: {failure}'
        if error is None:
            return outcome, f'{PW_ERROR}; no error found in {output}'
        advice = error_advice(error)
        return outcome, f'{PW_ERROR}: {error} (output: {output})' + (
            f'. Advice: {advice}' if advice else '')

    # --- jobs ------------------------------------------------------------------

    def run_over(self, job_id, claim):
        """Whether the run of a job that wrote a claim is over.

        Returns
        -------
        verdict : str
            ``'over'``, ``'running'``, ``'held'`` or ``'uncertain'``.
        detail : str
            For ``'over'`` the state of the job as printed, otherwise why.
        """
        job = self.manager.jobs.get(job_id)
        if job is None:
            try:
                with hpc_only(self.scheduler.scheduler_name):
                    found = self.scheduler.get_job_state(job_id)
            except JobSchedulerError as error:
                return 'uncertain', f'job {job_id}, not followed by the job manager: {error}'
            if found.state is None:
                return 'uncertain', f'job {job_id}, not followed by the job manager, not reported'
            return self._judge(job_id, found.state, found.active, claim, None, None,
                               found.hold_reason)
        state, active = job['state'], job['active']
        hold = job['hold']['reason'] if job['hold'] is not None else None
        if job['error'] is not None:
            if active:
                verdict = 'held' if job['hold'] is not None else 'running'
                return verdict, f'job {job_id} {state} at its last known state; the last ' \
                                f'query failed: {job["error"]}'
            return 'uncertain', f'job {job_id}: the last query failed (last known state ' \
                                f'{state}): {job["error"]}'
        if job['reported'] is not True:
            return 'uncertain', f'job {job_id} not reported by the scheduler (last known state ' \
                                f'{state}): how it ended is not known'
        return self._judge(job_id, state, active, claim, job['state_since'], job['checked'], hold)

    def _judge(self, job_id, state, active, claim, first, checked, hold_reason=None):
        """Verdict of ``run_over`` for a reported state."""
        scheduler = self.scheduler
        if active is None:
            return 'uncertain', f'job {job_id}: state {state!r} not known'
        if active and scheduler.is_held(state):
            return 'held', f'job {job_id} {state}: {HOLD_MESSAGES[hold_reason]}; kept as it is, ' \
                           'not released nor replaced'
        if active:
            if scheduler.is_queued(state):
                return 'over', state
            restarts, why = self._restarts(job_id, claim)
            if restarts == 'more':
                return 'over', state
            if restarts == 'fewer':
                return 'uncertain', why
            return 'running', f'job {job_id} {state}' + (f' ({why})' if why else '')
        name = scheduler.state_name(state)
        if name in REVERSIBLE_STATES.get(scheduler.scheduler_name, ()):
            if first is None or checked is None or _seconds(first, checked) < self.polling_interval:
                return 'running', f'job {job_id} {state}: to be confirmed by a later query'
            restarts, why = self._restarts(job_id, claim)
            if restarts in ('same', 'more'):
                return 'over', state
            return 'uncertain', f'job {job_id} {state}: {why}'
        if scheduler.is_final(state):
            return 'over', state
        return 'uncertain', f'job {job_id}: state {state!r} not final'

    def _restarts(self, job_id, claim):
        """``'more'``, ``'same'``, ``'fewer'`` restarts of the job than the claim, or None.

        None when the number is not known, with the reason as second value.
        """
        if self.scheduler.scheduler_name != 'slurm':
            return None, 'the scheduler does not tell the restarts'
        if RESTART_COUNT_KEY not in claim:
            return None, 'the claim has no restart count'
        recorded = claim[RESTART_COUNT_KEY]
        if recorded is None:
            recorded = 0
        elif type(recorded) is not int:
            return None, f'restart count of the claim {recorded!r} is not a number'
        try:
            with hpc_only(self.scheduler.scheduler_name):
                restarts = self.scheduler.get_restart_count(job_id)
        except JobSchedulerError as error:
            return None, f'restarts of job {job_id} not read: {error}'
        if restarts is None:
            return None, f'restarts of job {job_id} not reported'
        if restarts > recorded:
            return 'more', None
        if restarts == recorded:
            return 'same', None
        return 'fewer', f'job {job_id} has {restarts} restarts, the claim {recorded}'

    def _job_end(self, state):
        """``'killed'`` if the scheduler stopped or requeued the job, ``'finished'`` otherwise."""
        scheduler = self.scheduler
        if scheduler.is_active(state):
            return 'killed'
        killed = KILLED_STATES.get(scheduler.scheduler_name, ())
        return 'killed' if scheduler.state_name(state) in killed else 'finished'

    def _end_from_output(self, path, job, energy_model):
        """End of an attempt whose job ended, from its output.

        Returns
        -------
        tuple
            Status, reason of the stop, clean stop, reading of the results
            (``Parsed``) and states of the output (``PwStatus``, None without
            a readable output).
        """
        calculation, _ = read_input(path / INPUT_FILE)
        output = path / OUTPUT_FILE
        if not output.is_file() or output.stat().st_size == 0:
            return Status(process=_PROCESS_FROM_JOB[job]), None, None, Parsed(None), None
        try:
            pw = read_pw_status(output, calculation)
        except PwOutputError:
            return Status(), None, None, Parsed(None), None
        status = record_status(pw, job)
        parsed = Parsed(None)
        if status.summary == 'completed':
            try:
                parsed = parse_calculation(path, calculation, energy_model)
            except (OSError, PwOutputError) as error:
                parsed = Parsed('failed', reason=f'output not read: {error}')
        return status, pw.stop_reason, pw.clean_stop, parsed, pw

    # --- groups ----------------------------------------------------------------

    def listing(self, system, calc_id, n):
        """Groups of jobs that list attempt ``n`` of a calculation, in the order they were
        written; read from the manifests only."""
        return self._groups(system, calc_id, n)

    def _groups(self, system, calc_id, n):
        return tuple(name for name, _ in self.launches.get((system, calc_id), {}).get(n, []))

    def _group_over(self, name):
        return name in self.manager.groups and self.manager.group_complete(name)

    def _progress(self, name):
        """Whether a worker of a group took at least one of the attempts it lists.

        For a calculation replaced since, the progress recorded by the
        replacement counts, not the attempts of the calculation prepared again.
        """
        for launch in self.groups[name].calculations:
            retired = self.retired.get(launch.calc, {})
            if name in retired:
                if retired[name]:
                    return True
                continue
            path = calc_dir(self.run_dir, launch.system, launch.calc_id)
            try:
                made = len(read_record(system_dir(self.run_dir, launch.system),
                                       launch.calc_id).attempts)
            except (OSError, ValueError):
                continue
            if made >= launch.n:
                return True
            if (path / CLAIM_FILE).exists():  # taken, perhaps not yet in the record
                claim = read_claim(path / CLAIM_FILE)
                if claim is None or claim['n'] >= launch.n:
                    return True
        return False

    def _no_progress(self, name):
        """Evidence of a group of jobs that ended without progress."""
        jobs = [f'{job_id} {self.manager.jobs[job_id]["state"]}'
                for job_id in self.manager.group_jobs(name)]
        return (f'no progress: group {name} ended without any of its '
                f'{len(self.groups[name].calculations)} attempts taken; jobs: '
                f'{", ".join(jobs) or "none"}; logs of the jobs in '
                f'{job_dir(self.run_dir, name)}')

    def _launch(self, system, calc_id, n, job_id):
        """Launch of attempt ``n``: the one of the group of the job, or the only one listed."""
        entries = self.launches.get((system, calc_id), {}).get(n, [])
        job = self.manager.jobs.get(job_id)
        for name, launch in entries:
            if job is not None and name == job['group']:
                return launch
        return _only_launch(entries) if entries else None


def _maker(system, calc_id, attempts, released):
    def make(state, reason=None, groups=(), launch=None):
        return CalcState(system, calc_id, state, attempts, reason, released, groups,
                         launch=launch)
    return make


def _seconds(first, last):
    return (datetime.datetime.fromisoformat(last)
            - datetime.datetime.fromisoformat(first)).total_seconds()
