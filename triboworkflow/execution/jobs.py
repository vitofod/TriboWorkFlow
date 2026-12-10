# Author: Vito Foderà
# Created: 2026-10-27

"""Groups of jobs: manifest, jobscript and submission.

The calculations of a group are spread over several jobs, all submitted from
the same jobscript. Each job runs one worker, which goes through the list of
the group and takes the calculations one at a time (``worker.py``). A group
lives in ``<run>/jobs/<name>/`` (see ``layout.py``):

- ``manifest.json``: the calculations, in the order the workers take them,
  each with the attempt to run (``Launch``), and how to run them (engine
  and its resources, scheduler, command, command of the post-processing of
  the calculations that give the charge density, digest of the jobscript of
  the user, walltime of the step, time margin). The calculations of a group
  share one engine: pw.x runs them one at a time, ``mlip-torchsim`` all at
  once with one command (``worker.py``);
- ``jobscript.sh``: the jobscript of the user, copied unchanged, with one
  line added at the end that starts the worker on the manifest;
- ``submitted.json``: the ids of the jobs submitted so far and, while a
  submission runs, the time it started (``pending``). A ``pending`` left by
  an interruption tells that a job may exist without its id;
- ``withdrawn.json``: written when the group is withdrawn before any of its
  jobs was submitted (``JobManager.withdraw``); a withdrawn group is never
  submitted and its launches no longer count for any calculation.

The jobscript of the user is never changed. The jobs of a group differ only
by their ids. The walltime of the step (``[execution.<step>]``) and the name
of the job (``job_name``: ``<step>_<name>``, the name of the jobscript after
the step) go to the submission command of each job, e.g. ``sbatch
--time=12:00:00 --job-name=ppes_testFe``, which overrides a time limit and a
name written in the jobscript (``JobScheduler.submit_job``).

A group can also hold, instead of calculations, the analysis of one step of
one system that needs a compute node (e.g. the interpolation of a potential
energy surface, too large for the login node where the orchestrator runs).
Such a group has ``analysis.json`` in place of ``manifest.json`` (system,
step, scheduler, walltime, digest of its jobscript: the one of
``[execution.analysis]``, else the one of ``[execution]``) and
runs one job; the line added to its jobscript starts the analysis
(``ANALYSIS_MODULE``), which leaves its outcome in ``outcome.json``. Its name
is ``<system>.<step>.<k>`` as for the groups of calculations, and a group of
a later ``k`` replaces it. The workers, the reconciliation of the
calculations and the replacements read only the groups with a manifest.

Each calculation of a manifest names the attempt the group runs: its number
``n``, why it runs (``LAUNCH_KINDS``), the level of the remedies and the
parameters changed. A worker runs a calculation only while its record has
``n - 1`` attempts, so every attempt belongs to one group: a group whose
attempt was already made, e.g. a late job of a group that was replaced, finds
nothing to run. A new attempt of a calculation always goes in a new group.

Notes
-----
The copy of the jobscript with the launch line appended follows Xsorb
(``xsorb/io/jobs.py``, CC BY 4.0); one jobscript submitted once per group of
calculations, with a worker that loops over them, follows SCS
(``labelling/QuantumEspresso/qe.py``, ``labelling/labelling.py``).
"""

import contextlib
import copy
import datetime
import logging
import os
import re
import shlex
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path

from triboworkflow.core.guard import NotOnHPCError, hpc_only
from triboworkflow.core.settings.schema import (ANALYSIS_JOB_STEPS, DEFAULT_WALLTIME,
                                                ENGINE_RESOURCES, ENGINES,
                                                slurm_time_min_option)
from triboworkflow.core.store.atomic import check_json_value, read_json, write_json
from triboworkflow.core.store.fingerprint import bytes_digest, check_fingerprint
from triboworkflow.core.store.record import check_keys, check_name, read_record, split_calc_id

from triboworkflow.engines.base import adapter

from .layout import PP_INPUT_FILE, calc_dir, job_dir, system_dir
from .scheduler import JobSchedulerError

logger = logging.getLogger(__name__)

MANIFEST_VERSION = 5
# Manifests read: one of version 4 has no engine and no resources, and is of pw.x.
MANIFEST_READ_VERSIONS = (4, 5)
MANIFEST_FILE = 'manifest.json'
JOBSCRIPT_FILE = 'jobscript.sh'
SUBMITTED_FILE = 'submitted.json'
WITHDRAWN_FILE = 'withdrawn.json'
ANALYSIS_VERSION = 2
ANALYSIS_FILE = 'analysis.json'
OUTCOME_FILE = 'outcome.json'

# Key of submitted.json with the start of a submission whose outcome is not
# recorded yet.
PENDING_KEY = 'pending'

# Module started by the line added to the jobscript.
WORKER_MODULE = 'triboworkflow.execution.worker'
# Module started by the line added to the jobscript of an analysis.
ANALYSIS_MODULE = 'triboworkflow.cli.analysis_job'

# Why an attempt runs: the first one; again with the input of the attempt it
# repeats, after a crash or a kill; at the next level of the remedies, to help
# convergence; asked for by the user.
LAUNCH_KINDS = ('initial', 'unchanged', 'remedy', 'manual')
# mixing_beta of an attempt at level 1 relaunched after a stop at its time limit, when the one
# of the user is at most TIME_LIMIT_BETA_BELOW (policy.time_limit_values): the only value that
# a launch at level 1 may replace.
TIME_LIMIT_BETA = 0.5
TIME_LIMIT_BETA_BELOW = 0.3

_MANIFEST_KEYS = ('schema_version', 'name', 'engine', 'scheduler', 'run_command', 'pp_command',
                  'resources', 'jobscript_digest', 'walltime', 'max_seconds_margin',
                  'calculations')
_MANIFEST_KEYS_SINCE_5 = ('engine', 'resources')
_LAUNCH_KEYS = ('system', 'calc_id', 'n', 'kind', 'level', 'values', 'initial_values', 'restart')
_ANALYSIS_KEYS = ('schema_version', 'name', 'system', 'step', 'scheduler', 'walltime',
                  'jobscript_digest')


class JobError(ValueError):
    """A group of jobs that cannot be written, read or submitted."""


def _seconds(value, where):
    if type(value) is not int or value <= 0:
        raise JobError(f'{where}: {value!r} is not an integer > 0')
    return value


@dataclass(frozen=True)
class Launch:
    """One calculation of a group: the attempt to run and how.

    Parameters
    ----------
    system : str
        Name of the system.
    calc_id : str
        ``<step>/<label>`` of the calculation.
    n : int
        Number of the attempt, counted from 1. A worker runs it only while
        the record of the calculation has ``n - 1`` attempts.
    kind : str
        Why the attempt runs, one of ``LAUNCH_KINDS``: ``'initial'`` for
        attempt 1 only; the others for a later attempt.
    level : int
        Level of the remedies of the attempt, from 1 (``input.pwi`` as
        prepared); ``'initial'`` runs at level 1, ``'remedy'`` at level 2 or
        more. An unchanged or manual launch keeps the level, and so the
        input, of the attempt it repeats.
    values : dict, optional
        Values of the parameters of the remedies at ``level``, by name, that
        replace those of ``input.pwi`` (some may be equal to them); not empty
        above level 1. At level 1, empty or, after a stop at the time limit,
        ``{'mixing_beta': TIME_LIMIT_BETA}`` (``policy.time_limit_values``).
    initial_values : dict, optional
        Effective values of the same parameters at level 1, read from the
        summary of pw.x, from which the levels are computed; not empty above
        level 1, and at level 1 only with ``values``.
    restart : bool, optional
        True if the attempt continues the previous one from the files that
        pw.x left in the output directory (``restart_mode = 'restart'``);
        False, the default, if it starts from scratch. Always False for the
        first attempt.

    Raises
    ------
    JobError
        If a field is not valid.
    """

    system: str
    calc_id: str
    n: int
    kind: str
    level: int
    values: dict = field(default_factory=dict)
    initial_values: dict = field(default_factory=dict)
    restart: bool = False

    def __post_init__(self):
        where = f'calculations: {self.system}/{self.calc_id}'
        try:
            check_name(self.system, 'system')
            split_calc_id(self.calc_id)
        except ValueError as error:
            raise JobError(f'calculations: {error}') from None
        for name in ('n', 'level'):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise JobError(f'{where}: {name} = {value!r} is not an integer >= 1')
        if self.kind not in LAUNCH_KINDS:
            raise JobError(f'{where}: kind = {self.kind!r} is not one of '
                           f'{", ".join(LAUNCH_KINDS)}')
        if self.kind == 'initial' and (self.n, self.level) != (1, 1):
            raise JobError(f'{where}: an initial launch is attempt 1 at level 1, not attempt '
                           f'{self.n} at level {self.level}')
        if self.kind != 'initial' and self.n == 1:
            raise JobError(f'{where}: attempt 1 is an initial launch, not {self.kind!r}')
        if self.kind == 'remedy' and self.level < 2:
            raise JobError(f'{where}: a remedy runs at level 2 or more, not {self.level}')
        for name in ('values', 'initial_values'):
            value = getattr(self, name)
            if not isinstance(value, dict):
                raise JobError(f'{where}: {name} must be a JSON object, not {value!r}')
            try:
                check_json_value(value, f'{where}: {name}')
            except ValueError as error:
                raise JobError(str(error)) from None
            if self.level == 1 and value and (self.values != {'mixing_beta': TIME_LIMIT_BETA}
                                              or not self.initial_values):
                raise JobError(f'{where}: at level 1 the input runs as prepared, but for '
                               f'mixing_beta = {TIME_LIMIT_BETA} after a stop at the time '
                               f'limit, with initial_values: {name} = {value!r}')
            if self.level > 1 and not value:
                raise JobError(f'{where}: {name} is empty at level {self.level}')
            object.__setattr__(self, name, copy.deepcopy(value))
        if type(self.restart) is not bool:
            raise JobError(f'{where}: restart = {self.restart!r} is not true or false')
        if self.restart and self.n == 1:
            raise JobError(f'{where}: attempt 1 has no previous attempt to continue')

    @classmethod
    def initial(cls, system, calc_id):
        """Launch of the first attempt of a calculation."""
        return cls(system, calc_id, 1, 'initial', 1)

    @property
    def calc(self):
        """``(system, calc_id)``."""
        return self.system, self.calc_id

    def remedies(self):
        """What the worker writes in ``remedies`` of the attempt: kind, level, values, restart."""
        return {'kind': self.kind, 'level': self.level, 'values': copy.deepcopy(self.values),
                'initial_values': copy.deepcopy(self.initial_values), 'restart': self.restart}

    def to_dict(self):
        """JSON object of the launch."""
        return {'system': self.system, 'calc_id': self.calc_id, 'n': self.n, 'kind': self.kind,
                'level': self.level, 'values': copy.deepcopy(self.values),
                'initial_values': copy.deepcopy(self.initial_values), 'restart': self.restart}

    @classmethod
    def from_dict(cls, data):
        """Launch from its JSON object, with exactly the keys of ``to_dict``."""
        check_keys(data, _LAUNCH_KEYS, 'calculations')
        return cls(**data)


@dataclass(frozen=True)
class Manifest:
    """Calculations of a group of jobs and how to run them.

    Parameters
    ----------
    name : str
        Name of the group, i.e. of its directory in ``<run>/jobs/``.
    scheduler : str
        Scheduler the jobs run under; it tells the worker where to read its
        job id.
    run_command : str
        Command up to the input file, e.g. ``mpirun -np 32 pw.x -nk 4``.
    walltime : int
        Walltime of each job, in seconds: passed to the submission command,
        it sets the time the worker may use.
    max_seconds_margin : int
        Seconds kept free at the end of the walltime; < ``walltime``.
    calculations : tuple of Launch
        The attempt to run for each calculation, in the order the workers
        take them; each calculation once.
    jobscript_digest : str or None, optional
        ``file_digest`` of the jobscript of the user, which sets the
        resources of the jobs; ``write_job`` sets it from the jobscript it
        copies.
    pp_command : str or None, optional
        Command of pp.x up to the input file, run after pw.x in the
        calculations that give the charge density; required when the group
        has one of them (``write_job``).
    engine : str, optional
        Engine of the calculations of the group (``schema.ENGINES``), the one
        of their records: it tells the worker how to run them. ``'qe'`` by
        default, and for a manifest of version 4.
    resources : dict, optional
        Resources of the engine (``[execution.engines.<engine>]``, e.g.
        ``max_active`` and ``max_atoms`` of ``mlip-torchsim``), None where
        not given; empty for ``qe``.

    Raises
    ------
    JobError
        If a field is not valid.
    """

    name: str
    scheduler: str
    run_command: str
    walltime: int
    max_seconds_margin: int
    calculations: tuple
    jobscript_digest: str | None = None
    pp_command: str | None = None
    engine: str = 'qe'
    resources: dict = field(default_factory=dict)

    def __post_init__(self):
        try:
            check_name(self.name, 'name')
        except ValueError as error:
            raise JobError(str(error)) from None
        if self.engine not in ENGINES:
            raise JobError(f'engine: {self.engine!r}; one of {", ".join(ENGINES)}')
        allowed = ENGINE_RESOURCES.get(self.engine, ())
        if not isinstance(self.resources, dict) or set(self.resources) - set(allowed):
            raise JobError(f'resources: {self.resources!r}; the engine {self.engine} takes '
                           f'{", ".join(allowed) or "none"}')
        for field_name in ('scheduler', 'run_command'):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise JobError(f'{field_name}: a non-empty string is required, not {value!r}')
        if self.pp_command is not None and (not isinstance(self.pp_command, str)
                                            or not self.pp_command.strip()):
            raise JobError(f'pp_command: a non-empty string or null is required, not '
                           f'{self.pp_command!r}')
        if self.jobscript_digest is not None:
            try:
                check_fingerprint(self.jobscript_digest, 'jobscript_digest')
            except ValueError as error:
                raise JobError(str(error)) from None
        _seconds(self.walltime, 'walltime')
        _seconds(self.max_seconds_margin, 'max_seconds_margin')
        if self.max_seconds_margin >= self.walltime:
            raise JobError(f'max_seconds_margin: must be < walltime ({self.walltime}), '
                           f'got {self.max_seconds_margin}')
        calculations = tuple(self.calculations)
        if any(not isinstance(c, Launch) for c in calculations):
            raise JobError(f'calculations: {calculations!r} is not a sequence of Launch')
        if not calculations:
            raise JobError('calculations: the group has no calculations')
        seen = set()
        for launch in calculations:
            if launch.calc in seen:
                raise JobError(f'calculations: {launch.system}/{launch.calc_id} is listed twice')
            seen.add(launch.calc)
        object.__setattr__(self, 'calculations', calculations)

    @classmethod
    def from_execution(cls, name, calculations, execution, walltime, engine='qe'):
        """Manifest of a group from the ``[execution]`` settings.

        Parameters
        ----------
        name : str
            Name of the group.
        calculations : iterable of Launch
            The attempt to run for each calculation.
        execution : triboworkflow.core.settings.schema.ExecutionParams
            Settings of ``[execution]``.
        walltime : int
            Walltime of the jobs, in seconds: the one of the step
            (``ExecutionParams.walltime_of``).
        engine : str, optional
            Engine of the calculations (``Settings.engine``); its resources
            are those of ``[execution.engines.<engine>]``.
        """
        return cls(name=name, scheduler=execution.scheduler, run_command=execution.run_command,
                   walltime=walltime, max_seconds_margin=execution.max_seconds_margin,
                   calculations=tuple(calculations), pp_command=execution.pp_command,
                   engine=engine, resources=execution.engine_resources(engine))

    def to_dict(self):
        """JSON object of the manifest."""
        return {'schema_version': MANIFEST_VERSION, 'name': self.name, 'engine': self.engine,
                'scheduler': self.scheduler, 'run_command': self.run_command,
                'pp_command': self.pp_command, 'resources': dict(self.resources),
                'jobscript_digest': self.jobscript_digest,
                'walltime': self.walltime, 'max_seconds_margin': self.max_seconds_margin,
                'calculations': [launch.to_dict() for launch in self.calculations]}

    @classmethod
    def from_dict(cls, data, source=None):
        """Manifest from its JSON object; ``source`` prefixes the error messages.

        A manifest of version 4 has no ``engine`` and no ``resources``: its
        calculations are of pw.x (``engine = 'qe'``, no resources).
        """
        try:
            version = data.get('schema_version') if isinstance(data, dict) else None
            if type(version) is not int or version not in MANIFEST_READ_VERSIONS:
                raise JobError(f'schema_version: {version!r}; this version reads '
                               f'{" and ".join(map(str, MANIFEST_READ_VERSIONS))}')
            if version < 5:
                check_keys(data, [k for k in _MANIFEST_KEYS if k not in _MANIFEST_KEYS_SINCE_5],
                           'manifest')
                data = {**data, 'engine': 'qe', 'resources': {}}
            check_keys(data, _MANIFEST_KEYS, 'manifest')
            if not isinstance(data['calculations'], list):
                raise JobError('calculations: a JSON array is required')
            calculations = [Launch.from_dict(calc) for calc in data['calculations']]
            return cls(name=data['name'], scheduler=data['scheduler'],
                       run_command=data['run_command'], walltime=data['walltime'],
                       max_seconds_margin=data['max_seconds_margin'],
                       calculations=tuple(calculations),
                       jobscript_digest=data['jobscript_digest'],
                       pp_command=data['pp_command'], engine=data['engine'],
                       resources=data['resources'])
        except ValueError as error:  # JobError, and StoreError from check_keys
            raise JobError(f'{source}: {error}' if source else str(error)) from None


def read_manifest(path):
    """Read a manifest; the run is the directory three levels above it.

    Returns
    -------
    manifest : Manifest
    run_dir : pathlib.Path
        Directory of the run (``<run>/jobs/<name>/manifest.json``).
    """
    path = Path(path).resolve()
    manifest = Manifest.from_dict(read_json(path), source=path)
    if path.parent.name != manifest.name:
        raise JobError(f'{path}: manifest of the group {manifest.name!r} found in '
                       f'{path.parent}')
    return manifest, path.parent.parent.parent


def jobscript_path(settings):
    """Jobscript of ``[execution]``, relative to the folder of the settings file.

    Without a settings file (settings built from a dict) a relative path is
    relative to the current directory.
    """
    path = Path(settings.execution.jobscript)
    if not path.is_absolute() and settings.source is not None:
        path = Path(settings.source).parent / path
    return path


def slurm_seconds(value):
    """Seconds of a time limit of Slurm, as ``--time`` takes it.

    The formats are those of ``sbatch``: ``M``, ``M:S``, ``H:M:S``, ``D-H``,
    ``D-H:M`` and ``D-H:M:S``.

    Raises
    ------
    ValueError
        If ``value`` is not in one of these formats (e.g. ``UNLIMITED``).
    """
    days, dash, clock = value.partition('-')
    if not dash:
        days, clock = '0', value
    try:
        days, parts = int(days), [int(part) for part in clock.split(':')]
    except ValueError:
        parts = None
    if parts is None or len(parts) > 3 or min(days, *parts) < 0:
        raise ValueError(f'{value!r} is not a time limit of Slurm')
    if dash:  # D-H, D-H:M, D-H:M:S
        hours, minutes, seconds = parts + [0] * (3 - len(parts))
    elif len(parts) == 3:  # H:M:S
        hours, minutes, seconds = parts
    else:  # M, M:S
        hours, (minutes, seconds) = 0, parts + [0] * (2 - len(parts))
    return ((days * 24 + hours) * 60 + minutes) * 60 + seconds


def jobscript_time(path):
    """``--time`` of the ``#SBATCH`` lines of a jobscript of Slurm, in seconds.

    As ``sbatch``, the ``#SBATCH`` lines are read up to the first line that
    is neither blank nor a comment; ``--time=T``, ``--time T``, ``-t T`` and
    ``-tT`` are recognised, and the last one counts.

    Returns
    -------
    int or None
        None if the jobscript gives no ``--time``.

    Raises
    ------
    OSError
        If the jobscript cannot be read.
    ValueError
        If a ``--time`` is not a time limit of Slurm (``slurm_seconds``).
    """
    found = None
    for words in _sbatch_lines(path):
        for i, word in enumerate(words):
            if word.startswith('--time='):
                found = word[len('--time='):]
            elif word in ('--time', '-t') and i + 1 < len(words):
                found = words[i + 1]
            elif word.startswith('-t') and not word.startswith('--') and len(word) > 2:
                found = word[2:]
    return None if found is None else slurm_seconds(found)


def jobscript_time_min(path):
    """Whether the ``#SBATCH`` lines of a jobscript of Slurm give a ``--time-min``.

    With it Slurm may give a job less than the time limit that the submission
    asks for, and the worker counts on the walltime of its step. The lines are
    read as ``jobscript_time`` reads them.

    Raises
    ------
    OSError
        If the jobscript cannot be read.
    """
    return any(slurm_time_min_option(word) for words in _sbatch_lines(path) for word in words)


def jobscript_qos(path):
    """``--qos`` of the ``#SBATCH`` lines of a jobscript of Slurm.

    The lines are read as ``jobscript_time`` reads them: a line that starts
    with another ``#`` (``##SBATCH``) is a comment. ``--qos=Q``, ``--qos Q``,
    ``-q Q`` and ``-qQ`` are recognised, and the last one counts.

    Returns
    -------
    str or None
        None if the jobscript gives no QoS.

    Raises
    ------
    OSError
        If the jobscript cannot be read.
    """
    found = None
    for words in _sbatch_lines(path):
        for i, word in enumerate(words):
            if word.startswith('--qos='):
                found = word[len('--qos='):]
            elif word in ('--qos', '-q') and i + 1 < len(words):
                found = words[i + 1]
            elif word.startswith('-q') and len(word) > 2:
                found = word[2:]
    return found or None


def _sets_slurm_qos(option):
    """Whether an option of ``sbatch`` sets the QoS of the job (``--qos``, ``-q``)."""
    option = option.strip()
    return re.split(r'[=\s]', option, maxsplit=1)[0] == '--qos' or option.startswith('-q')


def qos_notes(execution, steps, jobscript, analysis_jobscript):
    """Warnings on an ``#SBATCH --qos`` in the jobscripts of a run, for ``check`` and ``start``.

    The QoS of a jobscript holds for the jobs of every step that uses it and
    gives no ``--qos`` in its ``submit_options``: a QoS for short tests (a
    short walltime, few jobs) written there reaches the long calculations too.

    Parameters
    ----------
    execution : triboworkflow.core.settings.schema.ExecutionParams
    steps : iterable of str
        Steps of the run.
    jobscript, analysis_jobscript : path-like or None
        Jobscript of the calculations and of the analyses in a job
        (``jobscript_path``, ``analysis_jobscript_path``).

    Returns
    -------
    list of str
        One warning for each jobscript with a QoS, naming the steps it holds
        for; none without Slurm. A jobscript that cannot be read is left to
        the writing of the jobs, which reports it.
    """
    if execution.scheduler != 'slurm':
        return []
    users = {}
    for step in execution.job_steps(list(steps)):
        path = analysis_jobscript if step in ANALYSIS_JOB_STEPS else jobscript
        if path is not None and not any(map(_sets_slurm_qos, execution.options_of(step))):
            users.setdefault(Path(path), []).append(step)
    notes = []
    for path, names in users.items():
        try:
            qos = jobscript_qos(path)
        except (OSError, ValueError):
            continue
        if qos is not None:
            notes.append(f'{path} has an #SBATCH --qos={qos}: it holds for the jobs of '
                         f'{", ".join(names)}, which give no --qos in their submit_options; a QoS '
                         'for short tests belongs in [execution.<step>].submit_options of the '
                         'steps that need it')
    return notes


def _sbatch_lines(path):
    """Words of each ``#SBATCH`` line of a jobscript, up to the first line that is neither blank
    nor a comment, where ``sbatch`` stops reading them."""
    lines = []
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        if line.strip() and not line.lstrip().startswith('#'):
            break
        if line.startswith('#SBATCH'):
            lines.append(shlex.split(line[len('#SBATCH'):], comments=True))
    return lines


def jobscript_name(path):
    """``--job-name`` of the ``#SBATCH`` lines of a jobscript of Slurm.

    The lines are read as ``jobscript_time`` reads them; ``--job-name=N``,
    ``--job-name N``, ``-J N`` and ``-JN`` are recognised, and the last one
    counts.

    Returns
    -------
    str or None
        None if the jobscript gives no name.

    Raises
    ------
    OSError
        If the jobscript cannot be read.
    """
    found = None
    for words in _sbatch_lines(path):
        for i, word in enumerate(words):
            if word.startswith('--job-name='):
                found = word[len('--job-name='):]
            elif word in ('--job-name', '-J') and i + 1 < len(words):
                found = words[i + 1]
            elif word.startswith('-J') and len(word) > 2:
                found = word[2:]
    return found or None


# A placeholder of an example jobscript left in a jobscript, e.g. <venv> or <account>; a
# redirection of the shell (< file, <<EOF) has no closing ">" right after the name.
_PLACEHOLDER = re.compile(r'<[A-Za-z][A-Za-z0-9_.-]*>')
# Directives of the schedulers: the comment lines read for placeholders.
_DIRECTIVES = ('#SBATCH', '#PBS', '#BSUB', '#$')


def jobscript_placeholders(path):
    """Placeholders like ``<venv>`` left in a jobscript, for ``check``.

    The lines of commands and of directives of the schedulers are read, not
    the other comments.

    Returns
    -------
    list of tuple
        ``(line number, placeholder)`` for each one found, counted from 1.

    Raises
    ------
    OSError
        If the jobscript cannot be read.
    """
    found = []
    for number, line in enumerate(Path(path).read_text(encoding='utf-8').splitlines(), 1):
        text = line.strip()
        if text.startswith('#') and not text.startswith(_DIRECTIVES):
            continue
        found += [(number, match) for match in _PLACEHOLDER.findall(text)]
    return found


def group_step(path):
    """Step and system of a group, read from ``analysis.json`` or the first calculation.

    Not from the name of the group, ``<system>.<step>.<k>``, where a dot of an
    id of a slab would be ambiguous.

    Returns
    -------
    step, system : str
    """
    path = Path(path)
    if is_analysis(path):
        analysis, _ = read_analysis(path / ANALYSIS_FILE)
        return analysis.step, analysis.system
    first = read_manifest(path / MANIFEST_FILE)[0].calculations[0]
    return split_calc_id(first.calc_id)[0], first.system


def job_name(path, scheduler):
    """Name of the jobs of a group: ``<step>_<name>``.

    ``<name>`` is the ``--job-name`` of its jobscript with Slurm
    (``jobscript_name``), else the system (``group_step``).

    Parameters
    ----------
    path : path-like
        Directory of the group.
    scheduler : str
        Name of the scheduler.
    """
    path = Path(path)
    step, system = group_step(path)
    base = jobscript_name(path / JOBSCRIPT_FILE) if scheduler == 'slurm' else None
    return f'{step}_{base or system}'


def walltime_notes(execution, steps, jobscripts):
    """Warnings on the walltimes of the jobs of a run, for ``check`` and ``start``.

    Parameters
    ----------
    execution : triboworkflow.core.settings.schema.ExecutionParams
        Settings of ``[execution]``.
    steps : iterable of str
        Steps of the run.
    jobscripts : iterable of path-like
        Jobscripts of the run (``jobscript_path``, ``analysis_jobscript_path``).

    Returns
    -------
    list of str
        The steps without a walltime, which get ``DEFAULT_WALLTIME``; with
        Slurm, the jobscripts with a ``--time``, which the walltime of the
        step overrides, and those with a ``--time-min``, which does not let
        the jobs count on the walltime. A jobscript that cannot be read is
        left to the writing of the jobs, which reports it.
    """
    notes = []
    missing = execution.missing_walltimes(list(steps))
    if missing:
        notes.append(f'no walltime in [execution.<step>] for {", ".join(missing)}: their jobs '
                     f'get {DEFAULT_WALLTIME}')
    if execution.scheduler == 'slurm':
        for path in jobscripts:
            try:
                found = jobscript_time(path)
            except OSError:
                continue
            except ValueError:
                found = None
            if found is not None:
                notes.append(f'{path} has an #SBATCH --time: the walltime of each step in '
                             '[execution.<step>] replaces it')
            try:
                time_min = jobscript_time_min(path)
            except (OSError, ValueError):
                continue
            if time_min:
                notes.append(f'{path} has an #SBATCH --time-min: Slurm may give the jobs less '
                             'than the walltime of the step, which the workers count on; remove '
                             'it')
    return notes


def worker_line(manifest_path, python=None):
    """Line added to the jobscript: the worker started on the manifest.

    Parameters
    ----------
    manifest_path : path-like
        Manifest of the group, written as an absolute path.
    python : str or None, optional
        Python interpreter of the worker; the one running this code by
        default.
    """
    python = python or sys.executable
    manifest = os.path.abspath(manifest_path)
    return f'{shlex.quote(python)} -m {WORKER_MODULE} {shlex.quote(manifest)}'


def write_job(run_dir, manifest, jobscript, python=None):
    """Write the directory of a group of jobs: manifest and jobscript.

    Parameters
    ----------
    run_dir : path-like
        Directory of the run.
    manifest : Manifest
        Calculations of the group and how to run them.
    jobscript : path-like
        Jobscript of the user; it is copied, never changed.
    python : str or None, optional
        Python interpreter of the worker (see ``worker_line``).

    Returns
    -------
    pathlib.Path
        Directory of the group, ``<run>/jobs/<name>``.

    Raises
    ------
    JobError
        If a calculation has no prepared input of the engine of the group
        (``input.pwi`` for pw.x), one that gives the charge density has no
        ``input.ppi`` or the manifest no ``pp_command``, the jobscript is
        missing or the group already exists.
    """
    input_file = adapter(manifest.engine).input_file
    missing = [f'{c.system}/{c.calc_id}' for c in manifest.calculations
               if not (calc_dir(run_dir, c.system, c.calc_id) / input_file).is_file()]
    if missing:
        raise JobError(f'calculations without {input_file} in {run_dir}: {", ".join(missing)}')
    density = [c for c in manifest.calculations if _gives_density(run_dir, c)]
    names = ', '.join(f'{c.system}/{c.calc_id}' for c in density)
    if density and manifest.pp_command is None:
        raise JobError('calculations that give the charge density, and no pp_command in '
                       f'[execution] to run pp.x: {names}')
    missing = [f'{c.system}/{c.calc_id}' for c in density
               if not (calc_dir(run_dir, c.system, c.calc_id) / PP_INPUT_FILE).is_file()]
    if missing:
        raise JobError(f'calculations that give the charge density without {PP_INPUT_FILE} in '
                       f'{run_dir}: {", ".join(missing)}')
    jobscript = Path(jobscript)
    if not jobscript.is_file():
        raise JobError(f'jobscript {jobscript} not found')
    template = jobscript.read_bytes()
    manifest = replace(manifest, jobscript_digest=bytes_digest(template))

    path = job_dir(run_dir, manifest.name)
    try:
        path.mkdir(parents=True)
    except FileExistsError:
        raise JobError(f'group of jobs {path} already exists') from None
    write_json(path / MANIFEST_FILE, manifest.to_dict())
    line = worker_line(path / MANIFEST_FILE, python)
    (path / JOBSCRIPT_FILE).write_bytes(template + os.fsencode(f'\n{line}\n'))
    return path


def _gives_density(run_dir, launch):
    """Whether the record of a calculation says it gives the charge density; False without one."""
    try:
        record = read_record(system_dir(run_dir, launch.system), launch.calc_id)
    except FileNotFoundError:
        return False
    except ValueError as error:
        raise JobError(f'{launch.system}/{launch.calc_id}: {error}') from None
    return record.density


# --- groups of an analysis ----------------------------------------------------------

@dataclass(frozen=True)
class Analysis:
    """The analysis of one step of one system, in a job of its own.

    Parameters
    ----------
    name : str
        Name of the group, ``<system>.<step>.<k>`` with ``k`` an integer
        >= 1, i.e. of its directory in ``<run>/jobs/``.
    system, step : str
        The step analysed and its system.
    scheduler : str
        Scheduler the job runs under.
    walltime : int
        Walltime of the job, in seconds, passed to the submission command:
        the one of the step (``ExecutionParams.walltime_of``).
    jobscript_digest : str or None, optional
        ``file_digest`` of the jobscript of the analyses
        (``analysis_jobscript_path``), which sets the resources of the job;
        ``write_analysis`` sets it from the jobscript it copies.

    Raises
    ------
    JobError
        If a field is not valid.
    """

    name: str
    system: str
    step: str
    scheduler: str
    walltime: int
    jobscript_digest: str | None = None

    def __post_init__(self):
        try:
            check_name(self.name, 'name')
            check_name(self.system, 'system')
            check_name(self.step, 'step')
        except ValueError as error:
            raise JobError(str(error)) from None
        number = self.name.removeprefix(f'{self.system}.{self.step}.')
        if number == self.name or not number.isdigit() or int(number) < 1:
            raise JobError(f'name: {self.name!r} is not {self.system}.{self.step}.<k>, k >= 1')
        if not isinstance(self.scheduler, str) or not self.scheduler.strip():
            raise JobError(f'scheduler: a non-empty string is required, not {self.scheduler!r}')
        _seconds(self.walltime, 'walltime')
        if self.jobscript_digest is not None:
            try:
                check_fingerprint(self.jobscript_digest, 'jobscript_digest')
            except ValueError as error:
                raise JobError(str(error)) from None

    @property
    def number(self):
        """``k`` of the name: the groups of the step are numbered from 1."""
        return int(self.name.rsplit('.', 1)[1])

    def to_dict(self):
        """JSON object of the group."""
        return {'schema_version': ANALYSIS_VERSION, 'name': self.name, 'system': self.system,
                'step': self.step, 'scheduler': self.scheduler, 'walltime': self.walltime,
                'jobscript_digest': self.jobscript_digest}

    @classmethod
    def from_dict(cls, data, source=None):
        """Group from its JSON object; ``source`` prefixes the error messages."""
        try:
            check_keys(data, _ANALYSIS_KEYS, 'analysis')
            version = data['schema_version']
            if type(version) is not int or version != ANALYSIS_VERSION:
                raise JobError(f'schema_version: {version!r}; this version reads '
                               f'{ANALYSIS_VERSION}')
            return cls(name=data['name'], system=data['system'], step=data['step'],
                       scheduler=data['scheduler'], walltime=data['walltime'],
                       jobscript_digest=data['jobscript_digest'])
        except ValueError as error:  # JobError, and StoreError from check_keys
            raise JobError(f'{source}: {error}' if source else str(error)) from None


def is_analysis(path):
    """Whether the group in directory ``path`` holds an analysis (``analysis.json``)."""
    return (Path(path) / ANALYSIS_FILE).is_file()


def read_analysis(path):
    """Read the ``analysis.json`` of a group; the run is the directory three levels above it.

    Returns
    -------
    analysis : Analysis
    run_dir : pathlib.Path
        Directory of the run (``<run>/jobs/<name>/analysis.json``).
    """
    path = Path(path).resolve()
    analysis = Analysis.from_dict(read_json(path), source=path)
    if path.parent.name != analysis.name:
        raise JobError(f'{path}: analysis of the group {analysis.name!r} found in {path.parent}')
    return analysis, path.parent.parent.parent


def analysis_jobscript_path(settings):
    """Jobscript of the analyses in a job, relative to the folder of the settings file.

    Returns
    -------
    pathlib.Path or None
        The one of ``[execution.analysis]`` if it gives one, else the one of
        ``[execution]`` (``jobscript_path``); None without ``[execution]``. Without a settings
        file a relative path is relative to the current directory.
    """
    execution = settings.execution
    if execution is None:
        return None
    if execution.analysis is None or execution.analysis.jobscript is None:
        return jobscript_path(settings)
    path = Path(execution.analysis.jobscript)
    if not path.is_absolute() and settings.source is not None:
        path = Path(settings.source).parent / path
    return path


def analysis_line(analysis_path, python=None):
    """Line added to the jobscript of an analysis: the analysis started on its group.

    Parameters
    ----------
    analysis_path : path-like
        ``analysis.json`` of the group, written as an absolute path.
    python : str or None, optional
        Python interpreter of the job; the one running this code by default.
    """
    python = python or sys.executable
    path = os.path.abspath(analysis_path)
    return f'{shlex.quote(python)} -m {ANALYSIS_MODULE} {shlex.quote(path)}'


def write_analysis(run_dir, analysis, jobscript, python=None):
    """Write the directory of the group of an analysis: ``analysis.json`` and jobscript.

    Parameters
    ----------
    run_dir : path-like
        Directory of the run.
    analysis : Analysis
        The step analysed and how the job runs.
    jobscript : path-like
        Jobscript of the analyses (``analysis_jobscript_path``); it is
        copied, never changed.
    python : str or None, optional
        Python interpreter of the job (see ``analysis_line``).

    Returns
    -------
    pathlib.Path
        Directory of the group, ``<run>/jobs/<name>``.

    Raises
    ------
    JobError
        If the jobscript is missing or the group already exists.
    """
    jobscript = Path(jobscript)
    if not jobscript.is_file():
        raise JobError(f'jobscript {jobscript} of the analyses not found')
    template = jobscript.read_bytes()
    analysis = replace(analysis, jobscript_digest=bytes_digest(template))
    path = job_dir(run_dir, analysis.name)
    try:
        path.mkdir(parents=True)
    except FileExistsError:
        raise JobError(f'group of jobs {path} already exists') from None
    write_json(path / ANALYSIS_FILE, analysis.to_dict())
    line = analysis_line(path / ANALYSIS_FILE, python)
    (path / JOBSCRIPT_FILE).write_bytes(template + os.fsencode(f'\n{line}\n'))
    return path


def most_jobs(path):
    """Most jobs a group runs: one per calculation of its manifest, one for an analysis.

    Raises
    ------
    JobError
        If the group has neither ``manifest.json`` nor ``analysis.json``, or
        the one it has is not valid.
    """
    path = Path(path)
    if is_analysis(path):
        read_analysis(path / ANALYSIS_FILE)
        return 1
    if not (path / MANIFEST_FILE).is_file():
        raise JobError(f'{path / MANIFEST_FILE} not found: write the group first')
    manifest, _ = read_manifest(path / MANIFEST_FILE)
    return len(manifest.calculations)


def group_walltime(path):
    """Walltime of the jobs of a group, in seconds, from its manifest or ``analysis.json``."""
    path = Path(path)
    if is_analysis(path):
        return read_analysis(path / ANALYSIS_FILE)[0].walltime
    return read_manifest(path / MANIFEST_FILE)[0].walltime


def set_group_walltime(path, walltime):
    """Write another walltime, in seconds, in the manifest or ``analysis.json`` of a group.

    For a group none of whose jobs was submitted (e.g. refused by the
    scheduler for its walltime): the jobs submitted later and their workers
    read the new one.

    Raises
    ------
    JobError
        If the walltime is not valid (an integer > 0, above the margin of a
        manifest).
    """
    path = Path(path)
    if is_analysis(path):
        analysis, _ = read_analysis(path / ANALYSIS_FILE)
        write_json(path / ANALYSIS_FILE, replace(analysis, walltime=walltime).to_dict())
    else:
        manifest, _ = read_manifest(path / MANIFEST_FILE)
        write_json(path / MANIFEST_FILE, replace(manifest, walltime=walltime).to_dict())


def is_withdrawn(path):
    """Whether the group in directory ``path`` was withdrawn (``withdrawn.json``)."""
    return (Path(path) / WITHDRAWN_FILE).is_file()


def surely_not_created(error):
    """Whether a failed submission surely created no job.

    True when the command is missing (``NotOnHPCError``) or the scheduler
    refused the job (``JobSubmissionError.accepted`` False, or an error that
    does not tell); False when the job may exist (``accepted`` None).
    """
    return isinstance(error, NotOnHPCError) or getattr(error, 'accepted', False) is not None


def _local_stamp():
    return datetime.datetime.now().astimezone().isoformat(timespec='seconds')


def submit_jobs(path, scheduler, count, now=None, options=None):
    """Submit the jobscript of a group once per worker.

    ``count`` workers are asked for, but never more than the calculations of
    the group, and one for an analysis (``most_jobs``): a worker without a
    calculation to take would only exit. The
    reduction is logged. Before each submission ``submitted.json`` gets the
    time it starts (``pending``); the job id replaces it as soon as the job
    is submitted, so that an interruption in between leaves the trace of a
    job that may exist. A failure that surely created no job removes it; a
    failure after which the job may exist leaves it to the caller
    (``JobManager``), which records the submission as one of outcome not
    known. Submissions run from the directory of the group, where the
    scheduler writes the logs of the jobs, with the walltime of the group
    (``group_walltime``) and the name of its jobs (``job_name``) as options
    of the command, followed by ``options``. In a dry run nothing is submitted
    or written, and the commands are left in ``scheduler.commands``.

    Parameters
    ----------
    path : path-like
        Directory of the group (``write_job``).
    scheduler : triboworkflow.execution.scheduler.JobScheduler
        Scheduler of the jobs.
    count : int
        Number of workers chosen by the user (``groups`` of ``[execution]``).
    now : callable or None, optional
        Time of a submission that starts, as an ISO 8601 string; the local
        time by default.
    options : list of str or None, optional
        Options of the submission command given after the walltime and the
        name, as they are (``ExecutionParams.options_of``).

    Returns
    -------
    list
        Job ids (str), or None for each job in a dry run; one per job
        submitted, i.e. ``min(count, number of calculations)``.

    Raises
    ------
    JobError
        If ``count`` is not valid, the group is not written, or
        ``submitted.json`` holds a submission whose outcome is not recorded.
    NotOnHPCError
        If the submission command of the scheduler is not found.
    JobSchedulerError
        If a submission fails; the jobs submitted before stay in
        ``submitted.json``.
    """
    path = Path(path)
    if type(count) is not int or count <= 0:
        raise JobError(f'number of jobs: {count!r} is not an integer > 0')
    jobscript = path / JOBSCRIPT_FILE
    if not jobscript.is_file():
        raise JobError(f'{jobscript} not found: write the group first')
    jobs = min(count, most_jobs(path))
    walltime = group_walltime(path)
    name = job_name(path, scheduler.scheduler_name)
    if jobs < count:
        logger.warning('Group %s: %d jobs submitted instead of %d, %s', path.name, jobs, count,
                       'one for an analysis' if is_analysis(path) else 'one per calculation')
    submitted = path / SUBMITTED_FILE
    stamp = now or _local_stamp
    job_ids = []
    for _ in range(jobs):
        data = None
        if not scheduler.dry_run:
            existed = submitted.exists()
            data = read_json(submitted) if existed else {'job_ids': []}
            if data.get(PENDING_KEY) is not None:
                raise JobError(f'{submitted}: the submission started at {data[PENDING_KEY]} has '
                               'no outcome recorded; the job manager records it first (recover)')
            write_json(submitted, {**data, PENDING_KEY: stamp()})
        try:
            with hpc_only(scheduler.scheduler_name):
                job_id = scheduler.submit_job(str(jobscript), cwd=path, walltime=walltime,
                                              job_name=name, extra_options=options)
        except (NotOnHPCError, JobSchedulerError) as error:
            if data is not None and surely_not_created(error):
                if existed or data['job_ids']:
                    write_json(submitted, data)
                else:
                    with contextlib.suppress(FileNotFoundError):
                        os.unlink(submitted)
            raise
        job_ids.append(job_id)
        if data is not None:
            write_json(submitted, {**data, 'job_ids': data['job_ids'] + [job_id]})
    return job_ids
