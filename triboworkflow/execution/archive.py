# Author: Vito Foderà
# Created: 2026-10-27

"""Archiving of the last attempt of a calculation, before a new one.

An attempt leaves in the calculation directory its claim, ``run.pwi`` and
``output.pwo`` (``worker.py``); with an MLIP, ``job.json`` and ``result.json``
in their place, with the start and last structures and the log of the
optimizers (``batch.py``, ``ATTEMPT_FILES``). Before the calculation can run
again, the attempt is archived:

1. the number ``n`` of the attempt comes from the claim; an empty claim (a
   worker stopped right after creating it) gets the number the worker would
   have used, the attempts in the record plus one, written in the claim
   with nothing else known;
2. a record without attempt ``n`` (a worker stopped before writing it) gets
   it, with what the claim tells (job, host, time) and the rest null;
3. ``run.pwi`` and ``output.pwo`` (with an MLIP ``job.json`` and
   ``result.json``, then its other files) are moved to ``attempts/<n>/`` with
   ``os.replace``, after checking them against the digests recorded, and
   ``structure_out.extxyz`` with them when the output was parsed, and
   ``trajectory.extxyz`` when written (they have no digest: they are read
   again from the output when needed); for a calculation
   that gives the charge density, ``output.ppo`` and ``density.filplot`` too,
   checked against the digests of the post-processing (``input.ppi``, as
   prepared, stays in place);
4. attempt ``n`` in the record gets the archived paths and their digests;
5. the claim is removed, last.

Each step can be repeated, so an archiving interrupted at any point is
completed by running it again, with nothing lost and the claim kept until
the record is up to date. A file found both in the calculation directory
and in the archive is an error, and nothing is moved or deleted. ``OUT/`` is
not touched: what to keep of it for a restart is decided elsewhere.

The caller makes sure that no worker is running the attempt. An attempt
still recorded as ``running`` is not archived: its state is set first, from
the scheduler.
"""

import dataclasses
import json
import os

from triboworkflow.core.store import Attempt, AttemptFile, file_digest, read_record, write_record
from triboworkflow.core.store.atomic import write_json

from triboworkflow.engines.mlip.ase_run import RESULT_FILE
from triboworkflow.engines.mlip.torchsim_engine import ATTEMPT_EXTRA_FILES
from triboworkflow.engines.mlip.torchsim_job import JOB_FILE

from .layout import (ATTEMPTS_DIR, CLAIM_FILE, DENSITY_FILE, OUTPUT_FILE, PP_OUTPUT_FILE,
                     RUN_INPUT_FILE, STRUCTURE_OUT_FILE, TRAJECTORY_FILE, attempt_dir, calc_dir,
                     system_dir)

_CLAIM_KEYS = ('n', 'job_id', 'host', 'pid', 'since')
RESTART_COUNT_KEY = 'restart_count'
# Input and output of the engine in an attempt, by engine: the attempt has their digests
# (Attempt.input and Attempt.output).
ENGINE_FILES = {'qe': (RUN_INPUT_FILE, OUTPUT_FILE), 'mlip-torchsim': (JOB_FILE, RESULT_FILE)}
# Files of an attempt, moved to its archive, by engine. pw.x: its input and output, the final
# structure, the frames of a relaxation, and the post-processing of the charge density. MLIP:
# job and result of the executor, start and last structures, log of the optimizers, final
# structure.
ATTEMPT_FILES = {
    'qe': (*ENGINE_FILES['qe'], STRUCTURE_OUT_FILE, TRAJECTORY_FILE, PP_OUTPUT_FILE,
           DENSITY_FILE),
    'mlip-torchsim': (*ENGINE_FILES['mlip-torchsim'], *ATTEMPT_EXTRA_FILES, STRUCTURE_OUT_FILE),
}
# Files of an attempt that only a worker writes, never there without a claim.
RUN_FILES = {
    'qe': (*ENGINE_FILES['qe'], PP_OUTPUT_FILE, DENSITY_FILE),
    'mlip-torchsim': (*ENGINE_FILES['mlip-torchsim'], *ATTEMPT_EXTRA_FILES),
}


class ArchiveError(RuntimeError):
    """An attempt whose files or record do not allow archiving it safely."""


def read_claim(path):
    """Content of a claim file, or None for an empty or unreadable claim.

    Returns
    -------
    dict or None
        ``n``, ``job_id``, ``host``, ``pid`` and ``since``, None where the
        claim does not have them, and ``restart_count`` only if the claim has
        it, as written: the worker always writes it, so a claim without it
        (written before, or rewritten by the archiving of an empty claim)
        does not tell which run of its job wrote it.
    """
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or type(data.get('n')) is not int or data['n'] < 1:
        return None
    claim = {key: data.get(key) for key in _CLAIM_KEYS}
    if RESTART_COUNT_KEY in data:
        claim[RESTART_COUNT_KEY] = data[RESTART_COUNT_KEY]
    return claim


def released_claim(n):
    """Claim written by the archiving of an empty claim: the number ``n`` of its attempt alone.

    No worker writes it: a claim with this content is the one of an
    archiving interrupted before the record had attempt ``n``.
    """
    return {**dict.fromkeys(_CLAIM_KEYS), 'n': n}


def released_in_part(claim, record):
    """Where an archiving of an empty claim stopped, if this claim is the one it left.

    Parameters
    ----------
    claim : dict or None
        Content of the claim (``read_claim``).
    record : triboworkflow.core.store.Record
        Record of the calculation.

    Returns
    -------
    str or None
        ``'claim'`` when the claim has the number of the next attempt alone
        and the record has not that attempt yet (stopped after step 1);
        ``'record'`` when the record has it too, as step 2 writes it from
        that claim (no job, host or start), and the files and the claim are
        left (stopped after step 2); None for any other claim.
    """
    k = len(record.attempts)
    if claim == released_claim(k + 1):
        return 'claim'
    last = record.attempts[-1] if k else None
    if (k and claim == released_claim(k)
            and (last.job_id, last.host, last.started) == (None, None, None)):
        return 'record'
    return None


def _check_digest(path, recorded, where):
    if recorded is not None and file_digest(path) != recorded:
        raise ArchiveError(f'{path}: its digest differs from the one recorded for {where}; '
                           'nothing was moved')


def archive_attempt(run_dir, system, calc_id, launch=None):
    """Archive the last attempt of a calculation and free it for a new one.

    Parameters
    ----------
    run_dir : path-like
        Directory of the run.
    system, calc_id : str
        The calculation.
    launch : triboworkflow.execution.jobs.Launch or None, optional
        Launch of the attempt, given to it (``Launch.remedies``) when the
        record does not have it yet and it is added here (step 2); left out,
        the attempt added has no launch.

    Returns
    -------
    int or None
        Number of the attempt archived; None when there is no claim and no
        file of an attempt, i.e. nothing to archive.

    Raises
    ------
    ArchiveError
        If the attempt is still recorded as running, the files are not
        those recorded, a file is both in place and in the archive, there
        are files of an attempt without a claim, the claim and the record
        disagree on the number of the attempt, or ``launch`` is not the one
        of this attempt.
    """
    path = calc_dir(run_dir, system, calc_id)
    sdir = system_dir(run_dir, system)
    claim_path = path / CLAIM_FILE
    if not claim_path.exists():
        left = [name for name in dict.fromkeys(name for names in RUN_FILES.values()
                                               for name in names) if (path / name).exists()]
        if left:
            raise ArchiveError(f'{path}: {", ".join(left)} without a claim: the attempt they '
                               'belong to is unknown')
        return None

    record = read_record(sdir, calc_id)
    engine = record.engine.name
    # 1. Number of the attempt.
    claim = read_claim(claim_path)
    n = claim['n'] if claim is not None else len(record.attempts) + 1
    if launch is not None and (launch.calc != (system, calc_id) or launch.n != n):
        raise ArchiveError(f'{path}: launch of attempt {launch.n} given for attempt {n} of '
                           f'{system}/{calc_id} ({launch.system}/{launch.calc_id}); nothing was '
                           'changed')
    if claim is None:
        claim = released_claim(n)
        write_json(claim_path, claim)

    # 2. Attempt n in the record.
    if len(record.attempts) == n - 1:
        attempt = Attempt(n=n, job_id=claim['job_id'], host=claim['host'],
                          started=claim['since'],
                          remedies=launch.remedies() if launch is not None else {})
        record = dataclasses.replace(record, attempts=record.attempts + (attempt,))
        write_record(sdir, record)
    elif len(record.attempts) != n:
        raise ArchiveError(f'{path}: the claim is for attempt {n}, the record has '
                           f'{len(record.attempts)} attempts')
    attempt = record.attempts[-1]
    if attempt.status.process == 'running':
        raise ArchiveError(f'{path}: attempt {n} is recorded as running; set its state from '
                           'the job before archiving it')

    # 3. Files to the archive, once all of them are checked.
    archive = attempt_dir(path, n)
    post = attempt.density
    input_name, output_name = ENGINE_FILES[engine]
    recorded = {input_name: attempt.input, output_name: attempt.output,
                PP_OUTPUT_FILE: post.output if post is not None else None,
                DENSITY_FILE: post.density if post is not None else None}
    for name in ATTEMPT_FILES[engine]:
        source, target = path / name, archive / name
        if source.exists() and target.exists():
            raise ArchiveError(f'{source} and {target} both exist; nothing was moved or deleted')
        if name not in recorded:
            continue
        digest = recorded[name].digest if recorded[name] is not None else None
        for found in (source, target):
            if found.exists():
                _check_digest(found, digest, f'attempt {n}')
    for name in ATTEMPT_FILES[engine]:
        if (path / name).exists():
            archive.mkdir(parents=True, exist_ok=True)
            os.replace(path / name, archive / name)

    # 4. Archived files in the record.
    files = {}
    for name in recorded:
        target = archive / name
        files[name] = (AttemptFile(f'{ATTEMPTS_DIR}/{n}/{name}', file_digest(target))
                       if target.exists() else None)
    done = dataclasses.replace(attempt, input=files[input_name], output=files[output_name])
    if post is not None:
        done = dataclasses.replace(done, density=dataclasses.replace(
            post, output=files[PP_OUTPUT_FILE], density=files[DENSITY_FILE]))
    if done != attempt:
        write_record(sdir, dataclasses.replace(record, attempts=record.attempts[:-1] + (done,)))

    # 5. The calculation is free.
    os.unlink(claim_path)
    return n
