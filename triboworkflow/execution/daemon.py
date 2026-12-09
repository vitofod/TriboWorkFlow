# Author: Vito Foderà
# Created: 2026-10-29

"""The orchestrator of a run in the background, on the login node.

``start`` launches the orchestrator of a run as a process of its own,
detached from the terminal (a new session, the standard output and error in
``<run>/orchestrator.log``), and returns once that process has confirmed its
start or has ended. ``status`` reads ``<run>/orchestrator.pid`` and tells
whether the process runs; ``stop`` sends it SIGTERM: the orchestrator ends
the pass under way, saves its state and exits, removing the file. The jobs
already submitted go on; a later start recovers them.

The start goes in two steps. ``start`` creates the pid file with ``O_EXCL``,
so that a run has one instance: it holds the host, the start time, the
command and a token of this start, but no pid yet. The background process
handles SIGTERM, builds the orchestrator and only then writes its own pid in
that file, provided the file still holds its token; otherwise it exits
without running. ``start`` waits for that pid. A process that ends first, or
does not confirm its start within ``timeout`` seconds and is then killed,
leaves no pid file behind, and ``start`` reports it.

A pid file left by a process that no longer runs on this host is replaced,
with a warning; one written on another host is never touched, since whether
its process runs cannot be seen from here. A pid that now belongs to another
program (its command line, where the system shows it, does not run this
module) counts as a process that no longer runs.

The orchestrator holds the lock of the run (``lock.py``) for its whole life,
so that no command changes the run while it runs. ``start`` takes the lock
right after creating the pid file, with the same token, and before the
process starts: a run held by a command is refused, and no command gets in
between. The background process adopts the lock before loading anything of
the run, and removes it at the end. A start that fails leaves neither file.

The orchestrator is built in the background process by a factory, given as
``"module:function"`` and called with the directory of the run and the
arguments given to ``start`` (``factory_args``, written in the command of the
process); it returns an object with the ``run`` method of ``Orchestrator``.
Before anything starts, the submission command of the scheduler is looked
for (``require_scheduler``): away from the HPC machine nothing starts.

Each pass runs in a process of its own (``pass_in_child``: the same module,
action ``pass``), which builds the orchestrator again with the factory, runs
one pass (``Orchestrator.logged_pass``) and tells by its exit code whether
the passes are over; the background process only waits between passes. The
login nodes of some HPC machines stop a process that has used a given CPU
time (on Leonardo 600 s, ``ulimit -t``): so each pass has the whole limit,
the background process lasts, and a pass stopped by a signal leaves a line
in the log. The next pass completes it, as after any interruption. A pass
whose process ends with an error is treated the same way: the error may be
transient (an input/output error when the process starts). After
``MAX_PASSES_KILLED`` failed passes in a row the orchestrator stops, since
the limit is then too low for a pass, or the error is not transient.

The handler of SIGTERM only records the request (``StopRequest``). Python
runs it in the main thread between two instructions, also while that thread
holds a lock or writes to the log, so the handler takes no lock and writes
nothing. The orchestrator sees the request after each pass and while it
waits between two passes, which it does in short steps. The pass under way
is not signalled: it ends, then the background process stops.

Notes
-----
As in SCS (``example/Complete_setups/DP/start_scs.sh``, ``stop_scs.sh``,
``is_running.sh``, CC BY 4.0): the orchestrator started in the background as
with ``nohup``, its pid in a file, stopped with a signal, checked from the pid.
Unlike SCS the pid file also holds the host, the time and the command, a
second instance is refused, the process confirms its start, and SIGTERM is
handled so that the state is saved at the end of the pass.
"""

import argparse
import datetime
import importlib
import json
import logging
import os
import secrets
import shlex
import signal
import socket
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from triboworkflow.core.guard import require_scheduler
from triboworkflow.core.store.atomic import write_json
from triboworkflow.execution.lock import RunLock, RunLockError

logger = logging.getLogger(__name__)

PID_FILE = 'orchestrator.pid'
LOG_FILE = 'orchestrator.log'
MODULE = 'triboworkflow.execution.daemon'

# Seconds start() waits for the process to confirm its start; on a loaded login node building
# the orchestrator may take minutes.
START_TIMEOUT = 600.0
# Longest sleep, in seconds, between two checks of a stop request.
STOP_STEP = 0.2
# Exit codes of the process of a pass: passes to go on, passes over.
PASS_GOES_ON, PASS_OVER = 0, 3
# Passes failed in a row (stopped by a signal or ended with an error) after which the
# orchestrator stops.
MAX_PASSES_KILLED = 2


class DaemonError(RuntimeError):
    """An orchestrator that cannot be started, stopped or found."""


@dataclass(frozen=True)
class DaemonStatus:
    """What the pid file of a run tells.

    Attributes
    ----------
    running : bool or None
        True if the process runs, False if it does not (no pid file, or one
        left by a process gone), None if it cannot be told from here (another
        host, or a start not yet confirmed).
    stale : bool
        True for a pid file left by a process that no longer runs here.
    pid : int or None
    host, since, command : str or None
        As written in the pid file.
    message : str
        The status in words.
    """

    running: bool | None
    stale: bool
    pid: int | None
    host: str | None
    since: str | None
    command: str | None
    message: str


def _now():
    return datetime.datetime.now().astimezone().isoformat(timespec='seconds')


def _alive(pid):
    """Whether process ``pid`` runs this module, as far as this host shows it."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass  # it exists, owned by another user
    try:
        cmdline = Path(f'/proc/{pid}/cmdline').read_bytes()
    except OSError:
        return True  # the command line is not shown here
    return MODULE.encode() in cmdline


def _read(path):
    """Content of a pid file, None if it is missing or not readable."""
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None


def _remove_own(path, token):
    """Remove the pid file if it holds ``token``: never the file of another start."""
    data = _read(path)
    if isinstance(data, dict) and data.get('token') == token:
        path.unlink(missing_ok=True)


def _running(pid, host, since, command):
    return DaemonStatus(True, False, pid, host, since, command,
                        f'running: pid {pid} on {host} since {since}')


def status(run_dir):
    """Status of the orchestrator of a run, from its pid file.

    Returns
    -------
    DaemonStatus
    """
    path = Path(run_dir) / PID_FILE
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
    except FileNotFoundError:
        return DaemonStatus(False, False, None, None, None, None, f'not running: no {path}')
    except (OSError, ValueError) as error:
        return DaemonStatus(None, False, None, None, None, None, f'{path} not readable: {error}')
    pid, host = data.get('pid'), data.get('host')
    fields = dict(pid=pid, host=host, since=data.get('since'), command=data.get('command'))
    if host != socket.gethostname():
        return DaemonStatus(None, False, **fields,
                            message=f'{path} written on host {host}: check there whether pid '
                                    f'{pid} runs')
    if type(pid) is not int:
        return DaemonStatus(None, False, **fields,
                            message=f'{path} without a pid: the orchestrator is starting, or its '
                                    'start stopped before confirming it')
    if _alive(pid):
        return _running(**fields)
    return DaemonStatus(False, True, **fields,
                        message=f'not running: pid {pid} of {path} no longer runs on {host}')


def start(run_dir, factory, scheduler, factory_args=(), python=None, timeout=START_TIMEOUT,
          poll=0.05):
    """Start the orchestrator of a run in the background.

    Parameters
    ----------
    run_dir : path-like
        Directory of the run.
    factory : str
        ``"module:function"`` building the orchestrator from the directory.
    scheduler : str
        Scheduler of ``[execution]``, whose submission command must be found.
    factory_args : sequence of str, optional
        Arguments given to the factory after the directory, written in the
        command of the background process.
    python : str or None, optional
        Interpreter of the background process; the one running this code by
        default.
    timeout : float, optional
        Seconds to wait for the process to confirm its start; past them it is
        killed.
    poll : float, optional
        Seconds between two checks while waiting.

    Returns
    -------
    DaemonStatus
        Of the process started: running once it has confirmed its start, or
        not running if it ended with code 0 before its confirmation was seen
        (an orchestrator with nothing left to do).

    Raises
    ------
    NotOnHPCError
        If the submission command of the scheduler is not found.
    DaemonError
        If an orchestrator of the run may be running, another command holds
        the run, or the process started exited with an error or did not
        confirm its start in time.
    """
    require_scheduler(scheduler)
    run_dir = Path(run_dir).resolve()
    path = run_dir / PID_FILE
    log_path = run_dir / LOG_FILE
    token = secrets.token_hex(8)
    command = [python or sys.executable, '-m', MODULE, 'serve', str(run_dir), factory, token,
               *map(str, factory_args)]
    shown = ' '.join(shlex.quote(part) for part in command)
    owner = {'pid': None, 'host': socket.gethostname(), 'since': _now(), 'command': shown,
             'token': token}
    for _ in range(2):
        try:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
            break
        except FileExistsError:
            found = status(run_dir)
            if not found.stale:
                raise DaemonError(f'orchestrator not started: {found.message}') from None
            logger.warning('%s; the pid file is replaced', found.message)
            path.unlink(missing_ok=True)
    else:
        raise DaemonError(f'orchestrator not started: {path} was created again meanwhile')
    with os.fdopen(fd, 'w', encoding='utf-8') as fh:
        fh.write(json.dumps(owner) + '\n')
    # The run is taken before the process starts, with the token of this
    # start, so that no command gets in between; the process adopts the lock.
    lock = RunLock(run_dir, 'orchestrator', token)
    try:
        lock.acquire()
    except RunLockError as error:
        path.unlink(missing_ok=True)
        raise DaemonError(f'orchestrator not started: {error}') from None
    try:
        with open(log_path, 'ab') as log:
            process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log,
                                       stderr=subprocess.STDOUT, cwd=run_dir,
                                       start_new_session=True)
    except BaseException:
        lock.release()
        path.unlink(missing_ok=True)
        raise
    deadline = time.monotonic() + timeout
    while process.poll() is None:
        data = _read(path)
        if isinstance(data, dict) and data.get('token') == token \
                and data.get('pid') == process.pid:
            logger.info('Orchestrator of %s started: pid %d', run_dir, process.pid)
            return _running(process.pid, data.get('host'), data.get('since'), data.get('command'))
        if time.monotonic() >= deadline:
            process.kill()
            process.wait()
            _remove_own(path, token)
            lock.release()
            raise DaemonError(f'orchestrator not started: pid {process.pid} did not confirm its '
                              f'start within {timeout} s and was killed; see {log_path}')
        time.sleep(poll)
    _remove_own(path, token)
    lock.release()
    if process.returncode != 0:
        raise DaemonError(f'orchestrator not running: pid {process.pid} exited with code '
                          f'{process.returncode} at its start; see {log_path}')
    logger.info('Orchestrator of %s started and done: pid %d exited with code 0', run_dir,
                process.pid)
    return DaemonStatus(False, False, process.pid, owner['host'], owner['since'], shown,
                        f'not running: pid {process.pid} exited with code 0 at its start, '
                        f'nothing left to do; see {log_path}')


def stop(run_dir, timeout=None, poll=0.2):
    """Ask the orchestrator of a run to stop at the end of its pass (SIGTERM).

    Parameters
    ----------
    run_dir : path-like
        Directory of the run.
    timeout : float or None, optional
        Seconds to wait for the process to exit; it is not waited for by
        default.
    poll : float, optional
        Seconds between two checks while waiting.

    Returns
    -------
    bool
        Whether the process exited (always False without ``timeout``).

    Raises
    ------
    DaemonError
        If no orchestrator of the run runs on this host.
    """
    found = status(run_dir)
    if found.running is not True:
        raise DaemonError(f'nothing to stop: {found.message}')
    os.kill(found.pid, signal.SIGTERM)
    logger.info('SIGTERM sent to the orchestrator of %s (pid %d)', Path(run_dir).resolve(),
                found.pid)
    if timeout is None:
        return False
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _alive(found.pid):
            return True
        time.sleep(poll)
    return not _alive(found.pid)


class StopRequest:
    """A stop asked by SIGTERM, recorded by a handler that takes no lock.

    ``request`` is the handler and only sets an attribute. Python runs it in
    the main thread between two instructions, also while that thread holds a
    lock or writes to the log: ``threading.Event.set`` there would wait
    forever for the lock that ``Event.wait`` holds, and a message would be
    written in the middle of another. The main thread waits in steps of
    ``step`` seconds and logs the request when it first sees it.

    Parameters
    ----------
    step : float, optional
        Longest sleep, in seconds, between two checks of the request.
    """

    def __init__(self, step=STOP_STEP):
        self.step = step
        self._asked = False
        self._logged = False

    def request(self, signum, frame):
        """Handler of SIGTERM: record the request."""
        self._asked = True

    def asked(self):
        """Whether a stop was asked; logged the first time it is seen."""
        if self._asked and not self._logged:
            self._logged = True
            logger.info('SIGTERM received: stopping at the end of the pass')
        return self._asked

    def wait(self, seconds):
        """Sleep ``seconds``, less if a stop is asked meanwhile.

        Returns
        -------
        bool
            Whether a stop was asked.
        """
        deadline = time.monotonic() + seconds
        while not self.asked():
            left = deadline - time.monotonic()
            if left <= 0:
                return False
            time.sleep(min(left, self.step))
        return True


def load_factory(factory):
    """Function named by ``"module:function"``."""
    module, sep, name = factory.partition(':')
    if not sep or not module or not name:
        raise DaemonError(f'factory {factory!r} is not "module:function"')
    return getattr(importlib.import_module(module), name)


def _cpu_limit():
    """Limit of the CPU time of this process, ``(soft, hard)`` in seconds, or ``'unknown'``.

    Notes
    -----
    To remove: temporary diagnostics (Q51), with its use in ``serve`` and
    ``orchestrator.cpu_note``; remove before the release.
    """
    try:
        import resource
    except ImportError:
        return 'unknown'
    return resource.getrlimit(resource.RLIMIT_CPU)


def pass_in_child(run_dir, factory, factory_args=(), python=None):
    """A function that runs pass ``n`` of the orchestrator in a process of its own.

    The process (``python -m triboworkflow.execution.daemon pass``) builds the
    orchestrator with the factory and runs one pass (``run_one_pass``); its
    log goes where the log of this process goes.

    Parameters
    ----------
    run_dir : path-like
        Directory of the run.
    factory : str
        ``"module:function"`` building the orchestrator.
    factory_args : sequence of str, optional
        Arguments of the factory after the directory.
    python : str or None, optional
        Interpreter of the process; the one running this code by default.

    Returns
    -------
    callable
        ``one_pass(n)`` → whether the passes are over, for
        ``Orchestrator.run``. A pass stopped by a signal, or whose process
        ends with another code than those of a pass (e.g. a ``BrokenPipeError``
        when it starts), is logged and the passes go on: the next
        pass completes it, as after any interruption.

    Raises
    ------
    DaemonError
        From ``one_pass``: if ``MAX_PASSES_KILLED`` passes in a row fail so.
    """
    failed = []

    def one_pass(n):
        code = subprocess.call([python or sys.executable, '-m', MODULE, 'pass', str(run_dir),
                                factory, str(n), *map(str, factory_args)],
                               stdin=subprocess.DEVNULL, cwd=run_dir)
        if code in (PASS_GOES_ON, PASS_OVER):
            failed.clear()
            return code == PASS_OVER
        failed.append((n, code))
        if code >= 0:
            logger.error('Pass %d: its process ended with code %d (see the lines above); the '
                         'next pass completes it', n, code)
        else:
            try:
                name = signal.Signals(-code).name
            except ValueError:
                name = str(-code)
            logger.error('Pass %d: its process was stopped by the signal %s (on a login node, '
                         'likely its limit of CPU time, "ulimit -t"); the next pass completes '
                         'it', n, name)
        if len(failed) >= MAX_PASSES_KILLED:
            passes = ', '.join(str(m) for m, _ in failed)
            if all(c < 0 for _, c in failed):
                raise DaemonError(f'passes {passes} stopped by a signal in a row: the '
                                  'orchestrator stops. Is the limit of CPU time of the login '
                                  'node ("ulimit -t") too low for a pass?')
            raise DaemonError(f'passes {passes} failed in a row (ended with an error or stopped '
                              'by a signal): the orchestrator stops; see their lines in the log')
        return False

    return one_pass


def run_one_pass(run_dir, factory, n, factory_args=()):
    """Body of the process of a pass: build the orchestrator and run its pass ``n``.

    Returns
    -------
    int
        ``PASS_OVER`` when no step waits or runs, else ``PASS_GOES_ON``.
    """
    orchestrator = load_factory(factory)(run_dir, *factory_args)
    _, over = orchestrator.logged_pass(n)
    return PASS_OVER if over else PASS_GOES_ON


def serve(run_dir, factory, token, factory_args=()):
    """Body of the background process: run the orchestrator until it is done or stopped.

    SIGTERM is handled first; then the lock of the run created by ``start``
    with ``token`` is adopted, before anything of the run is loaded, and held
    until the end; then the orchestrator is built, by the factory called with
    the directory and ``factory_args``, and the pid of this process written
    in the pid file, which confirms the start to ``start``. Each pass then
    runs in a process of its own (``pass_in_child``). The pid file and the
    lock are removed at the end, if they still hold ``token``.

    Raises
    ------
    DaemonError
        If the lock or the pid file does not hold ``token``: they are not the
        ones of this start, and the orchestrator does not run.
    """
    run_dir = Path(run_dir)
    path = run_dir / PID_FILE
    request = StopRequest()
    signal.signal(signal.SIGTERM, request.request)
    lock = None
    try:
        try:
            lock = RunLock.adopt(run_dir, token)
        except RunLockError as error:
            raise DaemonError(f'the lock of the run is not the one of this start ({error}): the '
                              'orchestrator does not run') from None
        orchestrator = load_factory(factory)(run_dir, *factory_args)
        data = _read(path)
        if not isinstance(data, dict) or data.get('token') != token:
            raise DaemonError(f'{path} is not the one of this start: the orchestrator does not '
                              'run')
        write_json(path, {**data, 'pid': os.getpid()})
        logger.info('Orchestrator of %s running: pid %d', run_dir, os.getpid())
        logger.info('CPU time limit of the process (soft, hard): %s', _cpu_limit())  # To remove
        report = orchestrator.run(sleep=request.wait, stop=request.asked,
                                  one_pass=pass_in_child(run_dir, factory, factory_args))
        logger.info('Orchestrator %s', 'stopped by a signal' if request.asked() else 'done')
        return report
    finally:
        _remove_own(path, token)
        if lock is not None:
            lock.release()


def main(argv=None):
    """Entry point of the background process.

    ``python -m triboworkflow.execution.daemon serve <run> <factory> <token> [arg ...]``, and
    for one pass ``... pass <run> <factory> <n> [arg ...]``, whose exit code is that of
    ``run_one_pass``.
    """
    parser = argparse.ArgumentParser(description='Orchestrator of a run in the background.')
    sub = parser.add_subparsers(dest='action', required=True)
    serve_parser = sub.add_parser('serve', help='run the orchestrator (started by start())')
    serve_parser.add_argument('run_dir')
    serve_parser.add_argument('factory', help='"module:function" building the orchestrator')
    serve_parser.add_argument('token', help='token of the pid file written by start()')
    serve_parser.add_argument('factory_args', nargs='*', help='arguments of the factory')
    pass_parser = sub.add_parser('pass', help='run one pass (started by the orchestrator)')
    pass_parser.add_argument('run_dir')
    pass_parser.add_argument('factory', help='"module:function" building the orchestrator')
    pass_parser.add_argument('n', type=int, help='number of the pass')
    pass_parser.add_argument('factory_args', nargs='*', help='arguments of the factory')
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    if args.action == 'pass':
        return run_one_pass(args.run_dir, args.factory, args.n, args.factory_args)
    serve(args.run_dir, args.factory, args.token, args.factory_args)
    return 0


if __name__ == '__main__':
    sys.exit(main())
