# Author: Vito Foderà
# Created: 2026-11-03

"""Reading of the results of a calculation from the files of its directory.

``parse_calculation`` reads the output of the current attempt of a
calculation (``output.pwo``) with the structure of its input
(``structure_in.extxyz``), as ``engines/qe/results.py`` does, and writes the
final structure in ``structure_out.extxyz`` when the output is parsed. It
needs nothing but the files of the directory, so it can be run on its own;
the worker calls it at the end of each attempt, and the reconciliation when
it fixes an attempt whose worker did not end it.

For a ``relax``, whatever its outcome (converged, not converged, stopped,
crashed), ``write_trajectory`` writes first every ionic step of the attempt
in ``trajectory.extxyz`` (``engines/qe/trajectory.py``), archived with the
attempt. It is for the user to look at, nothing reads it: a trajectory that
cannot be written leaves a warning in the log, and the parsing and the
record never depend on it.

``parse_mlip_calculation`` does the same for an MLIP calculation, from the
``result.json`` of its executor (``engines/mlip/torchsim_engine.py``).

``with_parsed`` puts what it read in the record: the state ``parsing``, the
results, ``observed``, the version printed (``Engine.version``) and, for an
output that cannot be parsed, the reason in the attempt (``parse_error``).

The output is read only when its states say that the calculation is over
with the SCF and the geometry converged; otherwise ``parsing`` stays None.
A structure of the input that cannot be read, an unexpected error of the
parser or a final structure that cannot be written give ``parsing =
'failed'`` with the reason, never an exception: the attempt is recorded in
any case.

``density_problem`` tells whether the charge density that pp.x wrote after
pw.x can be used: the output of pp.x (``output.ppo``) closes its run without
errors (``ppi.pp_output_problem``), and the file of the density
(``density.filplot``) is complete, is the charge density and agrees with the
final structure of the calculation (``structure_out.extxyz``,
``density.structure_differences``).
"""

import dataclasses
import logging
from pathlib import Path

from triboworkflow.core.store import Record
from triboworkflow.core.store.atomic import read_json, write_text
from triboworkflow.core.structures import StructureError, read_structure
from triboworkflow.engines.qe.density import (DENSITY_PLOT_NUM, DensityError, read_filplot,
                                              structure_differences)
from triboworkflow.engines.qe.ppi import pp_output_problem
from triboworkflow.engines.qe.results import Parsed, parse_output
from triboworkflow.engines.qe.status import pw_status
from triboworkflow.engines.qe.trajectory import trajectory_text

from .layout import (DENSITY_FILE, INPUT_FILE, OUTPUT_FILE, PP_OUTPUT_FILE, RECORD_FILE,
                     STRUCTURE_IN_FILE, STRUCTURE_OUT_FILE, TRAJECTORY_FILE)

logger = logging.getLogger(__name__)


def _converged(pw):
    return pw.process == 'ended' and pw.scf == 'converged' and pw.geometry in ('converged', 'n/a')


def parse_calculation(path, calculation=None, energy_model=None):
    """Results of the current attempt of a calculation, from the files of its directory.

    Parameters
    ----------
    path : path-like
        Directory of the calculation, with ``output.pwo`` and
        ``structure_in.extxyz``.
    calculation : str, optional
        ``'scf'`` or ``'relax'``; read from ``input.pwi`` when not given.
    energy_model : dict, optional
        Energy model of the record, for the form of ``observed``; read from
        ``record.json`` when not given.

    Returns
    -------
    triboworkflow.engines.qe.results.Parsed
        As ``parse_output``. With ``parsing = 'ok'``, ``structure_out.extxyz``
        is written in the directory; for a ``relax``, ``trajectory.extxyz``
        whatever the outcome (``write_trajectory``).

    Raises
    ------
    OSError
        If ``output.pwo`` (or, when needed, ``input.pwi`` or ``record.json``)
        cannot be read.
    triboworkflow.engines.qe.status.PwOutputError
        If ``output.pwo`` is not a pw.x output whose states can be read.
    """
    path = Path(path)
    if calculation is None:
        # Imported here: the worker imports this module.
        from .worker import read_input
        calculation, _ = read_input(path / INPUT_FILE)
    if energy_model is None:
        energy_model = Record.from_dict(read_json(path / RECORD_FILE),
                                        source=path / RECORD_FILE).energy_model
    text = (path / OUTPUT_FILE).read_text(encoding='utf-8', errors='replace')
    status = pw_status(text, calculation)
    if calculation == 'relax':
        write_trajectory(path, text)
    if not _converged(status):
        return Parsed(None)
    try:
        structure = read_structure(path / STRUCTURE_IN_FILE, format='extxyz')
    except StructureError as error:
        return Parsed('failed', reason=f'input structure not read: {error}')
    try:
        parsed = parse_output(text, calculation, structure, energy_model)
    except Exception as error:  # the attempt is recorded whatever the parser does
        logger.exception('%s: error of the parser', path)
        return Parsed('failed', reason=f'error of the parser: {type(error).__name__}: {error}')
    if parsed.parsing == 'ok':
        try:
            write_text(path / STRUCTURE_OUT_FILE, parsed.structure_text)
        except (OSError, StructureError) as error:
            return dataclasses.replace(parsed, parsing='failed', results=None, structure=None,
                                       reason=f'{STRUCTURE_OUT_FILE} not written: {error}')
    return parsed


def parse_mlip_calculation(path, energy_model):
    """Results of the current attempt of an MLIP calculation, from its ``result.json``.

    As ``parse_calculation`` for pw.x: the results are read only when the
    executor ended and the geometry converged (``torchsim_engine.parse``), and
    ``structure_out.extxyz`` is written when they are.

    Parameters
    ----------
    path : path-like
        Directory of the calculation, with ``job.json``, ``result.json`` and
        ``structure_in.extxyz``.
    energy_model : dict
        Energy model of the record.

    Returns
    -------
    parsed : triboworkflow.engines.qe.results.Parsed
        ``'failed'`` with the reason, never an exception, when the files
        cannot be read or the final structure cannot be written.
    version : str or None
        Version of the package of the model found by the executor
        (``Engine.version``), None unless the results are read.
    """
    # Imported here: the MLIP engine is not needed by pw.x runs.
    from triboworkflow.engines.mlip.torchsim_engine import parse

    path = Path(path)
    try:
        structure = read_structure(path / STRUCTURE_IN_FILE, format='extxyz')
        parsed, version = parse(path, structure, energy_model)
    except StructureError as error:
        return Parsed('failed', reason=f'input structure not read: {error}'), None
    except Exception as error:  # the attempt is recorded whatever the reader does
        logger.exception('%s: error of the reader of result.json', path)
        return Parsed('failed', reason=f'result.json not read: {type(error).__name__}: '
                                       f'{error}'), None
    if parsed.parsing == 'ok':
        try:
            write_text(path / STRUCTURE_OUT_FILE, parsed.structure_text)
        except (OSError, StructureError) as error:
            return dataclasses.replace(parsed, parsing='failed', results=None, structure=None,
                                       reason=f'{STRUCTURE_OUT_FILE} not written: {error}'), None
    return parsed, version


def write_trajectory(path, text):
    """Write the frames of a relaxation in ``trajectory.extxyz`` of its directory.

    Parameters
    ----------
    path : path-like
        Directory of the calculation, with ``structure_in.extxyz``.
    text : str
        Content of its ``output.pwo``.

    Returns
    -------
    bool
        True if the file was written. Never raises: an input structure or an
        output that cannot be read, or a file that cannot be written, leave a
        warning in the log and no file; an output without a configuration
        with results (pw.x stopped in its first SCF cycle) leaves no file.
    """
    path = Path(path)
    try:
        structure = read_structure(path / STRUCTURE_IN_FILE, format='extxyz')
        trajectory = trajectory_text(text, structure)
        if trajectory is None:
            logger.info('%s: no ionic step with results in %s: no %s', path, OUTPUT_FILE,
                        TRAJECTORY_FILE)
            return False
        write_text(path / TRAJECTORY_FILE, trajectory)
    except Exception as error:  # the trajectory is for the user: never fails the parsing
        logger.warning('%s: %s not written: %s: %s', path, TRAJECTORY_FILE,
                       type(error).__name__, error)
        return False
    return True


def with_parsed(record, attempt, parsed, version):
    """Record and last attempt with what the reading of the output gave.

    Parameters
    ----------
    record : triboworkflow.core.store.Record
    attempt : triboworkflow.core.store.Attempt
        The attempt that wrote the output, with its states (``parsing``
        None); it replaces the last attempt of the record.
    parsed : triboworkflow.engines.qe.results.Parsed
    version : str or None
        Version printed in the output, None if the output could not be read.

    Returns
    -------
    triboworkflow.core.store.Record
        With the states of the attempt and ``parsing``, the results,
        ``observed`` and ``engine.version``; the attempt has ``parse_error``
        when the parsing failed.
    """
    status = dataclasses.replace(attempt.status, parsing=parsed.parsing)
    done = dataclasses.replace(attempt, status=status, parse_error=parsed.reason)
    return dataclasses.replace(record, status=status, attempts=record.attempts[:-1] + (done,),
                               results=parsed.results, observed=parsed.observed,
                               engine=dataclasses.replace(record.engine, version=version))


def density_problem(path):
    """Why the charge density written by pp.x in a calculation directory cannot be used.

    Parameters
    ----------
    path : path-like
        Directory of the calculation, with ``output.ppo``,
        ``density.filplot`` and ``structure_out.extxyz``.

    Returns
    -------
    str or None
        The reason (an output that is missing or does not close its run, an
        error of pp.x, a file of the density missing, incomplete, not the
        charge density or of another structure); None when the density can
        be used.
    """
    path = Path(path)
    try:
        text = (path / PP_OUTPUT_FILE).read_text(encoding='utf-8', errors='replace')
    except OSError as error:
        return f'{PP_OUTPUT_FILE} not read: {error}'
    problem = pp_output_problem(text)
    if problem is not None:
        return problem
    if not (path / DENSITY_FILE).is_file():
        return f'{DENSITY_FILE} not written'
    try:
        filplot = read_filplot(path / DENSITY_FILE)
    except (OSError, DensityError) as error:
        return f'{DENSITY_FILE} not read: {error}'
    if filplot.plot_num != DENSITY_PLOT_NUM:
        return f'{DENSITY_FILE}: plot_num = {filplot.plot_num}, not the charge density'
    try:
        structure = read_structure(path / STRUCTURE_OUT_FILE, format='extxyz')
    except (OSError, StructureError) as error:
        return f'{STRUCTURE_OUT_FILE} not read: {error}'
    differences = structure_differences(filplot, structure)
    if differences:
        return f'{DENSITY_FILE} disagrees with {STRUCTURE_OUT_FILE}: {"; ".join(differences)}'
    return None
