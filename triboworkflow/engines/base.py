# Author: Vito Foderà
# Created: 2026-12-10

"""Contract of the engines that run the calculations of a workflow.

One engine runs every calculation of a run, the one of ``[interface] engine``
(``Settings.engine``): energies of different engines are never combined. The engines are
``'qe'`` (pw.x, one command per calculation) and ``'mlip-torchsim'`` (an MLIP evaluated by
TorchSim on one GPU, one command for the calculations of a group of jobs).

The contract has seven functions:

==============  ===============================================  =================================
function        qe                                               mlip-torchsim
==============  ===============================================  =================================
energy_model    ``engines.qe.model.energy_model``                ``torchsim_engine.energy_model``
prepare         ``engines.qe.prepare.qe_calculation``            ``torchsim_engine.mlip_calculation``
run_input       ``run.pwi`` from ``input.pwi`` (worker)          ``torchsim_engine.attempt_job``
command         ``<run_command> -in run.pwi >> output.pwo``      ``<run_command> torchsim_run.py
                                                                 batch.json >> torchsim_run.log
                                                                 2>&1``
status          ``engines.qe.status.read_pw_status``             ``torchsim_engine.status``
parse           ``execution.parsing.parse_calculation``          ``torchsim_engine.parse``
relaunch        ``execution.policy.decide``                      ``execution.policy`` (rules of an
                                                                 engine without remedies)
==============  ===============================================  =================================

``adapter`` gives what the code common to the engines uses: the name and the program of the
engine, its prepared input, whether it runs the calculations of a group with one command,
``energy_model``, ``prepare`` and ``command``. ``run_input``, ``status``, ``parse`` and
``relaunch`` belong to the flow of each engine in the worker and in the reconciliation: pw.x
runs one calculation per command, with levels and restarts; the MLIP runs a group at once and
starts a relaxation again only from its last structure.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

__all__ = ['EngineAdapter', 'adapter']


@dataclass(frozen=True)
class EngineAdapter:
    """What the code common to the engines uses of an engine.

    Attributes
    ----------
    name : str
        One of ``schema.ENGINES``, as in ``Record.engine.name``.
    program : str
        As in ``Record.engine.program``.
    input_file : str
        Prepared input of a calculation, next to ``structure_in.extxyz``; never changed after
        the preparation.
    batch : bool
        True when one command runs all the calculations of a group.
    energy_model : callable
        ``energy_model(settings) -> dict``: the energy model of the calculations.
    prepare : callable
        ``prepare(system, calc_id, calc_type, structure, kpoints, settings, prefix, outdir,
        density_file=None)``: the calculation as the settings give it now, nothing written
        (``QECalculation`` or ``MlipCalculation``).
    command : callable
        ``command(run_command) -> str``: the line run with bash, in the directory of the
        calculation (``qe``) or of the group (``batch``).
    """

    name: str
    program: str
    input_file: str
    batch: bool
    energy_model: Callable
    prepare: Callable
    command: Callable


def _qe():
    from triboworkflow.engines.qe import model
    from triboworkflow.engines.qe.prepare import qe_calculation
    from triboworkflow.execution.layout import INPUT_FILE, OUTPUT_FILE, RUN_INPUT_FILE

    def command(run_command):
        return f'{run_command} -in {RUN_INPUT_FILE} >> {OUTPUT_FILE}'

    return EngineAdapter(model.ENGINE, model.PROGRAM, INPUT_FILE, False, model.energy_model,
                         qe_calculation, command)


def _mlip_torchsim():
    from triboworkflow.engines.mlip import torchsim_engine

    def prepare(system, calc_id, calc_type, structure, kpoints, settings, prefix, outdir,
                density_file=None):
        # k-points, prefix and outdir are of pw.x; the charge density is refused at loading.
        if density_file is not None:
            raise ValueError(f'{calc_id}: the charge density is given by pw.x only')
        return torchsim_engine.mlip_calculation(system, calc_id, calc_type, structure, settings)

    return EngineAdapter(torchsim_engine.ENGINE, torchsim_engine.PROGRAM,
                         torchsim_engine.INPUT_FILE, True, torchsim_engine.energy_model, prepare,
                         torchsim_engine.command)


_ADAPTERS = {'qe': _qe, 'mlip-torchsim': _mlip_torchsim}


def adapter(name):
    """The adapter of an engine.

    Parameters
    ----------
    name : str
        One of ``schema.ENGINES``.

    Returns
    -------
    EngineAdapter

    Raises
    ------
    KeyError
        For an engine without an adapter.
    """
    if name not in _ADAPTERS:
        raise KeyError(f'engine {name!r}: no adapter (engines: {", ".join(_ADAPTERS)})')
    return _ADAPTERS[name]()
