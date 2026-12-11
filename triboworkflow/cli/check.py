# Author: Vito Foderà
# Created: 2026-10-30

"""Command ``check``: read and validate the settings of a run.

Notes
-----
As ``settings`` of Xsorb (``xsorb/cli/settings.py``, CC BY 4.0): a summary of
the settings read.
"""

import logging
from pathlib import Path

from .command import CLICommandBase

logger = logging.getLogger(__name__)


class CLICommand(CLICommandBase):
    """read and validate config.toml, and print a summary of it

The settings are read as every command reads them: an error names the TOML
path of the field. The advice on the values changed by the relaunches is
printed as a warning. The engine of the calculations is printed, with the
model of an MLIP and its resources, and so are the jobscript of the
calculations and the command lines that the workers run (pw.x in each
calculation, pp.x after it with charge; for an MLIP, one line per job for
the calculations of its group); the sections given that the engine does not use (e.g. the
tables of pw.x with an MLIP) are listed in one warning. The walltime and the jobs per group of each step are
printed; the steps without a walltime in [execution.<step>] (they get
24:00:00) and, with Slurm, the jobscripts with a --time, which the walltimes
replace, are printed as warnings, and so are, with Slurm, the jobscripts
with an #SBATCH --qos, which holds for every step without a --qos in its
submit_options. A relative pseudo_dir is printed as a warning: pw.x reads it
from the directory of each calculation, not from the folder of config.toml.
A pseudo_dir that exists on this machine and lacks a UPF file of
[[atomic_species]] is printed as a warning. The placeholders left in the settings and in the
jobscripts (e.g. <venv>) are listed. Nothing is written.

Example:
 $ triboworkflow check
 $ triboworkflow check -r ~/runs/CuAl
    """

    loads_run = False

    def add_arguments(self, parser):
        pass

    def run(self, args, run_dir, settings):
        from triboworkflow.core.settings import load_settings
        from triboworkflow.execution.jobs import jobscript_path

        from .run import config_file, print_placeholders, print_step_jobs, system_name

        path = config_file(run_dir)
        settings = load_settings(path)
        print(f'Settings: {path}')
        for sentence in settings.species_read:
            print(f'Species read from the structure files: {sentence}')
        if settings.interface is not None:
            print(f'Interface workflow, system {system_name(settings)}')
            print(f'Steps: {", ".join(settings.interface.steps)}')
        else:
            print(f'One calculation: {settings.structure.file}')
        print(f'Engine: {engine_summary(settings)}')
        execution = settings.execution
        if execution is None:
            print('Execution: no [execution]')
        else:
            groups = 'not set (give them in [execution.<step>], --groups, or answer in a ' \
                'terminal)' if execution.groups is None else execution.groups
            print(f'Execution: scheduler {execution.scheduler}, default groups (of the steps '
                  f'without their own): {groups}')
            print(f'Jobscript of the calculations: {jobscript_path(settings)}')
            for line in command_lines(settings):
                print(f'Command: {line}')
            if settings.interface is not None:
                print_step_jobs(settings)
        notes = [inactive_note(settings)]
        if settings.engine == 'qe':
            notes += [pseudo_dir_note(settings), missing_pseudo_note(settings)]
        for note in notes:
            if note is not None:
                logger.warning('%s', note)
        print_placeholders(settings)


def engine_summary(settings):
    """The engine of the calculations, with the model of an MLIP or the version of pw.x."""
    if settings.engine == 'qe':
        return f'qe (pw.x {settings.qe.version or "version not given"})'
    mlip = settings.mlip
    resources = settings.execution.engine_resources(settings.engine) if settings.execution \
        else {}
    limits = ', '.join(f'{key} {"no limit" if value is None else value}'
                       for key, value in resources.items())
    dispersion = ('' if mlip.dispersion is None else
                  f', plus D3(BJ) of PBE, two-body, tables {mlip.dispersion.parameters}')
    return (f'{settings.engine}: {mlip.type} {mlip.path}, version {mlip.version}, kwargs '
            f'{mlip.kwargs}{dispersion}' + (f'; {limits}' if limits else ''))


def command_lines(settings):
    """The lines the workers run with bash, and where, as the engine of the settings makes them."""
    from triboworkflow.engines.base import adapter
    from triboworkflow.execution.layout import PP_INPUT_FILE, PP_OUTPUT_FILE

    engine = adapter(settings.engine)
    execution = settings.execution
    if engine.batch:
        return [f'{engine.command(execution.run_command)}  (once per job, for all the '
                'calculations of its group, in jobs/<group>/)']
    lines = [f'{engine.command(execution.run_command)}  (in the directory of each calculation)']
    steps = settings.interface.steps if settings.interface is not None else ()
    if 'charge' in steps and execution.pp_command is not None:
        lines.append(f'{execution.pp_command} -in {PP_INPUT_FILE} >> {PP_OUTPUT_FILE}  (after '
                     'pw.x, in the calculations that give the charge density)')
    return lines


def inactive_note(settings):
    """Warning listing the sections given that the engine does not use, or None."""
    inactive = settings.inactive_sections()
    if not inactive:
        return None
    return f'given but not used with engine = {settings.engine!r}: {", ".join(inactive)}'


def missing_pseudo_note(settings):
    """Warning on the UPF files of ``[[atomic_species]]`` missing from ``pseudo_dir``, or None.

    Only for an absolute ``pseudo_dir`` that exists on this machine: a run
    prepared on another computer has its pseudopotentials where it runs, and
    nothing is said of them here.
    """
    key = settings.namelists.key('CONTROL', 'pseudo_dir')
    value = settings.namelists.CONTROL[key] if key is not None else None
    if not isinstance(value, str) or not Path(value).is_absolute() or not Path(value).is_dir():
        return None
    missing = [species.pseudopotential for species in settings.atomic_species
               if not (Path(value) / species.pseudopotential).is_file()]
    if not missing:
        return None
    return (f'namelists.CONTROL.{key} = {value!r}: {", ".join(missing)} not found there; pw.x '
            'stops at the start of every calculation without them')


def pseudo_dir_note(settings):
    """Warning on a relative ``pseudo_dir``, or None.

    pw.x runs in the directory of each calculation, where a relative path is
    not the one written next to ``config.toml``.
    """
    key = settings.namelists.key('CONTROL', 'pseudo_dir')
    value = settings.namelists.CONTROL[key] if key is not None else None
    if not isinstance(value, str) or Path(value).is_absolute():
        return None
    return (f'namelists.CONTROL.{key} = {value!r} is a relative path: pw.x reads it from the '
            'directory of each calculation (systems/<system>/<step>/<label>/), not from the '
            'folder of config.toml; give an absolute path')
