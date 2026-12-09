# Author: Vito Foderà
# Created: 2026-12-09

"""Magnetization of the calculations that an analysis of the interface combines.

A spin-polarized calculation may converge to one of several magnetic states
(the moments of one slab reversed, a different order near the contact, ...),
with different energies. The analyses subtract the energies of calculations
that must describe the same magnetic state: the PES compares the lateral
shifts of the interface, the adhesion and the charge displacement an
interface with its two slabs. Calculations in different states give energies
that look plausible and are wrong. Which state is right, and how to reach it
(``starting_magnetization``, the moments of the atoms, the mixing), is a
choice of physics that the workflow does not make: it compares the total and
the absolute magnetization of the calculations combined, as pw.x prints them
(``output.total_magnetization`` and ``output.absolute_magnetization`` of the
results, in Bohr magnetons per cell), and warns when they disagree. The
analysis goes on unchanged.

Comparisons
-----------
- calculations of the same atoms (the lateral shifts of ``pes`` and
  ``pes_scf``, the two interfaces of ``adhesion``): the smallest and the
  largest |total| and absolute magnetization (``spread_problems``);
- an interface and its two slabs (``adhesion``, ``charge``): the absolute
  magnetization of the interface against the sum of those of the slabs, and
  its |total| against the sum of the |total| of the slabs, i.e. slabs
  magnetized in the same direction (``slabs_problems``).

The sign of the total magnetization is ignored: without spin-orbit coupling,
reversing every moment gives the same energy. Two values disagree when they
differ by more than ``RELATIVE_TOLERANCE`` of the larger one and by more than
``ABSOLUTE_TOLERANCE``, which keeps the magnetizations of a nonmagnetic
system, close to zero, apart. The contact changes the moments of the atoms
near it, so a small difference between an interface and its slabs is
expected. The PPES moves the slabs apart, and the magnetization changes with
the distance: ``ppes`` only writes it in its table (``table_lines``).
Calculations without spin polarization have no magnetization and are not
compared.
"""

# Two magnetizations disagree when they differ by more than this fraction of the larger one...
RELATIVE_TOLERANCE = 0.10
# ... and by more than this, in Bohr magnetons per cell.
ABSOLUTE_TOLERANCE = 0.5


def magnetizations(record):
    """Total and absolute magnetization of a calculation, in Bohr magnetons per cell.

    Parameters
    ----------
    record : triboworkflow.core.store.Record
        With its results.

    Returns
    -------
    tuple
        ``(total, absolute)``, each None when the results do not have it
        (no spin polarization, or a record written before they were read).
    """
    output = (record.results or {}).get('output') or {}
    return output.get('total_magnetization'), output.get('absolute_magnetization')


def by_label(records):
    """``magnetizations`` of each record, by its label, in the order given."""
    return {record.label: magnetizations(record) for record in records}


def _disagree(first, second):
    return abs(first - second) > max(RELATIVE_TOLERANCE * max(abs(first), abs(second)),
                                     ABSOLUTE_TOLERANCE)


def spread_problems(values):
    """Disagreements among calculations of the same atoms.

    Parameters
    ----------
    values : dict
        Name of each calculation -> ``(total, absolute)``, as ``magnetizations``.

    Returns
    -------
    list of str
        One sentence for the |total| and one for the absolute magnetization
        whose smallest and largest values disagree; empty when they agree or
        fewer than two calculations have them.
    """
    read = {name: pair for name, pair in values.items() if None not in pair}
    if len(read) < 2:
        return []
    problems = []
    for kind, index, value_of in (('|total|', 0, abs), ('absolute', 1, float)):
        ordered = sorted(read, key=lambda name: value_of(read[name][index]))
        low, high = ordered[0], ordered[-1]
        smallest, largest = value_of(read[low][index]), value_of(read[high][index])
        if _disagree(smallest, largest):
            problems.append(f'{kind} magnetization from {smallest:.2f} ({low}) to '
                            f'{largest:.2f} ({high})')
    return problems


def slabs_problems(name, interface, bot_slab, top_slab):
    """Disagreements between an interface and its two slabs.

    Parameters
    ----------
    name : str
        Name of the interface, in the sentences.
    interface, bot_slab, top_slab : tuple
        ``(total, absolute)`` of each, as ``magnetizations``.

    Returns
    -------
    list of str
        The |total| of the interface against the sum of the |total| of the
        slabs, and the absolute magnetization against the sum of the absolute
        ones, when they disagree; empty when one of the values is missing.
    """
    if None in (*interface, *bot_slab, *top_slab):
        return []
    problems = []
    total = abs(bot_slab[0]) + abs(top_slab[0])
    if _disagree(abs(interface[0]), total):
        problems.append(f'|total| magnetization of {name} {abs(interface[0]):.2f}, of the slabs '
                        f'{abs(bot_slab[0]):.2f} + {abs(top_slab[0]):.2f} = {total:.2f}')
    absolute = bot_slab[1] + top_slab[1]
    if _disagree(interface[1], absolute):
        problems.append(f'absolute magnetization of {name} {interface[1]:.2f}, of the slabs '
                        f'{bot_slab[1]:.2f} + {top_slab[1]:.2f} = {absolute:.2f}')
    return problems


def interface_problems(values, interfaces):
    """Disagreements of the interfaces of an analysis among themselves and with their slabs.

    Parameters
    ----------
    values : dict
        Label -> ``(total, absolute)`` (``by_label``), with ``bot_slab`` and
        ``top_slab``.
    interfaces : sequence of str
        Labels of the interfaces.

    Returns
    -------
    list of str
        ``spread_problems`` of the interfaces, then ``slabs_problems`` of each.
    """
    problems = spread_problems({name: values[name] for name in interfaces})
    for name in interfaces:
        problems += slabs_problems(name, values[name], values['bot_slab'], values['top_slab'])
    return problems


def warning(system, step, problems):
    """Warning of an analysis whose calculations disagree in magnetization (``problems``)."""
    return (f'{system}/{step}: the magnetizations of the calculations combined disagree ('
            f'{"; ".join(problems)}, in Bohr magnetons per cell): their energies may describe '
            'different magnetic states. The results are written as computed; read the total and '
            'absolute magnetization of the outputs before using them')


def table_lines(values, problems=()):
    """Lines of a text file of a step: the magnetization of each calculation.

    Parameters
    ----------
    values : dict
        Name of each calculation -> ``(total, absolute)``, as ``magnetizations``.
    problems : sequence of str, optional
        Disagreements found, written after the table.

    Returns
    -------
    list of str
        Comment lines (``#``); none when no calculation has a magnetization.
    """
    if all(pair == (None, None) for pair in values.values()):
        return []
    lines = ['#', '# Magnetization of each calculation, Bohr magnetons per cell',
             f'#   {"calculation":<20} {"total":>10} {"absolute":>10}']
    for name, pair in values.items():
        total, absolute = ('nan' if value is None else f'{value:.2f}' for value in pair)
        lines.append(f'#   {name:<20} {total:>10} {absolute:>10}')
    for problem in problems:
        lines.append(f'# Warning: {problem}')
    return lines
