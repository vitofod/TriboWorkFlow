# Author: Vito Foderà
# Created: 2026-11-05

"""Step ``match`` of the interface workflow: the interface of two slabs.

The step runs no calculation. From the two slabs of ``[interface]`` it builds
the interface cell and the high-symmetry points of the two facing surfaces,
and writes them in the document of the system:

- ``structure.init.interface``: the interface, with vacuum around it;
- ``structure.init.bot_slab``, ``structure.init.top_slab``: the two slabs
  strained to the common cell and placed as in the interface;
- ``inter_params``: the matching parameters used, after the enlargements;
- ``highsym``: the high-symmetry points of each surface (``bot_unique``,
  ``bot_all``, ``top_unique``, ``top_all``) and the lateral shifts of the
  interface (``inter_unique``, ``inter_all``), which the PES step uses.

The work goes in this order:

1. inputs (``match_inputs``): the slabs (``read_workflow_slab``); the
   matching parameters: the keys of ``[interface.inter_params]``, then the
   defaults of the workflow (``INTER_PARAMS_DEFAULTS``: ``max_area`` 160.0,
   ``interface_distance`` 2.0, ``max_angle_tol`` 0.4), then those of the
   matching; with ``set_bm`` the strain weights are the bulk moduli of the
   two slabs; the ids of the interface: ``mid`` is ``<id1>_<id2>``, from the
   ``id`` of the two slabs in the settings, ``formula``
   and ``name`` join those of the settings, or are made from the slabs (e.g.
   ``Cu_Al`` and ``Cu111-Al111``);
2. the document of the system is created when missing, with the ids and an
   empty ``structure``; an existing document is kept, and must have the same
   ids;
3. the five entries of the step already in the document are emptied, so that
   nothing of an earlier interface is left among the new data;
4. matching (``generate_interface``): the slab whose formula and Miller
   indices come first alphabetically goes on top. When no match is found,
   ``max_area``, ``max_length_tol`` and ``max_area_ratio_tol`` are multiplied
   by 1.01, then by 1.02, and so on, the products accumulating, until a match
   is found or the factor reaches 1.5, which is an error; ``max_angle_tol``
   stays as given. Vacuum is set around the interface; the interface, the
   aligned slabs and the final parameters are written;
5. high-symmetry points: the matching is done again from the parameters of
   step 1, without vacuum, and ``get_hspts`` computes the points of the
   aligned slabs; each lateral shift gets every position of the cell
   equivalent to it (``interface_shifts``): a position equivalent to two
   shifts is an error, positions equivalent to none are listed in a warning;
   they are written;
6. ``MatchStep.analyse`` writes ``match/interface.extxyz`` and
   ``match/interface.json`` in the folder of the system, records the
   provenance of the five entries, saves the document and writes
   ``match/match.output`` (``match_output``): the slabs, the parameters
   requested and used, the cell of each slab, the supercell that the
   matching paired with the other slab and the strain that the interface
   gives it (a, b, gamma and area), the interface, the high-symmetry points
   and the calculations of the PES. Nothing is saved when a part fails. The
   step is done only when ``match.output`` carries the stamp of the entries
   saved (``outputs.written_by``). The message of the step gives the slab on
   top, the attempts, the parameters used and the strain of the two slabs;
   what the matching code prints goes to the log at debug level.

Where it runs: never in the orchestrator, on the login node
(``Step.manual_analysis``). The matching of two large slabs takes more CPU time
than a login node may give a process (10 minutes on some machines), and the
process would be killed. The orchestrator submits the step in a job of its own
on a compute node, with the jobscript of ``[execution.analysis]`` or else of
``[execution]`` and the walltime of ``[execution.match]``, and follows the job,
which runs ``analyse`` of this step (``cli/analysis_job.py``); the steps after
it wait for that job. The user may also run ``triboworkflow analyse match``
where there is enough CPU time, e.g. in an interactive job; that command takes
the lock of the run, so it runs with the orchestrator stopped or ended.

Notes
-----
To remove: port of TribChem's ``FT_StartInterfaceMatch`` (inputs and
document, ``highput/firetasks/run.py:985-1176``), ``FT_GenerateInterface``
(``highput/firetasks/slabs.py:347-443``) and ``FT_GetHighSymmetryPts``
(``slabs.py:485-502``, ``559-679``), chained as ``InterfaceWF.match_interface``
does (``highput/workflows/interface.py:34-123``), each Firework with its own
copy of the parameters. The database calls go through ``core/store/legacy.py``
with the arguments of the original calls. Deviations: DEV-01
(``max_angle_tol`` of the user at every attempt, instead of 0.4 forced),
DEV-33 (the recursion of ``FT_GenerateInterface`` works: its debug prints
raised ``UnboundLocalError`` at the first failed attempt, A73), DEV-34
(``best_match`` only ``'area'``, checked in the settings), DEV-35 (no
``comp_params`` in the document), DEV-36 (entries emptied before being
written again), DEV-63 (every position of the cell goes to its lateral
shift, ``interface_shifts``). Not ported: ``override`` and ``override_inter_db`` (the
provenance decides when the step runs again, the document is created only
when missing as by default in TribChem, A45); the ``is_done`` check on
``structure.init.interface`` alone (``MatchStep.done`` checks the five
entries and ``match.output``); the prints. ``decompose_structure`` is called as in TribChem and its
result is not used.
"""

import contextlib
import copy
import io
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from monty.json import jsanitize
from pymatgen.analysis.structure_matcher import StructureMatcher

import triboworkflow.vendored.highput as highput
from triboworkflow.core.store import Provenance, SystemWriter, is_done, read_system
from triboworkflow.core.store.atomic import write_json
from triboworkflow.core.store.legacy import LegacyStore
from triboworkflow.core.structures import write_structure
from triboworkflow.core.structures.inputs import load_workflow_slabs, structure_path
from triboworkflow.execution.layout import system_dir
from triboworkflow.execution.orchestrator import Step
from triboworkflow.vendored.highput.utils.errors import InterfaceMatchError
from triboworkflow.vendored.highput.utils.manipulate_struct import (ManipulateStruct,
                                                                     generate_interface_ids,
                                                                     recenter_aligned_slabs,
                                                                     slab_to_structure)
from triboworkflow.vendored.highput.utils.tasktools import get_miller_str, read_default_params
from triboworkflow.vendored.physics.base.solidstate import get_cell_info
from triboworkflow.vendored.physics.tribology.highsym import (assign_replicate_points,
                                                               get_interface_hs, get_slab_hs,
                                                               pbc_hs_points,
                                                               remove_equivalent_shifts)
from triboworkflow.vendored.physics.tribology.interface_matcher import (InterfaceMatcher,
                                                                         flip_slab)

from .outputs import analysis_stamp, header, place, staged, written_by

logger = logging.getLogger(__name__)

STEP = 'match'
# Defaults of the matching code: matching parameters ('inter_params') and
# start of the step ('StartInterfaceMatch': entries, vacuum, update options).
DEFAULTS = Path(highput.__file__).parent / 'firetasks' / 'defaults.json'
# Collection of the interface documents in the historic database calls.
# To remove: default of TribChem's command line (-ci,
# entrypoints/parsers/utils.py:673-674).
COLLECTION = 'PBE.interface_elements'
# Keys of the filter that selects the document of the interface.
FILTER_KEYS = ('mid', 'formula', 'name', 'miller', 'adsorbate')
# Two shifted interfaces are compared with the slabs this far apart, in angstrom, and with
# these tolerances: equivalent ones are the same lateral shift.
# To remove: the values of the original ``fix_hs_dicts``.
SHIFT_GAP = 4.5
SHIFT_TOLERANCES = {'ltol': 0.01, 'stol': 0.01, 'angle_tol': 0.01, 'primitive_cell': False,
                    'scale': False}
# Rule that gives each lateral shift its positions in the cell, kept in the provenance of the
# step: entries written under another rule are not current, and the step runs again.
HIGHSYM_POSITIONS = 'all_label_pairs'
# Decimals of the fractional coordinates that tell two positions of the cell apart.
POSITION_DECIMALS = 3
# Files of the step in the folder of the system.
OUTPUT_DIR = 'match'
INTERFACE_FILE = 'interface.extxyz'
INTERFACE_JSON = 'interface.json'
OUTPUT_FILE = 'match.output'


@dataclass
class InterfaceMatch:
    """A match of two slabs.

    Attributes
    ----------
    interface : pymatgen.core.structure.Structure
        The interface; with vacuum around it when asked.
    bot_slab, top_slab : pymatgen.core.surface.Slab
        The aligned slabs, placed as in the interface.
    matcher : InterfaceMatcher
        The matcher of the attempt that found the match.
    attempts : int
        Attempts made, the last one included.
    """

    interface: object
    bot_slab: object
    top_slab: object
    matcher: object
    attempts: int


@dataclass
class MatchInputs:
    """What the step reads from the settings.

    Attributes
    ----------
    slabs : list of WorkflowSlab
        The two slabs, in the order of ``[[interface.slabs]]``.
    files : list of pathlib.Path
        Their files.
    params : dict
        ``mid``, ``miller``, ``formula`` and ``name`` of the two slabs, as
        lists; ``formula`` and ``name`` are None when not given.
    inter_params : dict
        Complete matching parameters, with the strain weights.
    set_bm : bool
        Whether the strain weights are the bulk moduli.
    start : dict
        Defaults of the start of the step: ``inter_entry``, ``hs_entry``,
        ``vacuum``, ``update_op``, ``to_mongodb``, ...
    ids : dict
        ``mid``, ``formula``, ``name`` and ``miller`` of the interface.
    """

    slabs: list
    files: list
    params: dict
    inter_params: dict
    set_bm: bool
    start: dict
    ids: dict = field(default_factory=dict)

    def provenance(self):
        """Provenance of the entries of the step (``match_provenance``)."""
        return _provenance(self.params, self.inter_params, self.set_bm, self.start, self.files)


@dataclass
class MatchResult:
    """What ``run_match`` computed and wrote.

    Attributes
    ----------
    match : InterfaceMatch
        The match of the interface, written in ``structure.init``.
    inter_params : dict
        The matching parameters of that match, written in ``inter_params``.
    hs_match : InterfaceMatch
        The match from which the high-symmetry points were computed.
    hs : dict
        The high-symmetry points, written in ``highsym``.
    unassigned : list
        Positions of the cell equivalent to no lateral shift (``interface_shifts``).
    """

    match: InterfaceMatch
    inter_params: dict
    hs_match: InterfaceMatch
    hs: dict
    unassigned: list


# --- inputs ---------------------------------------------------------------------------

def start_defaults():
    """Defaults of the start of the step: entries, vacuum and update options.

    Returns
    -------
    dict
    """
    return read_default_params(str(DEFAULTS), 'StartInterfaceMatch', {})


def match_entries(start=None):
    """The five entries that the step writes.

    Parameters
    ----------
    start : dict, optional
        As ``start_defaults``, read when not given.

    Returns
    -------
    list of tuple of str
    """
    start = start_defaults() if start is None else start
    inter = tuple(start['inter_entry'])
    return [inter + ('interface',), inter + ('bot_slab',), inter + ('top_slab',),
            ('inter_params',), tuple(start['hs_entry'])]


def _ids_of(slabs, key):
    # The values of one id of the two slabs, or None when no slab gives it.
    values = [getattr(slab, key) for slab in slabs]
    return None if all(v is None for v in values) else values


def match_parameters(settings):
    """Parameters of the matching from the settings, without reading the slabs.

    Parameters
    ----------
    settings : triboworkflow.core.settings.Settings
        With an ``[interface]`` table.

    Returns
    -------
    params : dict
        ``mid`` (the ``id`` of the two slabs), ``miller``, ``formula`` and
        ``name`` of the two slabs.
    inter_params : dict
        Complete matching parameters, in the order of the defaults of the
        matching, with the strain weights.
    start : dict
        As ``start_defaults``.

    Raises
    ------
    InterfaceMatchError
        If ``formula`` or ``name`` is given without the other.

    Notes
    -----
    To remove: ``FT_StartInterfaceMatch.run_task`` checks the inputs with
    ``InterfaceMatchError.check_inputs`` (``run.py:991``), then fills
    ``inter_params`` with ``read_default_params`` (``run.py:1085-1087``) and
    sets the strain weights (``set_bulk_modulus``, ``run.py:1098-1150``). The
    bulk moduli are those of ``[[interface.slabs]]`` instead of the database
    (``bm_custom`` not ported). ``check_inputs`` refuses formula without
    name, and the reverse, although ``generate_interface_ids`` could make the
    name from the formula (A75); the settings check it earlier, with the
    names of the fields.
    """
    interface = settings.interface
    params = {'mid': [slab.id for slab in interface.slabs],
              'miller': [list(slab.miller) for slab in interface.slabs],
              'formula': _ids_of(interface.slabs, 'formula'),
              'name': _ids_of(interface.slabs, 'name')}
    InterfaceMatchError.check_inputs(params)
    inter_params = read_default_params(str(DEFAULTS), 'inter_params',
                                       interface.inter_params.requested())
    if interface.set_bm:
        inter_params['strain_weight_1'] = interface.slabs[0].bulk_modulus
        inter_params['strain_weight_2'] = interface.slabs[1].bulk_modulus
    return params, inter_params, start_defaults()


def slab_files(settings):
    """Paths of the two slab files."""
    return [structure_path(settings, slab.file, f'interface.slabs[{i}].file')
            for i, slab in enumerate(settings.interface.slabs)]


def _provenance(params, inter_params, set_bm, start, files):
    return Provenance.build(STEP, parameters={
        'mid': params['mid'], 'miller': params['miller'], 'formula': params['formula'],
        'name': params['name'], 'inter_params': inter_params, 'set_bm': set_bm,
        'vacuum': start['vacuum'], 'highsym_positions': HIGHSYM_POSITIONS},
        files={f'slab_{i + 1}': path for i, path in enumerate(files)})


def match_provenance(settings):
    """Provenance that the entries of the step have when computed now.

    The same for the five entries: the ids and the miller indices of the two
    slabs, the complete matching parameters, ``set_bm``, the vacuum, the rule
    that gives the lateral shifts their positions (``HIGHSYM_POSITIONS``) and
    the content of the two slab files.

    Parameters
    ----------
    settings : triboworkflow.core.settings.Settings

    Returns
    -------
    Provenance
    """
    params, inter_params, start = match_parameters(settings)
    return _provenance(params, inter_params, settings.interface.set_bm, start,
                       slab_files(settings))


def match_inputs(settings):
    """Everything the step reads from the settings.

    Parameters
    ----------
    settings : triboworkflow.core.settings.Settings
        With an ``[interface]`` table.

    Returns
    -------
    MatchInputs

    Raises
    ------
    InterfaceMatchError
        As ``match_parameters``.
    StructureError
        If a slab cannot be read or used by the workflow.

    Notes
    -----
    To remove: ``FT_StartInterfaceMatch.query_structure``
    (``run.py:1014-1096``) without the database and without ``comp_params``
    (DEV-35). The ids are made by ``generate_interface_ids`` from the slabs
    in the order of the settings, as TribChem's slab 1 and slab 2.
    """
    params, inter_params, start = match_parameters(settings)
    slabs = load_workflow_slabs(settings)
    mid, formula, name, miller = generate_interface_ids(params, [s.slab for s in slabs])
    return MatchInputs(slabs=slabs, files=slab_files(settings), params=params,
                       inter_params=inter_params, set_bm=settings.interface.set_bm,
                       start=start,
                       ids={'mid': mid, 'formula': formula, 'name': name, 'miller': miller})


# --- matching ---------------------------------------------------------------------------

def generate_interface(slabs, inter_params, vacuum=None, factor=1, delta_f=0.01, attempt=1):
    """Match two slabs, enlarging the tolerances until a match is found.

    Parameters
    ----------
    slabs : list of pymatgen.core.surface.Slab
        The two slabs, as ``slab_1`` and ``slab_2`` of the matcher.
    inter_params : dict
        Complete matching parameters. Changed in place: at the end they hold
        the values of the attempt that found the match.
    vacuum : float, optional
        Vacuum around the interface, in angstrom; none is set when not given.
    factor : float, optional
        Factor that multiplies ``max_area``, ``max_length_tol`` and
        ``max_area_ratio_tol`` at this attempt.
    delta_f : float, optional
        Increase of the factor at each new attempt.
    attempt : int, optional
        Number of this attempt.

    Returns
    -------
    InterfaceMatch

    Raises
    ------
    InterfaceMatchError
        When the factor reaches 1.5 without a match.

    Notes
    -----
    To remove: port of ``FT_GenerateInterface.generate_interface``
    (``slabs.py:360-411``, with ``vacuum``) and of the effective
    ``FT_GetHighSymmetryPts.generate_interface`` (``slabs.py:559-597``,
    without), apart from ``max_angle_tol``, which is neither enlarged nor
    forced to 0.4 (DEV-01), and the prints, which made the recursion of
    ``FT_GenerateInterface`` fail (A73, DEV-33). The save of
    ``FT_GenerateInterface`` (``slabs.py:410``) is done by ``write_interface``
    after the return.
    """
    # Raise an error if the matching has not converged after the recursions.
    if factor >= 1.5:
        raise InterfaceMatchError('Error in generating the interface. '
                                  'Matching not converged')

    # Enlarge the tolerances; the factors of the attempts accumulate.
    inter_params['max_area'] *= factor
    inter_params['max_length_tol'] *= factor
    inter_params['max_area_ratio_tol'] *= factor

    # Try to generate the interface.
    matcher = InterfaceMatcher(slab_1=slabs[0], slab_2=slabs[1], **inter_params)
    top_aligned, bot_aligned = matcher.get_centered_slabs()
    interface = matcher.get_interface()
    interface = slab_to_structure(interface)

    # Add the vacuum.
    if vacuum is not None and interface is not None:
        manipulate = ManipulateStruct(structure=interface)
        interface = manipulate.make_vacuum_around(vacuum=vacuum)
        manipulate.decompose_structure()

    # Try again with larger tolerances.
    if any([t is None for t in [bot_aligned, top_aligned, interface]]):
        return generate_interface(slabs, inter_params, vacuum, factor + delta_f, delta_f,
                                  attempt + 1)
    return InterfaceMatch(interface, bot_aligned, top_aligned, matcher, attempt)


def get_hspts(bot_slab, top_slab):
    """High-symmetry points of the two facing surfaces and lateral shifts of the interface.

    Parameters
    ----------
    bot_slab, top_slab : pymatgen.core.surface.Slab
        The aligned slabs of a match.

    Returns
    -------
    hs : dict
        ``bot_unique``, ``bot_all``, ``top_unique``, ``top_all``: the points
        of each surface; ``inter_unique``, ``inter_all``: the shifts of the
        top slab, as JSON data.
    unassigned : list
        Positions of the cell without a shift (``interface_shifts``).

    Notes
    -----
    To remove: ``FT_GetHighSymmetryPts.get_hspts`` (``slabs.py:600-679``)
    without the prints and with the positions of ``interface_shifts``
    (DEV-63).
    """
    # The top slab is mirrored to find the points of its surface at the interface.
    flipped_top = flip_slab(top_slab)
    top_hsp_unique, top_hsp_all = get_slab_hs(flipped_top)
    bottom_hsp_unique, bottom_hsp_all = get_slab_hs(bot_slab)

    cell = bot_slab.lattice.matrix
    hsp_unique = get_interface_hs(bottom_hsp_unique, top_hsp_unique, cell)
    hsp_all = get_interface_hs(bottom_hsp_all, top_hsp_all, cell)
    c_hsp_u, c_hsp_a, unassigned = interface_shifts(hsp_unique, hsp_all, top_slab, bot_slab)

    b_hsp_u = pbc_hs_points(bottom_hsp_unique, cell)
    b_hsp_a = pbc_hs_points(bottom_hsp_all, cell)
    t_hsp_u = pbc_hs_points(top_hsp_unique, cell)
    t_hsp_a = pbc_hs_points(top_hsp_all, cell)

    hs = {
        'bot_unique': b_hsp_u,
        'bot_all': b_hsp_a,
        'top_unique': t_hsp_u,
        'top_all': t_hsp_a,
        'inter_unique': jsanitize(c_hsp_u),
        'inter_all': jsanitize(c_hsp_a)}
    return hs, unassigned


def interface_shifts(hsp_unique, hsp_all, top_slab, bot_slab):
    """Lateral shifts of the interface, each with every position of the cell equivalent to it.

    The pairs of surface sites that give equivalent interfaces are one shift:
    only one of them stays among the unique ones. Some positions of the cell
    may be held by the dropped pairs only: they are added to those of the
    pairs that stay. Every position is then compared with the shifts that
    stay, and takes the label of the one it is equivalent to. The PES is
    interpolated on all of them.

    Parameters
    ----------
    hsp_unique, hsp_all : dict
        Of each pair of sites, the first position and every position of the
        shift, ``{label: [[x, y], ...]}`` (``get_interface_hs``).
    top_slab, bot_slab : pymatgen.core.surface.Slab
        The aligned slabs of a match.

    Returns
    -------
    inter_unique : dict
        The pairs of ``hsp_unique`` that stay.
    inter_all : dict
        For each of them, the positions of the cell equivalent to it.
    unassigned : list
        Positions ``[x, y]``, in angstrom, equivalent to no shift of
        ``inter_unique``: the PES has no energy there.

    Raises
    ------
    InterfaceMatchError
        If a position is equivalent to two shifts of ``inter_unique``: its
        energy would be ambiguous.

    Notes
    -----
    To remove: the original ``fix_hs_dicts`` gives ``assign_replicate_points``
    the list of positions without the dropped labels, so that the positions
    found only under those labels are lost and the PES is interpolated on an
    incomplete set (DEV-63). Its two functions are called here, with its
    tolerances; the second one also receives one point of each lost position,
    so that without losses its result is that of the original.
    """
    cell = bot_slab.lattice.matrix
    points = [list(point) for shifts in hsp_all.values() for point in shifts]
    # The first x, y of each position of the cell.
    first = {}
    for key, point in zip(cell_positions(points, cell), points):
        first.setdefault(key, point)

    top, bot = recenter_aligned_slabs(top_slab, bot_slab, d=SHIFT_GAP)
    matcher = StructureMatcher(**SHIFT_TOLERANCES)
    inter_unique, kept = remove_equivalent_shifts(
        hs_u=dict(hsp_unique), hs_a=dict(hsp_all), top_slab=top, bot_slab=bot,
        structure_matcher=matcher)
    held = {key for shifts in kept.values() for key in cell_positions(shifts, cell)}
    lost = [point for key, point in first.items() if key not in held]
    if lost:
        kept = {**kept, 'lost': lost}
    inter_all = assign_replicate_points(
        hs_u=inter_unique, hs_a=kept, top_slab=top, bot_slab=bot, structure_matcher=matcher)

    labels_of = {key: [] for key in first}
    for label, shifts in inter_all.items():
        for key in set(cell_positions(shifts, cell)):
            labels_of[key].append(label)
    for key, labels in labels_of.items():
        if len(labels) > 1:
            raise InterfaceMatchError(
                f'the position {_position(first[key])} of the cell is equivalent to the shifts '
                f'{", ".join(labels)}: its energy in the PES would be ambiguous')
    unassigned = [first[key] for key, labels in labels_of.items() if not labels]
    return inter_unique, inter_all, unassigned


def cell_positions(points, cell):
    """The position in the cell of each point ``[x, y]``: equal keys are one position.

    Parameters
    ----------
    points : sequence of [x, y]
        In angstrom.
    cell : array-like
        Lattice matrix; its vectors a and b are in the plane x, y.

    Returns
    -------
    list of tuple
        The fractional coordinates of each point in [0, 1), rounded to
        ``POSITION_DECIMALS``, so that periodic images and points that differ
        by numerical noise have the same key.
    """
    fractional = np.asarray(points, dtype=float)[:, :2] @ np.linalg.inv(
        np.asarray(cell, dtype=float)[:2, :2])
    wrapped = np.round(fractional, POSITION_DECIMALS) % 1.0
    return [tuple(row) for row in (np.round(wrapped, POSITION_DECIMALS) % 1.0).tolist()]


def _position(xy):
    return f'({xy[0]:.3f}, {xy[1]:.3f})'


# --- document ---------------------------------------------------------------------------

def set_filter(params, keys=FILTER_KEYS):
    """Filter of the document: the ids among ``keys`` that are not None.

    Notes
    -----
    To remove: ``FireTaskTribChem.set_filter`` (``core.py:136-161``).
    """
    return {k: copy.deepcopy(params[k]) for k in keys if params.get(k) is not None}


def set_interface_document(store, ids):
    """Create the document of the interface when missing.

    Parameters
    ----------
    store : LegacyStore
    ids : dict
        ``mid``, ``formula``, ``name`` and ``miller`` of the interface.

    Raises
    ------
    StoreError
        If the system has a document with other ids.

    Notes
    -----
    To remove: ``FT_StartInterfaceMatch.set_interface_document``
    (``run.py:1152-1176``) without ``comp_params`` (DEV-35) and without
    ``override_inter_db`` (A45).
    """
    fltr = set_filter(ids)
    field_, _ = store.query_db(COLLECTION, fltr=fltr)
    if field_ is None:
        inter_slab = {
            'mid': ids['mid'],
            'formula': ids['formula'],
            'miller': ids['miller'],
            'structure': {},
        }
        if ids['name'] is not None:
            inter_slab.update({'name': ids['name']})
        store.insert_db(inter_slab, COLLECTION)


def clear_entries(document, entries):
    """Empty the entries that exist, so that a new write leaves nothing of the old one.

    Parameters
    ----------
    document : SystemDocument
    entries : list of tuple of str

    Notes
    -----
    To remove: DEV-36, and DEV-40 for the entries of the PES steps. The
    historic writes merge the new data into the old ones key by key; the
    points of ``highsym`` and of the PES are keyed by their labels, which
    change with the interface.
    """
    for entry in entries:
        if document.get(entry) is not None:
            document.replace(entry, {})


def write_interface(store, ids, match, inter_params, start):
    """Write the interface, its aligned slabs and the matching parameters.

    Notes
    -----
    To remove: ``FT_GenerateInterface.update_db`` (``slabs.py:413-443``).
    """
    fltr = set_filter(ids)
    data = {
        'interface': match.interface.as_dict(),
        'bot_slab': match.bot_slab.as_dict(),
        'top_slab': match.top_slab.as_dict()
    }
    for d, entry in zip([data, inter_params], [start['inter_entry'], 'inter_params']):
        store.update_db(d, COLLECTION, entry=entry, fltr=fltr, update_op=start['update_op'],
                        to_mongodb=start['to_mongodb'])


def write_highsym(store, ids, hs, start):
    """Write the high-symmetry points.

    Notes
    -----
    To remove: ``FT_GetHighSymmetryPts.run_task`` (``slabs.py:498-500``),
    with the defaults of ``FireTaskTribChem.update_db`` (``core.py:274-276``).
    """
    store.update_db(hs, COLLECTION, entry=start['hs_entry'], fltr=set_filter(ids))


def run_match(inputs, store):
    """Match the slabs and write the entries of the step, without their provenance.

    Parameters
    ----------
    inputs : MatchInputs
    store : LegacyStore
        On the document of the system, which is changed and not saved.

    Returns
    -------
    MatchResult

    Raises
    ------
    InterfaceMatchError
        If the matching does not converge.
    StoreError
        If the document of the system has other ids.
    """
    set_interface_document(store, inputs.ids)
    clear_entries(store.document, match_entries(inputs.start))

    # The interface: each part starts from its own copy of the parameters.
    slabs = [workflow_slab.slab for workflow_slab in inputs.slabs]
    inter_params = copy.deepcopy(inputs.inter_params)
    match = generate_interface(copy.deepcopy(slabs), inter_params,
                               vacuum=inputs.start['vacuum'])
    write_interface(store, inputs.ids, match, inter_params, inputs.start)

    # The high-symmetry points, from the same matching without vacuum.
    hs_match = generate_interface(copy.deepcopy(slabs), copy.deepcopy(inputs.inter_params))
    hs, unassigned = get_hspts(hs_match.bot_slab, hs_match.top_slab)
    write_highsym(store, inputs.ids, hs, inputs.start)
    return MatchResult(match, inter_params, hs_match, hs, unassigned)


# --- message ------------------------------------------------------------------------------

def _label(slab):
    return f'{slab.composition.reduced_formula}({get_miller_str(slab.miller_index)})'


def top_index(matcher, slabs):
    """Index in ``slabs`` of the slab that the matcher put on top."""
    top = matcher.top_slab
    same = (top.composition.reduced_formula == slabs[0].composition.reduced_formula
            and list(top.miller_index) == list(slabs[0].miller_index))
    return 0 if same else 1


def cell_parameters(lattice):
    """a and b in angstrom, gamma in degrees and area in angstrom^2 of the plane of a lattice.

    Parameters
    ----------
    lattice : pymatgen.core.lattice.Lattice
        Of a slab or an interface: a and b in the plane of the surface.

    Returns
    -------
    tuple of float
        ``(a, b, gamma, area)``.
    """
    area, _ = get_cell_info(lattice.matrix)
    return float(lattice.a), float(lattice.b), float(lattice.gamma), float(area)


def match_cells(match):
    """Cell, matched supercell and strain of the two slabs of a match, the top one first.

    Parameters
    ----------
    match : InterfaceMatch

    Returns
    -------
    slabs : list of dict
        For the top and the bottom slab: ``position`` (``top``, ``bottom``);
        ``cell`` and ``supercell``, each as ``cell_parameters``; ``cells``,
        the cells of the slab in its supercell; ``atoms_cell`` and ``atoms``,
        of the cell and of the supercell; ``weight``, its strain weight;
        ``strain``, ``{'a', 'b', 'gamma', 'area'}``: a, b and the area in %,
        gamma in degrees.
    aligned : bool
        Whether the two slabs had the same cell already: then the supercell
        of each slab is its cell and the strain is zero.

    Notes
    -----
    The supercell of a slab is the one that the matching paired with the
    other slab, before the strain. The strain of a, b and gamma is that of
    ``InterfaceMatcher.get_strain``: the cell of the interface (the average
    of the two supercells, weighted by the strain weights) against the
    supercell; the area is compared in the same way, in %.
    """
    matcher = match.matcher
    strain = matcher.get_strain()
    interface = cell_parameters(matcher.interface.lattice)
    # Slabs with the same cell: the matching code gives a strain of a and b only, both zero.
    aligned = not isinstance(strain['top'], dict)
    slabs = []
    for key, position, cell_slab, slab, weight in (
            ('top', 'top', matcher.top_slab, match.top_slab, matcher.top_weight),
            ('bot', 'bottom', matcher.bot_slab, match.bot_slab, matcher.bot_weight)):
        cell = cell_parameters(cell_slab.lattice)
        if aligned:
            supercell = cell
            values = {'a': 0.0, 'b': 0.0, 'gamma': 0.0}
        else:
            supercell = cell_parameters(getattr(matcher, f'unstrained_{key}_lattice'))
            values = dict(strain[key])
        values['area'] = 100 * (interface[3] - supercell[3]) / supercell[3]
        slabs.append({'position': position, 'cell': cell, 'supercell': supercell,
                      'cells': int(round(supercell[3] / cell[3])), 'atoms_cell': len(cell_slab),
                      'atoms': len(slab), 'weight': weight, 'strain': values})
    return slabs, aligned


def _strain(values):
    return (f'a {values["a"]:+.3f} %, b {values["b"]:+.3f} %, gamma {values["gamma"]:+.3f} deg, '
            f'area {values["area"]:+.3f} %')


def _positions(result):
    # The positions of the cell that the lateral shifts hold (inter_all).
    cell = result.hs_match.bot_slab.lattice.matrix
    return {key for shifts in result.hs['inter_all'].values()
            for key in cell_positions(shifts, cell)}


def output_path(sdir):
    """Text file of the step: ``match/match.output`` in the folder of the system."""
    return Path(sdir) / OUTPUT_DIR / OUTPUT_FILE


def _number(value):
    # Parameters as the user writes them: integers without decimals, the others to 6 digits.
    return f'{value:.6g}' if isinstance(value, float) else str(value)


def match_output(system, inputs, result, now=None, stamp=None):
    """Text of ``match.output``: slabs, parameters, cells, strain, interface and points.

    Parameters
    ----------
    system : str
    inputs : MatchInputs
    result : MatchResult
    now : datetime.datetime or None, optional
        Time written in the header; the current local time by default.
    stamp : str or None, optional
        ``outputs.analysis_stamp`` of the entries saved.

    Returns
    -------
    str
        Lines starting with ``#`` describe the parameters, the units and the
        columns; the others are the tables of the cells and of the strain.
    """
    slabs = [workflow_slab.slab for workflow_slab in inputs.slabs]
    top = top_index(result.match.matcher, slabs)
    order = (top, 1 - top)
    cells, aligned = match_cells(result.match)
    requested, used = inputs.inter_params, result.inter_params
    attempts = result.match.attempts
    interface = result.match.interface
    elements = ', '.join(f'{element} {int(amount)}' for element, amount
                         in interface.composition.get_el_amt_dict().items())

    lines = header('Match of the interface', system, STEP, now, stamp) + [
        '#', '# Slabs: the one whose formula and Miller indices come first alphabetically is on top']
    for index, values in zip(order, cells):
        lines.append(f'#   {values["position"]:<7} slab {index + 1}, id {inputs.params["mid"][index]}, '
                     f'{_label(slabs[index])}, {values["atoms_cell"]} atoms, strain weight '
                     f'{_number(values["weight"])}, file {inputs.files[index]}')
    lines += ['#', f'# Matching parameters, requested and used: match found at attempt {attempts}' + (
        '' if attempts == 1 else
        '; max_area, max_length_tol and max_area_ratio_tol multiplied by 1.01 at attempt 2, by '
        '1.02 at attempt 3 and so on, the factors accumulating')
        + '; max_angle_tol never enlarged',
        f'#   {"parameter":<20} {"requested":>14} {"used":>14}']
    for key in requested:
        lines.append(f'#   {key:<20} {_number(requested[key]):>14} {_number(used[key]):>14}')

    lines += ['#', '# Cells: a and b in angstrom, gamma in degrees, area in angstrom^2. The supercell of a',
              '# slab is the one that the matching paired with the other slab, before the strain; the',
              '# interface has their average cell, weighted by the strain weights.']
    if aligned:
        lines.append('# The two slabs have the same cell: no supercell and no strain.')
    lines.append(f'# {"cell":<17} {"a":>11} {"b":>11} {"gamma":>11} {"area":>12} '
                 f'{"cells":>6} {"atoms":>6}')
    for values in cells:
        for name, key, count, atoms in (('cell', 'cell', 1, 'atoms_cell'),
                                        ('supercell', 'supercell', values['cells'], 'atoms')):
            a, b, gamma, area = values[key]
            lines.append(f'  {values["position"] + "_" + name:<17} {a:>11.6f} {b:>11.6f} '
                         f'{gamma:>11.6f} {area:>12.6f} {count:>6d} {values[atoms]:>6d}')
    a, b, gamma, area = cell_parameters(result.match.matcher.interface.lattice)
    lines += [f'  {"interface":<17} {a:>11.6f} {b:>11.6f} {gamma:>11.6f} {area:>12.6f} '
              f'{"":>6} {len(interface):>6d}',
              '#', '# Strain of each slab in the interface: (interface - supercell) / supercell, in %',
              '# for a, b and the area; interface - supercell, in degrees, for gamma.',
              f'# {"slab":<17} {"a_%":>11} {"b_%":>11} {"gamma_deg":>11} {"area_%":>12}']
    for values in cells:
        s = values['strain']
        lines.append(f'  {values["position"]:<17} {s["a"]:>+11.4f} {s["b"]:>+11.4f} '
                     f'{s["gamma"]:>+11.4f} {s["area"]:>+12.4f}')

    positions = _positions(result)
    lines += ['#', f'# Interface: {len(interface)} atoms ({elements}); vacuum around it '
                   f'{_number(inputs.start["vacuum"])} angstrom, cell c {interface.lattice.c:.6f} '
                   f'angstrom; distance between the slabs {_number(used["interface_distance"])} '
                   f'angstrom',
              f'# High-symmetry points: {len(result.hs["bot_unique"])} sites on the surface of the '
              f'bottom slab, {len(result.hs["top_unique"])} on that of the top slab; '
              f'{len(result.hs["inter_unique"])} lateral shifts of the top slab (inter_unique) at '
              f'{len(positions)} positions of the cell (inter_all)']
    if result.unassigned:
        lines.append(f'# Positions of the cell equivalent to no lateral shift, without an energy in '
                     f'the PES (x, y in angstrom): '
                     f'{", ".join(_position(xy) for xy in result.unassigned)}')
    else:
        lines.append('# Every position of the cell is equivalent to a lateral shift.')
    lines.append(f'# Calculations of pw.x: {len(result.hs["inter_unique"])} in pes and as many in '
                 f'pes_scf, one per lateral shift.')
    return '\n'.join(lines) + '\n'


def describe(inputs, result):
    """Lines of the message of the step: slabs, attempts, parameters, strain, points.

    Parameters
    ----------
    inputs : MatchInputs
    result : MatchResult

    Returns
    -------
    list of str
    """
    slabs = [workflow_slab.slab for workflow_slab in inputs.slabs]
    top = top_index(result.match.matcher, slabs)
    bot = 1 - top
    p = result.inter_params
    attempts = result.match.attempts
    lines = [
        f'interface {inputs.ids["mid"]}: {_label(slabs[top])} (slab {top + 1}, '
        f'{inputs.params["mid"][top]}) on top of {_label(slabs[bot])} (slab {bot + 1}, '
        f'{inputs.params["mid"][bot]})',
        f'match found at attempt {attempts}' + (
            '' if attempts == 1 else
            '; max_area, max_length_tol and max_area_ratio_tol enlarged at each attempt'),
        f'parameters used: max_area = {p["max_area"]:.6g} angstrom^2, '
        f'max_length_tol = {p["max_length_tol"]:.6g}, '
        f'max_area_ratio_tol = {p["max_area_ratio_tol"]:.6g}, '
        f'max_angle_tol = {p["max_angle_tol"]:.6g} (never enlarged), '
        f'interface_distance = {p["interface_distance"]}, '
        f'strain weights = {p["strain_weight_1"]}, {p["strain_weight_2"]} '
        f'(slab 1, slab 2)',
    ]
    cells, _ = match_cells(result.match)
    lines.append(f'strain of the top slab: {_strain(cells[0]["strain"])}; of the bottom slab: '
                 f'{_strain(cells[1]["strain"])}; interface of {len(result.match.interface)} '
                 f'atoms')
    lines.append(f'high-symmetry points: {len(result.hs["inter_unique"])} lateral shifts '
                 f'(inter_unique), at {len(_positions(result))} positions of the cell (inter_all)')
    return lines


# --- step ---------------------------------------------------------------------------------

def _load_run(run_dir):
    # Imported here: the command line imports the registry of the steps.
    from triboworkflow.cli.run import load_run

    return load_run(run_dir)


def slab_changes(workflow_slab):
    """What the workflow changed in a slab read from a file, one sentence each.

    Parameters
    ----------
    workflow_slab : triboworkflow.core.structures.WorkflowSlab

    Returns
    -------
    list of str
        The exchange of the vectors a and b of a left-handed cell, the
        rotation to the frame of the workflow and the data dropped; empty
        when nothing changed.
    """
    changed = []
    if workflow_slab.swapped:
        changed.append('vectors a and b exchanged (left-handed cell)')
    if workflow_slab.rotated:
        changed.append('rotated to the frame of the workflow')
    if workflow_slab.dropped:
        changed.append(f'{", ".join(workflow_slab.dropped)} dropped')
    return changed


class MatchStep(Step):
    """Step ``match``: interface and high-symmetry points, no calculation.

    Never analysed by the orchestrator (``manual_analysis``), but in a job of
    its own or by hand: the matching of large slabs passes the CPU time of a
    login node.
    """

    name = STEP
    manual_analysis = True

    def done(self, run_dir, system):
        """Whether the five entries are done (``entries_done``) and ``match.output`` was
        written by the matching saved (``outputs.written_by``)."""
        return self.entries_done(run_dir, system) and \
            written_by(*self.exports(run_dir, system))

    def entries_done(self, run_dir, system):
        """Whether the five entries are written and current (``match_provenance``), whatever
        ``match.output``."""
        sdir = system_dir(run_dir, system)
        document = read_system(sdir)
        expected = match_provenance(_load_run(run_dir))
        return all(is_done(document, entry, expected, sdir) for entry in match_entries())

    def exports(self, run_dir, system):
        """Files of the matching saved and the stamp each carries: ``(paths, stamp)``."""
        sdir = system_dir(run_dir, system)
        provenance = read_system(sdir).provenance(match_entries()[0])
        return [output_path(sdir)], analysis_stamp(provenance)

    def analyse(self, run_dir, system, calculations):
        """Match the slabs, write the files and the entries with their provenance."""
        inputs = match_inputs(_load_run(run_dir))
        if inputs.ids['mid'] != system:
            raise ValueError(f'system {system!r}: the slabs of the settings make the interface '
                             f'{inputs.ids["mid"]!r}')
        for i, workflow_slab in enumerate(inputs.slabs):
            changed = slab_changes(workflow_slab)
            if changed:
                logger.warning('%s: slab %d (%s): %s', system, i + 1, inputs.files[i],
                               '; '.join(changed))
        sdir = system_dir(run_dir, system)
        with SystemWriter(sdir) as writer:
            # The matching code prints its progress: kept in the log, at debug level.
            printed = io.StringIO()
            try:
                with contextlib.redirect_stdout(printed):
                    result = run_match(inputs, LegacyStore(sdir, writer.document, COLLECTION))
            finally:
                if printed.getvalue():
                    logger.debug('%s: output of the matching code:\n%s', system,
                                 printed.getvalue())
            out = sdir / OUTPUT_DIR
            out.mkdir(exist_ok=True)
            write_structure(result.match.interface, out / INTERFACE_FILE)
            write_json(out / INTERFACE_JSON, result.match.interface.as_dict())
            provenance = inputs.provenance()
            for entry in match_entries(inputs.start):
                writer.document.set_provenance(entry, provenance)
            output = output_path(sdir)
            with staged([output]) as partials:
                partials[output].write_text(
                    match_output(system, inputs, result, stamp=analysis_stamp(provenance)),
                    encoding='utf-8')
                writer.save()
                place(partials)
        for line in describe(inputs, result):
            logger.info('%s: %s', system, line)
        if result.unassigned:
            logger.warning('%s: %d positions of the cell are equivalent to no lateral shift, so '
                           'the PES has no energy there (x, y in angstrom): %s', system,
                           len(result.unassigned),
                           ', '.join(_position(xy) for xy in result.unassigned))
        logger.info('%s: interface written in %s and %s; cells, strain and points in %s', system,
                    Path(OUTPUT_DIR) / INTERFACE_FILE, Path(OUTPUT_DIR) / INTERFACE_JSON,
                    Path(OUTPUT_DIR) / OUTPUT_FILE)
