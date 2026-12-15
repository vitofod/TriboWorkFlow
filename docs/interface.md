# Interface workflow: steps `match`, `pes`, `pes_scf`, `plotpes`, `plotpes_scf`, `shear`, `adhesion`, `ppes` and `charge`

The interface workflow starts from two slabs, given in `[interface]` of the
settings ([configuration.md](configuration.md)). Its first step, `match`,
runs no calculation: it builds the interface cell of the two slabs and the
high-symmetry points of the two facing surfaces, which the next steps use.
The steps `pes` and `pes_scf` compute the potential energy surface of the
interface from those points, relaxed along z and static; `plotpes` and
`plotpes_scf` interpolate the one and the other over the whole plane;
`shear` computes the shear strength of the interface from the interpolation of
the relaxed PES; `adhesion` computes the adhesion energy of the interface at
the site of lowest and at the site of highest energy of one of the two
surfaces; `ppes` computes the energy of the interface that `adhesion` relaxed
as its two slabs move apart or closer along z; `charge` computes the charge
density of that interface and of its two slabs, and the charge displacement
they give. In this version all nine steps are available:

```bash
triboworkflow analyse match
triboworkflow prepare pes_scf
```

`match`, `plotpes`, `plotpes_scf` and `shear` run no calculation, and are
never analysed by the orchestrator: in a job of their own or by hand (*Where
it runs* of `match`, *Where they run*, *Step `shear`*).

**Files of an analysis.** Besides their entries in `system.json`, the steps
`plotpes`, `plotpes_scf`, `shear`, `adhesion`, `ppes` and `charge` write
files in the folder of the step (figures, tables, the cube file of
`charge`; each step lists them below). Each file carries the stamp of the
analysis that wrote it, `triboworkflow analysis sha256:…`, a digest of the
provenance saved with the entries: in a header line of a text file, in the
metadata of a PNG (`Comment`) and of a PDF (`Subject`), in the comment line
of a cube file. The files are written under temporary names, `system.json`
is saved, and only then are they renamed. A step is done only when each of
its files is there with the stamp of the provenance saved: after an
interruption between the save and the renaming, or with a file left by
another analysis (other settings, other results, a file copied by hand),
the step is not done and is analysed again.

**Magnetization.** A spin-polarized calculation may converge to one of
several magnetic states (the moments of one slab reversed, a different order
near the contact), with different energies; the analyses subtract energies
that must describe one state. The workflow does not choose the state, which
is a choice of physics (`starting_magnetization`, the moments of the atoms,
the mixing): it compares the total and the absolute magnetization of the
calculations an analysis combines (`output.total_magnetization` and
`output.absolute_magnetization` of the records, [qe_results.md](qe_results.md))
and warns when they disagree. The results are written as computed.

| Step | Compared |
|---|---|
| `pes`, `pes_scf` | the points among themselves: the smallest and the largest \|total\| and absolute magnetization |
| `adhesion` | the two interfaces among themselves; each interface against its two slabs: its absolute magnetization against the sum of theirs, its \|total\| against the sum of their \|total\| (slabs magnetized in the same direction) |
| `charge` | the interface against its two slabs, as in `adhesion` |
| `ppes` | nothing: the magnetization changes with the distance between the slabs; the table of the step lists it |

The sign of the total magnetization is ignored (reversing every moment gives
the same energy without spin-orbit coupling). Two values disagree when they
differ by more than 10 % of the larger one and by more than 0.5 Bohr
magnetons per cell. The warning follows the message of the step; `adhesion`,
`ppes` and `charge` also list the magnetization of each calculation in their
table, with the disagreements. For example, on a Fe(110)/Ni(111) interface:

```text
<system>/adhesion: the magnetizations of the calculations combined disagree (|total| magnetization from 39.74 (interface_max) to 73.95 (interface_min); |total| magnetization of interface_max 39.74, of the slabs 11.49 + 65.08 = 76.57; absolute magnetization of interface_max 70.59, of the slabs 12.96 + 67.78 = 80.74, in Bohr magnetons per cell): their energies may describe different magnetic states. The results are written as computed; read the total and absolute magnetization of the outputs before using them
```

Calculations without spin polarization, and records written before the
magnetizations were read, have none and are not compared.
`tests/hpc/interface_check.py report` compares also the interfaces of one
geometry in different steps ([run_report.md](run_report.md)).

## Step `match`

### What the step does

1. **Inputs.** The two slab files are read as the workflow uses them
   ([structures.md](structures.md)); a slab rotated to the frame of the
   workflow, or with data dropped, is reported with a warning. The matching
   parameters are the keys of `[interface.inter_params]`, then the defaults
   (`max_area` 160.0, `interface_distance` 2.0, `max_angle_tol` 0.4, then the
   defaults of the matching code); with `set_bm = true` the strain weights are the bulk moduli of the
   two slabs. The ids of the interface are `<id1>_<id2>` (from the `id` of
   the two slabs; the key `mid` of the document), `formula1_formula2`
   and `name1_name2`, or, without formula and name, made from the slabs
   (`Cu_Al`, `Cu111-Al111`).
2. **Document.** The document of the system (`systems/<id1>_<id2>/system.json`,
   [store.md](store.md)) is created when missing, with `mid`, `formula`,
   `miller`, an empty `structure` and `name`. An existing document is kept: it
   must have the same ids, otherwise the step stops with an error naming the
   field that differs.
3. **Matching.** The slab whose formula and Miller indices come first in
   alphabetical order goes on top (Al(111) on Cu(111)); with the same formula
   and indices, slab 1 goes on top. The supercells of the two slabs are
   matched with the algorithm of Zur and McGill, and both are strained to the
   common cell, the average of the two cells weighted by the strain weights
   (with the bulk moduli, the stiffer slab is strained less). When no match is
   found, `max_area`,
   `max_length_tol` and `max_area_ratio_tol` are multiplied by 1.01, then by
   1.02, and so on (the products accumulate), until a match is found; when
   the factor reaches 1.5 the step stops with `Error in generating the
   interface. Matching not converged`. `max_angle_tol` is used unchanged at
   every attempt. 15 Å of vacuum are set around the interface.
4. **High-symmetry points.** The matching is done again from the parameters
   of step 1, without vacuum, and the high-symmetry points of the top surface
   of the bottom slab and of the bottom surface of the top slab are found;
   their combinations are the lateral shifts of the interface. Combinations
   that give equivalent interfaces are one shift, and only one of them is
   computed. Every position of the cell, from every combination, then takes
   the label of the shift it is equivalent to: the PES is interpolated on all
   of them. A position equivalent to two shifts stops the step (its energy
   would be ambiguous); positions equivalent to none are listed in a warning,
   and the PES has no energy there.
5. **Writing.** The entries below and the files are written together, at the
   end: when any part fails, nothing is written. `match.output` sums up the
   match: read it before the steps that run pw.x (*Checking the match*).

### Entries and files

| Entry of `system.json` | Content |
|---|---|
| `structure.init.interface` | the interface, with vacuum (pymatgen `Structure` dict) |
| `structure.init.bot_slab`, `structure.init.top_slab` | the two slabs strained to the common cell, placed as in the interface (pymatgen `Slab` dicts) |
| `inter_params` | the matching parameters of the attempt that found the match |
| `highsym` | `bot_unique`, `bot_all`, `top_unique`, `top_all`: the points of each surface, by label (`ontop_1`, `bridge_1`, `hollow_1`, …); `inter_unique`, `inter_all`: the lateral shifts of the interface, by the labels of the two points (e.g. `hollow_1-bridge_1`): in `inter_unique` the ones computed, in `inter_all` every position of the cell equivalent to each of them |

Each of the five entries records its provenance: the ids and Miller indices
of the slabs, the complete matching parameters, `set_bm`, the vacuum, the
rule that gives the lateral shifts their positions (`highsym_positions`) and
the content of the two slab files. Before writing, the entries already in the
document are emptied, so that nothing of an earlier interface (e.g. points
whose labels no longer exist) is left among the new data.

In `systems/<id1>_<id2>/match/`:

| File | Content |
|---|---|
| `interface.extxyz` | the interface, with vacuum |
| `interface.json` | the same, as a pymatgen `Structure` dict |
| `match.output` | text: the slabs, the matching parameters requested and used, the cell of each slab, its supercell and the strain that the interface gives it, the interface, the high-symmetry points and the calculations of the PES |

### Checking the match

`match.output` tells whether the interface is the one wanted before any
calculation is spent on it. For Fe3C(010) on Ni(111):

```text
# Cells: a and b in angstrom, gamma in degrees, area in angstrom^2. The supercell of a
# slab is the one that the matching paired with the other slab, before the strain; the
# interface has their average cell, weighted by the strain weights.
# cell                        a           b       gamma         area  cells  atoms
  top_cell             8.981690   13.478615   90.000000   121.060744      1    128
  top_supercell        8.981690   13.478615   90.000000   121.060744      1    128
  bottom_cell          4.989620    4.989609   60.000059    21.560799      1     16
  bottom_supercell     8.642263   13.201278   70.893547   107.803994      5     80
  interface            8.831887   13.356224   81.567427   116.685406           208
#
# Strain of each slab in the interface: (interface - supercell) / supercell, in %
# for a, b and the area; interface - supercell, in degrees, for gamma.
# slab                      a_%         b_%   gamma_deg       area_%
  top                   -1.6679     -0.9080     -8.4326      -3.6142
  bottom                +2.1941     +1.1737    +10.6739      +8.2385
```

- **Strain.** The supercell of a slab is the cell, made of `cells` cells of
  the slab, that the matching paired with the other slab; the interface
  strains both to their average. Here a and b change by 1–2 %, but the angle
  between them by 8° and 11°, and the area of the Ni slab by 8 %:
  `max_angle_tol` (0.4 by default) is a relative tolerance on the angle
  between the two supercells (90° against 70.9° here is 0.27) and allows
  such a match. The workflow sets no limit on the strain: whether it is
  acceptable is a choice of the user.
- **Attempts.** A match found after many attempts used tolerances larger
  than those requested: the table of the parameters gives both.
- **Size.** `atoms` of the interface sets the cost of every calculation (and
  its memory); `Calculations of pw.x` gives how many there are in `pes` and in
  `pes_scf`.

To check the match before the rest, run the workflow with
`[interface] steps = ["match"]`, read `match.output`, then add the other
steps ([user_guide.md](user_guide.md)). The message of the step gives the
strain too.
### Where it runs

Never in the orchestrator, on the login node. The matching of two large slabs
(e.g. a Fe3C(010) 2×2 slab on Ni(111)) takes more CPU time than a login node
may give a process (`ulimit -t`, e.g. 10 minutes on the login nodes of
Leonardo), and the process is killed. Like `plotpes`, the step runs:

- **in a job of its own** on a compute node: once the run starts, the
  orchestrator writes the group `jobs/<system>.match.<k>/`, submits it with
  the jobscript of `[execution.analysis]` (else of `[execution]`), the
  walltime of `[execution.match]` and its `submit_options` (e.g. a debug
  queue, `["--qos=boost_qos_dbg"]` with `walltime = "00:30:00"`), and
  follows the job ([execution.md](execution.md), *Analyses in a job of
  their own*); the steps after it wait for that job. `start --dry-run` on a
  new run therefore prints the job of `match` only: the steps after it are not
  prepared ([cli.md](cli.md), *Dry run*);
- **by hand** with `triboworkflow analyse match`, where there is enough CPU
  time (e.g. in an interactive job), with the orchestrator stopped or ended.

### Message

The step reports, in the terminal and in `cli.log` (in a job of its own, in
the log of the job, `jobs/<system>.match.<k>/`):

```text
Cu111_Al111: interface Cu111_Al111: Al(111) (slab 2, Al111) on top of Cu(111) (slab 1, Cu111)
Cu111_Al111: match found at attempt 1
Cu111_Al111: parameters used: max_area = 160 angstrom^2, max_length_tol = 0.02, max_area_ratio_tol = 0.05, max_angle_tol = 0.4 (never enlarged), interface_distance = 2.0, strain weights = 140.0, 76.0 (slab 1, slab 2)
Cu111_Al111: strain of the top slab: a +1.150 %, b +1.150 %, gamma -0.000 deg, area +2.314 %; of the bottom slab: a -0.614 %, b -0.614 %, gamma -0.000 deg, area -1.223 %; interface of 64 atoms
Cu111_Al111: high-symmetry points: 6 lateral shifts (inter_unique), at 756 positions of the cell (inter_all)
Cu111_Al111: interface written in match/interface.extxyz and match/interface.json; cells, strain and points in match/match.output
```

The strain is that of the lattice vectors a and b of each slab and of the
area of its cell, in percent, and of the angle between a and b, in degrees,
as in `match.output`; two slabs that are already aligned have no strain.
What the matching code prints goes to the log at debug level only.

### When the step runs again

The step is done when the five entries exist, their provenance is the one
that the settings and the slab files give now, and `match.output` carries
the stamp of that provenance (its third line). A run whose match was done by
a version of the package that did not write `match.output` runs the match
once more: with the same slabs and parameters it writes the same entries,
and the later steps stay done. Changing a slab file, a key
of `[interface.inter_params]`, a bulk modulus with `set_bm = true`, or
`set_bm`, or using a version of the package that gives the positions by
another rule, makes it run again at the next `analyse match`, or in a job of its
own from the next pass of the orchestrator; the entries of the later steps computed from the old interface
are then no longer current. Changing `formula`, `name` or `id` gives
another interface: `id` names another system; `formula` and `name` differ
from the existing document, which is an error (remove `system.json` of the
system, or restore the ids).

Notes
-----
To remove: port of TribChem's `FT_StartInterfaceMatch`, `FT_GenerateInterface`
and `FT_GetHighSymmetryPts` (`highput/firetasks/run.py`, `slabs.py`), chained
as in `InterfaceWF.match_interface`. The golden cases `match_step_*` compare
the database calls of the step with those of the Firetasks. Deviations:
DEV-01 (`max_angle_tol` of the user at every attempt, not 0.4 forced), DEV-33
(the recursion of `FT_GenerateInterface` works; its debug prints broke it,
A73), DEV-34 (`best_match` only `"area"`), DEV-35 (no `comp_params` in the
document), DEV-36 (entries emptied before being written again). Not ported:
`override`, `override_inter_db` (A45) and the bulk moduli read from the
database (`bm_custom`).

## Steps `pes` and `pes_scf`

The potential energy surface (PES) of the interface is its energy as a
function of the lateral position of the top slab on the bottom one. It is
sampled at the lateral shifts written by `match` (`highsym.inter_unique`):
one pw.x calculation per point, with the top slab shifted laterally by the
point and placed at `interface_distance` (of `[interface.inter_params]`,
default 2.0 Å) from the bottom one. Two steps compute it; each runs when
listed in `[interface].steps`, also both, and neither is the default:

| Step | Calculation of each point | Calculations | Entry |
|---|---|---|---|
| `pes` | `relax` in which the atoms move only along z, the hydrogen atoms in every direction (`calc_type` `interface_z_relax`) | `pes/<point>` | `pes` |
| `pes_scf` | `scf` (`calc_type` `slab_from_scratch`), on the complete slabs or on slabs reduced to their layers next to the interface | `pes_scf/<point>` | `pes_scf` |

Both need only `match`: one can be computed without the other, and either
first. Each has its own commands:

```bash
triboworkflow prepare pes_scf
triboworkflow submit pes_scf
triboworkflow analyse pes_scf
```

### Calculations

1. **Inputs.** The entries of `match` that the steps read
   (`structure.init.interface`, `.bot_slab`, `.top_slab`, `highsym`) must
   be done and current: otherwise the step is blocked with what is missing.
   The k-point grid comes from its density: `[k_points] mode = "kdens"` is
   required, since the cell of the interface is known only after the
   matching; another mode stops the step with an error on `k_points.mode`.
2. **Reduced slabs** (`pes_scf` only, `short = true` in
   `[interface.pes_scf]`). The bottom and the top slab keep only their
   `layers` next to the interface; without `layers`, 3 for a (111) slab and 2
   for the others, by the Miller indices of the slab below and of the slab
   above. In the example, Cu(111) below Al(111) gives 3 and 3 layers;
   `layers = [2, 1]` keeps 2 layers of Cu and 1 of Al. The relaxed PES always
   uses the complete slabs.
3. **Points.** For each point the top slab is moved by the first lateral
   shift of the point and stacked on the bottom one; the constraints and the
   k-point grid are those of the calculation type, and the pw.x input is
   written as for every calculation of the workflow
   ([configuration.md](configuration.md)). The two steps give the same
   structures and grids on the same slabs; they differ in the calculation and
   the constraints.

### Analysis

`analyse <step>`, or the orchestrator once every calculation is completed,
uses the results only when each calculation is complete with the
fingerprint that the settings give now, and all share one energy model
(engine, pseudopotentials, cutoffs, k-points, smearing, spin, vdW); otherwise
it stops with the calculations at fault and writes nothing. Then it writes:

| Entry of `system.json` | Content |
|---|---|
| `<step>.data.<point>` | the results of the calculation of the point: `output.nsites`, `output.density` (g/cm^3), `output.energy` and `output.energy_per_atom` (eV, the total energy of pw.x), `output.forces`, `output.stress`, `output.structure` (the final structure) and `input.structure`; `output.task_label`, `output.task_id` and `output.dir_name` hold the calculation (`pes/hollow_1-bridge_1`). The keys that pw.x does not give (`bandgap`, `cbm`, `vbm`, `is_gap_direct`, `pseudo_potential`, and `forces` or `stress` when not printed) are null |
| `<step>.energy.grid.hs_unique_ev` | `[point, x, y, energy]` of every point, sorted by energy (eV); `x, y` (Å) is the first lateral shift of the point; equal energies keep the order of the points |
| `<step>.energy.grid.hs_unique_jm2` | the same, with the energies in J/m^2 on the area of the cell of the minimum |
| `<step>.energy.min_site`, `<step>.energy.max_site` | the points of lowest and highest energy |
| `structure.opt.<step>.min`, `structure.opt.<step>.max` | the final structures of those two points |

The energies are total energies: only their differences have a meaning, in
eV and in J/m^2 alike. The empty dicts of the structures (`properties: {}`)
are not stored; the structures are read back the same.

Before writing, the three entries of the step (`<step>`,
`structure.opt.<step>.min` and `.max`) are emptied, so that nothing of an
earlier analysis (e.g. the points of an earlier interface, or their
interpolation) is left among the new data; the other PES and the entries of
`match` are not touched. Everything is written together, at the end: when any
part fails, nothing is written, the emptying included. Each of the seven
entries of the table (`<step>.data` as one) records its provenance: the parameters of the
step (calculation type, k-point density, `interface_distance`, layers), the
calculations with their fingerprints and the results used, and the content
of the entries of `match` read. The interpolation, written by `plotpes` or
`plotpes_scf` next to them in `<step>.energy`, leaves them current.

### Message

```text
<system>: <step>: <n> high-symmetry points, <kind> (<calc_type>)
<system>: minimum at <point>: <energy> eV; maximum at <point>: <energy> eV
<system>: corrugation (maximum - minimum): <difference> eV, <difference> J/m^2
```

`<kind>` is `relaxed along z` for `pes`; `static, on the complete slabs` or
`static, on the slabs reduced to <bottom> (bottom) and <top> (top) layers`
for `pes_scf`. The energies have 6 decimals. What the code that builds the
points prints goes to the log at debug level only.

### When the steps run again

A PES step is done when its seven entries exist and their provenance is the
one that the settings, the calculations and the entries of `match` give now.
Changing `kdens`, `interface_distance`, a parameter of the calculations
(e.g. `ecutwfc`) or the interface (a new `match`) makes both run again;
`short` or `layers` only `pes_scf`; new results of a calculation, run again
with the same input, only the PES that uses it. A PES analysed again removes
its interpolation, which is then done again. A PES is done only while `match`
is done and current too: the provenance holds the content that the step read,
so changing the settings of `match` and not analysing it again leaves the
PES not done, even if its own settings did not change.

The step `shear` reads the relaxed PES, through `plotpes`; it never reads the
static one (*Step `shear`*).

Notes
-----
To remove: port of TribChem's `FT_StartPES` (with
`FireTaskInterface.query_interface`), `InterfaceWF.calculate_pes`, the
`FT_MoveTagResults` of its points and `FT_PotentialEnergySurface`
(`arrange_data`, `_update_opt_structure`); the interpolation, commented out
there, is not part of these steps. The two steps are the two values of `-pt`
of TribChem's command line, which ran one PES per invocation, `pes` by default
(DEV-37). The golden cases `pes_step_*` compare the calculations and the
database writes of the steps with those of the Firetasks. Deviations: DEV-35
(the k-point density from the settings, not from `comp_params` of the
document), DEV-38 (the layers of the reduced slabs are those of the bottom and
of the top slab, and the default rule takes the Miller indices of the slab
below and above, where TribChem's command line took them in the order given,
A81), DEV-39 (the writes use the ids of the document of `match`, A80), DEV-40
(the three entries emptied before being written again). TribChem's command
line always passed the layers, so its static PES was always on reduced slabs;
here the complete slabs are the default (D07). Not ported: `override`,
`run_vasp`, `to_file`, `get_main_folder` (A47) and `FT_SaveVASPOutputs` (the
files of each calculation stay in its directory).

## Steps `plotpes` and `plotpes_scf`

Each step interpolates one PES over the whole plane of the interface, from
the energies of its high-symmetry points; neither runs a calculation:

| Step | PES interpolated | Entries read | Figure |
|---|---|---|---|
| `plotpes` | `pes`, relaxed along z | `highsym` (of `match`), `pes.data` | `plotpes/pes_<name>.png`, `.pdf`, `pes_<name>_points.png` |
| `plotpes_scf` | `pes_scf`, static | `highsym` (of `match`), `pes_scf.data` | `plotpes_scf/pes_<name>.png`, `.pdf`, `pes_<name>_points.png` |

Each runs when listed in `[interface].steps`, also both, and neither is the
default. `<name>` is the name of the interface in the document
(`Cu111-Al111`). The figure is sized for one column of an article and saved
as a PNG of 600 dpi and as a PDF (vector, for LaTeX).

### What the steps do

1. **Inputs.** The entries read must be done and current: otherwise the step
   is blocked with what is missing. The points are `highsym.inter_unique`,
   each with its first lateral shift `x, y`, and its energy
   `<pes>.data.<point>.output.energy` (eV); they are sorted by energy
   (`[point, x, y, energy]`, equal energies in the order of the points), and
   converted to J/m^2 on the area of the cell of the final structure of the
   point of lowest energy, whose cell is the one of the interpolation.
2. **Interpolation.** Every replica of each point in the cell
   (`highsym.inter_all`) takes the energy of its point; the duplicates are
   removed, the points brought into the cell and the minimum set to zero.
   The points are replicated 6 times on each side of the cell (12 x 12
   copies) and interpolated with radial basis functions (thin-plate spline,
   smoothing 1e-3), then evaluated on a grid of 50 points per Å^2. This is
   done twice, as in TribChem: with the energies in eV, then in J/m^2.
3. **Figure.** The interpolation in J/m^2 is evaluated on 300 x 300 points of
   a square window centred on the minimum, 1.1 times as wide as the larger
   extent of the cell along x and y, so that at least one cell is shown in
   both directions, and drawn with the levels and colours of TribChem's figure
   (40 levels, `RdYlBu_r`, the minimum of the window at zero). The
   coordinates drawn are translated so that the map starts at 0 along x and
   y (the window around the minimum would start below 0), and the ticks have
   the same step on both axes. The translation is for the layout only: the
   axes of the map are those of the interpolation, whose minimum is at the
   origin, moved by the lower bound of the window along x and y (half its
   side, about 4.1 Å for Ni(111)/Ni(111)); the energies, the interpolation
   and every value written are unchanged. The figure is laid out for one
   column of a two-column article: no title, a width of 8.5 cm, sans-serif
   text of 11 points (labels `x (Å)`, `y (Å)`), 10 (label of the colour bar)
   and 8 (ticks), the colour bar as tall as the map and labelled
   `ΔE (J/m^2)`, the energy above the minimum (not the adhesion energy),
   cropped to what is drawn; saved as a PNG of 600 dpi and as a PDF.
   TribChem's own figure (two cells from the origin, 7 x 7 inches, 300 dpi,
   with a title, the bar labelled E_adh) is not drawn.

   **Positions of the interpolation.** The same map is saved once more, in
   `pes_<name>_points.png`, with a black dot on every position given to the
   interpolation (the points of `highsym.inter_all` and their periodic
   replicas); the dots get smaller when the window holds many. It is there to
   check the surface: dots that miss some of the high-symmetry positions, or a
   map that lacks the symmetry of the surfaces, are a sign of a problem. The
   figure for the article has no dots.
4. **Writing.** The entries and the three files of the figure are written
   together, at the end: when any part fails, or the entries read change
   during the interpolation, nothing is written and no figure is left.

### Entries and files

| Entry of `system.json` | Content |
|---|---|
| `<pes>.energy.grid.hs_all_ev` | `[point, x, y, energy]` of every replica of each point in the cell (eV) |
| `<pes>.energy.grid.hs_all_jm2` | the same, in J/m^2 |
| `<pes>.energy.pes_ev` | `[x, y, energy]` of the points interpolated: in the cell, without duplicates, the minimum at zero (eV) |
| `<pes>.energy.pes_jm2` | the same, in J/m^2 |

Each of the four entries records its provenance: the calculation type and
`pes_type` of the PES, and the content of the entries read (replicas,
sorted energies, cell). They are written next to the entries of the PES
step, which stay current. The figure of the PES in J/m^2 is a file of the
folder of the system, not an entry: TribChem also stored it in the document
(`image`), the same image encoded again; the two steps write in two folders,
so their figures never overwrite each other.

| File, in `systems/<system>/<step>/` | Content |
|---|---|
| `pes_<name>.png` | the figure of the PES in J/m^2 for one column of an article, 600 dpi |
| `pes_<name>.pdf` | the same, vector |
| `pes_<name>_points.png` | the same map with the positions given to the interpolation, 600 dpi: to check the surface |

### Where they run

The interpolation solves a dense linear system on all the points
replicated, whose memory grows with the square of their number (*Cost*). It
never runs in the orchestrator, which lives on the login node. It runs in
one of two ways, with the same code and the same results:

- **in a job of its own** on a compute node, in every run
  ([configuration.md](configuration.md)): once the step is ready the
  orchestrator writes its group of jobs, submits it with the jobscript of
  `[execution.analysis]` (memory, partition), else the one of
  `[execution]`, and the walltime of the step in `[execution.plotpes]`, and
  follows the job;
  the job interpolates and writes the entries, and the step is completed
  once they are done. A job that ends without them (out of memory, walltime)
  makes the step **failed**, with the state of the job and its outcome, and
  is never submitted again automatically: give the jobscript more memory or
  the step more time, then `triboworkflow retry plotpes` ([execution.md](execution.md),
  *Analyses in a job of their own*);
- **by hand**, outside the orchestrator: where there is enough memory, with
  the orchestrator ended or stopped and no job of the analysis that may run
  ([cli.md](cli.md), *The interpolation of the PES*):

```bash
triboworkflow analyse plotpes
triboworkflow analyse plotpes_scf
```

The command holds the lock of the run for the whole interpolation; the job
does not take it, and writes only the entries of its step and its outcome.
An interpolation stopped before its end writes nothing, and the next one
starts it from the beginning; an interpolation completed is recognised from
its entries, their provenance and the three files of its figure with the
stamp of that provenance (*Files of an analysis* below), without
interpolating again.

The memory of the job is about the size of the matrix (*Cost*): 8·N² bytes
for N centres, N = 144 × the points left after the duplicates, with some
more for the rest (the peak measured on the 20 736 centres below is about
1.1 times the matrix). The linear algebra uses the threads of NumPy's BLAS:
set them in the jobscript (e.g. `export OMP_NUM_THREADS=8`) to the cores
asked for.

### Cost

Measured with `tests/plotpes_cost.py` on the interfaces of the tests, with
synthetic energies, on a laptop with the linear algebra on one thread. The
centres are the points replicated 12 x 12; the matrix is their dense matrix
(8 bytes per element), close to the peak memory measured:

| Interface | Points (unique, in the cell) | Centres | Matrix | Interpolation in eV | In J/m^2 with the figure | Construction | Figure |
|---|---|---|---|---|---|---|---|
| Cu(111)/Cu(111) | 4, 8 | 1 152 | 0.01 GiB | 0.22 s | 1.35 s | 0.22 s | 1.08 s |
| Pt(111)/Ag(111) | 6, 12 | 1 728 | 0.02 GiB | 0.40 s | 1.78 s | 0.38 s | 1.40 s |
| Cu(111)/Al(111), `max_area` 20 | 6, 144 | 20 736 | 3.2 GiB (peak 3.5 GiB) | 122 s | 132 s | 115 s | 14 s |
| Cu(111)/Al(111) of the example | 6, 756 | 108 864 | 88.3 GiB | not measured | | | |

The times of the figure are those of TribChem's figure (7 x 7 inches, 300
dpi), measured before it was replaced: the figure drawn now evaluates the
same 90 000 points. On the small interfaces the figure takes most of the time: its 90 000
points are evaluated on all the centres. On the large ones the construction
does (the dense linear system), and it grows faster than the matrix. The
second call repeats the whole interpolation of the first, then draws the
figure.

Measured in jobs on compute nodes of an HPC machine, a walltime of 30
minutes each (the job of `plotpes`; that of `plotpes_scf` took the same
within ten seconds); the peak memory is the `MaxRSS` of `sacct`:

| Interface | Points (unique, in the cell, after the duplicates) | Centres | Matrix | Interpolation in eV | In J/m^2 with the figure | Job | Peak memory |
|---|---|---|---|---|---|---|---|
| Ni(111)/Ni(111) | 4, 94, 76 | 10 944 | 0.89 GiB | 14.2 s | 42.0 s | 1 min 43 s | 1.3 GiB |
| Fe/Fe | 6, 189, 178 | 25 632 | 4.9 GiB | 72.0 s | 133.7 s | 4 min 9 s | 5.4 GiB |
| Fe(110)/Ni(111) | 9, 272, 258 | 37 152 | 10.3 GiB | 150.4 s | 234.2 s | 6 min 59 s | 10.8 GiB |
| Fe3C(010)/Ni(111), `plotpes_scf` | 24, 480, not reached | at most 69 120 | at most 35.6 GiB | not ended | | stopped at its walltime, 33 min 20 s | 0.47 GiB |

The last job wrote no line after reading the entries: it was stopped before
the first interpolation ended, with little memory used. For a cell of some
hundreds of positions give the analysis hours, not the 30 minutes of a queue
for tests, and the memory of the matrix: the first line of the log gives
both numbers before the interpolation starts (*Message*). The number of
positions is in `match/match.output` once the match is done.

### Message

```text
<step>: interpolation in eV started: <n> high-symmetry points, <m> positions in the cell, at most <144 m> points replicated 6 x 6 around it (a matrix of at most <size> GiB alone)
<step>: interpolation in eV: <seconds> s
<step>: interpolation in J/m^2 and figure: <seconds> s
<system>: <step>: PES <pes> (<calc_type>) interpolated: <n> high-symmetry points, <m> in the cell, <k> after removing the duplicates
<system>: interpolation in eV <seconds> s, in J/m^2 with the figure <seconds> s
<system>: figure written in <step>/: pes_<name>.png and pes_<name>.pdf; with the positions of the interpolation: pes_<name>_points.png
```

The first line comes before the interpolation: a job stopped during it, by
its time limit or its memory, shows how large the problem was. The size is
that of the matrix of the radial basis functions on all the points
replicated, 8 bytes per element, an upper bound (the duplicates are removed
first); the analysis needs more. What the interpolation code prints goes to
the log at debug level only.

### When the steps run again

An interpolation step is done when its four entries exist, their provenance
is the one the entries read give now, and the three files of its figure
exist (a run analysed before the PDF or the figure of the positions was
written is analysed again once).
Analysing its
PES again (new calculations, other settings, a new `match`) removes the
interpolation, which is then done again; a figure removed makes the step run
again. An interpolation is done only while its PES and `match` are done and
current too.

Notes
-----
To remove: port of TribChem's `FT_StartInterpolation` (with
`FireTaskInterface.query_interface`), `InterfaceWF.pes_interpolation` and
`FT_PESInterpolation` (`arrange_data`, `compute_pes`). The two steps are the
two values of `-pt` of TribChem's command line, which interpolated one PES
per invocation, `pes` by default (DEV-41). The golden cases `plotpes_step_*`
compare the entries read and written with those of the Firetasks, for both
PES; the figure is not compared. Deviations: DEV-42 (the figure stays a
file, `image` is not written), DEV-60 (the figure of `PES.plot` is replaced
by one for an article), DEV-39 (the writes use the ids of the
document of `match`); the analysis only by hand until the job of its own
(D54). The figure is closed once saved (A84); the interpolation is computed
twice, as there (A07). Not ported: `override`, `check_entry` (the provenance
decides), `to_file` (A83), `db_file`, `database`.

## Step `shear`

The step computes the shear strength of the interface: the largest force that
opposes the sliding of one slab on the other, along three paths of minimum
energy (MEP) of the PES that `plotpes` interpolated. It runs no calculation.
It reads the PES relaxed along z, so it needs `pes` and `plotpes`, and never
the static one (`pes_scf`): the surface is not a setting.

| Entry read | Content |
|---|---|
| `pes.energy.pes_jm2` | `[x, y, energy]` of the points of the PES, in J/m^2, the minimum at zero (written by `plotpes`) |
| `structure.init.interface.lattice.matrix` | the cell of the interface (written by `match`) |

The two entries must be done and current, and so must `pes`, `plotpes` and
`match` behind them: otherwise the step is blocked with what is missing
(`entries missing or not current: pes.energy.pes_jm2; ...`) and nothing is
computed.

### What the step does

1. **Interpolation.** The points are interpolated again, once for the three
   paths, with radial basis functions (thin-plate spline, smoothing 1e-3),
   replicated 5 times on each side of the cell (10 x 10 copies). The
   interpolation also builds a grid of density 20 that the step does not use.
2. **Three strings.** For each starting string (`bs_line`, the straight line,
   among the orientations in steps of one degree, along which the largest
   derivative of the PES is the smallest, perturbed by a random noise of about
   1e-4 of the cell; `x` and `y`, the axes of the cell) the string method at
   zero temperature evolves the string until its mean displacement per step is
   at most `tol` or `nstepmax` steps are done. Its parameters are the settings
   `[interface.shear.mep]`.
3. **Shear strength.** Along each path the force is minus the derivative of the
   PES along its tangent, taken with the step `delta` of `[interface.shear]`;
   the shear strength is the largest absolute value of the force, in GPa (J/m^2
   per angstrom times 10).
4. **Writing.** The three strings are written together at the end, with the
   provenance of the step: when any of them fails, or the entries read change
   during the analysis, nothing is written.

### Settings

`[interface.shear]` has `delta` (step of the derivative of the force along the
path, 0.01 Å) and `seed` (0); `[interface.shear.mep]` has the parameters of
the string method: `npts` (101), `extent` (`[1.5, 1.5]`), `h` (0.01),
`nstepmax` (99999), `tol` (1e-8) and `delta` (step of the derivative of the
surface inside the method, 1e-4 Å; not the other `delta`)
([configuration.md](configuration.md)). The defaults are the recommended
values, and the step tells in its message which parameters of the run are
not the recommended ones. Every one of them changes the numbers when it
changes, and the step is then done again. `npts` is at least 6 (the entries
hold the first six points of the path, see below) and `seed` goes from 0 to
4294967295, the range of the seed of NumPy: a value outside them is refused
when the settings are read, not after the strings are computed.

### Entries and files

| Entry of `system.json` | Content |
|---|---|
| `shearstr.along_bs_line`, `shearstr.along_x`, `shearstr.along_y` | one for each string: `nstep` and `tol`, the index of the last step of the string method (the steps done minus one) and its mean displacement in it; `shear_strength_GPa`; and `lxy`, `dvx`, `dvy`, `vz`, `ve` and `force` (see below) |

The three entries have the same provenance: the parameters of the step, the
seed and the content of the entries read (the points of the PES and the cell).

**`lxy`, `dvx`, `dvy`, `vz`, `ve` and `force` are not profiles along the
path.** The table that the code of the string method builds has one row per
point of the path and one column per quantity (length along the path,
derivatives in x and y, integral of the force, energy of the PES, force);
the six entries hold its first six rows, one list of six numbers each (the
quantities at one of the first six points), under the names of the six
columns. The numbers are written as the original code gives them, so that
the entries have its keys and values; `shear_strength_GPa`, `nstep` and `tol`
are correct. A change that writes the columns would change the numbers under
these six names, and is not made. The shear strength itself is computed on the
whole path. The profiles are in `shear.output` (below).

| File, in `systems/<system>/shear/` | Content |
|---|---|
| `shear.output` | text: the system and the time; the parameters (`[interface.shear]`, `[interface.shear.mep]`, the method, the points and centres of the interpolation); a table with `shear_strength_GPa`, `nstep` and `tol` of each string, as in the entries; for each string its profile, one row per point of the path, with the columns below |
| `mep_<name>.png`, `.pdf` | the map of the PES on which the paths were found (the energy above its minimum, in J/m^2, drawn as the figure of `plotpes`), with the three paths drawn on it in three colours (two can run on the same line): the best straight line, along x, along y; the map covers the paths, with a margin, and their legend is above it |
| `mep_profile_<name>.png`, `.pdf` | along each path, against the length along it: above ΔE (`ve`), below the shear stress, 10 times `force`, in GPa; the largest absolute value of the shear stress is the shear strength |

`<name>` is the name of the interface, as in the figure of `plotpes`. The
figures are sized for one column of an article, as that one: 8.5 cm, text of
8 and 9 points in the profiles (serif), of 8, 10 and 11 points in the map
(sans-serif, as in `plotpes`), PNG of 600 dpi and PDF, no title.

| Column of a profile | Unit | Content |
|---|---|---|
| `x`, `y` | Å | position of the point in the plane of the interface, in the coordinates of the interpolation (minimum of the PES at the origin); the axes of `mep_<name>` are these moved so that the map starts at 0 |
| `lxy` | Å | length along the path from its first point |
| `dvx`, `dvy` | J/m^2 per Å | derivatives of the PES along x and y |
| `vz` | J/m^2 | integral of the force along the path, minimum at zero |
| `ve` | J/m^2 | energy of the PES at the point, minimum at zero |
| `force` | J/m^2 per Å | force along the path: minus the derivative of the PES along its tangent; the shear strength is 10 times its largest absolute value, in GPa |

The profile is the table from which the shear strength is computed, not
computed again; its first six rows, columns `lxy` to `force`, are the six
entries of `system.json` described above. The lines that describe the
parameters and the columns start with `#`. The file and the figures are
written with the entries, in the same save: a step without them is not done.

**A step done is not a converged string.** A string that reaches `nstepmax`
without its displacement falling below `tol` is written like one that
converged, and the step is done: nothing in the entries says it, except that
`nstep` is `nstepmax - 1` and `tol` is larger than the `tol` of the settings.
The analysis tells it in a warning of the log (`string x: not converged, ...`),
written as soon as that string ends, so that a job stopped on a later string
(by its walltime, for one) has told it, and in a `# Warning` line of
`shear.output`, with the steps done and the displacement reached by each
string. A string that does not converge, with the
recommended `nstepmax` (99999), usually has a PES that is not smooth: look at
the energies of the points (for a spin-polarized interface, at the
magnetizations of the calculations, which `pes` and `pes_scf` warn about)
before asking for more steps or a longer walltime: a job that reaches its
walltime twice on the shear is more likely to have such a PES than to need more
time. In particular when `nstepmax` or `tol` are not
the recommended values, compare `nstep` and `tol` of the entries with the
settings before trusting a shear strength (*Cost*: on the Cu/Cu, stopping at
3000 steps changed the shear strengths by about 1e-3).

### The seed

The starting string of `bs_line` carries a random noise, drawn with the global
generator of NumPy. The step seeds it with `[interface.shear] seed` before each
string and puts the generator back as it found it, so an analysis can be
repeated; only `bs_line` draws numbers. Another seed is another sample of the
same noise, and the shear strength changes in its last digits (*Cost*).
Changing the seed makes the step run again.

### The cell

The starting strings are built on the two diagonal elements of the cell, which
are its two lengths only for a square cell with its sides along x and y. For
any other cell (a hexagonal one, a rectangle of different sides, a square
rotated) the step warns, with the lengths a and b of the two lateral vectors
and the angle gamma between them, and goes on with the algorithm as it is.

### Where it runs

As the interpolations of the PES, never in the orchestrator: in a job of its
own, or by hand,

```bash
triboworkflow analyse shear
```

with the orchestrator ended or stopped ([execution.md](execution.md),
*Analyses in a job of their own*). The same jobscript serves all the analyses
(`[execution.analysis]`, else the one of `[execution]`): give it the memory
of the heaviest; the walltime of each is the one of its step, here
`[execution.shear]`. The linear
algebra uses the threads of NumPy's BLAS (set them in the jobscript, e.g.
`export OMP_NUM_THREADS=8`); the numbers of a run can differ in the last digits
with the number of threads, and the provenance does not record them.

### Cost

Measured with `tests/shear_cost.py` on the interfaces of the tests, with
synthetic energies, on a laptop with the linear algebra on one thread and the
recommended parameters. The centres are the points of the PES replicated
10 x 10 (100 times the points); the matrix is their dense matrix (8 bytes per
element), close to the memory of the interpolation:

| Interface | Points (unique, in the cell) | Centres | Matrix | Interpolation | One step of a string | `nstep` (`bs_line`, `x`, `y`) | Analysis |
|---|---|---|---|---|---|---|---|
| Cu(111)/Cu(111) | 4, 8 | 800 | 0.005 GiB | 0.5 s | 6.9 ms | 13 106, 14 756, 12 040 | 274 s |
| Pt(111)/Ag(111) | 6, 12 | 1 200 | 0.011 GiB | 0.6 s | 9.4 to 10.3 ms | 1 419, 1 426, 2 172 | 49 s |
| Cu(111)/Al(111), `max_area` 20 | 6, 144 | 14 400 | 1.5 GiB | 106 s | 102 to 132 ms | 400 each, stopped there | 241 s for the 400 steps |
| Cu(111)/Al(111) of the example | 6, 756 | 75 600 | 45.7 GiB | not measured | estimated 0.6 s | | |

The interpolation costs little next to the strings (the same order of magnitude
as the one of `plotpes` on the same points, 0.4 to 0.8 times it), because the
points are replicated 5 times and not 6 and the grid of density 20 that the
step does not use is small. **The cost is the string method**: each step asks
the interpolation four times for the value of the PES at the 101 points of the
string, so a step costs in proportion to the centres (6.9 ms with 800,
about 10 ms with 1 200, 102 to 132 ms with 14 400), and the steps needed
depend on the surface: from about 1 400 on the Pt/Ag to 12 000 to 15 000 on the
Cu/Cu with the recommended tolerance `tol = 1e-8`. For the Cu(111)/Al(111) of
the tests, if it needed as many steps as the Cu/Cu (13 000) at about 120 ms per
step, a string would take about half an hour and the step more than an hour;
for the interface of the example, whose interpolation alone needs about 46 GiB,
the estimate is hours per string (an extrapolation from the measures above, not
a measure). Two ways to reduce it are in the settings: a looser `tol` or a
lower `nstepmax` (on the Cu/Cu, `nstepmax = 3000` brought the analysis from 274
to 62 s and changed the shear strengths by about 1e-3 of their value), and
fewer points `npts` of the string. The time per step also changes with the load
and the threads of the machine: the same Cu/Cu took 2.8 ms per step in
another session of the laptop.

On a compute node of a GPU partition, with an interface of 48 atoms (6 points
in the cell, 189 with the replicas, 178 unique, 17 800 centres), the analysis
took 5 minutes and 2.8 GiB: 35 s of interpolation and strings of 259, 275 and
508 steps, 55 to 101 s each, i.e. about 0.2 to 0.3 s per step. The steps
needed are far below the ones of the table (`tol = 1e-8` reached early on this
surface) and the time per step above it: the estimate of the table gives the
order of magnitude, not the time of a run, which depends on the surface.

Two more jobs, with a walltime of 30 minutes each, on cells that are not a
square (the strings on the diagonal elements only): on a Ni(111)/Ni(111) of
76 unique points (7 600 centres, γ = 60°) the interpolation took 10.1 s and
the strings 666, 678 and 5 671 steps, 60.6, 53.2 and 445.6 s: 10 min 35 s in
all, 0.83 GiB; on a Fe(110)/Ni(111) of 258 unique points (25 800 centres,
γ = 65.54°) the interpolation took 70.3 s and the first string did not end
before the walltime (the job stopped at 33 min 24 s, 5.5 GiB). The steps of a string are not known before it runs:
give the step hours on cells of some hundreds of points, then lower the time
once a run has measured it.

**The seed.** Six seeds of the noise of `bs_line` changed its shear strength
by 2e-7 of its value on the Cu/Cu (2.479835 GPa on average, spread of 5.5e-7
GPa, 13 091 to 13 107 steps) and by 3e-9 on the Pt/Ag (2.039640 GPa, 1 419
steps in all): on these surfaces the seed matters in the seventh digit or
less. The shear strengths along the three paths differ among themselves more
than that (2.4798, 2.4798 and 2.4830 GPa on the Cu/Cu); more runs with other
seeds are not needed for these surfaces.

### Message

```text
interpolation of the PES: <seconds> s, <n> centres
string <bs_line|x|y>: <n> steps, <seconds> s
<system>: shear strength along bs_line <GPa> GPa, along x <GPa> GPa, along y <GPa> GPa
<system>: PES of <n> points, <m> centres: interpolation <seconds> s; strings bs_line <seconds> s (<n> steps), x ..., y ...
<system>: parameters other than the recommended ones: <key> = <value> (recommended <default>), ...
```

The line `<system>: profiles along the strings in <path of shear.output>;
figures of the paths: mep_<name>.png, ...` comes before these three. The last line only when some parameter is not the
recommended one (the seed is not listed). A cell that is not a square gives a warning of its own before
the calculation. What the code of the string method prints (the coordinates of
the paths and the shear strength) goes to the log at debug level only.

### When the step runs again

The step is done when its three entries exist, their provenance is the one
that the settings and the entries read give now, and `shear.output` and the
two figures exist (a run analysed before the files were added is analysed
again once). Changing `delta`, `seed` or
any parameter of `[interface.shear.mep]`, analysing `plotpes` again (new
points of the PES) or `match` again (another cell) makes it run again. The
step is done only while `plotpes`, `pes` and `match` are done and current.

Notes
-----
To remove: port of TribChem's `FT_StartShearStrength` and
`FT_CalcShearStrength` (through `ShearstrWF.calculate_shearstr`). Deviations:
DEV-46 (the seed of the noise), DEV-47 (the parameters of the string method act:
in TribChem the options of the command line did not reach it, and it ran with
the defaults of its own file, which are the defaults here, A94). The
original read `comp_params` and the grid of the PES, which it did not use, and
failed with the static PES alone (A58, A96); it saved after each string and was
done after the first (A95); it moved the arrays of the path in place, by
rounding errors (A97); the six keys of the path are the first rows of the table
(A98). The golden cases `shear_step_*` compare the inputs, the three writes and
every number with those of the Firetasks, with the defaults (the Firetask as the
command line calls it) and with other parameters of the string method (the same
string method called with them).

## Step `adhesion`

The adhesion energy of an interface is the energy that binds its two slabs:
the energy of the interface minus those of the two slabs alone. The step
computes it with four pw.x calculations, for the interface at the site of
lowest energy and at the site of highest energy of a PES, and takes the
difference of the two as the corrugation. It runs when listed in
`[interface].steps`, and has its own commands like the PES steps:

```bash
triboworkflow prepare adhesion
triboworkflow submit adhesion
triboworkflow analyse adhesion
```

### Which surface and which slabs

`[interface.adhesion]` ([configuration.md](configuration.md)) chooses, for the
whole run, the PES that gives the two sites and the kind of adhesion. The
step waits for that PES (and for `match`), not for the other one:

| `pes` | `type` | Interfaces of the two sites | Slabs |
|---|---|---|---|
| `pes` (default) | `regular` (default) | the final structures of the minimum and of the maximum of the relaxed PES (`structure.opt.pes.min`, `.max`) | the complete slabs of `match` |
| `pes_scf` | `regular` | the complete slabs of `match`, stacked at the sites of lowest and highest energy of the static PES (`pes_scf.energy.min_site`, `.max_site`, with the shifts of `highsym.inter_unique`) | the complete slabs of `match` |
| `pes_scf` | `short` | the input structures of the static PES at those two sites (`pes_scf.data.<site>.input.structure`) | the atoms below and above the plane z = 0 of the interface at the lowest site, taken as slabs again |

`short` needs `short = true` in `[interface.pes_scf]` (the reduced slabs of the
PES), and `pes = "pes"` with `short` is an error: the relaxed PES always
uses the complete slabs. The interface of the second row is stacked at a
distance of 2 Å between the slabs, whatever `interface_distance` of
`[interface.inter_params]` is. One variant per run: to compute another, make
another run, or change the settings and replace the calculations
(`prepare adhesion --replace`, [cli.md](cli.md)).

### Calculations

| Calculation | System | `calc_type` | Atoms that move |
|---|---|---|---|
| `adhesion/bot_slab` | the bottom slab alone | `slab_pos_relax` | all |
| `adhesion/top_slab` | the top slab alone | `slab_pos_relax` | all |
| `adhesion/interface_min` | the interface at the site of lowest energy | `slab_pos_relax` | all |
| `adhesion/interface_max` | the interface at the site of highest energy | `interface_z_relax` | only along z, the hydrogen atoms in every direction |

All four are `relax` calculations, with the k-point grid from its density as
for the PES (`[k_points] mode = "kdens"` is required) and the pw.x input
written as for every calculation of the workflow. The entries read must be
done and current, otherwise the step is blocked with what is missing: the
slabs of `match` (`structure.init.bot_slab`, `.top_slab`) and, by variant,
`structure.opt.pes.min` and `.max` of `pes`; or `pes_scf.energy.min_site` and
`.max_site` of `pes_scf` together with `highsym` of `match` (`regular`) or
with `pes_scf.data` (`short`).

### Analysis

`analyse adhesion`, or the orchestrator once every calculation is
completed, uses the results only when each calculation is complete with the
fingerprint that the settings give now, and the four share one energy model
(engine, pseudopotentials, cutoffs, k-points, smearing, spin, vdW): energies
of different models are never combined, and the step stops with the
calculations at fault and writes nothing. Then it writes, with `<type>` the
`type` of `[interface.adhesion]`:

| Entry of `system.json` | Content |
|---|---|
| `data.<label>` (`data.short.<label>` with `short`) | the results of each calculation: `nsites`, `density` (g/cm^3), `energy` and `energy_per_atom` (eV, the total energy of pw.x), `forces`, `stress`, `dir_name`, `task_id`, `task_label` (the calculation, `adhesion/bot_slab`); the keys that the calculation does not give (`bandgap`, `cbm`, `vbm`, `is_gap_direct`, `pseudo_potential`, `forces`, which the records no longer keep, and `stress` when not printed) are null |
| `structure.opt.<type>.<label>` | the final structure of each calculation; the two slabs are slabs again (pymatgen `Slab` dicts, with the Miller indices and the other keys of the slabs they started from), the two interfaces stay structures |
| `adhesion.<type>` | `min_site` and `max_site`, each with `adhesion_energy_ev` and `adhesion_energy_jm2`; `corrugation_ev` and `corrugation_jm2` |
| `structure.init.short.bot_slab`, `.top_slab`, `.interface` | only with `short`: the reduced slabs and the interface at the lowest site, written with the rest |

The adhesion energy at a site is the energy of the interface at that site
minus those of the top slab and of the bottom slab: **negative for an
interface that binds**. The corrugation is the energy of the interface at
the highest site minus that at the lowest one. The energies are in eV; the
J/m^2 divide them by the area of the cell of the final structure of
`adhesion/interface_min`. The empty dicts of the structures (`properties:
{}`) are not stored; the structures are read back the same.

| File, in `systems/<system>/adhesion/` | Content |
|---|---|
| `adhesion_<type>.output` | text: the system and the time; `[interface.adhesion]` and the two sites of the surface; the total energy of the four calculations (eV) and the area of the cell (Å^2); for each site its name, the adhesion energy in eV and in J/m^2, the work of separation (minus the adhesion energy, J/m^2) and the distance between the slabs of the relaxed interface (the lowest atom of the top slab minus the highest atom of the bottom slab, Å; `nan` when the slabs of the atoms cannot be told); the corrugation |

Everything is written together, at the end, the file in the same save as the
entries: when any part fails, nothing is written. The writes replace the same keys at every analysis, so nothing of an
earlier one is left, and the entries of the other kind (`regular` or `short`)
are not touched. Each entry of the table (`data.<label>` and the other
entries by label) records its provenance: the parameters of the step (the
surface, the kind, the `calc_type` of each calculation, the k-point density),
the calculations with their fingerprints and the results used, and the
content of the entries read.

### Message

```text
<system>: adhesion: <type> adhesion <on the complete slabs|on the reduced slabs>, from the PES <pes> (<relaxed along z|static>), at <site> (lowest energy) and <site> (highest energy)
<system>: adhesion energy at <site>: <energy> eV, <energy> J/m^2
<system>: adhesion energy at <site>: <energy> eV, <energy> J/m^2
<system>: corrugation (maximum - minimum): <difference> eV, <difference> J/m^2
<system>: table of the adhesion in <path of adhesion_<type>.output>
```

The energies have 6 decimals. What the code that builds the structures
prints goes to the log at debug level only.

### When the step runs again

The step is done when its entries exist, their provenance is the one that
the settings, the calculations and the entries read give now, and
`adhesion_<type>.output` exists (a run analysed before the file was added is
analysed again once, from the calculations already done). Changing
`[interface.adhesion]`, `kdens`, a parameter of the calculations (e.g.
`ecutwfc`), or analysing the PES or `match` again (new calculations, other
settings) makes it run again: the structures of the calculations differ, so
`prepare adhesion` stops with the list and `prepare adhesion --replace`
prepares them again. New results of a calculation, run again with the same
input, make the step run again at the next `analyse` or pass. The step is
done only while the PES it reads and `match` are done and current too: after
a change to the PES that is not analysed again, `adhesion` is not done and its
analysis stops, naming the steps to run first.

Notes
-----
To remove: port of TribChem's `FT_StartAdhesion` (with
`FireTaskInterface.query_interface`), `InterfaceWF.adhesion_energy`, the
`FT_MoveTagResults` of its four calculations and `FT_AdhesionEnergy`
(`calculate_adhesion`, `_change_slabs`). TribChem read the surface and the
kind of adhesion as two options, `pes_type` (`pes` by default) and
`adhesion_type` (`regular`), with `regular` on `pes` and `short` on `pes_scf`
reachable from its command line, `regular` on `pes_scf` only in the code, and
`short` on `pes` refused (D56). The golden cases `adhesion_step_*` compare the
structures, `calc_type` and k-points of the four calculations and the database
writes with those of the Firetasks, for the three variants. Differences:
DEV-35 (the k-point density from the settings, not from `comp_params` of the
document), DEV-39 (the writes use the ids of the document of `match`); the
adhesion was never found done there, since `check_entry` was not passed
(A57), and here it is done when its entries and their provenance are current;
`structure.init.short` is written with the results, not before the
calculations. The distance of the interface of `pes_scf` with `regular` is
that of the function that stacks the slabs, as there (A86). Not ported:
`override`, `run_vasp`, `get_main_folder` (A47), `FT_SaveVASPOutputs` (the
files of each calculation stay in its directory) and the other `calc_type`
that `adhesion_energy` accepts at one's own risk.

## Step `ppes`

The perpendicular PES (PPES) is the energy of an interface as its two slabs
move apart or closer along z, rigidly. The step starts from the interface that
`adhesion` relaxed, moves the slab on top by each of the shifts of
`[interface.ppes]` and runs one static pw.x calculation for each, with no
atom free to move. It runs when listed in `[interface].steps`, and has its own
commands like the other steps with calculations:

```bash
triboworkflow prepare ppes
triboworkflow submit ppes
triboworkflow analyse ppes
```

### Which interface

The step waits for `adhesion` and, behind it, for its PES and `match`. One
run covers one kind and one site:

| Setting | Chooses | Entry read |
|---|---|---|
| `type` of `[interface.adhesion]` (`regular` or `short`) | the kind of interface, the one that `adhesion` computed | `structure.opt.<type>.interface_min` or `.interface_max` |
| `site` of `[interface.ppes]` (`min_site` or `max_site`) | the interface at the site of lowest energy or of highest energy | `interface_min` for `min_site`, `interface_max` for `max_site` |

The entry must be written by `adhesion` and current, otherwise the step is
blocked with what is missing. To compute the other site, change `site` and run
again: the calculations are other ones, and the results of the two sites stay
side by side in the document. For the other kind make another run, as for the
adhesion.

### Calculations

One calculation per shift, `ppes/<site>_<shift>`, with the shift in angstrom as
it is written in `shifts`: `ppes/min_site_-0.75`, `ppes/min_site_0.25`. All are
`scf` calculations (`calc_type` `slab_from_scratch`) of the relaxed interface
with the slab on top moved by the shift along z, a negative shift bringing the
slabs closer: shift 0 is the interface as `adhesion` left it. No atom is
fixed, whatever the relaxation of `adhesion` fixed. The k-point grid comes from
its density (`[k_points] mode = "kdens"` is required) and the pw.x input is
written as for every calculation of the workflow. With the 16 default shifts
([configuration.md](configuration.md)) a site needs 16 calculations.

The atoms to move are those of the slab on top, told by the slab each atom
belongs to and not by its position in the cell: the site property
`interface_region` (`bot_slab` or `top_slab`) that `match` gives to every atom of
an interface and that the pw.x adapter returns with the final structure. Each
shift moves the whole slab on top by the same distance along z, whatever the
thickness of the two slabs, the origin of the cell and whether the coordinates
are wrapped; the cell and the atoms of the bottom slab stay where they are. The
slabs are not told by their elements, which may be the same in both.

The slab of each atom is checked before any calculation is prepared. The
interface of the document must carry it, and must come from the input of the
calculation of the adhesion that gave it. The document does not keep that input
but the record of the calculation does (`adhesion/interface_min` or
`adhesion/interface_max`): the interface must have the same number of atoms,
the same species in the same order and the same slab for each atom (the
positions are not compared, since the calculation moved the atoms). Otherwise
nothing is prepared and the step says why; in a run it is `failed`, with the
message among its errors, and no job is submitted:

| Case | Message of the error |
|---|---|
| the interface carries no `interface_region` | `structure.opt.<type>.interface_min: the atoms carry no 'interface_region' (the slab each belongs to); run adhesion again` |
| a value other than `bot_slab` or `top_slab`, or no atom in one of the two slabs | `…: atom 2 is of the slab 'middle_slab', not 'bot_slab' or 'top_slab'`, `…: no atom belongs to the slab 'top_slab'` |
| the record of the adhesion is missing, or has no input structure, or the input carries no `interface_region` | `<system>: the record adhesion/interface_min is missing: …; run adhesion again` |
| the number of atoms, their species in order or the slab of an atom differ between the interface and the input | `…: the interface has 62 atoms and the input of adhesion/interface_min has 63; …`, `…: atom 3 is of the slab 'top_slab' in the interface and of the slab 'bot_slab' in …` |

Results computed with another selection of the atoms are not reused: the
structures of the calculations change where the selection does, and so do their
fingerprints, so a step whose results were computed before is no longer done and
`prepare ppes --replace` computes it again. Where the selection by position
picked the slab on top (the slabs thin compared with the cell, the contact plane
at the origin) the structures, and the results, are the same.

### Analysis

`analyse ppes`, or the orchestrator once every calculation is completed, uses
the results only when each calculation is complete with the fingerprint that
the settings give now, and all share one energy model (engine,
pseudopotentials, cutoffs, k-points, smearing, spin, vdW): energies of
different models are never combined, and the step stops with the calculations
at fault and writes nothing. The energies are not combined with those of the
adhesion either. Then it writes, with `<type>` the `type` of
`[interface.adhesion]` and `<site>` the `site` of `[interface.ppes]`:

| Entry of `system.json` | Content |
|---|---|
| `ppes.<type>.data.<site>.shift_<shift>` | the results of each calculation, in `output` (`nsites`, `density` in g/cm^3, `energy` and `energy_per_atom` in eV, `forces`, `stress`, `dir_name`, `task_id`, `task_label`, and the final `structure`; the keys that pw.x does not give are null) and the input `structure`; the key has a comma for the point of the shift (`shift_-0,75`) |
| `ppes.<type>.energy.<site>.ppes_ev` | `[shift, energy]` for each shift, the total energy of the cell in eV |
| `ppes.<type>.energy.<site>.ppes_jm2` | the same, per area of the cell of the final structure, in J/m^2 |
| `ppes.<type>.energy.<site>.uber` | only with `fit = "uber"`: `g`, `l`, `sigma_g`, `sigma_l` |

The energy is the total energy of the cell, **not referred to the lowest
one**. Everything is written together, at the end: when any part fails,
nothing is written. Before writing, the two entries of the type and site run
(`data.<site>` and `energy.<site>`) are emptied, so that the shifts or the fit
of an earlier analysis do not stay under the provenance of this one; the other
site, the other type and the entries of the other steps are not touched. Each of
the two entries records its provenance: the parameters of the step (type, site,
shifts, fit, the `calc_type`, the k-point density), the calculations with
their fingerprints and the results used, and the content of the interface read.

The fit is the universal binding energy relation (UBER). It is made on the
shifts and the energies in eV, and only on the shifts that are zero or
positive, so:

- `g` is the depth of the curve in **eV per cell**, not in J/m^2, `l` is its
  length in **angstrom**, and `sigma_g` and `sigma_l` are their standard
  deviations, in the same units;
- with three shifts that are zero or positive the fit runs but the covariance
  cannot be estimated: the deviations are infinite and the step says so with a
  warning (they are written as such);
- with fewer than three it fails, and so does the analysis: it names the fit
  and the number of shifts it had, writes nothing and keeps the cause of the
  error; list more shifts or use `fit = "none"`;
- with four or more the deviations are finite.

The energies of the fit are referred to the lowest of them, which is the zero
of the curve: the offset is not a parameter of the fit. Keep the shift 0 among
the shifts (the default list has it), so that the lowest point is the minimum
of the curve. Without it the lowest point may lie above the minimum and `g`
comes out a little smaller: on a Ni(111)/Ni(111) with shifts from 0.1 Å,
3.699 J/m^2 against 3.749 J/m^2 with the offset left free on the same points.

| File, in `systems/<system>/ppes/` | Content |
|---|---|
| `ppes_<type>_<site>.output` | text: the system and the time; `[interface.ppes]` and `[interface.adhesion]`; the distance between the slabs of the interface relaxed by the adhesion (the lowest atom of the top slab minus the highest atom of the bottom slab, Å), the adhesion energy of the site and the energies of the two slabs alone of the adhesion (`data.bot_slab`, `data.top_slab`); one row per shift: `shift`, `distance` (that distance plus the shift, Å), `energy_eV` and `energy_Jm2` (as in the entries), `adhesion_Jm2` (`energy_Jm2` minus its value at the shift 0 plus the adhesion energy of the site), `separated_Jm2` (`energy_eV` minus the energies of the two slabs alone, per area); with the fit, `g` (also in J/m^2), `l`, `s0` (the shift of the minimum of the curve) and the deviations |
| `ppes_<type>_<site>_<name>.png`, `.pdf` | the PPES: `adhesion_Jm2` of each shift against the distance between the slabs, or `separated_Jm2` without the shift 0, with the UBER curve when fitted; the figure of the article as that of `plotpes` (8.5 cm, serif, 600 dpi and PDF) |

The adhesion energy at a distance is the energy of the shift referred so that
the shift 0, the interface relaxed by the adhesion, has the adhesion energy of
the site (`adhesion.<type>.<site>`): the curve goes from that value towards
zero as the slabs part. Without the shift 0 among the shifts `adhesion_Jm2`
is `nan` (the original workflow stops), and the figure gives `separated_Jm2`,
E(shift) − E(bot_slab) − E(top_slab): each point where its calculation puts
it, referred to the slabs apart as the adhesion energy is, going towards zero
as the slabs part. With the shift 0 the two columns differ only by the
difference between the scf of the shift 0 and the relaxation of the adhesion
on the same geometry. The slabs are subtracted only when their records share
the energy model of the shifts; otherwise `separated_Jm2` is `nan`, a warning
says why, and the figure gives ΔE, the energy above the lowest one. When the
slabs of the atoms cannot be told, the distance is `nan` and the figure is
against the shift. `s0` comes from the same fit run again on the same energies, whose
`g` and `l` must be those written. The file and the figure are written with the
entries, in the same save.

### Message

```text
<system>: ppes: <type> PPES at <site>, <n> shifts of the slab on top from <min> to <max> angstrom (slab_from_scratch)
<system>: total energy per area: lowest <energy> J/m^2 at the shift <shift>, highest <energy> J/m^2 at the shift <shift>
<system>: fit uber: g = <g> +- <sigma_g> eV per cell, l = <l> +- <sigma_l> angstrom
<system>: table of the PPES in <path of the .output>, figure in ppes_<type>_<site>_<name>.png and ppes_<type>_<site>_<name>.pdf
```

The third line is `no fit (fit = "none")` without the fit. The energies have
6 decimals. What the code that builds the structures prints goes to the log at
debug level only.

### When the step runs again

The step is done when its two entries exist, their provenance is the one
that the settings, the calculations and the interface read give now, and its
text file and figure exist (a run analysed before they were added is analysed
again once, from the calculations already done). It is not
done, and its analysis stops with the steps to run first, when `adhesion`, the
PES it reads or `match` is not done and current: the provenance holds the
content that each step read, not whether that content is still current.

- Changing only `fit` computes nothing again: the fingerprints of the
  calculations do not depend on it, so no calculation is prepared or
  submitted, and the step only analyses the same results anew.
- Changing `shifts` or `site` makes the step not done and asks for the
  calculations of the shifts or of the site that are new; those that stay keep
  their results.
- Changing `kdens` or a parameter of the calculations (e.g. `ecutwfc`), or
  analysing `adhesion` again (a new interface), changes the calculations
  already prepared: `prepare ppes` stops with the list and `prepare ppes
  --replace` prepares them again.
- New results of a calculation, run again with the same input, make the step
  run again at the next `analyse` or pass.

Notes
-----
To remove: port of TribChem's `FT_StartPPES` (with
`FireTaskInterface.query_interface`), `InterfaceWF.calculate_ppes`,
`generate_ppes_inputs`, the `FT_MoveTagResults` of its calculations and
`FT_FitPPES`. The golden cases `ppes_step_*` compare the structures, `calc_type`
and k-points of the calculations and the database writes, the energies and the
fit included, with those of the Firetasks, at both sites and with both kinds;
the fit of the step on the files of `data/homogeneous/ppes_data` is compared
with the golden values of the fit function (`uber_ppes_data`). Differences:
DEV-35 (the k-point density from the settings, not from `comp_params` of the
document), DEV-39 (the writes use the ids of the document of `match`), DEV-43
(the two entries of the type and site run are emptied before the writes;
TribChem merged the new keys into the old ones). TribChem's command line never
passed the fit, so no fit was run (A88): `fit = "none"` is the default here
too. The fit function works only with `"uber"` (A06, A89), and the other names
are refused when the settings are read. The shifts of its command line are the
default ones, with the jump over 2.5 (A90) filled in here (DEV-48). The type of the PPES was an option
independent of the adhesion in TribChem; here it is the one of
`[interface.adhesion]`, and the PPES of a site was skipped there once the other
site was done (A59), where here "done" is the entries of the site with their
provenance (D57). TribChem chose the atoms to move by their fractional z, once
wrapped into the cell, below one half: the slab on top only while each slab lies
in one half of the cell, otherwise a slab thicker than half the cell was
deformed (a Cu(111)/Al(111) interface with slabs of different thickness moved 82
of the 105 atoms of the slab on top) and, with the origin moved by half a cell,
the bottom slab was moved (A91). Here the atoms are chosen by the slab each
belongs to and checked against the input of the adhesion (DEV-44); the rest of
the operations on the structures, the translation of the atoms and the input set
among them, are the original ones. Not ported: `override`, `run_vasp`, `get_main_folder`
(A47), `FT_SaveVASPOutputs`, the other values of `ppes_type` and the figure and
the csv of the PPES.

## Step `charge`

The charge displacement of an interface is the charge that the contact moves
between its two slabs: the density of the interface minus those of its two
slabs, computed in the same cell with the atoms where they are in the interface,
averaged in the plane and integrated in the region between the slabs. The step
starts from the interface that `adhesion` relaxed and runs three static pw.x
calculations, each followed by pp.x, which writes the charge density of the
calculation ([qe_charge.md](qe_charge.md)). It runs when listed in
`[interface].steps`, and has its own commands:

```bash
triboworkflow prepare charge
triboworkflow submit charge
triboworkflow analyse charge
```

### Which interface

The step waits for `adhesion` and, behind it, for its PES and `match`. One run
covers one kind and one site, chosen as for `ppes`:

| Setting | Chooses | Entry read |
|---|---|---|
| `type` of `[interface.adhesion]` (`regular` or `short`) | the kind of interface, the one that `adhesion` computed | `structure.opt.<type>.interface_min` or `.interface_max` |
| `site` of `[interface.charge]` (`min_site` or `max_site`) | the interface at the site of lowest energy or of highest energy | `interface_min` for `min_site`, `interface_max` for `max_site` |

The entry must be written by `adhesion` and current, otherwise the step is
blocked with what is missing. To compute the other site, change `site` and run
again: the calculations are named after the site, so they are other ones, and
the results of the two sites stay side by side in the document. For the other
kind make another run. The other setting of the table, `operations`, is the
algebra of the three densities (*Analysis*).

### Calculations

Three calculations, `charge/<site>_interface`, `charge/<site>_bot_slab` and
`charge/<site>_top_slab`: `charge/min_site_interface`. All are `scf`
calculations (`calc_type` `slab_from_scratch`) of the same cell, none with atoms
fixed, of the interface relaxed by `adhesion`, of its bottom slab and of its top
slab, the slabs with their atoms where they are in the interface. The interface
is first brought around z = 0, where the two slabs touch (the atoms beyond the
middle of the cell lose one cell along z: the interface that comes back from a
relaxation can have its bottom slab in the upper half of the cell), and the
three structures are then moved by half a cell along z, without wrapping any
atom, so that the contact plane is in the middle of the cell. The k-point grid
is that of the interface for the three (`[k_points] mode = "kdens"` is
required, and the same cell means the same grid), and the pw.x input is written
as for every calculation of the workflow.

Each calculation also gives its charge density: pp.x runs after pw.x in the same
job and writes `density.filplot` ([qe_charge.md](qe_charge.md)). That needs
`[execution] pp_command` and a `disk_io` with which pw.x writes the charge
density, otherwise nothing is prepared and the error says so. A record of these
calculations is complete only with the density `ok`.

The two slabs are told by the slab each atom belongs to and not by the sign of
z: the site property `interface_region` (`bot_slab` or `top_slab`) that `match`
gives to every atom of an interface and that the pw.x adapter returns with the
final structure, checked before any calculation is prepared as for `ppes`
(*Step `ppes`*): the interface of the document must carry it, with the atoms,
the species in order and the slab of each atom of the input of the calculation
of the adhesion that gave it, which the record of that calculation keeps. A
slab thicker than half the cell does not change the atoms of each fragment.
Otherwise nothing is prepared and the step says why, with the same messages as
`ppes`; in a run it is `failed`, with the message among its errors, and no job
is submitted.

The region between the slabs, where the density is integrated, is found from
the interface around z = 0: from the highest atom below the contact plane to the
lowest above it. That needs the contact plane at z = 0 once the interface is
brought around it, as the interfaces of `match` have it. When an atom lies
exactly at z = 0 (on neither side of the plane, where the original stops too),
or the highest atom below it is not of the bottom slab, or the lowest above it
is not of the top slab, or no atom lies on one side, the step stops, prepares
nothing and says so:

```text
structure.opt.regular.interface_min: the contact plane of the slabs cannot be placed at z = 0 once the interface is brought around it (the highest atom below z = 0 (atom 10) is of the slab 'top_slab'; …): the region between the slabs cannot be told
structure.opt.regular.interface_min: the contact plane of the slabs cannot be placed at z = 0 once the interface is brought around it (the plane z = 0 passes through the atoms 23, on neither side of it): the region between the slabs cannot be told
```

Results computed with other atoms in a fragment are not reused: the structure of
a fragment changes with its atoms, and so does its fingerprint, so a step whose
results were computed before is no longer done and `prepare charge --replace`
computes it again.

### Analysis

`analyse charge`, or the orchestrator once the three calculations are completed,
uses the results only when each calculation is complete with the fingerprint
that the settings give now and its density is `ok`, the three share one energy
model (engine, pseudopotentials, cutoffs, k-points, smearing, spin, vdW), and
the three densities are on the same grid, in the same cell, from the same
cutoffs: otherwise the step stops with the calculations or the differences at
fault and writes nothing. Then it writes, with `<type>` the `type` of
`[interface.adhesion]`, `<site>` the `site` of `[interface.charge]` and `<part>`
one of `interface`, `bot_slab` and `top_slab`:

| Entry of `system.json` | Content |
|---|---|
| `charge.<type>.data.<site>.<part>` | the results of the calculation (`nsites`, `density` in g/cm^3, `energy` and `energy_per_atom` in eV, `forces`, `stress`, `dir_name`, `task_id`, `task_label`; the keys that pw.x does not give are null) and its final `structure` |
| `charge.<type>.average.<site>.<part>.<axis>` | `[x, density]` for the density averaged in the plane perpendicular to the axis `x`, `y` or `z`: `x` in angstrom, from the origin of the cell and, for z, from the contact plane (half a cell less), the density in e/angstrom^3 |
| `charge.<type>.displacement.<site>.z.interface` | `integral` and `width`: the average of the absolute value of the planar average of the combined density in the region between the slabs, in e/angstrom^3 (the integral divided by the width), and the width of that region in angstrom |
| `charge.<type>.displacement.<site>.z.all` | the same over the whole cell |
| `charge.<type>.displacement.<site>.z.grid` | `[x, density]` of the combined density averaged in the plane, `x` as in the averages of z |
| `charge.<type>.displacement.<site>.z.rescale` | 1000, the number of points of the integration |

The combined density is that of the interface with the density of the bottom
slab and then that of the top slab combined by the two `operations` of
`[interface.charge]`, `"-"` and `"-"` by default: the interface minus the bottom
slab minus the top slab. The integration range, the axis (z) and the number of
points are not settings. The abscissa of the curves is `linspace(0, L, n)` for a
grid of `n` points along a vector of length `L`, as in the original, although the
points of a periodic grid are at `k L / n`. Everything is written together, at
the end: when any part fails, nothing is written. The keys are fixed, so there
is nothing to empty first. Each of the three entries (`data.<site>`,
`average.<site>` and `displacement.<site>`) records its provenance: the
parameters of the step (type, site, operations, `calc_type`, range of the
integration, number of points, k-point density), the calculations with their
fingerprints and the results used, the content of the interface read, and the
digests of the three files of the densities, which the results of the records do
not cover.

| File, in `systems/<system>/charge/` | Content |
|---|---|
| `charge_<type>_<site>.output` | text: the system and the time; `[interface.charge]` and `[interface.adhesion]`; the region between the slabs along z (contact plane at 0); the integrals and widths of the entries; one row per point of the grid along z: `z`, the planar averages of the densities of the interface and of the two slabs and the planar average of the charge displacement (e/Å^3) |
| `charge_<type>_<site>_<name>.png`, `.pdf` | the planar average of the charge displacement against z, the contact plane at 0, the region between the slabs (the range of the integral) shaded; the figure of the article as that of `plotpes` |
| `charge_<type>_<site>_<name>.cube` | the charge displacement in three dimensions, in e/bohr^3, on the grid of the densities and with the atoms of the interface, in the cell of the calculations (the contact plane at half the cell): a Gaussian cube file, which VESTA and OVITO read (OVITO, free version: the modifier *Create isosurface* on the voxel grid, one positive and one negative level; VESTA: the isosurfaces of the volumetric data) |

The file of the cube holds the whole grid, about 13 bytes per point (34 MB
for 72 x 72 x 500 points; writing the figure and the cube took about 15 s). The three files are written with the entries, in the
same save.

The analysis reads three text files and works on arrays of their size: on a
grid of 4 million points (100 x 100 x 400) it takes about 4 seconds and about
0.5 GiB over what the process already held, measured on synthetic files; it runs
in the orchestrator like the other steps with calculations, not by hand. The
figure and the cube file add the time of writing them.

### Message

```text
<system>: charge: <type> charge displacement at <site>: interface <op> bottom slab <op> top slab (slab_from_scratch)
<system>: integral of the planar average of the difference, over the region of the interface (<width> angstrom): <integral> e/angstrom^3; over the cell: <integral> e/angstrom^3
<system>: table in charge_<type>_<site>.output; figure and cube file in <folder of the step>/
```

What the code that builds the structures prints goes to the log at debug level
only.

### When the step runs again

The step is done when its three entries exist, their provenance is the one
that the settings, the calculations, the interface read and the files of the
densities give now, and its text file, figure and cube file exist (a run
analysed before they were added is analysed again once, from the calculations
already done). It is not done, and its analysis stops with the steps to run
first, when `adhesion`, the PES it reads or `match` is not done and current. It
is not done either when a file of a density is gone or has changed.

- Changing only `operations` computes nothing again: the fingerprints of the
  calculations do not depend on it, so no calculation is prepared or submitted,
  and the step only analyses the same results anew.
- Changing `site` makes the step not done and asks for the three calculations of
  the other site; those of the site left keep their results and entries.
- Changing `kdens` or a parameter of the calculations (e.g. `ecutwfc`), or
  analysing `adhesion` again (a new interface), changes the calculations
  already prepared: `prepare charge` stops with the list and `prepare charge
  --replace` prepares them again.
- New results of a calculation, run again with the same input, make the step
  run again at the next `analyse` or pass.

Notes
-----
To remove: port of TribChem's `FT_StartChargeDisplacement` (with
`FireTaskInterface.query_interface`), `ElectronicsWF.charge_displacement`,
`generate_chargedisp_inputs`, the `FT_MoveTagResults` of its calculations,
`FT_AverageCharge` and `FT_ChargeDisplacement`. The golden cases
`charge_step_*` compare the structures, k-points and range of integration of
the calculations and the database writes, the planar averages and the
displacement included, with those of the Firetasks, on the lowest site of the
relaxed PES, on the highest site with the interface wrapped into the cell and on
the lowest site of the static PES with reduced slabs; the densities reach the
original as CHGCAR files and the step as pp.x files, so the numbers of the
analysis agree to the digits of the files (D32). Differences: DEV-35 (the k-point
density from the settings, not from `comp_params` of the document), DEV-39 (the
writes use the ids of the document of `match`), DEV-45 (the two fragments are the
slabs, told by the slab each atom belongs to and checked against the input of the
adhesion). TribChem took them with `decompose_structure`, by the sign of z once
`fix_interface` had brought the atoms beyond half the cell below the origin: with
the slab on top thicker than half the cell some of its atoms landed in the bottom
fragment, so the density of the "slab" had an atom of another material and the
difference did not remove the charge of the slabs, without an error (A92).
`fix_interface` is still used to bring the interface around z = 0, as in the
original; it moves atoms by a cell vector, which does not change a periodic
calculation. The operations and the site came from the command line (`-op`,
`-s`); the integration range (`integrate_in`), the axis and the number of points
were not options, and an `integrate_in` given made the workflow fail (A32); the
number of points is 1000 in `defaults.json` and 10000 in the signatures of the
functions (A93). The type of the charge was an option independent of the
adhesion in TribChem; here it is the one of `[interface.adhesion]`, and the
charge of a site was skipped there once the other site was done (A59), where
here "done" is the entries of the site with their provenance (D59). Not ported:
`to_plot` (the figure), `override`, `run_vasp`, `get_main_folder` (A47),
`FT_SaveVASPOutputs`, the `gunzip` and `rm` of the CHGCAR files and the
analysis of `analyzer.py` (Q18, [qe_charge.md](qe_charge.md)).
