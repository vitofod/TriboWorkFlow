# Tutorial: a Ni(111) slab on a Ni(111) slab

This tutorial takes you through one complete run of the interface workflow, from the two
slab files to the figures, on a small system: a Ni(111) slab placed on another Ni(111) slab.
You run it on a cluster with Quantum ESPRESSO (QE) and Slurm, with the files of
[`examples/ni_ni/`](../examples/ni_ni/). Every command is given, together with what you
should see and what to do when you do not.

The tutorial follows the order of the [user guide](user_guide.md), which is the manual:
each part of this page points to the section of the guide that explains every setting and
every command of that part. When a detail is not here, look there; the reference documents
[`configuration.md`](configuration.md), [`cli.md`](cli.md), [`execution.md`](execution.md)
and [`interface.md`](interface.md) hold the rest.

The software is pre-alpha and the examples assume Slurm. Conventions: `<name>` is something
you fill in; `$RUN` is the folder of the run.

## Contents

1. [The task](#1-the-task)
2. [Before you start](#2-before-you-start)
3. [The run folder, the slab and the bulk modulus](#3-the-run-folder-the-slab-and-the-bulk-modulus)
4. [The settings file](#4-the-settings-file)
5. [The jobscripts](#5-the-jobscripts)
6. [First stage: the match](#6-first-stage-the-match)
7. [Second stage: the complete chain](#7-second-stage-the-complete-chain)
8. [Following the run, and when it stops](#8-following-the-run-and-when-it-stops)
9. [Collecting and reading the results](#9-collecting-and-reading-the-results)
10. [Where to go next](#10-where-to-go-next)

## 1. The task

*User guide: section 1.*

Two slabs of the same material are stacked into an interface. The workflow strains them to
a common cell, computes with `pw.x` how the energy of the interface depends on their lateral
position and on their distance, and derives from it the quantities of tribology:

| Question | Step | What you get |
|---|---|---|
| Which interface is computed? | `match` | the common cell, the strain of each slab, the lateral positions to compute |
| How does the energy change when one slab slides on the other? | `pes`, `pes_scf` | the potential energy surface (PES), with the atoms relaxed along z (`pes`) or static (`pes_scf`) |
| What does the whole surface look like? | `plotpes`, `plotpes_scf` | the interpolation of the PES over the cell, with its figure |
| How much does it take to slide? | `shear` | the shear strength along three minimum energy paths |
| How strongly do the slabs stick? | `adhesion` | adhesion energy and work of separation at the sites of lowest and highest energy |
| How does the energy change with the distance? | `ppes` | the perpendicular PES at one site, with a fit of the universal binding energy relation (UBER) |
| How does the charge move when the slabs meet? | `charge` | the charge displacement at one site, as a planar average and as a cube file |

The steps depend on each other as follows:

```mermaid
flowchart LR
    match --> pes --> plotpes --> shear
    match --> pes_scf --> plotpes_scf
    pes --> adhesion
    pes_scf -.-> adhesion
    adhesion --> ppes
    adhesion --> charge
```

`adhesion` waits for the PES chosen in `[interface.adhesion]` (`pes` or `pes_scf`, dotted
line). The orchestrator starts a step as soon as the steps it needs are done, and the steps
that are ready at the same time run together.

**The system.** The slab of the tutorial, `Ni_111_2x2.pwi`, is a Ni(111) slab of four layers,
with a 2×2 surface cell of 16 atoms. It stands twice in `config.toml`: one copy is the
bottom slab and the other the top one. The interface has 32 atoms. With such a small cell
the whole chain needs a few calculations per step.

**The cost.** In the run that the example comes from, each calculation job used one node with
four GPUs, four MPI tasks of eight cores each, and a limit of 30 minutes. No job ran for more
than 21 minutes: the longest were the relaxations of `pes` (about 20 minutes) and the shifts of
`ppes` (about 20 minutes); `pes_scf`, `adhesion`, `charge`, `shear` and the interpolations
took between 2 and 14 minutes. On a CPU-only machine take more time and more nodes.

## 2. Before you start

*User guide: section 2.*

You need:

- Linux, Python 3.12 and `git`, on the machine from which you run the workflow: the login
  node of the cluster;
- `pw.x` and `pp.x` of QE 7.1, 7.2 or 7.3, reachable from a jobscript (a module, or a
  path). The tutorial was run with QE 7.2;
- the pseudopotential of Ni, `Ni.pbe-n-rrkjus_psl.0.1.UPF`: an ultrasoft PBE pseudopotential
  of the PSlibrary 0.1 set. Put it in a folder of the cluster and keep its **absolute
  path**: you give it as `pseudo_dir` (part 4);
- a Slurm account and partition, and a parallel filesystem for the runs.

Install `triboworkflow` in a virtual environment that the compute nodes can see, as in
section 2 of the user guide (route A, the locked environment, is the preferred one), and
check it:

```bash
source $HOME/venvs/triboworkflow/bin/activate
triboworkflow -v
```

Activate the environment in every new shell, and in the jobscripts (part 5): the jobs run
`triboworkflow` code.

## 3. The run folder, the slab and the bulk modulus

*User guide: section 4.*

A run is one folder with `config.toml` in it: every command works on the current folder, or
on the one given with `-r DIR`. One run is one interface. Make it on the parallel filesystem
and copy the files of the example into it:

```bash
mkdir -p <parallel-fs>/runs/Ni-Ni && cd <parallel-fs>/runs/Ni-Ni
cp <clone>/examples/ni_ni/{config.toml,jobscript.sh,analysis.sh,Ni_111_2x2.pwi} .
```

Everything the program writes stays inside this folder.

### The slab

The workflow takes the two slabs as they are: it does not relax them. `Ni_111_2x2.pwi` holds
the structure of a slab that was relaxed with `pw.x` (PBE, the pseudopotential above, cutoffs
of 60 and 480 Ry): the cell (4.99 Å, with an angle of 60° between `a` and `b`, and 24.95 Å
along `c`, the slab with its vacuum), the 16 atomic positions in ångström, and the species
with its mass and the name of its UPF file. It is a pw.x input in format, but it has only
what the workflow reads, and it is not meant to be run with `pw.x`. From a `pwi` the workflow
takes the cell (`CELL_PARAMETERS` with `ibrav = 0`), the positions and the species; the mass
and the name of the pseudopotential are used when `config.toml` asks for them (`"auto"`).

With your own slabs, the file can be a `pwi` like this one, the `pwo` of the relaxation itself
(the workflow reads the final structure of its last run, if that run finished with a converged
SCF and a converged geometry; the file is larger, hundreds of kilobytes), or an `extxyz`, `cif`,
`poscar` or `json` file. What the workflow requires of a slab (the `c` axis perpendicular to
`a` and `b`, element symbols as labels, the constraints, the magnetization) is in section 4
of the user guide and in [structures.md](structures.md). Two points matter for the
quality of the result:

- **Relax the slab with the settings of the workflow.** The workflow uses the cutoffs, the
  smearing and the pseudopotentials of `config.toml` for every calculation. A slab relaxed with
  other settings has the lattice constant and the interlayer distances of those settings, not of
  these. (The slab of the tutorial was relaxed with the cutoffs and the pseudopotential of the
  run and a Gaussian smearing of 0.01 Ry, not the Marzari–Vanderbilt smearing of `config.toml`:
  good for a tutorial, not for a quantitative work.)
- **Mind the number of layers.** The slab of the tutorial has four. The interface has the
  atoms of both slabs, and the number of atoms sets the time and the memory of every
  calculation: it is the main lever on the cost.

### The bulk modulus

`config.toml` asks for the bulk modulus of each material (`bulk_modulus`, in GPa) because
`set_bm = true`: the strain that takes the two slabs to their common cell is shared between
them in proportion to these values, and the stiffer slab is strained less. The values come
from you: from a fit of the energy against the volume of the bulk, done with the same
settings, or from a database (for example the Voigt–Reuss–Hill modulus that Materials
Project gives from the elastic tensor). In this tutorial the two slabs are the same, so the
strain weights are equal and the value does not change the result; with two different
materials it does.

### The pseudopotentials

Put the UPF files in one folder and give its **absolute** path as `pseudo_dir`. `pw.x` runs
inside the folder of each calculation, so a relative path would be read from there; `check`
warns of it and, when the folder exists on the machine where you run it, tells you if a
file is missing.

## 4. The settings file

*User guide: section 5; every key: [configuration.md](configuration.md).*

`config.toml` is the only file you edit that matters. Open the one of the example and go
through it; it is commented, and the keys fall in four groups.

**The workflow: `[interface]` and its tables.**

- `steps` lists the steps to run. For the first run you will write only `["match"]` (part 6).
- `engine = "qe"`: the engine of the steps that run calculations.
- `set_bm = true`: the strain weights are the bulk moduli.
- `[[interface.slabs]]`, twice: `file` is the slab file, `id` its name (letters, digits, `-`
  and `.`, no `_`: the system is `<id1>_<id2>`, here `Ni111_Ni111`, and its folder
  `systems/Ni111_Ni111`), `miller` its Miller indices (required: the file does not say) and
  `bulk_modulus`.
- `[interface.inter_params]`: how the two slabs are matched. `max_area` (Å², 160 here) is
  the largest area of the interface cell; `interface_distance` (Å) is the distance between
  the two slabs, also in the calculations of the two PES; `max_length_tol` and
  `max_area_ratio_tol` are the tolerances on the lengths of the lattice vectors and on the
  ratio of the areas of the two cells. If no match is found, `max_area` and the two
  tolerances are multiplied by 1.01, then by 1.02, and so on (the factors accumulate), until
  a match is found; when the factor reaches 1.5 the step stops with an error.
- `[interface.pes_scf]`, `[interface.adhesion]`, `[interface.ppes]`, `[interface.charge]`,
  `[interface.shear]`: one table per step. They hold the choices of that step: the surface
  that `adhesion` reads (`pes` or `pes_scf`), the site of `ppes` and `charge` (`min_site` or
  `max_site`; one per run, change it and run again for the other), the shifts and the fit of
  `ppes`, the parameters of the minimum energy paths of `shear`. The values of the example are
  the defaults, except `fit = "uber"` in `[interface.ppes]`: the default is `"none"`, which
  writes the energies of the shifts and no fit.

**The calculation: `[namelists.*]`, `[[atomic_species]]`, `[k_points]`, `[qe]`.**

- The namelists are the template of every `pw.x` input. Their keys are written as you give
  them, and the keys you leave out take the `pw.x` defaults. The workflow sets
  `calculation`, `prefix`, `outdir`, `title` and `restart_mode` itself: do not write them.
  `pseudo_dir` is the placeholder you fill in; the cutoffs (`ecutwfc`, `ecutrho`), the
  smearing, `nspin = 2` and the convergence thresholds are the physics of the run. The
  values of the example are not recommendations: choose yours as for any `pw.x` calculation.
- `[[atomic_species]]`: one entry per element, in the order you want. `mass = "auto"` reads
  the mass from the slab file, `pseudopotential` is the name of the UPF file and
  `starting_magnetization` is yours: slab files do not carry it.
- `[k_points]` with `mode = "kdens"`: the grid comes from a density, `kdens` points per
  inverse angstrom of each reciprocal vector, once the cell of the interface is known.
  `ppes` and `charge` require this mode.
- `[qe] version`: the version of `pw.x` that you expect (7.1, 7.2 or 7.3), compared with the
  output of every calculation.

**The machine: `[execution]` and `[execution.<step>]`.**

- `scheduler = "slurm"`, `jobscript`, and the commands that start `pw.x` and `pp.x`
  (`run_command`, `pp_command`). `run_command` must agree with the resources of the
  jobscript: here four MPI tasks, hence `-np 4`. Nothing checks it: if they disagree, the
  jobs run badly and you find out from the output.
- `[execution.<step>]`: the `walltime` of the jobs of each step, and, for the steps that
  run calculations, `groups`, the number of jobs that work on the step at once. The
  walltime replaces any `--time` in the jobscript. A step without a walltime gets 24 hours,
  and a queue with a shorter limit refuses its jobs. `submit_options` (commented in the
  example) are options given as they are to `sbatch` for the jobs of one step, for example
  the queue.
- `[execution.analysis]` gives the analyses (`match`, `plotpes`, `plotpes_scf`, `shear`) their
  own, lighter jobscript.

**What you must change.** `triboworkflow check` reads the whole file and lists what is
still to fill in:

```bash
triboworkflow check
```

With the files of the example it prints, among other lines, the placeholders:

```text
Placeholders: namelists.CONTROL.pseudo_dir, jobscript.sh line 11: <account>, jobscript.sh line 12: <partition>, jobscript.sh line 22: <quantum-espresso>, jobscript.sh line 24: <path-to-the-environment>, analysis.sh line 12: <account>, analysis.sh line 13: <partition>, analysis.sh line 20: <path-to-the-environment>
```

Fill them in (part 5 for the jobscripts) and run `check` again until it says
`Placeholders: none`. `check` stops at the first error of the file, so a file with several
errors needs one run for each. It does not judge values that are not placeholders:
`run_command` against the jobscript, the partition, the modules and the walltimes are yours.

## 5. The jobscripts

*User guide: section 6.*

The program does not run `jobscript.sh` directly. For each group of jobs it **copies** it to
`jobs/<group>/jobscript.sh`, **adds a last line** that starts the worker (or the analysis)
and submits the copy with `sbatch --time=<walltime> --job-name=<step>_<name> …`. So a
jobscript holds only:

- the resources (`#SBATCH` lines: nodes, tasks, CPUs, GPUs, account, partition);
- the environment (`module load …`, `export …`);
- the activation of the virtual environment of `triboworkflow`;

and **no** line that runs `pw.x` or the worker, and no time limit you want to keep.

`jobscript.sh` of the example is for the calculations: one node, four tasks of eight cores,
four GPUs (a GPU build of QE; remove the `--gres` line for a CPU build), the OpenMP
variables, the module of QE and the environment of `triboworkflow`. Replace `<account>`,
`<partition>`, `<quantum-espresso>` and `<path-to-the-environment>`. `--ntasks-per-node=4`,
`OMP_NUM_THREADS=8` and the `-np 4` of `run_command` go together.

`analysis.sh` is for the analyses, which run Python only: no module of QE, one GPU where the
partition asks for one on every job, and the memory that `plotpes` and `shear` need. A QoS in
a jobscript holds for every step that uses it, the long analyses of a large cell included,
so give a short queue in the `submit_options` of the steps that fit in it, not here.

Run `check` again: it must now print `Placeholders: none`. For a first run that is all it can
tell you; the rest is in the output of the first jobs.

## 6. First stage: the match

*User guide: sections 3 and 8; [interface.md](interface.md), step `match`.*

Do not start with the whole chain. `match` runs no calculation, and what it finds decides the
cost of everything else: the size of the interface and the number of calculations of `pes` and
`pes_scf`. Run it alone and read its result first. In `config.toml` write

```toml
[interface]
steps = ["match"]
```

keeping the rest of the file, and run `check`:

```bash
triboworkflow check
```

```text
Settings: config.toml
Species read from the structure files: atomic_species[0].mass = 58.69 for Ni, read from Ni_111_2x2.pwi
Interface workflow, system Ni111_Ni111
Steps: match
Execution: scheduler slurm, default groups (of the steps without their own): 2
Jobs of the steps: match 00:30:00, 1 job
Placeholders: none
```

When the folder of `pseudo_dir` exists on the machine where you run `check`, it also tells
you if the UPF file is not in it: `Ni.pbe-n-rrkjus_psl.0.1.UPF not found there; pw.x stops at
the start of every calculation without them`. Nothing is checked on the machine that runs the
jobs, which may differ.

### The dry run

```bash
triboworkflow start --dry-run
```

runs the first pass of the orchestrator on a copy of the run, and shows what it would do
without submitting or leaving anything in the run:

```text
Group Ni111_Ni111.match.1: analysis of Ni111_Ni111/match in a job of its own
Jobs of the steps: match 00:30:00, 1 job
Dry run on a copy of the run, first pass only: nothing is submitted and nothing is left in the run; later passes, jobs and relaunches are not simulated
Ni111_Ni111/match: running (analysis in a job of its own, group Ni111_Ni111.match.1)
  job of the analysis: group Ni111_Ni111.match.1, folder jobs/Ni111_Ni111.match.1
Commands of the scheduler of the first pass: 1
  sbatch --time=00:30:00 --job-name=match_Ni ./jobs/Ni111_Ni111.match.1/jobscript.sh
```

Read the `sbatch` line: the walltime and the name of the job are the ones you chose, and the
jobscript is the copy that the job will use. The dry run does not ask the scheduler anything,
so an account or a partition that does not exist is found by `sbatch` at the first real
submission.

### The run

```bash
triboworkflow start
```

The command prints the walltime and the jobs of each step, then the state of the
orchestrator, and gives the shell back (you can log out):

```text
Orchestrator: running: pid <pid> on <login node> since <time>
```

The orchestrator submits one job for the match, looks at it every `polling_interval` seconds
(1800 in the example: the end of a job is registered at the next look, so up to half an hour
after it) and ends when nothing is left to do. In the meantime:

```bash
triboworkflow status
```

shows `match` as `running` and then as `completed`, and `Orchestrator: not running` when it is
over. The match of this tutorial takes a few minutes at most.

### Reading `match.output`

The result of the match is in `systems/Ni111_Ni111/match/`: the interface (`interface.extxyz`,
`interface.json`) and `match.output`, which sums it up. Open the interface in any viewer that
reads `extxyz`, for example `ase gui`, and read `match.output`:

```text
# Slabs: the one whose formula and Miller indices come first alphabetically is on top
#   top     slab 1, id Ni111, Ni(111), 16 atoms, strain weight 173.8, file Ni_111_2x2.pwi
#   bottom  slab 2, id Ni111, Ni(111), 16 atoms, strain weight 173.8, file Ni_111_2x2.pwi
#
# Matching parameters, requested and used: match found at attempt 1; max_angle_tol never enlarged
#   parameter                 requested           used
#   max_area                        160            160
#   interface_distance              2.2            2.2
#   max_angle_tol                   0.4            0.4
#   max_length_tol                 0.02           0.02
#   max_area_ratio_tol             0.05           0.05
#   strain_weight_1               173.8          173.8
#   strain_weight_2               173.8          173.8
#   best_match                     area           area
#
# The two slabs have the same cell: no supercell and no strain.
# cell                        a           b       gamma         area  cells  atoms
  top_cell             4.989620    4.989609   60.000059    21.560799      1     16
  top_supercell        4.989620    4.989609   60.000059    21.560799      1     16
  bottom_cell          4.989620    4.989609   60.000059    21.560799      1     16
  bottom_supercell     4.989620    4.989609   60.000059    21.560799      1     16
  interface            4.989620    4.989609   60.000059    21.560799            32
#
# slab                      a_%         b_%   gamma_deg       area_%
  top                   +0.0000     +0.0000     +0.0000      +0.0000
  bottom                +0.0000     +0.0000     +0.0000      +0.0000
#
# Interface: 32 atoms (Ni 32); vacuum around it 15 angstrom, cell c 29.174395 angstrom; distance between the slabs 2.2 angstrom
# High-symmetry points: 5 sites on the surface of the bottom slab, 5 on that of the top slab; 4 lateral shifts of the top slab (inter_unique) at 48 positions of the cell (inter_all)
# Every position of the cell is equivalent to a lateral shift.
# Calculations of pw.x: 4 in pes and as many in pes_scf, one per lateral shift.
```

(Excerpt: the comments that explain the tables are left out.) What to check, in this order:

1. **The slabs.** The ids, the number of atoms and the strain weights are the ones you
   meant, and the slab with the first formula and Miller indices (alphabetically) is on top.
2. **The parameters.** `used` equals `requested` when the match was found at the first
   attempt. A different value means that the workflow enlarged the tolerances to find a match,
   and the interface it found is looser than the one you asked for.
3. **The strain.** The two slabs are strained to their average cell, and the table gives the
   change of each slab. Here there is none, because the two cells are the same. With two
   different materials, read the strain of the lengths, of the angle and of the area: the
   workflow sets no limit on it, and whether a strain is acceptable is up to you.
4. **The size.** `interface` gives the atoms of every calculation: their number sets the
   cost of the whole run.
5. **The positions.** The four lateral shifts of the top slab are `ontop_1-ontop_1`,
   `ontop_1-bridge_1`, `ontop_1-hollow_1` and `bridge_1-hollow_1`. Each gets a calculation of
   `pes` and one of `pes_scf`; the other positions of the cell take the energy of the shift
   they are equivalent to. If the file lists positions that are equivalent to none, the PES
   has no energy there.

If the interface is not the one you wanted, change `[interface.inter_params]` or the slabs and
run `start` again: the match is made again, because its settings changed. If it is, go on.

## 7. Second stage: the complete chain

*User guide: section 8.*

Put the nine steps back in `config.toml`:

```toml
[interface]
steps = ["match", "pes", "pes_scf", "plotpes", "plotpes_scf", "shear", "adhesion", "ppes", "charge"]
```

The match is not made again: it is completed and its settings did not change, so the
orchestrator takes it as done. `check` now lists the jobs of the nine steps:

```text
Steps: match, pes, pes_scf, plotpes, plotpes_scf, shear, adhesion, ppes, charge
Jobs of the steps: pes 00:30:00, 1 jobs per group; pes_scf 00:30:00, 1 jobs per group; adhesion 00:30:00, 1 jobs per group; ppes 00:30:00, 1 jobs per group; charge 00:30:00, 1 jobs per group; match 00:30:00, 1 job; plotpes 00:30:00, 1 job; plotpes_scf 00:30:00, 1 job; shear 00:30:00, 1 job
Placeholders: none
```

and the dry run shows the first pass of the chain:

```bash
triboworkflow start --dry-run
```

```text
Group Ni111_Ni111.pes.1: 4 calculations of Ni111_Ni111/pes
Group Ni111_Ni111.pes_scf.1: 4 calculations of Ni111_Ni111/pes_scf
Ni111_Ni111/match: completed
Ni111_Ni111/pes: running
  calculations: 4 launched
Ni111_Ni111/pes_scf: running
  calculations: 4 launched
Ni111_Ni111/plotpes: waiting (waits for pes)
Ni111_Ni111/plotpes_scf: waiting (waits for pes_scf)
Ni111_Ni111/shear: waiting (waits for plotpes, pes)
Ni111_Ni111/adhesion: waiting (waits for pes)
Ni111_Ni111/ppes: waiting (waits for adhesion)
Ni111_Ni111/charge: waiting (waits for adhesion)
Commands of the scheduler of the first pass: 2
  sbatch --time=00:30:00 --job-name=pes_Ni ./jobs/Ni111_Ni111.pes.1/jobscript.sh
  sbatch --time=00:30:00 --job-name=pes_scf_Ni ./jobs/Ni111_Ni111.pes_scf.1/jobscript.sh
```

(The warnings that the `scf` calculations of `pes_scf` make one step, `nstep = 150 written
as 1`, are left out: `nstep` of the template is for the relaxations.) It is the picture of
section 1: `pes` and `pes_scf` start together, each in one job (`groups = 1`) that takes the
calculations of its step one after the other, and the other steps wait. A job whose walltime
is nearly over takes no more calculations (`max_seconds_margin`): the orchestrator then
submits another job for the rest, so a step can need more jobs than `groups`. Start:

```bash
triboworkflow start
```

and leave it. The orchestrator submits each step when the steps it needs are completed, and
you only look:

| When | What starts |
|---|---|
| at the first pass | `pes` and `pes_scf` |
| when `pes` is completed | `plotpes` and `adhesion` (`adhesion` waits for the PES that `[interface.adhesion]` names) |
| when `pes_scf` is completed | `plotpes_scf` |
| when `plotpes` is completed | `shear` |
| when `adhesion` is completed | `ppes` and `charge` |

In the run of the example, with the checks every 30 minutes, the chain took about two and a
half hours, apart from the relaunch of `charge` of part 8. The time between two steps is
mostly the wait for the next check, because the jobs are short. A shorter `polling_interval`
shortens it, at the price of more questions to the scheduler.

The first pass takes a few minutes before any job is in the queue (`squeue -u $USER` is
empty): the orchestrator writes the inputs of the calculations first.

## 8. Following the run, and when it stops

*User guide: sections 7, 8 and 10; [cli.md](cli.md); [execution.md](execution.md).*

### Following the run

```bash
triboworkflow status              # steps, their states, the calculations that need you
triboworkflow status --calcs      # every calculation, with its state, group and job
tail -f orchestrator.log          # one line per pass of the orchestrator
squeue -u $USER                   # the view of the scheduler
```

`status` reads the files: it shows the state saved at the end of the last pass, with its time,
and does not ask the scheduler. A job that has ended appears at the next pass. The log has one
line per pass, with the number of steps in each state, the jobs waiting, held or to check, and
the groups of jobs written in that pass (the numbers here are an example):

```text
Pass 12: steps 2 waiting, 1 running, 4 completed; jobs 4 waiting, 0 held, 0 to check; groups written 0
```

When the run is over, `status` shows every step `completed`:

```text
Steps (state saved <time>)
  match       completed  <time>
  pes         completed  <time>  calculations: 4 completed
  pes_scf     completed  <time>  calculations: 4 completed
  plotpes     completed  <time>  analysed in the job of group Ni111_Ni111.plotpes.1; job of the analysis: jobs/Ni111_Ni111.plotpes.1
  plotpes_scf completed  <time>  analysed in the job of group Ni111_Ni111.plotpes_scf.1; job of the analysis: jobs/Ni111_Ni111.plotpes_scf.1
  shear       completed  <time>  analysed in the job of group Ni111_Ni111.shear.1; job of the analysis: jobs/Ni111_Ni111.shear.1
  adhesion    completed  <time>  calculations: 4 completed
  ppes        completed  <time>  calculations: 16 completed
  charge      completed  <time>  calculations: 3 completed
```

The calculations are 4, 4, 4, 16 and 3 in `pes`, `pes_scf`, `adhesion`, `ppes` and `charge`:
the first two as `match.output` said; `adhesion` always has four and `charge` three, and `ppes`
has one per shift of `[interface.ppes]` (16 in the example).

A **group** is a folder `jobs/<system>.<step>.<k>`: the jobscript copy and the logs of the jobs
that were submitted together for the calculations of a step. The `groups` of `[execution]` is
how many jobs each group has, not how many groups a step has; a step with a second group
(`Ni111_Ni111.pes.2` in the example run) needed a second round of jobs for the calculations
that the first one did not reach.

### Stopping and resuming

`triboworkflow stop` ends the automation at the end of the pass, and the jobs go on;
`triboworkflow start` goes on from the files, recovers the jobs and never submits one twice.
Logging out stops neither the orchestrator nor the jobs. If the orchestrator disappears (a
login node that restarts), `status` says `pid … no longer runs`: nothing is lost, look at the
end of `orchestrator.log` and `start` again. The commands that change the run (`prepare`,
`relaunch`, `retry`, …) are refused while the orchestrator runs: `stop` first.

### Cases of the example run

The runs that tested the workflow, this example among them, met the cases below. Each is a
line of the table of section 10 of the user guide; here they are in the order of a first run.

- **`run_command` and the jobscript disagree.** The first attempt of the run had
  `mpirun -np 32` against `--ntasks-per-node=4`: `check` is silent about it, and the jobs
  started and ran badly. Look at the head of an `output.pwo`:
  `Number of MPI processes` and `Threads/MPI process` are the ones you meant, and
  `GPU acceleration is ACTIVE` on a GPU machine.
- **`pseudo_dir` relative or wrong.** pw.x did not find the pseudopotential: it runs inside
  the folder of each calculation, where `PSEUDO/` does not exist. Write the absolute path,
  `stop`, and `relaunch` takes the new value (the `pseudo_dir` of `config.toml` is read again at
  each relaunch):

  ```bash
  triboworkflow stop --wait 60
  triboworkflow relaunch --step pes --calc ontop_1-bridge_1
  triboworkflow start
  ```

  `--calc` is the **label** of a calculation, as `status --calcs` lists it (the id of a
  calculation is `<step>/<label>`; for `ppes` the label includes the shift, `min_site_1.5`).
  With `--step` alone, every calculation of the step that can run again does.
- **A queue that refuses the job.** A jobscript with the `--qos` of a short queue and a step
  with a longer walltime: Slurm refuses the submission, and `status` names the group. A `--qos`
  written in the jobscript holds for every step, so it belongs in the `submit_options` of the
  steps that fit it. The jobscript is the cause, and the group already has its own copy of it,
  `jobs/<group>/jobscript.sh`, written when the group was created: a change in the `jobscript.sh`
  of the run, or in `config.toml`, does not reach that copy, and `clear-refusal` only lets the same
  copy be submitted again. So:

  ```bash
  triboworkflow stop --wait 60
  # in jobs/<group>/jobscript.sh: remove the #SBATCH --qos line and keep the last line, the worker
  # in jobscript.sh of the run: remove the same line, for the groups written later
  # in config.toml: put the --qos in the submit_options of the steps that fit it, and fix the walltime
  triboworkflow clear-refusal <group>
  triboworkflow start
  ```

  The `submit_options` of a step are read from `config.toml` at each submission, so for them
  `config.toml` is enough. `clear-refusal` also gives a group none of whose jobs was submitted the
  walltime that its step has in `config.toml` now.
- **`pp.x` that did not start.** In `charge` the calculations of pw.x were completed, but
  `status` listed them as needing you, with `charge density failed: no "Program POST-PROC v."
  line: pp.x did not start, or this is not its output`. A wrong `pp_command` is the first thing
  to check. Fix it in
  `config.toml`, `stop`, and

  ```bash
  triboworkflow relaunch --step charge
  triboworkflow start
  ```

  runs pw.x and pp.x again, from scratch, in the three calculations. Never remove the folder
  of a calculation to run it again: the record and the history of its attempts would be lost.
- **An analysis that runs out of memory or time.** `match`, `plotpes`, `plotpes_scf` and
  `shear` are not submitted again by themselves. In the example run `plotpes` needed 1.4 GB
  and `shear` 0.9 GB; a larger interface needs more. Give the jobscript of the analyses more
  memory, or the step more time, then `triboworkflow retry <step>`.
- **A calculation that stops at its time limit** runs again by itself, with the walltime of its
  step doubled, up to `max_walltime`; one that does not converge runs again with more `nstep`
  and a lower `mixing_beta`. After two such stops, or past the third level of remedies, it needs
  you: the table of the user guide gives the commands.

### Changing settings after the first jobs

Walltimes, `groups`, `submit_options`, `run_command`, `pp_command`, the jobscripts and the
resources of the input (`pseudo_dir`) can change at any time: they do not alter a calculation,
and a relaunch takes the new values. Everything that alters the energy model (cutoffs,
pseudopotentials, `kdens`, smearing, the magnetization) does: the calculations already done
are not reused.

`triboworkflow prepare <step> --replace` moves the calculations of the step that differ from the
settings, with their attempts, to `replaced/`, and writes their new inputs. It computes nothing:
the calculations run when the orchestrator runs (`start`). And a step reads the results of the
steps before it: one whose prerequisite is not current is blocked, and says what it misses,

```text
Ni111_Ni111/adhesion: blocked (entries missing or not current: structure.opt.pes.min, structure.opt.pes.max; run the steps that compute them first)
```

so a change that reaches every step, such as `ecutwfc`, is applied from upstream to downstream,
each step once the steps it reads are completed again:

```bash
triboworkflow stop --wait 60
# edit config.toml
triboworkflow prepare pes --replace
triboworkflow prepare pes_scf --replace
triboworkflow start
```

When `status` shows `pes` and `pes_scf` completed, `stop --wait 60`, `prepare adhesion --replace`
and `start`; when `adhesion` is completed, the same for `ppes` and `charge`, which read it. The
analyses (`plotpes`, `plotpes_scf`, `shear`) have nothing to prepare: `status` shows their state
and the orchestrator evaluates them again at every pass. Only the steps that your change reaches
need this: changing only `fit` in `[interface.ppes]`, for example, computes nothing again, and the
step only analyses the same results anew.

### Analysing by hand

The analyses `match`, `plotpes`, `plotpes_scf` and `shear` run in a job of their own, with
`analysis.sh`, and the orchestrator never runs them on the login node. When you want one yourself,
in an interactive job on a compute node for example, stop the orchestrator and run

```bash
triboworkflow stop --wait 60
triboworkflow analyse plotpes
```

The command works from the files only: every calculation of the step must be done, with the
fingerprint that the settings give now, otherwise nothing is written and the error says what each
calculation misses. `analyse` is also the third phase of the steps with calculations (`adhesion`,
`ppes`, `charge`): it writes their tables and figures again from calculations that are done. For
the four analyses it is refused while their job may still run.

## 9. Collecting and reading the results

*User guide: section 9; [interface.md](interface.md) for each step; [run_report.md](run_report.md).*

### Copying the run

When `status` shows every step `completed`, write the accounting of the scheduler into the run
(the ids of the jobs are in `jobs/*/submitted.json`, key `job_ids`) and copy the run to your
computer, leaving out the scratch directories of pw.x:

```bash
# on the cluster
sacct -P -j <id1>,<id2>,… -o JobID,JobName,State,ExitCode,Elapsed,Timelimit,ReqMem,MaxRSS,NodeList > <path-of-the-run>/sacct.txt
# on your computer
rsync -a --exclude OUT/ <cluster>:<path-of-the-run>/ ./Ni-Ni/
```

The `OUT/` folders hold the wavefunctions: the run of the example is about 4 GB with them and
about 150 MB without. `charge` also leaves a large `density.filplot` in each of its calculations
(add `--exclude density.filplot` if you only want the results; the report below then gives
`not observed` for the charge densities).

A read-only report says, topic by topic, whether the files agree with what the program promises,
and what each job cost in time and memory. It runs nothing and writes nothing:

```bash
python tests/hpc/interface_check.py report ./Ni-Ni --sacct ./Ni-Ni/sacct.txt
```

(from the clone, with the environment active). Each topic gets a verdict: `ok`; `note`, a
difference to look at; `not observed`, what the run did not show; `PROBLEM`, an inconsistency of
the files, and then the exit status is 1. Read it before the results.

### What is where

Everything of the system is in `systems/Ni111_Ni111/`. `system.json` holds the entries of every
step (energies, structures, fits), each with its provenance; the other files are written next
to the calculations:

| Step | Files in `systems/Ni111_Ni111/` |
|---|---|
| `match` | `match/match.output`, `match/interface.extxyz`, `match/interface.json` |
| `pes`, `pes_scf` | `pes/<label>/`, `pes_scf/<label>/`: `input.pwi`, `output.pwo`, `structure_out.extxyz`, `trajectory.extxyz`, `record.json` of each calculation |
| `plotpes`, `plotpes_scf` | `plotpes/pes_Ni111-Ni111.png` and `.pdf`; `pes_Ni111-Ni111_points.png` |
| `shear` | `shear/shear.output`; `shear/mep_Ni111-Ni111.png` and `.pdf`; `shear/mep_profile_Ni111-Ni111.png` and `.pdf` |
| `adhesion` | `adhesion/adhesion_regular.output` |
| `ppes` | `ppes/ppes_regular_min_site.output`; `ppes/ppes_regular_min_site_Ni111-Ni111.png` and `.pdf` |
| `charge` | `charge/charge_regular_min_site.output`; `…_Ni111-Ni111.png` and `.pdf`; `…_Ni111-Ni111.cube` |

The text files start with the system, the time and the stamp of the analysis that wrote them
(`triboworkflow analysis sha256:…`); the figures are the ones of an article column (8.5 cm,
600 dpi, and a PDF).

### The potential energy surface

`plotpes/pes_Ni111-Ni111.png` is the PES of `pes`, the interface relaxed along z at each lateral
position, interpolated over the cell and repeated around it:

![PES of the Ni(111)/Ni(111) interface, relaxed along z](figures/ni_ni/plotpes.png)

The colour is the energy above the minimum, in J/m². The maxima are the positions in which the
atoms of one slab are on top of the atoms of the other (`ontop_1-ontop_1`); the minima, the
positions in which they sit in the hollows of the other slab. The surface comes from the energies
of the four lateral shifts of `match.output`, and each of the 48 positions of the cell
that is equivalent to one of them takes its energy. `pes_Ni111-Ni111_points.png` is the same
figure with a dot on every position given to the interpolation:

![The same PES, with the positions given to the interpolation](figures/ni_ni/plotpes_points.png)

`plotpes_scf/` holds the same two figures for the static PES (`pes_scf`): the difference between
the two is the effect of letting the atoms relax along z. Look at the figure for what must be
true: the maxima and minima where the geometry says, the same value in equivalent positions, no
spots without colour (a position without energy is listed in `match.output`).

### The shear strength

`shear` runs no calculation: it takes the interpolated PES of `plotpes` (never the static one) and
finds, with the string method at zero temperature, three minimum energy paths over it: `bs_line`,
which starts from the straight line along which the largest derivative of the PES is the smallest,
and `x` and `y`, which start from the axes of the cell. The shear strength of a path is the
largest force that opposes the sliding along it: ten times the largest absolute value of the force
in J/m² per ångström, in GPa. `shear/shear.output` starts with the parameters and the result:

```text
# Parameters
#   [interface.shear]      delta = 0.01, seed = 0
#   [interface.shear.mep]  npts = 101, extent = [1.5, 1.5], h = 0.01, nstepmax = 99999, tol = 1e-08, delta = 0.0001
#   string method zerotemp; PES pes.energy.pes_jm2 of 100 points, interpolated with radial basis functions on 10000 centres (the points replicated 5 x 5)
#
# Shear strength along each string, as in shearstr.along_<string> of system.json
# string     shear_strength_GPa    nstep          tol
  bs_line          5.4251441512      286   9.2069e-09
  x                5.4251435392      297   9.9083e-09
  y                5.4275195941      395   9.7134e-09
```

and goes on with the profile along each path: position, length along the path, the derivatives of
the PES, the energy `ve` and the `force`. Two figures show them:

![The PES with the three minimum energy paths](figures/ni_ni/shear_mep.png)

![Energy and shear stress along the paths](figures/ni_ni/shear_profile.png)

The map has the PES behind the paths; the profile has, on top, the energy along the three paths
(the height of its peaks is the energy barrier, 0.23 J/m² here) and, below, the shear stress (the
largest absolute value of the lower panel is the shear strength, 5.4 GPa). What to look at:

- **The three strengths** agree here, to 0.05 %. On other surfaces they can differ: they are three
  paths, and which one is the shear strength of the interface is a choice of yours.
- **`nstep` is far below `nstepmax`, and the `tol` reached is at most the one of the settings**
  (1e-8). A string that stops at `nstepmax` without reaching `tol` is written like one that
  converged; the report of part 9 flags it as a `note`.
- **The warning about the cell.** The step prints
  `the cell of the interface is not a square (a = 4.9896, b = 4.9896 angstrom, gamma = 60.00 degrees):
  the strings are built on the diagonal elements of the cell only`. The starting strings are built
  on the two diagonal elements of the cell, which are its lengths only for a square cell with its
  sides along x and y; for any other cell, a hexagonal one as here, the step warns and goes on with
  the algorithm as it is.
- **`seed`.** The starting string of `bs_line` carries a random noise (about 1e-4 of the cell),
  drawn with the `seed` of `[interface.shear]`: the same seed gives the same number, another seed
  changes the last digits.

### The adhesion energy

`adhesion` computes four relaxations (`bot_slab`, `top_slab`, `interface_min` and
`interface_max`): the two slabs alone, and the interface at the position of lowest and at the
position of highest energy of the PES chosen in `[interface.adhesion]`. `adhesion/adhesion_regular.output`
lists the total energy of the four, the area of the cell, and for each site the adhesion energy, the
work of separation and the distance between the slabs:

```text
# Parameters
#   [interface.adhesion]  pes = "pes", type = "regular"
#   PES pes (relaxed along z): lowest energy at ontop_1-hollow_1, highest at ontop_1-ontop_1
#
# Total energy of each calculation, eV
#   bot_slab       -21889.72158581
#   top_slab       -21889.72159376
#   interface_min  -43784.48617198
#   interface_max  -43782.92587968
# Area of the cell of the interface at the lowest site: 21.560799 angstrom^2
#
# site      high_symmetry     adhesion_eV   adhesion_Jm2 separation_Jm2  distance_A
  min_site  ontop_1-hollow_1    -5.04299242    -3.74743271     3.74743271    2.048657
  max_site  ontop_1-ontop_1    -3.48270011    -2.58798413     2.58798413    2.344958
#
# Corrugation (highest site minus lowest site): 1.56029231 eV, 1.15944859 J/m^2
```

(Excerpt: the first lines, with the date and the fingerprint of the analysis, and the comments
that define the columns are left out. The file was written by the earlier version of the
workflow that made the run of the example; the version you run adds, at the end of the file, a
table of the total and absolute magnetization of the four calculations.)

How to read it:

- **The adhesion energy** is E(interface) − E(bot_slab) − E(top_slab): negative for an interface
  that binds. The work of separation is minus that, in J/m² (the energy divided by the area of the
  cell), and the corrugation is the energy at the highest site minus that at the lowest one.
- **Sanity checks.** `bot_slab` and `top_slab` are the same slab here: their energies must
  coincide, to the convergence of the SCF. For an interface of one material, the distance between
  the slabs at the lowest site is expected near the interlayer distance of the material (the slab
  of the tutorial has a lattice constant of 3.53 Å, hence 2.04 Å between the (111) layers).
- **The sites** are those of the PES you chose: with `pes = "pes"` the interfaces are the final
  structures of the lowest and of the highest calculation of the relaxed PES, with `"pes_scf"` the
  slabs stacked at the lowest and at the highest shift of the static one. They are shifts that
  were computed, not positions of the interpolation.

### The perpendicular PES

`ppes` moves the top slab along z from the interface relaxed by the adhesion at the site you
chose (`site = "min_site"`), one static calculation per shift, and `ppes/ppes_regular_min_site.output`
gives the energy against the distance between the slabs, and the fit of the universal binding
energy relation:

> **About this excerpt and this figure.** They come from an earlier run of the example, made with
> an earlier version of the workflow and with a list of shifts that has no shift 0. With the
> shifts of the `config.toml` of the example, which include the shift 0, your file differs in
> four points: the column `adhesion_Jm2` has numbers instead of `nan`; there is one more column,
> `separated_Jm2`, and one more line in the parameters with the energies of the two slabs alone;
> at the end there is the magnetization of the calculations of the shifts; and the figure shows
> the adhesion energy (in J/m²) instead of ΔE. The reading below holds for both.

```text
# Parameters
#   [interface.ppes]      site = "min_site", fit = "uber", shifts = [-0.75, -0.6, -0.35, -0.1, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.25, 1.6, 1.9, 2.5, 2.75, 3.0]
#   [interface.adhesion]  type = "regular"
#   distance between the slabs of the interface relaxed by the adhesion at min_site: 2.048657 angstrom
#   adhesion energy at min_site (adhesion.regular.min_site): -3.74743271 J/m^2
#
#      shift     distance          energy_eV         energy_Jm2   adhesion_Jm2
     -0.7500     1.298657    -43770.85781586    -32525.99463840            nan
         ...
     -0.1000     1.948657    -43784.38836679    -32536.04915067            nan
      0.1000     2.148657    -43784.37976078    -32536.04275557            nan
         ...
      1.0000     3.048657    -43781.29416087    -32533.74985543            nan
         ...
      3.0000     5.048657    -43779.46519816    -32532.39075866            nan
#
# Fit uber on the shifts >= 0 (ppes.regular.energy.min_site.uber): energy_eV minus its lowest value
#   = g (1 - (1 + (shift - s0)/l) exp(-(shift - s0)/l))
#   g = 4.97725111 eV per cell (3.69858054 J/m^2), l = 0.45600097 angstrom, s0 = 0.04032494 angstrom
#   sigma_g = 0.01009 eV per cell, sigma_l = 0.003245 angstrom
```

(Excerpt: the first lines, the comments that define the columns and 11 of the 16 rows are left
out, as the dots mark.)

![The perpendicular PES with its UBER fit](figures/ni_ni/ppes.png)

The figure plots the energy against the distance between the slabs (the `distance` column), with
the points of the calculations in black and the fit in red. Here the energy is zero near 2 Å, the
distance of the relaxed interface, and rises to about 3.7 J/m² at 5 Å, where the slabs hardly feel
each other any more. On the side of the short distances the energy rises steeply.

- **The shifts** are in ångström from the relaxed interface: a negative one brings the slabs
  closer, a positive one moves them apart. The shift 0 is the relaxed interface itself. With the
  shift 0 among the shifts, `adhesion_Jm2` is the energy of each shift minus that of the shift 0
  plus the adhesion energy of the site: the curve starts at the adhesion energy and goes to zero
  as the slabs part. Without the shift 0, `adhesion_Jm2` is `nan`. Keep the shift 0 in the list
  (see the fit, below).
- **`separated_Jm2`** refers each shift to the two slabs alone instead: the energy of the shift
  minus the energies of `bot_slab` and `top_slab` of `adhesion`, per area of the cell. The slabs
  are subtracted only when they were computed with the energy model of the shifts (cutoffs,
  pseudopotentials, k points, smearing, spin, van der Waals correction); otherwise
  `separated_Jm2` is `nan`, the step warns and says why, and a figure without the shift 0 shows
  ΔE.
- **The fit** uses the shifts that are zero or positive (the negative ones are in the table and in
  the figure, but not in the fit), and it refers the energies to the lowest of them, which becomes
  the zero of the curve: the offset is not a parameter of the fit. `g` is the depth of the curve
  (in eV per cell and in J/m²), `l` its length in ångström, `s0` the shift of its minimum and
  `sigma_g`, `sigma_l` the deviations of the fit. This is why the shift 0 matters: with it, the
  lowest point is the relaxed interface, the minimum of the curve. Without it, as in this excerpt,
  the lowest point may lie above the minimum, and `g` comes out a little smaller: here the lowest
  energy of the table is at the shift −0.1 Å, which the fit does not use, and the lowest of the
  fitted ones is at 0.1 Å.
- **Compare `g` with the work of separation of `adhesion`** at the same site, 3.75 J/m². In this
  excerpt `g` is 3.70 J/m², 1.3 % lower, and the cause is the missing shift 0: fitting the same
  points with the offset left free gives 3.749 J/m². With the shift 0 in the list the two numbers
  are still not the same quantity: `g` is the depth of the curve of two rigid slabs, because the
  PPES only moves the slab on top, while the work of separation takes the two slabs alone, each
  relaxed.

### The charge displacement

`charge` computes the charge density of the interface relaxed by the adhesion and of its two slabs,
in the same cell, with `pp.x` after each `pw.x`, and subtracts them: ρ(interface) − ρ(bot_slab) −
ρ(top_slab). `charge/charge_regular_min_site.output` gives the planar average of the three densities
and of the displacement along z, with the contact plane at z = 0, and the integral of the absolute
value of the displacement in the region between the slabs:

```text
# Parameters
#   [interface.charge]    site = "min_site", operations = ['-', '-']: interface - bot_slab - top_slab
#   [interface.adhesion]  type = "regular"
#   axis z; region between the slabs, the contact plane at z = 0: from -1.022431 to 1.026226 angstrom
#
# Integral of the absolute value of the planar average of the charge displacement,
# divided by the width (charge.regular.displacement.min_site.z):
#   region between the slabs: 0.015406484 e/angstrom^3, width 2.048657 angstrom
#   whole cell:               0.00179863 e/angstrom^3, width 29.174309 angstrom
#
#                z     rho_interface      rho_bot_slab      rho_top_slab              drho
 -1.0967785411e-01  2.9258533125e-01  1.8249115889e-01  8.2543601290e-02  2.7550571071e-02
 -3.6559284704e-02  2.7940362829e-01  1.4899761132e-01  9.9900957636e-02  3.0505059325e-02
  3.6559284704e-02  2.7505800663e-01  1.2237306583e-01  1.2115219687e-01  3.1532743926e-02
  1.0967785411e-01  2.7895892245e-01  1.0088882912e-01  1.4746839884e-01  3.0601694489e-02
```

(Excerpt: the file has 400 rows, one per point of the grid along z, and four of them, around the
contact plane, are shown; the first lines and the comments that define the columns are left out.
The file was written by the earlier version of the workflow that made the run of the example; the
version you run adds, before the table, the magnetization of the three calculations.) In each row
`drho` is `rho_interface` − `rho_bot_slab` − `rho_top_slab`: at z = 0.0366 Å, 0.2751 − 0.1224 −
0.1212 = 0.0315 e/Å³.

![Planar average of the charge displacement along z](figures/ni_ni/charge.png)

Positive values are charge that the contact adds, negative values charge that it removes. In the
figure the grey band is the region between the slabs. The charge accumulates in the middle of the
contact, with a peak of 0.03 e/Å³ at z = 0, and is depleted on the two sides of the peak (about
−0.02 e/Å³ inside the band and −0.01 e/Å³ just outside it); farther than about 8 Å from the
contact the displacement is zero, to the precision of the calculation. The figure shows the planar
average along z; the `.cube` file in the same folder has the displacement in three dimensions, to
open with VESTA or OVITO. The number to quote is the integral over the region between the slabs,
divided by its width: the region goes from the highest atom below the contact plane to the lowest
atom above it. When the atoms around z = 0 do not tell the two slabs apart (an atom exactly at
z = 0, or the highest atom below it not of the bottom slab), the step stops, prepares nothing and
says why.

### Before you trust a number

- `status --calcs` shows every calculation `completed`, and the report has no `PROBLEM`.
- In `output.pwo` of a calculation that matters: `JOB DONE`, the SCF converged and, for a
  relaxation, `bfgs converged`.
- **The magnetization.** The slabs of the example are magnetic (`nspin = 2`): an energy
  difference between calculations that converged to different magnetic states means nothing. The
  workflow compares the total and absolute magnetization of the calculations that an analysis
  combines, and when they disagree it writes the results anyway and warns: `the magnetizations of
  the calculations combined disagree`. Read the magnetization at the end of the outputs
  it names; what to do (`starting_magnetization`, the moments of the atoms, `mixing_beta`) is a
  choice of physics, followed by `prepare <step> --replace`.
- **One energy model.** The workflow never combines energies of calculations that differ in
  pseudopotentials, cutoffs, k points, smearing, spin or van der Waals correction: the analysis
  stops and names the calculations. Comparing your results with other calculations (a
  literature value, another code) is up to you, and needs the same cutoffs and the same k-point
  density.

## 10. Where to go next

*User guide: sections 4, 5 and 11.*

- **Your own system.** Prepare the two slab files (part 3), edit `[[interface.slabs]]`
  and the species, the pseudopotentials and the cutoffs of `config.toml`, and repeat the two
  stages of parts 6 and 7. `examples/fe3c_ni/` is a run of two different materials, with a strained
  match; its `match.output` is explained in [interface.md](interface.md).
- **The other site.** `ppes` and `charge` work on one site of the surface per run. Change `site`
  to `"max_site"` in `[interface.ppes]` and `[interface.charge]` and `start` again: the
  results of the two sites stay side by side.
- **Slabs reduced to their contact layers**: `short = true` in `[interface.pes_scf]` and
  `type = "short"` in `[interface.adhesion]`, described in [interface.md](interface.md).
- **Something does not work, or the run is over.** Section 11 of the user guide lists what to
  send back: the commit you cloned, the output of `check`, the logs, the report of part 9 and your
  settings.

The reference documents: [configuration.md](configuration.md) for every key of `config.toml`,
[cli.md](cli.md) for every command, [execution.md](execution.md) for the jobs and the
relaunches, [interface.md](interface.md) for every step, [structures.md](structures.md) for
the slab files and [run_report.md](run_report.md) for the report.
