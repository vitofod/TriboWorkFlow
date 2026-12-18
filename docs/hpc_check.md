# Integrated check on an HPC machine

`tests/hpc/qe_check.py` runs small pw.x and pp.x calculations through the
whole chain of the package on an HPC machine: preparation, groups of jobs,
the orchestrator in the background, polling, relaunches and restarts,
parsing, the charge density, the actions of the user. Of the steps of the
interface workflow the script gives the command line test steps in place of
all of them, whose
calculations are those of a case of the check (module
docstring of the script). It complements `tests/hpc/hpc_check.py` (fake
engine: claims, exit codes, locks; `execution.md`, "Checking a new
machine"). The jobs of the analyses (the matching, the interpolation of the
PES and the shear strength, with `[execution.analysis]` or the jobscript of
`[execution]`) run no pw.x and are not part
of this check, whose own steps match in the pass: they are checked with a run
of the interface workflow that interpolates its PES and analyses the shear strength
(`execution.md`, "Analyses in a job of their own"), which
`tests/hpc/interface_check.py` reads ([run_report.md](run_report.md)).
The engine of an MLIP, on one GPU, is checked by `tests/hpc/mlip_check.py`
(section 8).

Everything runs by hand, from a login node, in the virtual environment of
the package. Nothing of the runs goes into the repository: the run folders
are copied to a local folder for the analysis, without the output
directories of pw.x (`OUT/`).

In the commands below:

```bash
REPO=<clone of the repository>
QC="python $REPO/tests/hpc/qe_check.py"
M=<folder of your machine file>/machine.toml
R=<folder of the runs, on the parallel filesystem>
```

## 0. Installation and machine file

1. Clone the repository; Python 3.12 (e.g. `uv python install 3.12`); the
   environment of the lock, with the package installed without index and
   without build isolation (`envs/README.md`):

   ```bash
   PYTHON=$(uv python find 3.12) VENV=<venv> bash $REPO/envs/dev/create_env.sh
   source <venv>/bin/activate && triboworkflow --help
   ```

2. Load the module of QE and check `which pw.x pp.x`.
3. Put the UPF files of Al and Si in a `pseudo_dir`.
4. Copy `tests/hpc/machine_example.toml` and `tests/hpc/jobscript_example.sh`
   to a folder of your own and fill them in: account, venv, partition, QoS,
   module, `pseudo_dir`, the UPF file of each species; values of
   the namelists other than the defaults of the script if needed. The
   jobscript keeps `{time}` in its `--time` line: each case writes its own
   walltime there, for the case `single` submitted by hand; the other cases
   write it also in the sections `[execution.<step>]` of the steps, which the
   package gives to the submission of the jobs (`check` and `start` warn
   about the `--time` of the jobscript, overridden by the same value); the
   jobs are named `<step>_<job-name>`, e.g. `pes_qe_check`. Use `%j` in the
   names of the log files.
5. The runs live on the parallel filesystem of the jobs (`$R`); note which
   one, for Q11.

`write` builds every calculation of the run at once: an error of the
machine file or of the UPF files shows there, before anything is submitted.
Save the output of every command of the rounds, e.g. with
`2>&1 | tee -a $R/<run>/qe_check/console.log`.

With a QoS that limits the jobs of a user (e.g. a debug QoS with 2 jobs
running and 4 submitted), run one run at a time and keep the jobs within the
limit: `--groups` of `hpc_check.py prepare` and of `write` (e.g. `--groups 2`
for the case `restart`, whose relaunches add groups). A submission that the
scheduler refuses is never repeated automatically: the group waits for the
user (`cli status` names it). `clear-refusal` is refused while the
orchestrator runs: `$QC cli stop -r <run>`, `$QC cli clear-refusal <group>
-r <run>`, `$QC cli start -r <run>`.

## 1. Fake engine (`hpc_check.py`)

As in `execution.md`, with the launcher of the machine (`mpirun` here):

```bash
python $REPO/tests/hpc/hpc_check.py prepare $R/fake --jobscript <job.sh> --launcher "mpirun -np 4" --calcs 40 --groups 8 --walltime 1800 --margin 600 --sleep 20 --submit
python $REPO/tests/hpc/hpc_check.py report $R/fake
python $REPO/tests/hpc/hpc_check.py prepare $R/fake_short --jobscript <job15.sh> --launcher "mpirun -np 4" --walltime 900 --margin 600 --sleep 120 --submit
```

`<job.sh>` and `<job15.sh>` are jobscripts with a fixed `--time`
(`00:30:00` and `00:15:00`), not the template with `{time}`; `--walltime` is
given to the submission of the jobs and overrides it. Locks on two
nodes, within one allocation (`salloc -N 2 ...`, or a job with `--nodes=2`
running the commands below), the contenders started by `mpirun` (or `srun`
where it works):

```bash
mpirun -np 64 python $REPO/tests/hpc/hpc_check.py locks $R/locks --method excl --start-at $(( $(date +%s) + 30 ))
mpirun -np 64 python $REPO/tests/hpc/hpc_check.py locks $R/locks --method mkdir --start-at $(( $(date +%s) + 30 ))
python $REPO/tests/hpc/hpc_check.py locks-report $R/locks
```

The same locks on a second machine, if there is one (Q11).

## 2. One input of `gen` run by hand (case `single`)

```bash
$QC write $M $R/single --case single --system Al
cd $R/single && triboworkflow gen config.toml && sbatch jobscript.sh
$QC report $R/single        # once the job is over
```

## 3. The chain (case `chain`, Al and Si)

For each system (`--system Al`, then `--system Si`):

```bash
$QC write $M $R/chain_Al --case chain --system Al
$QC cli check -r $R/chain_Al
$QC cli start --dry-run -r $R/chain_Al
$QC cli start -r $R/chain_Al
$QC cli status --calcs -r $R/chain_Al        # now and then: jobs waiting, running
$QC snapshot $R/chain_Al                     # while jobs are queued
```

- The orchestrator in the background: `cat $R/chain_Al/orchestrator.pid`,
  then `ps -o pid,sid,cmd -p <pid>` (a session of its own: sid = pid).
- While jobs run: `$QC cli stop -r $R/chain_Al` (SIGTERM: the jobs go on),
  then `$QC cli start -r $R/chain_Al` again; the orchestrator takes the
  jobs back.
- In the run of Si, while the jobs of `adhesion` are queued or running:
  `cli stop`, change `ecutwfc` in `config.toml`, `$QC cli prepare adhesion
  --replace -r $R/chain_Si` (refused, nothing changed), restore `ecutwfc`,
  `cli start`.
- Once the run of Al is over: change `ecutwfc` in `config.toml`, then
  `$QC cli status -r $R/chain_Al`, `$QC cli prepare pes --replace -r
  $R/chain_Al` (the calculations of `pes` move to `replaced/`); restore
  `ecutwfc` and leave the run as it is.

At the end: `$QC snapshot $R/chain_Al` and `$QC report $R/chain_Al`.

## 4. Relaunches and restarts (case `restart`)

The walltime of the case is the margin (600 s) plus about two minutes:
`long_scf` and `long_relax` must run longer than that, so that pw.x stops at
the `max_seconds` set by the walltime. If they end earlier, make them
larger in `[structures]` (`big_size`, `big_layers`) of the machine file. On
GPUs the default structure ends early: on A100 GPUs `long_scf` ran past
`max_seconds` only with `big_layers = 48` (432 atoms), and then needed more
than three attempts, which the verdicts do not require. Use a copy of the
machine file for this run.

```bash
$QC write $M $R/restart --case restart --system Al
$QC cli start -r $R/restart
$QC snapshot $R/restart                      # once the run is over
$QC report $R/restart
```

Another `run_command`, a second run: `write` it to `$R/restart_b`, `cli
start`; once its first jobs run, `cli stop`, change `run_command` in its
`config.toml` (e.g. `-nk 2` into `-nk 1`), wait for those jobs to end, `cli
start`; at the end `snapshot` and `report`.

## 5. By hand: scancel, exit file, hold, requeue (case `manual`)

Where Slurm does not requeue a job by default (`scontrol show config` gives
`JobRequeue = 0`), add `#SBATCH --requeue` to `$R/manual/jobscript.sh` right
after `write`, before the groups are written; otherwise `scontrol requeue`
is refused.

```bash
$QC write $M $R/manual --case manual --system Al
$QC cli prepare adhesion -r $R/manual
$QC cli submit adhesion -r $R/manual
squeue -u $USER                    # at once: scontrol hold <a job still PENDING>
$QC snapshot $R/manual             # while it is held
scontrol release <that job>
$QC cli start -r $R/manual
```

The claim of a calculation names the job that runs it
(`systems/<system>/adhesion/<label>/claim`, `job_id`):

- `to_cancel`: `scancel <its job>` while pw.x runs. A job `CANCELLED` is
  left to the user (`execution.md`, the states of the jobs): the calculation
  needs the user, and is relaunched by hand from scratch: `cli stop`, `$QC
  cli relaunch --step adhesion --calc to_cancel -r $R/manual`, `cli start`.
- `to_exit`: while pw.x runs, `touch
  systems/<system>/adhesion/to_exit/adhesion_to_exit.EXIT`; pw.x stops and
  the calculation waits for the user. The relaunch is refused until the job
  of its claim is over (its worker may go on with other calculations): once
  `squeue` no longer lists it, `cli stop`, `$QC cli relaunch
  adhesion/to_exit -r $R/manual`, `cli start`.
- `to_requeue`: `scontrol requeue <its job>` while pw.x runs; `$QC snapshot`
  right after, and again once the job runs again.

At the end `snapshot` and `report`.

## 6. Empty claim (case `claim`), phases by hand

The jobscript of this case stops the worker right after it creates the
claim of `victim` (once).

```bash
$QC write $M $R/claim --case claim --system Al
$QC cli prepare adhesion -r $R/claim
$QC cli submit adhesion -r $R/claim
$QC cli release-claim adhesion/alive --worker-over -r $R/claim     # while alive runs: refused
$QC snapshot $R/claim
```

Once the job of `victim` is over (its worker killed, the claim empty):

```bash
$QC cli submit adhesion -r $R/claim                                 # victim: uncertain
$QC cli release-claim adhesion/victim --worker-over -r $R/claim
$QC cli relaunch --step adhesion --calc victim -r $R/claim
$QC cli submit adhesion -r $R/claim                                 # once its job is over
$QC cli analyse adhesion -r $R/claim
$QC snapshot $R/claim && $QC report $R/claim
```

## 7. Charge density (case `density`)

```bash
$QC write $M $R/density --case density --system Al
```

First, in its `config.toml`, `disk_io = "nowf"` and `$QC cli prepare charge
-r $R/density`: the step fails while checking, naming `disk_io`, and nothing
is written. Restore `disk_io`, then:

```bash
$QC cli retry charge -r $R/density
$QC cli start -r $R/density
$QC snapshot $R/density && $QC report $R/density        # once the run is over
```

The pp.x example of QE 7.2: run `PP/examples/example01` (`run_example`, with
the `environment_variables` of the machine), then pp.x on its scf with
`-in` and an input with `&INPUTPP` only (no `&PLOT`, `plot_num = 0`), and
keep its output. On a copy of the results:

```bash
mkdir -p <dir>/reference && cp results/sicharge results/si.scf.out <dir>/reference/
TRIBOWORKFLOW_QE_PP_EXAMPLE=<dir> python -m pytest $REPO/tests/test_qe_density.py -k pp_example
```

## 8. The MLIP engine on one GPU (`mlip_check.py`)

`tests/hpc/mlip_check.py` checks the engine `mlip-torchsim`
([mlip_torchsim.md](mlip_torchsim.md)) on the GPU of a job, with the
calculations of a run of the interface workflow: the same single points with
TorchSim in a batch and with the ASE calculator of the model, the batch
against the same calculations run one at a time, the relaxations of the PES
in a batch and one at a time with a fallback on `FIRE2`, a batch with more
atoms than the GPU holds, and the time of each. As a diagnostic, it also
computes with the MLIP the forces on the geometries that pw.x relaxed for the
same interface. `compare` then reads two runs of one interface, one with pw.x
and one with the MLIP.

Before:

1. The environment of the MLIP, with the versions of
   [mlip_torchsim.md](mlip_torchsim.md) ("Environment"), and the file of the
   model on the cluster.
2. A jobscript that asks for one GPU (`--gres=gpu:1` with Slurm) and
   gives `torch` and Warp a suitable CUDA driver, as the jobscript of the
   calculations ([mlip_torchsim.md](mlip_torchsim.md), "CUDA driver").
3. A run of the interface workflow with `[interface] engine =
   "mlip-torchsim"` and `default_dtype = "float64"` in `[mlip].kwargs`
   ([configuration.md](configuration.md)), whose steps `pes` and `pes_scf`
   are prepared: the run completed, or `triboworkflow prepare pes` and
   `triboworkflow prepare pes_scf` after the match.

4. For the diagnostic, a run of the same interface with `engine = "qe"`
   whose steps `pes` and `adhesion` ended, or a copy of it without `OUT/`.

```bash
MC="python $REPO/tests/hpc/mlip_check.py"
$MC prepare $R/<run> $R/<run>_check --copies 8 --qe-run <run with pw.x>   # login node, venv of the package
```

`prepare` writes a new folder (it refuses one that exists) and changes
nothing in the runs. Options:

| Option | Default | What it does |
|---|---|---|
| `--copies N` | 1 | each single point and relaxation N times, for the times |
| `--fallback-maxsteps N` | 5 | `maxsteps` of the copy of the first relaxation that falls back on `FIRE2`; 1 when the report says that `FIRE2` did not run (the copy converged within N steps) |
| `--oom-repeat N` | 4 | the structure of the case `oom` is the first one of `pes_scf` repeated N x N in the plane |
| `--oom-copies N` | 200 | copies of that structure in the batch of `oom` |
| `--sp-step`, `--relax-step` | `pes_scf`, `pes` | the steps the single points and the relaxations come from |
| `--qe-run RUN` | none | adds the case `qe_geometries`: single points of the MLIP on the geometries relaxed by pw.x in `RUN` |

**With D3.** For a run with `[mlip.dispersion]`, the cases of the
protocol run the model without D3: the ASE calculator, the reference, has
none. `prepare` adds two cases, `d3_batch` and `d3_sequence`: the single
points of `sp_batch` with the model plus D3, every calculation at once and
one at a time. D3 is checked against the same model without it, not
against another implementation of D3. The diagnostic `qe_geometries` runs
the model of the run, D3 included, and its notes say so (`MLIP + D3`).

With `--qe-run`, `prepare` refuses a run of pw.x whose initial interface is
not the one of the run with the MLIP: the same cell, the same atoms in the
same order and slabs, the same positions within 1e-4 Å. It takes the final
geometry (`structure_out.extxyz`) of every calculation of `pes` and of
`adhesion/interface_min` and `adhesion/interface_max` whose parsing is `ok`
and whose file is the final structure of its `record.json` (the same cell,
atoms, positions within 1e-6 Å and constraints), and names the others it
leaves out. The folder of each holds
`qe_reference.json`: the atoms, the positions, the components free in the
relaxation of pw.x (`if_pos`) and its forces when they act on that geometry,
that is when the relaxation converged; pw.x prints the forces of its last SCF,
which after the last step of a relaxation that did not converge are those of
the geometry before. The forces are read from `output.pwo`: the records of
the package no longer keep them (a record written before has them, and they
are taken from it).

The jobs of the cases (not those of a run) have `"record_forces": true`: their
`result.json` has the forces of the MLIP on every atom, which the cases
compare. A run of the workflow does not write them; it writes `max_force`.

Then, in a job with one GPU (all the cases, or those named):

```bash
bash $R/<run>_check/run.sh <python of the environment of the MLIP>
bash $R/<run>_check/run.sh <python of the environment of the MLIP> oom
```

Each case writes `run.log` (the output of the executors) and `wall.txt`
(its start, its end and the exit status of its commands) in its folder;
`gpu_usage.csv` holds the samples of `nvidia-smi`, one per second. A case run
again first puts the `result.json`, `run.log` and `wall.txt` of the attempt
before in `previous/<date>/` of the case: the report reads the last attempt
only, so a command that fails (a status other than 0 is a `PROBLEM`) cannot
pass on the results of an earlier one. Copy the folder back and read it:

```bash
$MC report <copy of the folder>
```

| Topic | `ok` when |
|---|---|
| `<case>` | every calculation wrote a `result.json` that says it ended well; the calculations that failed with one error are counted together, with the last line of the error |
| `environment` | the versions of the environment (those of `nvalchemi-toolkit-ops` and `warp-lang` are shown, not pinned: the runs of the check were made with 0.4.1 and 1.20.1, and the check accepts another version, so a different one is not a `PROBLEM` but not what was proven either; see [mlip_torchsim.md](mlip_torchsim.md)), one device of CUDA, `torch.float64` with TorchSim and `default_dtype = "float64"` for ASE (else `PROBLEM`: the tolerances hold in double precision), one file of the model; one SHA-256 of the model file in every calculation, and of the file of the tables of D3 in those with D3 (two are a `PROBLEM`); one head, the same with ASE and TorchSim, and the one written in `kwargs` of `[mlip]` when one is written (another is a `PROBLEM`) |
| `gpu` | the GPU was used (utilization above zero); a `note` if the job sees more than one |
| `sp TorchSim/ASE`, `sp batch/sequence` | energy within 1e-6 eV, forces within 1e-5 eV/Å, stress within 1e-6 eV/Å³; `not observed` when a stress is missing on one side |
| `times` | always: the times of the batches against one at a time, and the calls of the model |
| `relax` | same state and fallback, energy within 1e-4 eV and positions within 1e-3 Å in a batch and one at a time; no fixed component moved; the fallback copy fell back on `FIRE2`, which made at least one step, in a batch and one at a time (else `not observed`: a smaller `--fallback-maxsteps`) |
| `oom` | at least one call halved for the memory and no calculation failed out of memory, and the copies of one structure with one energy. A `PROBLEM` when calculations failed out of memory: without any call halved (the error was not recognised) or after the halving (one structure alone too large). `not observed` when no call ran out of memory: more `--oom-copies` |
| `d3 batch/sequence` (with D3) | energy within 1e-4 eV, forces within 1e-4 eV/Å, stress within 1e-6 eV/Å³: the kernel of D3 computes in single precision |
| `d3` (with D3) | every single point of `d3_batch` observed the tables of D3 and none of `sp_batch` did; the contribution of D3 (`d3_batch` minus `sp_batch`) is finite and negative on every structure. The line gives its range, its spread over the structures (how much D3 changes the relative energies of the PES) and the largest change of a force |
| `qe geometries` | a `note` for each geometry of pw.x, never `ok` nor `PROBLEM`: see below |

The steps of a relaxation can differ between a batch and one at a time: the
rounding of the GPU can change the path of the optimizer. They are a `note`.

The last line says `PASS` (exit status 0), `INCOMPLETE` with the topics not
observed (exit status 2), or `FAIL` with a `PROBLEM` (exit status 1). The
case `qe_geometries` does not decide it, and its results are not read by the
other topics (`<case>`, `environment`): a calculation of it not run, failed,
or in another precision is a `note` of `qe geometries`.

**Forces on the geometries of pw.x.** On a geometry that pw.x relaxed, the
forces of pw.x on the free components are below its threshold. The note of
each geometry gives the largest force of the MLIP on the components that
were free in the relaxation of pw.x (z only for the PES, as the constraints
of the step) and, when the forces of pw.x act on that same geometry, the
largest of pw.x and the largest difference between the two. A large force of
the MLIP says that the model still sees a slope there, so its minimum is
elsewhere. The forces are compared only when the MLIP computed the geometry
of `qe_reference.json`: the same cell, atoms and positions within 1e-6 Å;
else the note says why not. It is a diagnostic: the comparison with pw.x is
judged on the energies (below).

The run itself is read by `interface_check.py report` ([run_report.md](run_report.md)),
which also names the device of the calculations, reads the logs of the
batches and checks that every calculation of the run used one model file,
one file of the tables of D3 and one head (`model files`).

**Against pw.x.** Two runs of one interface, with the same slabs and the same
`[interface]` parameters, one with `engine = "qe"` and one with
`engine = "mlip-torchsim"`, both analysed with the same version of the
package (on copies, without the machine):

```bash
$MC compare <run with pw.x> <run with the MLIP>
```

`compare` refuses two runs whose initial interfaces are not one (the same
check as `prepare --qe-run`). It also refuses two runs whose replicated
positions of the high-symmetry points (`highsym.inter_all`, written by
`match`) differ: the interpolated PES and the shear strength depend on
them, and an earlier version of the package placed fewer of them. Analyse
the older run again with this version, on a copy and without the machine:
nothing is submitted, and `prepare` keeps the calculations that agree
with the settings.

```bash
triboworkflow analyse match -r <copy>
triboworkflow prepare pes -r <copy>; triboworkflow analyse pes -r <copy>
triboworkflow prepare pes_scf -r <copy>; triboworkflow analyse pes_scf -r <copy>
triboworkflow analyse plotpes -r <copy>; triboworkflow analyse plotpes_scf -r <copy>
triboworkflow analyse shear -r <copy>
```

Each value comes from the entries that the
analysis of its own run wrote: every difference of energies is taken within
one engine, with the same references, and only the results are compared. For
each indicator it prints the two values, their absolute and relative
difference and the tolerance:

| Indicator | Tolerance |
|---|---|
| site of the minimum and of the maximum of `pes_scf` | the same |
| corrugation of `pes_scf` per area | 30 % |
| adhesion energy of each site and kind | 20 % |
| distance between the slabs at the minimum of the PPES (fit `uber`) | 0.2 Å |
| depth of the PPES (`g` of the fit, per area of the interface) | 20 % |
| shear strength along each path | 30 % |

The two PPES values come from the fit `uber` of the entry. A run made with
`fit = "none"` has no fit in its entry: the check fits the energies kept in it
(`ppes_ev`) in the same way, so that both runs are read alike. A PPES without
its energies, or with fewer than three at a shift of zero or more (the fit has
three parameters), leaves the comparison incomplete.

A shear strength along a path whose string stopped at `nstepmax` without
reaching `tol` (the `tol` of the entry above the one of `[interface.shear.mep]`
in the `config.toml` of its run, the default if not written; the check trusts
that file, as it trusts it for the engine of each run, and does not know of a
change made to it after the run) is shown with
`string not converged in pw.x` or `in MLIP` in its name and has no tolerance
verdict: the entry is written like a converged one, and a `yes` would rest on a
path that is not a minimum one. It counts as missing.

A relative difference against a reference of 0 is 0 when both values are 0,
infinite otherwise. Then, `reported` without a tolerance, the shape: the
order of the sites of `pes_scf`, the energy of each site of `pes_scf` and of
each shift of each PPES with respect to the lowest of its own curve, in
J/m^2. A shift moves the slab on top from the interface that its own run
relaxed in `adhesion`: the row of the distance between the slabs at the
shift 0 says how far apart the same shift is in the two runs.

The last line says whether the model is sufficient for the interface:
`yes` when every indicator is within its tolerance, `no` with those outside
(exit status 0 in both cases), `incomplete` with those missing (exit status
2): on one side, e.g. a PPES without its energies, a site or a path of one
run only, a shear strength of a string that did not converge, or on both,
e.g. two runs without `adhesion`, `ppes` or the shear strength. When some are
outside and some missing, it is `no`: it says the outside ones, then the
missing. The forces are not compared here: see the case `qe_geometries`
above.

Before the forces, a note tells when the calculations of pw.x that an
indicator combines are not in one magnetic state, as the analyses of the
package check it: the total and absolute magnetization of the sites of `pes`
and of `pes_scf`, and of the two interfaces of `adhesion` with their slabs,
read from the records or, for a record that does not keep them, from the
last SCF cycle of `output.pwo`. The energies of calculations in different
states are not comparable, so the indicators built on them may not describe
one state; the note is a diagnostic and does not decide the verdict.

### cuEquivariance benchmark

Use a run with prepared `pes_scf` inputs, MACE-OMAT-0 and
`default_dtype = "float64"`. A single real interface such as Fe/Fe is
sufficient. Install the [GPU dependencies](mlip_torchsim.md#cuequivariance)
first. Set `RUN` to the run directory and `OUT` to a new directory.

```bash
# Login node, workflow environment
python "$REPO/tests/hpc/mlip_check.py" benchmark "$RUN" "$OUT" --batch-size 64 --repeats 5

# Inside a job with one GPU, using the MLIP environment
bash "$OUT/run.sh" "$MLIP_PYTHON"

# Workflow environment, also on a local copy of OUT
python "$REPO/tests/hpc/mlip_check.py" report "$OUT"
```

This comparison runs separately from `prepare`. Only the benchmark loads
an e3nn reference. The six cases run in separate processes, without D3.

| Pair | Work per evaluation |
|---|---|
| `ase_e3nn`, `ase_cueq` | All sites evaluated sequentially through ASE, with the model loaded once |
| `torchsim_e3nn`, `torchsim_cueq` | The same sites in one TorchSim call |
| `large_e3nn`, `large_cueq` | The same structures repeated cyclically to fill one larger TorchSim call |

Use a batch larger than the number of sites that fits in memory on both
paths. The benchmark keeps the batch size fixed. If it runs out of memory,
prepare a smaller pair in a new directory. Each case warms up twice and
times complete evaluations with CUDA synchronization. The report gives the
median and the ratio of e3nn to cuEq time. A ratio above one means a
speedup. Wall times include imports, conversion, warm-up and writing.
Repeat in a new folder with the order reversed before drawing conclusions
about speed. Pass the six case names to `run.sh` after `"$MLIP_PYTHON"`.

The report checks file hashes, head, precision, observed accelerator,
versions and GPU. It compares the final single points for each pair.
Maximum absolute differences must be at most **1e-6 eV** in total energy,
**1e-5 eV/Å** per force component and **1e-6 eV/Å³** per stress component.
The speed ratio is reported independently of these limits. Even a passing
comparison keeps e3nn energies separate from production energies.

## What to copy back

For each run: the run folder without `OUT/`, e.g. `rsync -a --exclude OUT/
<run>/ <local folder>/<run>/`; it holds the records, the outputs, the
claims, the groups with the logs of the workers (`jobs/*/job.*.err`), the
snapshots and `qe_check/console.log`. Also the outputs of `hpc_check.py`,
of `locks-report` and of the pp.x example. `qe_check.py report` reads a
copied run as it reads one on the cluster.

## What the report says

`report` prints each calculation with its attempts, then one verdict per
expectation: `ok`; `not observed` (the run did not show it, e.g. no
snapshot yet, or a calculation that ended before `max_seconds`); `note` (to
look at: the symmetries of pw.x differ from those of spglib, Q17);
`PROBLEM` (an inconsistency of the files, or a behaviour other than the
package's), with exit status 1.

| Round | Case | Verdicts |
|---|---|---|
| 2 | `single` | `single`, `single symmetry (Q17)` |
| 3 | `chain` | `<calc> completed`, `stress`, `z only`, `symmetry (Q17)`; `steps` |
| 4 | `restart` | `restart after max_seconds / max_steps / scf_not_converged`, `SCF restarted from its iteration`, `level 2`, `margin at max_seconds (Q09)`; `other run_command` (`restart_b`) |
| 5 | `manual` | `from scratch after killed`, `relaunch by hand after user_request`, `held job`, `requeued job` |
| 6 | `claim` | `empty claim released`, `completed` |
| 7 | `density` | `charge density`, `densities comparable`, `disk_io nowf` |
