# MLIP calculations in batches with TorchSim

Many small MLIP calculations, such as the sites of a PES or the
separations of a PPES, can share one GPU. They run in one process and
one batch: each calculation keeps its own structure, constraints and
optimizer of ASE, and the model evaluates the structures of all the
calculations that wait for it in one call on the GPU. The calculations
are those of [mlip_ase.md](mlip_ase.md): the same single point, the same
relaxation and the same files. The only difference is who evaluates
the model.

Two modules of `triboworkflow/engines/mlip/` divide the work, as for ASE:

- `torchsim_run.py`, the **executor of a batch**: a script of the
  Python environment of the MLIP. It runs every calculation of the
  batch with `run_job` of `ase_run.py`. It imports neither
  `triboworkflow` nor `pymatgen`.
- `torchsim_job.py`, the **workflow's half**: it writes `job.json` of
  each calculation and `batch.json` of the batch from the `[mlip]`
  settings. It imports no MLIP library. The states and the results of
  each calculation are read with `ase_job.ase_status` and
  `ase_job.parse_result`, as for ASE.

```python
from triboworkflow.engines.mlip import ase_job, torchsim_job

jobs = []
for calc_dir, calculation in calculations:   # the calculations of a group
    job = torchsim_job.job_of(calculation, settings.mlip, max_seconds=3600)
    jobs.append(torchsim_job.write_job(calc_dir, job))
batch = torchsim_job.batch_of(settings.mlip, jobs, max_active=None, max_atoms=None)
torchsim_job.write_batch(group_dir / torchsim_job.BATCH_FILE, batch)
# on a node with one GPU, in the environment of the MLIP:
#   <python of the MLIP> <torchsim_job.BATCH_EXECUTOR_PATH> batch.json
for calc_dir, calculation in calculations:
    status = ase_job.ase_status(calc_dir)
    parsed = ase_job.parse_result(calc_dir, calculation, structure)
```

The model is loaded once per batch, never by the workflow, and the
calculations run on one GPU.

## How a batch runs

The batches are made by [atombatch](https://github.com/deng-group/atombatch).
It is an installed dependency of the environment of the MLIP, never
copied into this repository, under GPL-3.0-or-later. Every calculation
runs `ase_run.run_job` in a thread of its own, with a calculator of
atombatch in place of a model of its own. Each time ASE needs an energy
or forces, the calculator sends a request to a scheduler and the thread
waits. When every running calculation is waiting, the scheduler joins
their structures into one `SimState` of
[TorchSim](https://torchsim.github.io/torch-sim/). It evaluates them in
one call of the model on the GPU, or in a few calls (see `max_atoms`
below), and gives each thread its own energy, forces and stress.

So, within one batch:

- the optimizers are those of ASE: `BFGSLineSearch(c1=0.1)`, then
  `FIRE2`, as with ASE. One calculation can be in the middle of a line
  search while another has already gone on to `FIRE2`;
- the constraints (`FixCartesian` from `move_mask`, fixed atoms), the
  threshold `fmax` on the forces with the constraints applied, the
  steps of each optimizer and the time budget are those of ASE;
- the optimizers, constraints and stopping criteria of TorchSim are
  not used.

A single point is one evaluation, so all the single points of a batch
are evaluated in one call of the model.

The results equal those of the same calculations run one after
another only to floating-point rounding. On a GPU the last digits may
also depend on the other structures of the call. A long relaxation can
therefore differ in its last digits from one batch to another. The
deterministic mode of PyTorch is not switched on.

## Files

Each calculation has the files of [mlip_ase.md](mlip_ase.md) in its own
directory: `job.json`, `structure_in.extxyz`, `structure_last.extxyz`,
`optimizer.log` and `result.json`. The batch adds `batch.json`, which
can be anywhere: for example, in the directory of the job of the
scheduler.

### `job.json`

The keys of the `job.json` of ASE, without `model`:

| Key | Value |
|---|---|
| `calculation` | `scf` (a single point) or `relax` |
| `package` | the distribution of the library of the model (`mace-torch`): its installed version is recorded |
| `model_path` | path of the model, recorded as resolved |
| `fmax`, `maxsteps` | threshold (eV/Å) and steps of **each** optimizer; relaxation only |
| `max_seconds` | time budget of the calculation, counted from the start of the executor (the loading of the model included), or `null` |

### `batch.json`

| Key | Value |
|---|---|
| `model` | the call that creates the TorchSim model, `{"factory": "module:class", "args": [], "kwargs": {...}}` |
| `max_active` | most calculations running at once; `null` for all |
| `max_atoms` | most atoms in one call of the model at the start; `null` for no bound |
| `jobs` | the `job.json` of the calculations, as absolute paths |

`max_active` and `max_atoms` are resources: they change how the
calculations share the GPU, not the model.

## The model

Only the type `MACE` has a TorchSim model: a model file on the cluster,
such as MACE-OMAT-0. The registry (`registry.torchsim_model_call`) describes the call:

```text
torch_sim.models.mace.MaceModel(model=<path>, device=cuda, dtype=<default_dtype>,
                                compute_forces=True, compute_stress=True, **kwargs)
```

- `kwargs` are those of `[mlip]` ([configuration.md](configuration.md)),
  the same as with ASE, passed as written and never completed.
- `default_dtype` is required, as with ASE, because it changes the
  energies. It reaches the model as `dtype` (`"float64"` →
  `torch.float64`).
- `kwargs` cannot set the path (`model`), `device`, `dtype`,
  `compute_forces` or `compute_stress`. The executor always reads the
  forces and the stress.
- `head` reaches the model only if `kwargs` has it.
- Options that change the kernels, such as `enable_cueq`, are off
  unless `kwargs` turns them on.

`MACE_MP` (the foundation models by name) and `DP` are not available
with TorchSim. `MaceModel` of TorchSim is the class `MaceTorchSimModel`
of `mace-torch`.

**Energy model.** A calculation with TorchSim is a different engine
from one with the ASE calculator of the same model: they evaluate the
model with different code (neighbor lists, precision). Their energies
must not be combined.

## What the executor does

1. It deletes the `result.json` of every calculation of the batch, so
   that a `result.json` always belongs to the last execution.
2. It checks that `torch` sees a CUDA device (`ase_run.check_cuda`), and
   then loads the model, once.
3. It runs every calculation as above. Each calculation writes its own
   `result.json`, in the format of [mlip_ase.md](mlip_ase.md). In
   `observed` it records:
   - `versions`: python, ase, the package of the model and torch, as for
     ASE, plus `torch-sim-atomistic` and `atombatch`;
   - `dtype` of the model, e.g. `torch.float64`.
4. At the end it prints the calls of the model, with how many
   structures and atoms they had.

`max_seconds` and `elapsed` of each calculation count from the start of
the process. The time is checked between two steps, as with ASE.

## Failures

| What happens | Result |
|---|---|
| an error in one calculation (e.g. a value that is not finite) | its `result.json` has `ok` false; the others go on |
| CUDA missing, or the model cannot be loaded | every `result.json` of the batch has `ok` false with the error |
| the GPU runs out of memory on a call | the call is split (below); no calculation fails |
| another error of the model on a call, or one structure alone too large for the GPU | every calculation of that call has `ok` false with the error |
| the process is killed (walltime, `scancel`) | no `result.json`; `structure_last.extxyz` of each calculation that started |

**Out of memory.** By itself, atombatch gives an error of the model to
every structure of the call. The executor wraps the model in
`HalvingBackend` instead. When a call runs out of GPU memory, the
wrapper:

1. frees the memory cached by `torch`;
2. lowers `max_atoms` to half the atoms of that call;
3. evaluates the two halves of the structures, each halved again if it
   runs out of memory too.

The scheduler reads `max_atoms` at every round, so the later calls are
already split and the failed call is paid once. Each split is printed.
`max_atoms` can also be set from the start.

The exit code is 0 when every calculation has its `result.json`, also
with `ok` false, and 1 otherwise. The states are always read
calculation by calculation, with `ase_job.ase_status`.

A calculation without `result.json` restarts, in a new attempt, from
its `structure_last.extxyz`, with new optimizers, as with ASE.

## In the workflow

With `[interface] engine = "mlip-torchsim"` every step that runs
calculations (`pes`, `pes_scf`, `adhesion`, `ppes`; not `charge`) runs
them with this engine ([configuration.md](configuration.md)). The steps,
the groups of jobs, the orchestrator and the analyses are those of pw.x
([execution.md](execution.md)); what changes is below.

**Preparation.** Each calculation has `input.json` (the `job.json` of its
first attempt without `max_seconds`), `structure_in.extxyz` and
`record.json`, with the energy model and the fingerprint of the MLIP. No
k-points enter the calculations.

**Worker.** The manifest of a group carries the engine. A worker refuses a
calculation whose record has another engine, and leaves it free. The worker
of a group of `mlip-torchsim` (`execution/batch.py`):

1. claims every calculation of the group still free, each with its own
   claim and attempt, as with pw.x; those claimed by another worker are
   left out, and the records of one batch must share one energy model;
2. writes the attempt in each record, then its `job.json`: `input.json`
   with `max_seconds`, the same for all, from the walltime of the job
   minus the time already spent minus `max_seconds_margin`. A relaxation
   relaunched to continue starts from `structure_start.extxyz`, the
   positions of the last `structure_last.extxyz` with the constraints of
   `structure_in.extxyz`;
3. writes `batch.json` in `jobs/<group>/batch_<job>_<pid>/` and runs
   there, once, `<run_command> <path of torchsim_run.py> batch.json >>
   torchsim_run.log 2>&1`;
4. closes each attempt from its `result.json`: states (`scf` is `n/a`),
   reason of the stop, steps of each optimizer, and, when the geometry
   converged, the results and `structure_out.extxyz`. A calculation
   without `result.json` after the command ended has crashed.

**Reconciliation.** A `result.json` missing while the job may still run
(active, or its state not known) means wait. Once the end of the job is
confirmed, every calculation that has its `result.json` is closed with
it, and only the others are interrupted (`killed` or `crashed`, as the job
ended).

**Relaunches.**

| Last attempt | Next |
|---|---|
| converged | done |
| stopped at `max_steps` or `max_seconds` | relaunched unchanged, a relaxation from its last structure |
| killed or crashed, no `result.json` | relaunched unchanged, a relaxation from its last structure when it wrote one, otherwise from `structure_in.extxyz` |
| `ok` false (an error of the executor or of the model) | left to the user, with the error read from `result.json` |
| the command did not start (exit code 126 or 127 of bash, e.g. a wrong `run_command`) | left to the user, with the `torchsim_run.log` of the batch, where bash wrote the error |

The limits are those of pw.x: at most two unchanged relaunches in a row,
then the user decides; a stop at the time limit doubles the walltime of
the next job, up to `max_walltime`. A relaunch runs each optimizer again
with `maxsteps` steps. An MLIP has no levels of remedies: `relaunch` by
hand takes level 1 only.

**Archiving.** Before the next attempt, `job.json`, `result.json`,
`structure_start.extxyz`, `structure_last.extxyz`, `optimizer.log` and
`structure_out.extxyz` move to `attempts/<n>/`.

**Provenance.** The entries of `adhesion` and `ppes` record, in
`upstream` of their provenance in `system.json`, the step, the
calculation, the engine and the energy model of the structures they take
from an earlier step ([store.md](store.md)).

## Environment

The environment of the MLIP is separate from that of the workflow.
These are the versions it was written for:

| Package | Version |
|---|---|
| Python | ≥ 3.12 |
| `torch` | with CUDA |
| `mace-torch` | ≥ 0.3.16 (`MaceTorchSimModel`), e.g. 0.3.17 |
| `torch-sim-atomistic` | 0.7.0 |
| `atombatch` | 0.2.3 |
| `ase` | 3.26.0, as the workflow |

These modules have not yet been run with them on a GPU.

## What is not done

- Molecular dynamics, a relaxation of the cell, other optimizers, the
  autobatchers of TorchSim and a run on CPU are not available.
- The other MLIP backends (ASE, LAMMPS) are not engines of the workflow;
  `charge` runs with pw.x only.
- The following have not been checked: the loading of MACE-OMAT-0 by
  `MaceModel`, the memory of a real GPU, the gain over the same
  calculations run one after another, the differences between batched
  and sequential results on a GPU, and a run of the workflow with a real
  model (the tests use an executor with the EMT potential of ASE). They
  need a GPU.
