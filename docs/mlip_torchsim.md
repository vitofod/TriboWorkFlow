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
| `model_path` | the file of the model, whose SHA-256 the executor records |
| `dispersion` | the DFT-D3 added to the model, `{"factory": "torch_sim.models.dispersion:D3DispersionModel", "kwargs": {"s6": ..., "a1": ..., "s8": ..., "a2": ..., "cutoff": ...}, "parameters": "<file of the tables>"}`, or `null` (see "D3") |
| `max_active` | most calculations running at once; `null` for all |
| `max_atoms` | most atoms in one call of the model at the start; `null` for no bound |
| `jobs` | the `job.json` of the calculations, as absolute paths |

`max_active` and `max_atoms` are resources: they change how the
calculations share the GPU, not the model.

## The model

Only the type `MACE` has a TorchSim model: a model file on the cluster,
any model of MACE, such as the foundation model MACE-OMAT-0 (see
"Models"). The registry (`registry.torchsim_model_call`) describes the call:

```text
torch_sim.models.mace.MaceModel(model=<path>, device=cuda, dtype=<default_dtype>,
                                compute_forces=True, compute_stress=True,
                                enable_cueq=True, **kwargs)
```

- The loader receives the [model options](configuration.md) supplied in
  `[mlip].kwargs` in addition to the fixed settings shown above.
- `default_dtype` is required, as with ASE, because it changes the
  energies. It reaches the model as `dtype` (`"float64"` →
  `torch.float64`).
- `kwargs` cannot set the path (`model`), `device`, `dtype`,
  `compute_forces` or `compute_stress`. The executor always reads the
  forces and the stress.
- `head` reaches the model only if `kwargs` has it. After loading the
  model, the executor reads its heads (`heads` of the MACE model, or
  `Default` for a model without them) and fails, before any
  calculation, if the model has more than one head and `head` is not
  written, or if `head` is not one of them. Otherwise TorchSim would
  take the head called `default` or the first, with a warning only.
- [cuEquivariance](#cuequivariance) is always active. No TOML option is needed.
  The executor checks the converted network before adding D3. If MACE
  falls back to OpenEquivariance or a convolution lacks the required
  kernel, the whole batch fails before the first evaluation.
- The neighbor list is the default of `MaceModel` (`torchsim_nl` of
  TorchSim). It runs the one of nvalchemi-toolkit-ops, on Warp, whenever
  that package can be imported, and `torch-sim-atomistic` 0.7.0 always
  installs it: Warp must see the GPU also without D3 ("Environment").

`MACE_MP` (the foundation models by name, downloaded when first used)
and `DP` are not available with TorchSim: the nodes of a cluster often
cannot reach the internet, and the file used must be the one written.
`MaceModel` of TorchSim is the class `MaceTorchSimModel` of
`mace-torch`.

**Energy model.** A calculation with TorchSim is a different engine
from one with the ASE calculator of the same model: they evaluate the
model with different code (neighbor lists, precision). Their energies
must not be combined.

### Models

Any model file of MACE is written in `[mlip].path`; changing the model
is changing the file (and `head`, for a model with several heads). The
energy model holds the path, so the results of two models are never
combined. Each model adopted is checked on the GPU like MACE-OMAT-0
(`tests/hpc/mlip_check.py`, [hpc_check.md](hpc_check.md)).

The foundation models of MACE for materials and surfaces, from the
README and the release notes of `mace-torch` (0.3.15-0.3.17), not from
their model cards. The files are in the releases of
[ACEsuit/mace-foundations](https://github.com/ACEsuit/mace-foundations):

| Model | Training data, theory | Licence | File | D3 of the workflow |
|---|---|---|---|---|
| MACE-MP-0a | MPTrj, PBE+U | MIT | `mace_mp_0/…` (small, medium, large) | yes |
| MACE-MP-0b3 | MPTrj, PBE+U | MIT | `mace_mp_0b3/mace-mp-0b3-medium.model` | yes |
| MACE-MPA-0 | MPTrj + sAlex, PBE+U | MIT | `mace_mpa_0/mace-mpa-0-medium.model` | yes |
| MACE-OMAT-0 | OMAT, PBE+U | ASL | `mace_omat_0/mace-omat-0-medium.model` (also small) | yes |
| MACE-MATPES-PBE-0 | MATPES, PBE without U | ASL | `mace_matpes_0/MACE-matpes-pbe-omat-ft.model` | yes |
| MACE-MATPES-r2SCAN-0 | MATPES, r2SCAN | ASL | `mace_matpes_0/MACE-matpes-r2scan-omat-ft.model` | no: other parameters |
| MACE-MH-1 | OMAT-24 pre-training, one head per theory | ASL | `mace_mh_1/mace-mh-1.model` | per head, below |
| MACE-OFF23, MACE-OMOL-0 | molecules, ωB97M with a dispersion | ASL | `mace_off23/…`, `mace_omol_0/…` | no: dispersion counted twice |

- **Heads of MACE-MH-1**, from the release notes of `mace-torch` 0.3.15:
  `omat_pbe` (PBE/PBE+U), `oc20_usemppbe` (PBE), `matpes_r2scan`
  (r2SCAN), `omol` (ωB97M-VV10), `spice_wB97M` (ωB97M-D3(BJ)),
  `rgd1_b3lyp` (B3LYP). D3 of the workflow suits `omat_pbe` and
  `oc20_usemppbe` only. The heads of a file are written in `observed.heads`
  of each calculation: check them on a first calculation.
- **Licences.** ASL (Academic Software License) is for non-commercial
  academic use; MIT is free. The workflow does not ship any model.
- The theory of the data decides D3: a model trained with a dispersion
  already has it; a model of another functional needs the parameters of
  that functional, which this workflow does not set.

### D3

`[mlip.dispersion]` ([configuration.md](configuration.md)) adds DFT-D3 to
the model: D3(BJ), two-body terms only, the parameters of PBE and a
cutoff of 95 bohr, the standard values set by the workflow
(`registry.D3_BJ_PBE`). The executor creates the D3 model of TorchSim
(`torch_sim.models.dispersion.D3DispersionModel`) on the device and with
the `dtype` of the MLIP, with the reference tables of the file, and sums
the two with `SumModel` of TorchSim: every call of the model gives the
energies, forces and stresses of MACE plus those of D3. The optimizers
and the constraints are those of ASE, as without D3.

- The kernel of D3 is the one of nvalchemi-toolkit-ops (NVIDIA, on
  Warp), installed with TorchSim. It computes in single precision,
  whatever `default_dtype`; its results are converted to the `dtype` of
  the model.
- The reference tables are not shipped by TorchSim nor by its kernel.
  `triboworkflow/engines/mlip/d3_tables.py` makes them once from the
  Fortran code of DFT-D3 of the Grimme group ([configuration.md](configuration.md),
  "`[mlip.dispersion]`").
- D3 enters the energy model: results with and without it are never
  combined.

## What the executor does

1. It deletes the `result.json` of every calculation of the batch, so
   that a `result.json` always belongs to the last execution.
2. It checks that `torch` sees a CUDA device (`ase_run.check_cuda`),
   computes the SHA-256 of the model file and of the file of the tables
   of D3, loads the model, once, checks its head and, with D3, sums it
   to the D3 model.
3. It runs every calculation as above. Each calculation writes its own
   `result.json`, in the format of [mlip_ase.md](mlip_ase.md). In
   `observed` it records:
   - `versions`: python, ase, the package of the model and torch, as for
     ASE, plus `torch-sim-atomistic`, `atombatch`,
     `nvalchemi-toolkit-ops`, `warp-lang` and the cuEquivariance packages
   - `enable_cueq` (true) and `cueq_method` (`uniform_1d`)
   - `dtype` of the model, e.g. `torch.float64`;
   - `heads` of the model and `head` used;
   - `model_sha256`, and with D3 `dispersion_path` (as resolved) and
     `dispersion_sha256`.
4. At the end it prints the calls of the model, with how many
   structures and atoms they had.

`max_seconds` and `elapsed` of each calculation count from the start of
the process. The time is checked between two steps, as with ASE.

## Failures

| What happens | Result |
|---|---|
| an error in one calculation (e.g. a value that is not finite) | its `result.json` has `ok` false; the others go on |
| CUDA missing, a file missing, the model or D3 cannot be loaded, or the head is missing or wrong | every `result.json` of the batch has `ok` false with the error |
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

The error is recognised by its type, `torch.cuda.OutOfMemoryError`, or by
its message: a part of the model compiled with TorchScript, as in MACE,
raises it again as a `RuntimeError` whose message keeps a line that starts
with `CUDA out of memory.`. Any other error of a call is printed once in
the log, with its traceback; each calculation of the call then says so in
one line, and its `result.json` has the error.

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
| `mace-torch` | 0.3.17 for the cuEquivariance checks |
| cuEquivariance | four matching packages, see [cuEquivariance](#cuequivariance) |
| `torch-sim-atomistic` | 0.7.0 |
| `atombatch` | 0.2.3 |
| `ase` | 3.26.0, as the workflow |
| `nvalchemi-toolkit-ops` | installed with `torch-sim-atomistic` (`[torch]`, ≥ 0.4.0): the neighbor list of the model and the kernel of D3 |
| `warp-lang` | installed with `nvalchemi-toolkit-ops`; its CUDA build must suit the driver of the GPU nodes (below) |

`torch-sim-atomistic` 0.7.0 asks for `nvalchemi-toolkit-ops[torch]>=0.4.0`
without an upper bound. Its extra `[torch]` asks for `torch>=2.8.0` at
0.4.1 and `torch>=2.10.0` at 0.6.0, so pip, left free, may replace the
`torch` with CUDA of the cluster. Install `torch` first and give
`nvalchemi-toolkit-ops` a version that accepts it. Its version and that of
`warp-lang` are recorded in `observed`.

### cuEquivariance

The workflow enables cuEquivariance for MACE on both ASE and TorchSim.
Keep `kwargs = { default_dtype = "float64" }` for MACE-OMAT-0. The GPU
environment needs the matching PyTorch frontend and CUDA kernels.

For Linux x86_64, Python 3.12, PyTorch 2.8.0+cu126 and MACE 0.3.17, use
[the CUDA 12 requirements](../envs/mlip/cueq-cu12.txt) in the MLIP environment.
Set `MLIP_PYTHON` to its Python executable and `REPO` to the checkout.
Check the proposed changes before installing. These commands use package
metadata only on the login node.

```bash
"$MLIP_PYTHON" -m pip install --dry-run -r "$REPO/envs/mlip/cueq-cu12.txt"
"$MLIP_PYTHON" -m pip install -r "$REPO/envs/mlip/cueq-cu12.txt"
"$MLIP_PYTHON" -m pip check
"$MLIP_PYTHON" -I - <<'PY'
from importlib.metadata import version
for name in ("torch", "mace-torch", "nvidia-cublas-cu12", "cuequivariance",
             "cuequivariance-torch", "cuequivariance-ops-cu12",
             "cuequivariance-ops-torch-cu12"):
    print(name, version(name))
PY
```

The four packages at 0.10.0 satisfy the
[MACE 0.3.17 requirements](https://github.com/ACEsuit/mace/blob/v0.3.17/setup.cfg).
Choose the CUDA family of the PyTorch build. Loading a newer driver
for Warp leaves a `cu126` build on CUDA 12. Package resolution alone cannot
verify that cuBLAS and the compiled extension load on the compute node.
In a one-GPU job check the imports and then run the
[paired benchmark](hpc_check.md#cuequivariance-benchmark).

```bash
"$MLIP_PYTHON" -I -c 'import torch, cuequivariance_ops_torch, cuequivariance_torch
print(torch.version.cuda, torch.cuda.get_device_name())'
```

Use a new run directory when moving from an older environment. A worker
refuses jobs prepared without the mandatory kernel identity. Historical
results are still readable.

### CUDA driver

Two libraries use the GPU of a job, `torch` and Warp,
and each needs an NVIDIA driver recent enough for the CUDA version it was
built with:

| Package | CUDA of the build | Driver |
|---|---|---|
| `torch` | that of the wheel chosen (e.g. `cu126`) | see the installation guide of PyTorch |
| `warp-lang` from PyPI (1.20.1) | 13 | R580 series or newer (CUDA 13) |
| `warp-lang` `+cu12` (releases of Warp on GitHub) | 12 | R525 series or newer |

Make sure that the jobs that run the MLIP (those of the workflow and
those of `tests/hpc/mlip_check.py`) see a suitable driver: the one of
the GPU nodes, or the one that the jobscript loads (e.g. a module of the
cluster). Check it in a job with one GPU, with the jobscript of the
calculations:

```bash
python -c "import torch; print(torch.cuda.is_available())"
python -c "import warp as wp; wp.init(); print(wp.is_cuda_available())"
```

Both must print `True`. With a driver too old for its build, Warp
prints `Insufficient CUDA driver version` when it starts and sees only
the CPU, while `torch` may still see the GPU: the neighbor list and D3
then have no GPU, even if the model loads. Warp prints the CUDA version
of the driver it uses when it starts (`Driver …`); `nvidia-smi` gives
the driver of the node, not one loaded by the jobscript.

**Loading of files.** `mace-torch` sets `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`
when it is imported (`mace/__init__.py`), to load its model files. Every
later `torch.load` of the process that does not pass `weights_only` then
unpickles the whole file, which can run code, and `torch` warns of it
(`UserWarning: Environment variable TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD
detected`, in the log of every batch). Use only model files from a source
you trust; the SHA-256 recorded in each calculation identifies the file
used. The tables of D3 are loaded with `weights_only=True`.

## What has been run

The following results predate mandatory cuEquivariance. They describe the
e3nn baseline. The new path still needs validation and timing on a GPU.

These modules have been run on one NVIDIA A100 (64 GB) with Python 3.12,
`torch` 2.8.0 (`cu126`), `mace-torch` 0.3.17, `torch-sim-atomistic` 0.7.0,
`atombatch` 0.2.3, `ase` 3.26.0, `nvalchemi-toolkit-ops` 0.4.1 and
`warp-lang` 1.20.1, with the model `mace-omat-0-medium` (head `default`) in
`float64`, on the Ni/Ni, Fe/Fe and Fe/Ni interfaces (the check of
[hpc_check.md](hpc_check.md) and the steps of the workflow). Observed:

- the single points of TorchSim against the ASE calculator and in a batch
  against one at a time, without D3 (energy within 1.1e-9 eV, forces within
  1.9e-9 eV/Å, stress within 2.1e-11 eV/Å³ on the three interfaces), and the
  relaxations in a batch against one at a time;
- D3 (BJ, two-body): the single points in a batch against one at a time agree
  within the tolerances of the kernel, which computes in single precision
  (energy within 3.8e-6 eV, forces within 6.4e-6 eV/Å);
- the split of the calls that run out of the memory of the GPU: with 200
  copies per interface (Fe/Fe and Fe/Ni) the limit of atoms was halved (31
  halvings in the reports of the check) and every calculation ended well;
- the change from `BFGSLineSearch` to `FIRE2` in a batch and one at a time,
  with a relaxation given one step of each (`--fallback-maxsteps 1`).

## What is not done

- Molecular dynamics, a relaxation of the cell, other optimizers, the
  autobatchers of TorchSim and a run on CPU are not available.
- The other MLIP backends (ASE, LAMMPS) are not engines of the workflow;
  `charge` runs with pw.x only.
- The recovery of a difficult relaxation to convergence by `FIRE2` has not
  been observed: the change of optimizer has been run, with a calculation
  stopped on purpose at its steps. In the workflow, no relaxation needed it.
- The checks of the split of the calls and of a batch against one at a time
  for the relaxations use the model without D3. The runs of the workflow with
  D3 include relaxations, but none ran out of memory.
- The gain of a batch over the same calculations one after another has not
  been shown: on the small sets run, the times are the same within the
  variation between runs. A conclusion needs repeated runs, alternating the
  order, and larger sets.
- D3 has not been compared with another implementation (no public test of
  TorchSim or of its kernel compares them with the code of Grimme), that
  the array `r2r4` of the Fortran code is what the kernel reads as `r4r2`,
  nor has the kernel of D3 been seen to run out of memory with the error of
  `torch` that halves the calls, nor the heads of a model compiled with
  `compile_mode`.
- D3 with another damping, the three-body term, or the parameters of
  another functional are not available.
- The versions above are the ones proven. The check accepts a range for
  `nvalchemi-toolkit-ops` and `warp-lang` (it shows them, it does not pin
  them); only `torch-sim-atomistic`, `atombatch` and `ase` are pinned.

