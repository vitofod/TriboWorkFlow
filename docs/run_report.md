# Report on a run of the interface workflow

`tests/hpc/interface_check.py report` reads the folder of a run of the
interface workflow, made with the `triboworkflow` commands on an HPC machine,
and says for each topic whether the files agree with what the package
promises. It is the tool to look at a run that has just finished, or a part
of it: whether the steps hand each other the right data, whether the jobs
that interpolate the PES and compute the shear strength did their work, and
what they cost.

It is read only. It writes nothing, in the run or elsewhere; it runs no
program, no scheduler and no calculation. It needs the virtual environment of
the package (it reads the records and the settings with the package), not the
HPC machine: copy the run and read it where you like.

```bash
rsync -a --exclude OUT/ <run>/ <local folder>/<run>/       # on your computer
python tests/hpc/interface_check.py report <local folder>/<run> [--sacct <file>]
```

The output directories of pw.x (`OUT/`) are not needed. Copy the rest: the
records, the outputs (`output.pwo`), the structures, the group folders with
the logs of the jobs (`jobs/*/job.*.err`), the figures, the text files of the
steps (`adhesion/*.output`, `ppes/*.output`, `charge/*.output`,
`shear/shear.output`), the cube files of `charge` (large: copy them only to
look at them), the slab files, and
the charge densities (`density.filplot`, large) if you want the charge checked.
The path of the run in the report is where you copied it.

## The file of `sacct`

Memory, walltime and the state of the jobs are known to the scheduler only.
On the machine, once the jobs are over, save its accounting outside the run
(the run is not changed) and copy it next to the run:

```bash
sacct -P -j <ids> -o JobID,JobName,State,ExitCode,Elapsed,Timelimit,ReqMem,MaxRSS,NodeList > sacct.txt
```

`<ids>` are the job ids of the groups, comma separated: they are in
`jobs/*/submitted.json` (`job_ids`). Give the file with `--sacct`. Without it
the memory and the walltime of the jobs are `not observed`, and so is the
`accounting` topic. `MaxRSS` is the largest of the job and its steps.

## Verdicts

One verdict per topic, as `qe_check.py report` gives them: `ok`; `note`, a
difference to look at; `not observed`, what the run did not show (a step not
run yet, a file not copied, no `sacct` file); `PROBLEM`, an inconsistency of
the files or a behaviour other than the package's. The exit status is 1 when
a verdict is `PROBLEM`.

| Topic | What it reads | `PROBLEM` when |
|---|---|---|
| `steps` | `orchestrator.json`; the entries of `system.json` of each step, done and current; apart, the files of the analysis of each step whose entries are current, with their stamp ([interface.md](interface.md), *Files of an analysis*) | a step is `failed` or `blocked`, or a file of a step carries the stamp of another analysis than the one saved. `not observed` while a step is waiting, running or `manual`, or when the entries of a step are not current, whatever its files. `note` for a run made before the files of the later versions were written (the PDF of the figure of the PES; `shear.output` and the figures of the paths; the tables, figures and cube file of `adhesion`, `ppes` and `charge`; the stamps): the text names, for each step, the files it lacks or that carry no stamp, which this version of the package writes analysing it again. A cube file not copied counts as lacking |
| `<step> calculations` | the record of each calculation of `pes`, `pes_scf`, `adhesion`, `ppes`, `charge` | parsing is not `ok`; the version or the UPF files printed differ from the expected; `structure_out.extxyz` is missing; the charge density is not `ok`; the calculations of the step do not share one energy model. With an MLIP the text names the device the executor found |
| `batches` (MLIP only) | the logs of the batches, `jobs/*/batch_*/torchsim_run.log` | never a `PROBLEM`. `note` when a call of the model was halved because the GPU ran out of memory: the text gives the lowest `max_atoms` reached, which `[execution.engines.mlip-torchsim] max_atoms` can give from the start. `not observed` without logs |
| `model files` (MLIP only) | `observed` of the records: `model_sha256`, `dispersion_sha256` (with `[mlip.dispersion]`) and `head` | Over every calculation of the run. `PROBLEM` when they observed two values of one of them: a file replaced, or another head, during the run. `not observed` when a calculation observed none (not run, stopped before its executor wrote, or an executor of an earlier version) |
| `spin` | `nspin` and `starting_magnetization(i)` of every `input.pwi`, against `[[atomic_species]]` | `nspin` differs among the inputs, or a magnetization differs from the settings. `note` when none is spin-polarized |
| `magnetization` | the total and absolute magnetization of every complete calculation of `pes`, `pes_scf`, `adhesion`, `ppes`, `charge`, from its record or, for a record written before they were read, from its `output.pwo` | never: a disagreement is physics, not files. `note` when the calculations that an analysis combines disagree, as the analyses compare them ([interface.md](interface.md), *Magnetization*), or when the interfaces of one geometry in different steps disagree (the interface of `adhesion` at a site, the shift 0 of `ppes` and the interface of `charge` there: same atoms, same positions); the text names the calculations and the values. `not observed` without a complete spin-polarized calculation |
| `slab 1`, `slab 2` (`slabs` when a file cannot be read) | the slab files as the workflow reads them ([structures.md](structures.md)) | a file cannot be read (e.g. its c is not perpendicular to a and b). `note` when a slab was rotated or lost data: it says which |
| `pes`, `pes_scf` | the entries `<pes>.data`, `energy.grid`, `min_site`, `max_site`, `structure.opt` | a key of the results is missing (the verdict names the point and the key; the other comparisons go on); an energy in eV differs from `Final energy` or the last `!` line of its output times the Ry in eV; `hs_unique_ev` is not sorted, or `min_site` and `max_site` are not its ends; a row of `hs_unique_ev` does not have the energy of its point or its first lateral shift; a row of `hs_unique_jm2` is not the same row with the energy converted to J/m^2 on the area of the cell of the lowest point |
| `plotpes`, `plotpes_scf` | `energy.pes_ev`, `pes_jm2`, `grid.hs_all_*`; the figure, `pes_<name>.png` and, when there, `pes_<name>.pdf` | the minimum of `pes_ev` is not 0, or a figure is not a PNG or a PDF. The text names the files of the figure, or says that the run has no PDF |
| `match job`, `plotpes job`, `plotpes_scf job`, `shear job` | the group folder of the analysis (`outcome.json`, `submitted.json`, the logs), the line of `sacct` | the outcome is not `analysed` or `done`, or the group folder is missing. The text gives the job, the time of the outcome, the size of the log and the warnings; with `--sacct` also the state, the walltime used and the memory |
| `adhesion` | `structure.opt.<type>.*`, `data.*`, `adhesion.<type>` | a slab is not a `Slab` with Miller indices; an interface carries no `interface_region` on both slabs; the adhesion energies or the corrugation differ from those recomputed from the energies of the four calculations. The text gives the k-point grids |
| `ppes` | the input of each shift against the interface of the adhesion | an atom of the bottom slab moved, or an atom of the top slab moved other than by the shift along z, by more than 1e-5 Å |
| `charge fragments` | the inputs of the three calculations against the interface of the adhesion and its `interface_region` | the interface of the first calculation is not the interface of the adhesion (same atoms, moved together); a fragment does not have the species, labels, order and coordinates of the atoms of its slab in that interface; the three are not in one cell |
| `charge densities` | the three `density.filplot` | one that is there cannot be read (the verdict gives the file and the error); they are not on one grid, cell, cutoffs and energy model. `not observed` only when a file is missing. The text gives the time to read them and, on Linux, the peak memory of the report |
| `charge contact plane` | `charge.<type>.displacement.<site>.z` | the region between the slabs has no width or no finite integral |
| `shear time`, `shear warnings` | the log of the job of the shear | `note` when the log has `DeprecationWarning` lines; the text gives their number, the warnings and the log size |
| `shear convergence` | `shearstr.*` against `[interface.shear.mep]` | a shear strength is not a finite number. `note` when a string stopped at `nstepmax` without reaching `tol`: it is written like one that converged ([interface.md](interface.md), *Step `shear`*) |
| `shear output` | `shear/shear.output` against `shearstr.*` and `npts` of `[interface.shear.mep]` | a shear strength (to 1e-9) or an `nstep` of its table differs from the entry, or a profile does not have `npts` rows. `not observed` when the file is not there (a run made before it was written, or not copied) |
| `shear cell` | `a`, `b` of `structure.init.interface` against the cell of the lowest point of the PES | the difference is above 1e-3 Å. `note` above 1e-6 Å |
| `accounting` | the file of `sacct`, the `manifest.json` and `analysis.json` of the groups | a job ended `OUT_OF_MEMORY` or `TIMEOUT`, or its `Timelimit` is not the walltime of its group (the one the worker takes `max_seconds` from and the submission gave the scheduler: they must be equal, but for the seconds, which Slurm rounds up to the next minute: 3601 s is `01:01:00`); a group written by an earlier version (its `schema_version` is below the current one, so it has no walltime of each step) is counted and not compared, whereas a group of the current version whose file is missing or cannot be read is a `PROBLEM` that names it and why. `note` when some jobs are not in the file |

A check that meets an entry or a file of a shape it does not expect does not stop
the report: its verdict is a `PROBLEM` that says the check stopped, with the error,
and the other topics go on.

## What it does not say

The report checks the files against one another and against the output of
pw.x. It does not check that the numbers are right. A `PROBLEM` is a file
that disagrees with another; an `ok` is that none does.

The run that `tests/test_interface_chain.py` makes to test the report has a
stand-in for pw.x (ASE's EMT, a classical potential) and for pp.x (a uniform
density): the surfaces vary from point to point, but the charge displacement
is zero and the energies are not DFT. It shows that the steps pass the right
data along, and that the report catches the breaks that
`tests/test_interface_check.py` makes on a copy.
