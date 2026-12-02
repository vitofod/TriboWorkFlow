# TriboWorkFlow

Workflows for the properties of solid interfaces (matching of two slabs,
potential energy surfaces, adhesion, perpendicular PES, charge displacement,
shear strength) with Quantum ESPRESSO, run through a batch scheduler on an HPC
cluster. It is a port of the TribChem interface workflows that needs no
MongoDB, FireWorks or atomate: the state of a run is a folder of plain files.

**Status: pre-alpha.** Only the interface workflow with Quantum ESPRESSO
(`pw.x`, `pp.x`) is implemented, and the examples assume Slurm. QE 7.1, 7.2
and 7.3 are the versions the code is written for; its
reading of `pw.x` output was checked on 7.1 and 7.2. The licence is still to be
decided; the licences of third-party code are in [NOTICE](NOTICE).

## Install

Python 3.12 and [uv](https://docs.astral.sh/uv/) are needed. The full
instructions, with a plain `pip` alternative, are in section 2 of the
[user guide](docs/user_guide.md#2-requirements-and-installation).

```bash
git clone https://github.com/vitofod/TriboWorkFlow.git
cd TriboWorkFlow
PYTHON=$(python3.12 -c 'import sys; print(sys.executable)') VENV=$HOME/venvs/triboworkflow \
    UV=<path-to-uv> bash envs/dev/create_env.sh
source $HOME/venvs/triboworkflow/bin/activate
triboworkflow --help
```

## Use

1. Read the [user guide](docs/user_guide.md): from the installation to the
   results of a complete run, with every setting explained.
2. Start from the files of [`examples/fe3c_ni/`](examples/fe3c_ni/):
   `config.toml` (settings of the run), `jobscript.sh` (resources and
   environment of the calculation jobs) and `analysis.sh` (resources of the
   analysis jobs). Their values are those of the machine where they were
   written: replace them with yours.
3. Check the settings with `triboworkflow check`, rehearse with
   `triboworkflow start --dry-run`, and run with `triboworkflow start`.

## Documentation

| Document | Content |
|---|---|
| [docs/user_guide.md](docs/user_guide.md) | installation, settings, jobscripts, commands, a complete run, troubleshooting |
| [docs/cli.md](docs/cli.md) | every command, with examples |
| [docs/configuration.md](docs/configuration.md) | every key of `config.toml` |
| [docs/interface.md](docs/interface.md) | the nine steps of the interface workflow |
| [docs/execution.md](docs/execution.md) | jobs, workers, relaunches, the orchestrator |

The other documents in `docs/` describe parts of the code for developers.
