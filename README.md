# TriboWorkFlow

Workflows for the properties of solid interfaces with Quantum ESPRESSO and MLIPs.

**Status: pre-alpha.** Only the interface workflow with Quantum ESPRESSO
(`pw.x`, `pp.x`) is implemented, and the examples assume Slurm. QE 7.1, 7.2
and 7.3 are the versions the code is written for. The licence is still to be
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
   results of a complete run, with every setting explained. For a first run
   follow the [tutorial](docs/tutorial.md): one system, from the two slabs to
   the figures, with the files of [`examples/ni_ni/`](examples/ni_ni/).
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
| [docs/tutorial.md](docs/tutorial.md) | a complete run of one system, step by step, with the results read |
| [docs/cli.md](docs/cli.md) | every command, with examples |
| [docs/configuration.md](docs/configuration.md) | every key of `config.toml` |
| [docs/interface.md](docs/interface.md) | the nine steps of the interface workflow |
| [docs/execution.md](docs/execution.md) | jobs, workers, relaunches, the orchestrator |

The other documents in `docs/` describe parts of the code for developers.
