"""Shared fixtures: lock files of envs/, installed distributions, MLIP model types.

OpenBLAS runs with one thread: its results depend on the number of threads
at round-off level, and the golden values are compared exactly
(golden_cases.py). This must happen before numpy is imported.
"""

import os

os.environ.update({'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1'})

import re  # noqa: E402
from dataclasses import replace  # noqa: E402
from importlib import metadata  # noqa: E402
from pathlib import Path  # noqa: E402

import pytest  # noqa: E402
from packaging.utils import canonicalize_name  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ENVS = ROOT / 'envs'


@pytest.fixture(scope='session')
def chain(tmp_path_factory):
    """The run of the nine steps of the interface workflow, finished (``chain_helpers.py``).

    Built once for the whole session, in about a minute, by the tests that read it.
    """
    from chain_helpers import build_chain

    return build_chain(tmp_path_factory.mktemp('chain'))


@pytest.fixture
def mlip_types_restored():
    """The registry of MLIP model types as it was, whatever the test registers."""
    from triboworkflow.engines.mlip.registry import MODEL_TYPES

    saved = dict(MODEL_TYPES)
    yield
    MODEL_TYPES.clear()
    MODEL_TYPES.update(saved)


@pytest.fixture
def write_magnetizations():
    """Set QE output moments in completed synthetic records, leaving other results intact."""
    from triboworkflow.core.store import read_record, write_record

    def write(sdir, pairs):
        for calc_id, (total, absolute) in pairs.items():
            record = read_record(sdir, calc_id)
            output = {**record.results['output'],
                      'total_magnetization': total, 'absolute_magnetization': absolute}
            write_record(sdir, replace(record, results={**record.results, 'output': output}))

    return write


@pytest.fixture
def read_lock():
    """Return a function giving the {name: version} pins of envs/<env>/requirements.lock."""

    def read(env):
        text = (ENVS / env / 'requirements.lock').read_text()
        pins = re.findall(r'^([A-Za-z0-9_.-]+)==(\S+)', text, re.M)
        return {canonicalize_name(name): version for name, version in pins}

    return read


@pytest.fixture
def installed_versions():
    """{name: version} of the distributions installed in the running interpreter.

    Build metadata left in the repository root (found when the root is on
    sys.path, as with 'python -m pytest') is not an installed distribution.
    """
    return {canonicalize_name(d.metadata['Name']): d.version
            for d in metadata.distributions()
            if Path(d.locate_file('')).resolve() != ROOT}
