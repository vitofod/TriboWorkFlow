# Author: Vito Foderà
# Created: 2026-12-17

"""Time one MACE benchmark case on a GPU in the MLIP environment.

Run by the script from ``mlip_check.py benchmark``. Only this test loads an
e3nn reference. The reference never enters a workflow job or a record.
"""

import json
import runpy
import sys
import time
from pathlib import Path

import ase
import numpy as np
from ase.io import read
from ase.stress import voigt_6_to_full_3x3_stress


def measure(backend, structures, synchronize, repeats):
    """Time complete evaluations of the same structures after two warm-up calls."""
    properties = ('energy', 'forces', 'stress')
    for _ in range(2):
        backend.evaluate(structures, properties)
    synchronize()
    seconds = []
    for _ in range(repeats):
        start = time.perf_counter()
        results = backend.evaluate(structures, properties)
        synchronize()
        seconds.append(time.perf_counter() - start)
    return results, seconds


def run(executor_path, case):
    """Write single points and timings of one isolated ASE or TorchSim case."""
    import torch
    from atombatch import SequentialBackend, TorchSimBackend

    runner = runpy.run_path(executor_path)
    executor = runner['ase_run']
    device = executor.check_cuda()
    plan = json.loads(Path('../mlip_check.json').read_text(encoding='utf-8'))
    names = plan['cases'][case]
    call = plan['calls'][case]
    ase_case = case.startswith('ase_')
    loader = executor.load_calculator if ase_case else runner['load_model']
    path = call['kwargs']['model_path' if ase_case else 'model']
    digest = executor.file_sha256(path)
    if case.endswith('_cueq'):
        loaded, observed = executor.load_mace(call, loader)
    else:
        loaded = loader(call)
        from e3nn import o3

        network = loaded.models[0] if ase_case else loaded.model
        parameter = next(network.parameters())
        if (loaded._enable_cueq or loaded._enable_oeq or parameter.device.type != 'cuda'
                or not network.interactions
                or not all(isinstance(layer.conv_tp, o3.TensorProduct)
                           for layer in network.interactions)):
            raise RuntimeError('Expected an e3nn reference on CUDA')
        observed = {'enable_cueq': False, 'dtype': str(parameter.dtype), 'versions': {}}
    heads = executor.calculator_heads(loaded) if ase_case else runner['model_heads'](loaded)
    observed.update(device=device['device'], model_path=str(Path(path).resolve()),
                    model_sha256=digest, heads=list(heads),
                    head=executor.check_head(heads, call['kwargs'].get('head')))
    versions = observed['versions']
    versions.update(python=sys.version.split()[0], ase=ase.__version__, torch=device['torch'])
    for package in ('mace-torch', 'e3nn', *runner['BATCH_PACKAGES']):
        versions[package] = executor.version_of(package)

    files = [Path(name) / executor.STRUCTURE_FILE for name in names]
    structures = [read(path, format='extxyz') for path in files]
    # SequentialBackend calls calculate even on identical copies, bypassing the ASE cache.
    backend = SequentialBackend(loaded) if ase_case else TorchSimBackend(loaded)
    results, times = measure(backend, structures, torch.cuda.synchronize, plan['repeats'])
    for path, result in zip(files, results, strict=True):
        stress = voigt_6_to_full_3x3_stress(result['stress'])
        executor.write_result(path.with_name(executor.RESULT_FILE), {
            'ok': True, 'energy': float(result['energy']),
            'forces': np.asarray(result['forces']).tolist(), 'stress': stress.tolist(),
            'input_sha256': executor.file_sha256(path), 'observed': observed,
            'batch_seconds': times,
        })


if __name__ == '__main__':
    run(sys.argv[1], sys.argv[2])
