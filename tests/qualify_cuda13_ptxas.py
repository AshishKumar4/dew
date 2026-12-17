"""Deviceless acceptance for the installed CUDA 13 plugin, run in a fresh process:
JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES='' PYTHONPATH=src:tests:tools python tests/qualify_cuda13_ptxas.py
"""
import hashlib
import tempfile
from pathlib import Path

import compile_records
import kernel_compile as gate
from test_kernel_configs import _gathered_on_a_b200

from dew import _cache
from dew._devices import cuda_builds
from dew.nn.kernels import generation
from dew.nn.kernels.templates import assembled, kernel_names, refusals


def qualify():
    if cuda_builds() != ['cuda13']:
        raise RuntimeError('this qualification requires the installed CUDA 13 plugin alone')
    assembler = gate.ptxas_of('cuda13')
    launch, args = _gathered_on_a_b200('input gradient, its rows gathered')
    with tempfile.TemporaryDirectory() as directory, refusals.scope(), generation.assumed('sm100'):
        tile = launch.derived(args, generation.gpu_target())
        if tile is None:
            raise RuntimeError('no gathered input-gradient tile on the B200')
        fn, operands = launch.lowering(args, tile)
        with _cache.uncached(), gate._dumped(directory):
            exe = gate.lowered_for(fn, operands, 'sm100').compile()
        binary, = assembled.binaries(exe, spills=True)
        if binary.kernel != launch.KERNEL or not binary.launch:
            raise RuntimeError(f'expected the named gathered launch, got {binary}')
        # No inherited PTX, evidence cache, or same-named PTX from another launch. There must be
        # exactly one fresh dump whose entry names the returned binary, including its launch digest.
        matches = []
        for path in Path(directory).glob('*.ptx'):
            ptx = path.read_text()
            entry = compile_records.PTX_ENTRY.search(ptx)
            if entry and kernel_names.kernel_of(entry[1]) == (binary.kernel, binary.launch, binary.index):
                matches.append(ptx)
        if len(matches) != 1:
            name = kernel_names.launch_name(binary.kernel, binary.launch, binary.index)
            raise RuntimeError(f'expected one fresh PTX dump for {name}, got {len(matches)}')
    ptx, = matches
    assembly = gate._assembled(ptx, 'sm100', assembler)
    if assembly.cubin is None or assembly.registers is None or assembly.spilled is None:
        raise RuntimeError(f'no independent ptxas register/spill report: {assembly}')
    offline = gate.ptxas_read(assembly)
    if binary.spilled is None:
        raise RuntimeError('CUDA plugin returned no spilled_bytes measurement')
    plugin = binary.registers, binary.spilled
    if (offline.registers, offline.spilled) != plugin or binary.spilled or offline.losses:
        raise RuntimeError(f'plugin {plugin}, offline {offline}: {assembly.notes}')
    print(f'{binary.kernel}/{binary.launch}: PTX {hashlib.sha256(ptx.encode()).hexdigest()}, '
          f'{assembler}, plugin {plugin}, offline ({offline.registers}, {offline.spilled})')


if __name__ == '__main__':
    qualify()
