# Copyright (c) 2026 KineGS contributors
# Use and redistribution terms are in LICENSE.

"""Build and load KineGS's optional CUDA extensions."""
from functools import lru_cache
from importlib import import_module
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig

import torch


def _windows_build_environment():
    if os.name != 'nt' or 'VSCMD_ARG_TGT_ARCH' in os.environ:
        return {}

    compiler = shutil.which('cl')
    if compiler is not None:
        for parent in Path(compiler).parents:
            vcvars = parent / 'Auxiliary' / 'Build' / 'vcvars64.bat'
            if not vcvars.is_file():
                continue
            # Use cl on PATH so an older NVCC does not get a newer MSVC via autodiscovery.
            command = f'cmd.exe /d /u /s /c "call "{vcvars}" >nul && set"'
            output = subprocess.check_output(command).decode('utf-16-le')
            keys = {'PATH', 'INCLUDE', 'LIB', 'LIBPATH', 'VSCMD_ARG_TGT_ARCH', 'VCINSTALLDIR'}
            pairs = [line.partition('=') for line in output.splitlines()]
            return {key.upper(): value for key, _, value in pairs if key.upper() in keys}

    from setuptools import distutils

    # PyTorch 2.1 reads this module via the parent package during MSVC discovery.
    import_module(f'{distutils.__name__}._msvccompiler')
    return {}


@lru_cache(maxsize=None)
def load_cuda_extension(stem: str) -> None:
    from torch.utils.cpp_extension import load

    cuda_dir = Path(__file__).with_name('cuda')
    build_environment = _windows_build_environment()
    path = build_environment.get('PATH', os.environ.get('PATH', ''))
    if shutil.which('ninja', path=path) is None:
        candidates = [
            sysconfig.get_path('scripts'),
            sysconfig.get_path('scripts', vars={'base': sys.base_prefix}),
        ]
        try:
            from ninja import BIN_DIR
        except ImportError:
            BIN_DIR = ''
        if BIN_DIR:
            candidates.append(str(BIN_DIR))
        for directory in candidates:
            if shutil.which('ninja', path=directory):
                build_environment['PATH'] = os.pathsep.join((directory, path))
                break
        else:
            raise RuntimeError('The KineGS CUDA extensions require Ninja to build.')
    previous_environment = {name: os.environ.get(name) for name in build_environment}
    os.environ.update(build_environment)
    try:
        load(
            name=f'kinegs_{stem}',
            sources=[str(cuda_dir / f'{stem}{suffix}') for suffix in ('.cpp', '.cu')],
            extra_cuda_cflags=['-O3'],
            is_python_module=False,
        )
    finally:
        for name, value in previous_environment.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def load_tile_loss_kernel():
    load_cuda_extension('tile_loss')
    return torch.ops.kinegs_tile_loss.image_gradient
