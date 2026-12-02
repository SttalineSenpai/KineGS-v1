# Copyright (c) 2026 KineGS contributors
# Use and redistribution terms are in LICENSE.

"""Report provenance for the installed CUDA backends."""
from functools import lru_cache
import hashlib
from pathlib import Path

from diff_gaussian_rasterization_kinegs import UPSTREAM_COMMIT, binary_fingerprints


ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / 'submodules/diff-gaussian-rasterization-kinegs'
COMMIT = UPSTREAM_COMMIT


@lru_cache(maxsize=1)
def backend_provenance() -> dict:
    import fused_ssim_cuda
    from simple_knn import _C as simple_knn_cuda

    fingerprints = binary_fingerprints()
    fingerprints.update({
        'fused_ssim': hashlib.sha256(Path(fused_ssim_cuda.__file__).read_bytes()).hexdigest(),
        'simple_knn': hashlib.sha256(Path(simple_knn_cuda.__file__).read_bytes()).hexdigest(),
    })
    return {
        'root': str(BACKEND),
        'repository_kind': 'bundled_submodules',
        'commit': COMMIT,
        'binary_sha256': fingerprints,
    }
