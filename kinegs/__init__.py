# Copyright (c) 2026 KineGS contributors
# Use and redistribution terms are in LICENSE.

"""KineGS: Standalone Zero-Render 3D Kinematic Gating and Secant Trajectory Extrapolation Engine for 3DGS."""
from .core import (
    KineGSCamera,
    KineGSConfig,
    KineGSModel,
    evaluate_kinegs,
    golden_ratio_stride,
    load_colmap_scene,
    render_kinegs,
    train_kinegs,
)
from .runtime import BACKEND, COMMIT, ROOT, backend_provenance

__all__ = [
    'BACKEND',
    'COMMIT',
    'ROOT',
    'KineGSCamera',
    'KineGSConfig',
    'KineGSModel',
    'backend_provenance',
    'evaluate_kinegs',
    'golden_ratio_stride',
    'load_colmap_scene',
    'render_kinegs',
    'train_kinegs',
]
