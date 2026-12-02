# Copyright (c) 2026 KineGS contributors
# Use and redistribution terms are in LICENSE.

"""CLI entrypoint for KineGS (`python -m kinegs` / `KineGS.cmd`)."""
from __future__ import annotations

from argparse import ArgumentParser
import ast
from collections.abc import Callable, Iterable
from datetime import datetime, timezone
import json
from pathlib import Path
import unittest

from .runtime import ROOT, backend_provenance

def _verify_zero_fastgs_python_imports(core_path: Path) -> dict:
    tree = ast.parse(core_path.read_text(encoding='utf-8'), filename=str(core_path))
    imports: list[str] = []
    forbidden_roots = {'arguments', 'gaussian_renderer', 'scene', 'utils', 'lpipsPyTorch', 'FastGS'}
    violations: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append(alias.name)
                if alias.name.split('.')[0] in forbidden_roots:
                    violations.append(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.append(node.module)
            if node.module.split('.')[0] in forbidden_roots:
                violations.append(node.module)
    return {
        'verified_zero_fastgs_python_imports': len(violations) == 0,
        'violations': violations,
        'cuda_extensions_reused': sorted(
            [m for m in set(imports) if m in ('diff_gaussian_rasterization_kinegs', 'fused_ssim', 'simple_knn._C')]
        ),
    }


def _run_core_unit_tests() -> dict:
    tests_dir = ROOT / 'tests'
    if not tests_dir.is_dir():
        return {'found': False, 'ran': 0, 'passed': True}
    loader = unittest.TestLoader()
    suite = loader.discover(str(tests_dir), pattern='test_*.py')
    runner = unittest.TextTestRunner(verbosity=0)
    res = runner.run(suite)
    return {
        'found': True,
        'ran': int(res.testsRun),
        'failures': len(res.failures),
        'errors': len(res.errors),
        'passed': res.wasSuccessful(),
    }


def cmd_check() -> int:
    prov = backend_provenance()
    import torch
    from . import core as kinegs_core

    ast_check = _verify_zero_fastgs_python_imports(Path(kinegs_core.__file__).resolve())
    unit_res = _run_core_unit_tests()

    ok = (
        bool(torch.cuda.is_available())
        and ast_check['verified_zero_fastgs_python_imports']
        and bool(unit_res['passed'])
    )

    out = {
        'project': 'KineGS',
        'root': str(ROOT),
        'core_engine': {
            'module': 'kinegs.core',
            'path': str(Path(kinegs_core.__file__).resolve()),
            **ast_check,
            'classes': ['KineGSConfig', 'KineGSModel', 'KineGSCamera'],
            'entrypoints': ['train_kinegs', 'render_kinegs', 'evaluate_kinegs', 'load_colmap_scene'],
        },
        'unit_tests': unit_res,
        'control_backend': prov,
        'torch_version': torch.__version__,
        'cuda_available': bool(torch.cuda.is_available()),
        'cuda_device': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        'status': 'PASS' if ok else 'FAIL',
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0 if ok else 1


def cmd_train(
    args, *, wrap_iterations: Callable[[range], Iterable[int]] | None = None
) -> int:
    from .core import KineGSConfig, train_kinegs

    scene_dir = Path(args.scene).resolve()
    ts = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    out_dir = (
        Path(args.out).resolve()
        if args.out
        else (ROOT / 'runs' / 'standalone_core' / scene_dir.name / f'{args.iterations}_{ts}')
    )
    cfg = KineGSConfig(
        iterations=args.iterations,
        resolution=args.resolution,
        llffhold=args.llffhold,
        seed=args.seed,
        grad_abs_thresh=args.grad_abs_thresh,
        dense=args.dense,
        highfeature_lr=args.highfeature_lr,
    )
    print(f'[KineGS Core] Training {scene_dir.name} ({cfg.iterations} steps) -> {out_dir}', flush=True)
    res = train_kinegs(
        scene_dir,
        cfg,
        out_dir=out_dir,
        save_ply=args.save_ply,
        save_ckpt=args.save_ckpt,
        save_eval_renders=args.save_eval_renders,
        skip_train_render=args.skip_train_render,
        cache_train_gt=args.cache_train_gt,
        cuda_event_timing=args.cuda_event_timing,
        wrap_iterations=wrap_iterations,
    )
    cuda_timing = f"CUDA events={res['cuda_train_seconds']:.2f}s | " if args.cuda_event_timing else ''
    print(
        f"[KineGS Core] Done in {res['train_loop_wall_seconds']:.2f}s (training loop wall) | "
        f"{cuda_timing}"
        f"ExRenders={res['extra_multiview_renders']} (densify={res['extra_densify_prune_renders']}, guard={res['extra_guard_verify_renders']}) | "
        f"Eval PSNR={res['eval_metrics']['mean_psnr']:.4f} dB | "
        f"Eval P10={res['eval_metrics']['p10_psnr']:.4f} dB | "
        f"Eval SSIM={res['eval_metrics']['mean_ssim']:.5f} | "
        f"Final Points={res['final_points']:,d}",
        flush=True,
    )
    return 0


def add_train_arguments(parser: ArgumentParser) -> None:
    parser.add_argument(
        '-s', '--scene', '--source_path', dest='scene', required=True,
        help='Path to COLMAP scene directory (containing images/ and sparse/0/).',
    )
    parser.add_argument('--iterations', type=int, default=5000, help='Total training iterations (default: 5000).')
    parser.add_argument('-r', '--resolution', type=int, default=-1, help='Resolution factor matching FastGS (-1: cap >1600w to 1600).')
    parser.add_argument('--llffhold', type=int, default=8, help='Hold-out every N-th view for evaluation (default: 8).')
    parser.add_argument('--seed', type=int, default=0, help='Random seed (default: 0).')
    parser.add_argument('--grad-abs-thresh', type=float, default=0.0004, help='Split absolute gradient threshold (default: 0.0004).')
    parser.add_argument('--dense', type=float, default=0.001, help='Extent fraction separating clone vs split (default: 0.001).')
    parser.add_argument('--highfeature-lr', type=float, default=0.015, help='Higher-order SH learning rate (default: 0.015).')
    parser.add_argument('-m', '--out', '--model_path', dest='out', default=None, help='Output directory.')
    parser.add_argument('--save-ply', action='store_true', help='Export final 3D Gaussians to point_cloud.ply.')
    parser.add_argument('--save-ckpt', action='store_true', help='Save full model+optimizer .pth checkpoint.')
    parser.add_argument('--save-eval-renders', action='store_true', help='Save eval rendered PNGs and GT PNGs.')
    parser.add_argument('--skip-train-render', action='store_true', help='Skip rendering training views for post-training metrics.')
    parser.add_argument('--cache-train-gt', action='store_true', help='Upload training reference images to GPU once, before the first step.')
    parser.add_argument('--cuda-event-timing', action='store_true',
                        help='Also report FastGS-style per-step CUDA event time.')

def main() -> int:
    parser = ArgumentParser(
        prog='kinegs',
        description='KineGS: Standalone Zero-Render 3D Kinematic Gating & Secant Trajectory Extrapolation Engine',
    )
    sub = parser.add_subparsers(dest='command')
    sub.add_parser(
        'check',
        help='Verify standalone kinegs.core AST imports, unit tests, installed CUDA sublibraries, and CUDA environment.',
    )

    tr = sub.add_parser('train', help='Train a scene directly using the standalone kinegs.core engine.')
    add_train_arguments(tr)

    args = parser.parse_args()
    if args.command in (None, 'check'):
        return cmd_check()
    if args.command == 'train':
        return cmd_train(args)
    parser.print_help()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
