# Copyright (c) 2026 KineGS contributors
# Use and redistribution terms are in LICENSE.

"""Run the KineGS v1 benchmark on user-provided COLMAP dataset roots."""
from __future__ import annotations

from argparse import ArgumentParser, BooleanOptionalAction
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import mean
import time
from unittest.mock import patch
from uuid import uuid4

from PIL import Image
import lpips
import torch

from . import core
from ._cuda_extensions import _windows_build_environment, load_tile_loss_kernel
from ._higs_adam import load_higs_kernels
from ._view_stats import load_view_stats_kernel
from .runtime import ROOT, backend_provenance

METHOD = 'kinegs_5k_a1a4_r4_cfsh_higs_bf16_fused_raw'
DATASETS = ('dtu', 'llff', 'mip360')
METRICS = ('mean_psnr', 'p10_psnr', 'mean_ssim', 'mean_lpips')


def discover_scenes(datasets, selected):
    roots = {}
    for dataset, directory in datasets:
        if dataset not in DATASETS or dataset in roots:
            raise ValueError(f'Use each dataset name at most once from {", ".join(DATASETS)}')
        root = Path(directory).expanduser().resolve()
        if not root.is_dir():
            raise ValueError(f'Dataset directory not found: {root}')
        roots[dataset] = root
    scenes = []
    for dataset, root in roots.items():
        for scene in sorted(root.iterdir()):
            if (not scene.is_dir() or (selected and scene.name not in selected)
                    or not ((scene / 'images').is_dir() or (scene / 'sparse').is_dir())):
                continue
            sparse = scene / 'sparse/0'
            cameras_ok = any(all((sparse / f'{kind}.{ext}').is_file() for kind in ('images', 'cameras'))
                             for ext in ('bin', 'txt'))
            points_ok = any((sparse / f'points3D.{ext}').is_file() for ext in ('ply', 'bin', 'txt'))
            if not (scene / 'images').is_dir() or not cameras_ok or not points_ok:
                raise ValueError(f'Missing COLMAP input: {scene}')
            scenes.append((dataset, scene.name, scene))
    missing = set(selected) - {name for _, name, _ in scenes}
    if missing:
        raise ValueError(f'Selected scenes were not found: {", ".join(sorted(missing))}')
    if not scenes:
        raise ValueError('No COLMAP scenes found under the requested dataset roots')
    return scenes


def write_json(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temp.replace(path)


def preload_cuda_extensions():
    # Resolve the compiler once for all the preloads and let the loaders reuse it.
    with patch.dict(os.environ, _windows_build_environment()):
        load_view_stats_kernel()
        load_tile_loss_kernel()
        load_higs_kernels()


def validate_scene(folder, report, *, load_checkpoint, iterations=5000, cuda_event_timing=False,
                   save_ckpt=True, save_eval_renders=True):
    if cuda_event_timing and 'cuda_train_seconds' not in report:
        raise RuntimeError(f'Missing CUDA event timing: {folder}')
    metrics = report['eval_metrics']
    if (report['total_iterations'] != iterations or report['train_metrics'] is not None
            or report['raster_backward'] != 'warp_shuffle' or report['optimizer_mode'] != 'higs_bf16'
            or not all(report.get(flag) is True for flag in ('morton_order', 'deferred_sh', 'fused_raw_backward'))):
        raise RuntimeError(f'Wrong training protocol: {folder}')
    trace = report['split_trace']
    if (len(trace) != len(range(400, report['freeze_iteration'], 100))
            or any(not 0 <= event['swaps'] <= int(0.15 * event['split_quota']) for event in trace)):
        raise RuntimeError(f'Invalid far-split history: {folder}')
    if not all(math.isfinite(metrics[key]) for key in METRICS):
        raise RuntimeError(f'Non-finite eval metrics: {folder}')
    expected_views = [{'index': i, 'file': f'{i:05d}.png', 'camera': view['camera']}
                      for i, view in enumerate(metrics['per_view'])]
    if not expected_views or metrics['count'] != len(expected_views):
        raise RuntimeError(f'Incomplete eval metrics: {folder}')

    checkpoint_name = f'chkpnt_{iterations}.pth'
    expected_items = {'kinegs_report.json'}
    if save_ckpt:
        expected_items.add(checkpoint_name)
    if save_eval_renders:
        expected_items.add('eval')
    if {entry.name for entry in folder.iterdir()} != expected_items:
        raise RuntimeError(f'Unexpected output files: {folder}')

    if save_eval_renders:
        eval_dir = folder / 'eval'
        if {entry.name for entry in eval_dir.iterdir()} != {'manifest.json', 'renders'}:
            raise RuntimeError(f'Unexpected eval output files: {eval_dir}')
        manifest = json.loads((eval_dir / 'manifest.json').read_text(encoding='utf-8'))
        render_dir = eval_dir / 'renders'
        if manifest != expected_views or {entry.name for entry in render_dir.iterdir()} != {view['file'] for view in manifest}:
            raise RuntimeError(f'Eval renders are incomplete: {folder}')
        if load_checkpoint:
            for view in manifest:
                with Image.open(render_dir / view['file']) as image:
                    image.verify()

    if save_ckpt:
        ckpt_path = folder / checkpoint_name
        if load_checkpoint:
            checkpoint = torch.load(ckpt_path, map_location='cpu', weights_only=True)
            if (checkpoint['iteration'] != iterations or checkpoint['xyz'].shape != (report['final_points'], 3)
                    or not checkpoint['optimizer'] or not checkpoint['shoptimizer']):
                raise RuntimeError(f'Checkpoint did not match the run: {folder}')
        elif ckpt_path.stat().st_size == 0:
            raise RuntimeError(f'Empty checkpoint: {folder}')


def train_scene(scene, stage, cfg, evaluator, use_cache, *, png_compress_level=0, cuda_event_timing=False,
                save_ckpt=True, save_eval_renders=True):
    start = time.perf_counter()
    report = core.train_kinegs(
        scene, cfg, out_dir=stage, save_ckpt=save_ckpt, save_eval_renders=save_eval_renders, save_eval_gt=False,
        eval_png_compress_level=png_compress_level, skip_train_render=True,
        cache_train_gt=use_cache, cuda_event_timing=cuda_event_timing,
        lpips_fn=lambda pred, gt: evaluator(pred, gt, normalize=True),
    )
    report['end_to_end_seconds'] = round(time.perf_counter() - start, 3)
    if save_eval_renders:
        report['eval_png_compress_level'] = png_compress_level
    validate_scene(stage, report, load_checkpoint=True, iterations=cfg.iterations,
                   cuda_event_timing=cuda_event_timing, save_ckpt=save_ckpt, save_eval_renders=save_eval_renders)
    return report


def train_with_retry(
    root, dataset, name, scene, destination, cfg, evaluator, fingerprint,
    *, png_compress_level=0, cuda_event_timing=False, save_ckpt=True, save_eval_renders=True,
):
    for use_cache in (True, False):
        stage = root / '_attempts' / dataset / name / uuid4().hex
        stage.mkdir(parents=True, exist_ok=False)
        try:
            report = train_scene(scene, stage, cfg, evaluator, use_cache,
                                 png_compress_level=png_compress_level, cuda_event_timing=cuda_event_timing,
                                 save_ckpt=save_ckpt, save_eval_renders=save_eval_renders)
        except torch.cuda.OutOfMemoryError:
            if not use_cache:
                raise
            print(f'RETRY {dataset}/{name}: CUDA memory pressure with GT cache', flush=True)
        else:
            report['dataset'] = dataset
            report['method'] = METHOD
            report['protocol_sha256'] = fingerprint
            if save_ckpt:
                report['checkpoint'] = (destination / f'chkpnt_{cfg.iterations}.pth').relative_to(root).as_posix()
            if save_eval_renders:
                report['eval_renders_dir'] = (destination / 'eval/renders').relative_to(root).as_posix()
            write_json(stage / 'kinegs_report.json', report)
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not all(path.resolve().is_relative_to(root) for path in (stage, destination)) or destination.exists():
                raise RuntimeError(f'Cannot publish verified output: {destination}')
            stage.rename(destination)
            return report
        gc.collect()
        torch.cuda.empty_cache()


def summarize(records):
    result = {}
    for dataset, by_scene in records.items():
        scenes = list(by_scene.values())
        if not scenes:
            continue
        result[dataset] = {
            'scene_count': len(scenes), 'eval_render_count': sum(s['eval_metrics']['count'] for s in scenes),
            'mean_train_seconds': round(mean(s['train_loop_wall_seconds'] for s in scenes), 3),
            'total_train_seconds': round(sum(s['train_loop_wall_seconds'] for s in scenes), 3),
            'mean_final_points': round(mean(s['final_points'] for s in scenes)),
            **{f'eval_{key}': round(mean(s['eval_metrics'][key] for s in scenes), 6) for key in METRICS},
        }
        if all('cuda_train_seconds' in scene for scene in scenes):
            result[dataset]['mean_cuda_train_seconds'] = round(mean(s['cuda_train_seconds'] for s in scenes), 3)
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--out-root', type=Path, required=True)
    parser.add_argument('--dataset', action='append', nargs=2, metavar=('NAME', 'ROOT'), required=True,
                        help='A dataset name (dtu, llff, mip360) and its scene directory. Repeat for more datasets.')
    parser.add_argument('--scene', action='append', default=[], metavar='NAME',
                        help='Select a scene directory by name. Repeat for more scenes.')
    parser.add_argument('--plan', action='store_true', help='Verify and list the scene inventory without training.')
    parser.add_argument('--cuda-event-timing', action='store_true',
                        help='Also record FastGS-style per-step CUDA event time.')
    parser.add_argument('--save-ckpt', action=BooleanOptionalAction, default=True,
                        help='Save a final checkpoint for each scene (default: on).')
    parser.add_argument('--save-eval-renders', action=BooleanOptionalAction, default=True,
                        help='Write held-out render PNGs and the manifest (default: on). Metrics always run.')
    parser.add_argument('--compact-eval-png', action='store_true',
                        help='Use lossless PNG compression level 1 instead of faster level 0 for new eval renders.')
    args = parser.parse_args()
    root = args.out_root.expanduser().resolve()
    try:
        scenes = discover_scenes(args.dataset, args.scene)
    except ValueError as error:
        parser.error(str(error))
    counts = Counter(ds for ds, _, _ in scenes)
    print(f'PLAN {METHOD} | {len(scenes)} scenes: {dict(counts)}', flush=True)
    if args.plan:
        print(json.dumps([(ds, name) for ds, name, _ in scenes], indent=2), flush=True)
        return

    cfg = core.KineGSConfig(iterations=5000, seed=0)
    runtime = backend_provenance()
    timing = {'train_time_field': 'train_loop_wall_seconds', 'cuda_event_timing': args.cuda_event_timing}
    output_options = {'save_ckpt': args.save_ckpt, 'save_eval_renders': args.save_eval_renders}
    artifacts = []
    if args.save_ckpt:
        artifacts.append(f'chkpnt_{cfg.iterations}.pth')
    if args.save_eval_renders:
        artifacts.extend(('eval/renders', 'eval/manifest.json'))
    protocol = {
        'timing': timing,
        'method': METHOD, 'config': asdict(cfg), 'backend_commit': runtime['commit'],
        'backend_binary_sha256': runtime['binary_sha256'],
        'sources': {path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
                    for path in sorted((ROOT / 'kinegs').rglob('*'))
                    if path.suffix in {'.py', '.cpp', '.cu', '.cuh'}},
        'scenes': [(ds, name, str(path.resolve())) for ds, name, path in scenes],
        'gpu': torch.cuda.get_device_name(), 'torch': torch.__version__,
        'outputs': artifacts,
        'eval_png_compress_level': int(args.compact_eval_png) if args.save_eval_renders else None,
        'training': (
            'A1+A4+R4, automatic short keys, closed-form SH, HiGS BF16-SR Adam, Morton ordering, '
            'deferred SH, fused raw backward, GT cache with OOM retry, fused view stats, warp shuffle, Tile SSIM + L1'
        ),
    }
    fingerprint = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    root.mkdir(parents=True, exist_ok=True)
    protocol_file = root / 'protocol.json'
    if protocol_file.exists():
        if json.loads(protocol_file.read_text(encoding='utf-8'))['sha256'] != fingerprint:
            raise RuntimeError(f'This run directory belongs to a different protocol: {root}')
    elif any(root.iterdir()):
        raise RuntimeError(f'Expected a new or resumable run directory: {root}')
    else:
        write_json(protocol_file, {'sha256': fingerprint, **protocol})

    preload_cuda_extensions()
    evaluator = lpips.LPIPS(net='vgg').cuda().eval().requires_grad_(False)
    records = {ds: {} for ds in counts}
    failures = {}
    for index, (ds, name, path) in enumerate(scenes, 1):
        destination = root / METHOD / ds / name
        print(f'START [{index}/{len(scenes)}] {ds}/{name}', flush=True)
        try:
            if destination.exists():
                result = json.loads((destination / 'kinegs_report.json').read_text(encoding='utf-8'))
                if result['protocol_sha256'] != fingerprint:
                    raise RuntimeError(f'Cached result has different provenance: {destination}')
                validate_scene(destination, result, load_checkpoint=False,
                               cuda_event_timing=args.cuda_event_timing, **output_options)
            else:
                result = train_with_retry(root, ds, name, path, destination, cfg, evaluator, fingerprint,
                                          png_compress_level=int(args.compact_eval_png),
                                          cuda_event_timing=args.cuda_event_timing, **output_options)
            records[ds][name] = result
            print(f'END [{index}/{len(scenes)}] {ds}/{name} '
                  f'train_loop_wall={result["train_loop_wall_seconds"]:.3f}s PSNR={result["eval_metrics"]["mean_psnr"]:.4f} '
                  f'eval_views={result["eval_metrics"]["count"]}', flush=True)
        except Exception as error:
            failures[f'{ds}/{name}'] = f'{type(error).__name__}: {error}'
            print(f'FAIL [{index}/{len(scenes)}] {ds}/{name}: {error}', flush=True)
        gc.collect()
        torch.cuda.empty_cache()
        progress = {
            'updated_at': datetime.now(timezone.utc).isoformat(), 'protocol_sha256': fingerprint,
            'scene_count': len(scenes), 'completed': sum(len(group) for group in records.values()),
            'timing': timing, 'failures': failures, 'datasets': summarize(records), 'records': {METHOD: records},
        }
        write_json(root / 'benchmark_summary.json', progress)
    print(json.dumps(progress['datasets'], indent=2), flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
