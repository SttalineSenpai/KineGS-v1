# Copyright (c) 2026 KineGS contributors
# Use and redistribution terms are in LICENSE.

"""Unit tests for critical mathematical and algorithmic invariants in `kinegs.core`."""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
import torch
from PIL import Image
from diff_gaussian_rasterization_kinegs import KineGSRasterizer, accumulate_sh_mm_view

from kinegs.core import (
    KineGSCamera,
    KineGSConfig,
    KineGSModel,
    PointCloud,
    align_quaternion_hemisphere,
    compute_exact_window_divisor,
    evaluate_kinegs,
    image_to_rgb_tensor,
    redistribute_far_splits,
    render_kinegs,
)


class TestKineGSInvariants(unittest.TestCase):
    def test_default_geometry_schedule(self) -> None:
        cfg = KineGSConfig()
        self.assertAlmostEqual(cfg.scaling_lr, 0.012)
        self.assertAlmostEqual(cfg.rotation_lr, 0.0024)
        self.assertAlmostEqual(cfg.batch4_ratio, 0.84)
        self.assertAlmostEqual(cfg.batch8_ratio, 0.94)

    def test_far_split_transfers_only_eligible_split_slots(self) -> None:
        n = 29
        model = SimpleNamespace(
            _xyz=torch.zeros(n, 3), get_scaling=torch.ones(n, 3), max_radii2D=torch.full((n,), 24.0),
            denom=torch.full((n, 1), 3.0), xyz_gradient_accum_abs=torch.ones(n, 1),
        )
        center = torch.tensor([10.0, 0, 0])
        model._xyz[:] = center
        model._xyz[19:, 0] += 2
        model._xyz[24, 0] = 11.5  # Exactly on the distance boundary (not far, rad=24 <= 64).
        model.max_radii2D[19:] = 64.0
        model.max_radii2D[24] = 64.0
        model.max_radii2D[25] = 32
        model.get_scaling[26] = 0.0001  # An admitted clone.
        model.denom[27] = 2
        grad = torch.arange(1, n + 1, dtype=torch.float)
        grad[19] = 0.001  # Admitted far split; protected from donation.
        grad[20:24] = torch.tensor([1.4, 3, 4, 5])
        model.max_radii2D[20:24] = torch.tensor([256, 33, 64, 48])
        grad[28] = 0
        model.xyz_gradient_accum_abs[:] = grad[:, None] * model.denom
        cfg = KineGSConfig()
        mask = torch.arange(n) < 20
        mask[26] = True
        original = mask.clone()
        result, event = redistribute_far_splits(model, cfg, 1.0, center, mask)
        self.assertEqual(event, {'split_quota': 20, 'swaps': 3})
        self.assertEqual(torch.where(result & ~mask)[0].tolist(), [21, 22, 23])
        self.assertEqual(torch.where(mask & ~result)[0].tolist(), [0, 1, 2])
        self.assertTrue(torch.equal(mask, original))
        self.assertEqual(int(result.sum()), int(mask.sum()))
        # Protect >32px near blobs and promote >64px near blobs.
        model.max_radii2D[0] = 40.0
        model.max_radii2D[24] = 80.0
        result_v, event_v = redistribute_far_splits(model, cfg, 1.0, center, mask)
        self.assertEqual(event_v, {'split_quota': 20, 'swaps': 3})
        self.assertTrue(bool(result_v[0].item()))   # >32px protected from demotion
        self.assertTrue(bool(result_v[24].item()))  # >64px near giant blob promoted
        self.assertEqual(torch.where(mask & ~result_v)[0].tolist(), [1, 2, 3])
        for empty_case in (torch.arange(n) < 6, model.max_radii2D > 32.0):
            unchanged, event = redistribute_far_splits(model, cfg, 1.0, center, empty_case)
            self.assertEqual(event['swaps'], 0)
            self.assertTrue(torch.equal(empty_case, unchanged))

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required for GPU veil pruning invariant')
    def test_veil_fix_deterministically_prunes_giant_low_opacity_veils(self) -> None:
        pts = np.array([[float(i), 0.0, 0.0] for i in range(4)], dtype=np.float32)
        cfg = KineGSConfig()
        model = KineGSModel(max_sh_degree=1)
        model.create_from_pcd(PointCloud(pts, np.full_like(pts, 0.5), np.zeros_like(pts)), 10.0, cfg)
        with torch.no_grad():
            model._scaling.fill_(-6.0)
            # idx 0: giant low-op veil (rad=200, op~0.10) with LOW pruning score 0.0 -> MUST be pruned
            # idx 1,2: moderate oversized (rad=40, op~0.10) with higher pruning scores -> 50% (1 of 2) pruned
            # idx 3: opaque giant (rad=200, op~0.80) -> MUST survive
            model._opacity.data.copy_(torch.tensor([[-2.2], [-2.2], [-2.2], [1.4]], device='cuda'))
            model.max_radii2D.copy_(torch.tensor([200.0, 40.0, 40.0, 200.0], device='cuda'))
            model.peak_op.copy_(torch.tensor([10.0, 11.0, 12.0, 13.0], device='cuda'))
        veils = model.densify_and_prune(
            max_screen_size=20, min_opacity=0.005, extent=10.0, cfg=cfg,
            metric_mask=torch.zeros(4, dtype=torch.bool, device='cuda'),
            pruning_score=torch.tensor([0.0, 0.2, 0.9, 0.5], device='cuda'),
            clamp_opacity_08=False,
        )
        self.assertEqual(veils, 1)
        surviving = sorted([int(round(v)) for v in model.peak_op.cpu().tolist()])
        self.assertEqual(surviving, [11, 13])

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required for GPU score invariance')
    def test_dual_triangle_score_has_no_gamma_ang_inflation(self) -> None:
        pts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32)
        cfg = KineGSConfig(iterations=5000, dense=0.001, grad_thresh=0.0, grad_abs_thresh=0.0)
        m = KineGSModel(max_sh_degree=1)
        m.create_from_pcd(PointCloud(pts, np.full_like(pts, 0.5), np.zeros_like(pts)), 10.0, cfg)
        with torch.no_grad():
            # Point 0: low-view oversized outer point; Point 1: high-view point.
            # Without gamma_ang, point 0 must NOT inflate its v_cov above point 1.
            m.denom.copy_(torch.tensor([[2.0], [20.0]], device='cuda'))
            m._scaling.copy_(torch.tensor([[1.0, 1.0, 1.0], [-1.0, -1.0, -1.0]], device='cuda'))
            m._opacity.fill_(0.0)
            m.xyz_gradient_accum.copy_(torch.tensor([[1.0], [10.0]], device='cuda'))
            m.xyz_gradient_accum_abs.copy_(torch.tensor([[2.0], [20.0]], device='cuda'))
        mask, _ = m.compute_dual_triangle_physical_scores(500, 1400, 10.0, cfg)
        self.assertEqual(mask.cpu().tolist(), [False, True])

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required for BF16-SR Adam')
    def test_higs_adam_updates_fp32_parameters_and_reuses_gradient_buffers(self) -> None:
        from kinegs._higs_adam import step_geometry

        torch.manual_seed(7)
        init = torch.randn((33, 3), device='cuda')
        p_ref = torch.nn.Parameter(init.clone())
        p_cuda = torch.nn.Parameter(init.clone())
        opt_ref = torch.optim.Adam([p_ref], lr=0.01, eps=1e-15)
        opt_cuda = torch.optim.Adam([p_cuda], lr=0.01, eps=1e-15)
        opt_cuda.state[p_cuda].update(
            exp_avg=torch.zeros_like(p_cuda, dtype=torch.bfloat16),
            exp_avg_sq=torch.zeros_like(p_cuda, dtype=torch.bfloat16),
        )
        p_cuda.grad = torch.zeros_like(p_cuda)
        for step_idx in range(1, 7):
            grad = torch.randn_like(p_cuda)
            if step_idx % 2 == 0:
                grad[:16].zero_()
            p_ref.grad = grad.clone()
            p_cuda.grad.copy_(grad)
            opt_ref.step()
            step_geometry(opt_cuda, step_idx, seed=7)
            torch.testing.assert_close(p_cuda, p_ref, atol=2e-4, rtol=1e-4)
            self.assertEqual(int(p_cuda.grad.count_nonzero()), 0)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required for deferred SH')
    def test_deferred_sh_flush_preserves_pending_visibility_and_updates_all_lanes(self) -> None:
        from kinegs._higs_adam import DeferredSH

        p = torch.nn.Parameter(torch.zeros((33, 15, 3), device='cuda'))
        optimizer = torch.optim.Adam([p], lr=0.001, eps=1e-15)
        optimizer.state[p].update(
            exp_avg=torch.zeros_like(p, dtype=torch.bfloat16),
            exp_avg_sq=torch.zeros_like(p, dtype=torch.bfloat16),
        )
        sh = DeferredSH(optimizer, max_steps=8, seed=11)
        p.grad = torch.full_like(p, 0.1)
        radii = torch.zeros(33, dtype=torch.int32, device='cuda')
        radii[0] = radii[32] = 1
        sh.mark(radii)
        sh.step(1)
        start = p.detach().clone()
        self.assertEqual(int(p.grad.count_nonzero()), 0)

        radii[0] = 0
        p.grad[32].fill_(0.2)
        sh.mark(radii)
        sh.step(2)
        torch.testing.assert_close(start[:32], p[:32], rtol=0, atol=0)
        self.assertEqual(sh.last_step.tolist(), [1, 2])

        radii[0], radii[32] = 1, 0
        p.grad[:32].fill_(0.3)
        sh.mark(radii)
        sh.flush(2)
        self.assertEqual(sh.visible.tolist(), [1, 0])
        self.assertEqual(sh.last_step.tolist(), [2, 2])
        torch.testing.assert_close(p.grad[:32], torch.full_like(p.grad[:32], 0.3))
        sh.step(3)
        self.assertEqual(sh.last_step.tolist(), [3, 2])
        self.assertEqual(int(p.grad.count_nonzero()), 0)
        self.assertTrue(bool((p[:32] < start[:32]).all()))

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required for Morton ordering')
    def test_morton_permutation_keeps_bf16_state_and_trackers_aligned(self) -> None:
        from kinegs._higs_adam import load_higs_kernels

        pts = np.array([[2, 2, 2], [0, 0, 0], [1, 1, 1]], dtype=np.float32)
        model = KineGSModel()
        model.create_from_pcd(PointCloud(pts, np.full_like(pts, 0.5), np.zeros_like(pts)), 3, KineGSConfig())
        model.init_cuda_optimizer_state()
        tags = torch.tensor([20, 0, 10], device='cuda', dtype=torch.float32)
        model.denom[:, 0] = tags
        model.optimizer.state[model._xyz]['exp_avg'][:, 0] = tags.to(torch.bfloat16)
        model.reorder_morton(load_higs_kernels().morton_codes, (0, 0, 0, 2, 2, 2))
        self.assertEqual(model._xyz[:, 0].tolist(), [0, 1, 2])
        self.assertEqual(model.denom[:, 0].tolist(), [0, 10, 20])
        adam_moment = model.optimizer.state[model._xyz]['exp_avg']
        self.assertEqual(adam_moment.dtype, torch.bfloat16)
        self.assertEqual(adam_moment[:, 0].tolist(), [0, 10, 20])

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required for fused raw rasterizer')
    def test_fused_raw_rasterizer_matches_accumulated_autograd(self) -> None:
        from diff_gaussian_rasterization_kinegs import backward_raw_accum, rasterize_raw
        from kinegs.core import _raster_settings

        pts = np.array([[0, 0, 2.1], [0.15, -0.06, 2.3], [-0.12, 0.02, 3], [0, 0, -1]], dtype=np.float32)
        model = KineGSModel()
        model.create_from_pcd(PointCloud(pts, np.full_like(pts, 0.6), np.zeros_like(pts)), 3, KineGSConfig())
        model.active_sh_degree = 3
        params = (model._xyz, model._features_dc, model._features_rest,
                  model._opacity, model._scaling, model._rotation)
        with torch.no_grad():
            model._scaling[:] = torch.tensor([-1.9, -1.7, -2.0], device='cuda')
            model._rotation[:] = torch.tensor([1.3, 0.2, -0.1, 0.3], device='cuda')
            model._features_rest.fill_(0.02)
            model._opacity.fill_(0.4)
        bg = torch.zeros(3, device='cuda')
        empty = bg.new_empty(0)
        scratch = tuple(bg.new_empty((len(pts), n)) for n in (4, 4, 1, 3))
        grads = tuple(torch.zeros_like(param) for param in params)
        for index, translation in enumerate(([0, 0, 0], [0.2, 0.05, 0], [0, 0, -20])):
            camera = KineGSCamera(index, index, np.eye(3), np.array(translation), 1., 1., torch.zeros(3, 64, 64), str(index))
            expected = render_kinegs(camera, model, bg, rasterizer_factory=KineGSRasterizer)
            signal = torch.linspace(-0.1, 0.2, expected['render'].numel(), device='cuda').reshape(3, 64, 64)
            expected['render'].backward(signal)
            settings = _raster_settings(camera, model, bg, 0.5)
            with torch.no_grad():
                actual = rasterize_raw(settings, *params, empty)
                torch.testing.assert_close(actual[2], expected['render'], rtol=2e-5, atol=2e-6)
                torch.testing.assert_close(actual[3], expected['radii'], rtol=0, atol=0)
                if index == 2:
                    self.assertEqual(int(actual[3].count_nonzero()), 0)
                backward_raw_accum(
                    settings, *params[:3], model._scaling, model._rotation, signal,
                    actual, scratch, grads, index == 0, index == 0,
                )
                visible = actual[3] > 0
                torch.testing.assert_close(
                    scratch[0][visible], expected['viewspace_points'].grad[visible], rtol=5e-4, atol=3e-6,
                )
                for fused, param in zip(grads, params):
                    torch.testing.assert_close(fused, param.grad, rtol=5e-4, atol=2e-5)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required for projected view statistics')
    def test_occluded_footprint_still_counts_as_a_projected_view(self) -> None:
        from kinegs._view_stats import load_view_stats_kernel

        pts = np.array([[0, 0, 1], [0, 0, 1.1], [0, 0, 1.2], [0, 0, 2]], dtype=np.float32)
        cfg = KineGSConfig()
        model = KineGSModel(max_sh_degree=1)
        model.create_from_pcd(PointCloud(pts, np.full_like(pts, 0.5), np.zeros_like(pts)), 1.0, cfg)
        camera = KineGSCamera(0, 1, np.eye(3), np.zeros(3), 1.0, 1.0, torch.zeros(3, 64, 64), 'occlusion')
        bg = torch.zeros(3, device='cuda')
        with torch.no_grad():
            model._opacity.fill_(14)
            model._scaling[:3].fill_(np.log(0.5))
            model._scaling[3].fill_(np.log(0.025))
        measured = render_kinegs(camera, model, bg, rasterizer_factory=KineGSRasterizer)
        measured['render'].sum().backward()
        self.assertEqual(torch.count_nonzero(measured['viewspace_points'].grad[3]).item(), 0)
        load_view_stats_kernel()(
            measured['viewspace_points'].grad, measured['radii'], model.max_radii2D,
            model.xyz_gradient_accum, model.xyz_gradient_accum_abs, model.denom,
        )
        self.assertEqual(model.denom.flatten().tolist(), [1.0, 1.0, 1.0, 1.0])
        self.assertGreater(model.max_radii2D[3].item(), 0)

    def test_image_loader_preserves_full_frame_without_alpha_mask(self) -> None:
        gray = np.full((16, 20), 128, dtype=np.uint8)
        t_gray = image_to_rgb_tensor(gray)
        self.assertEqual(tuple(t_gray.shape), (3, 16, 20))
        self.assertTrue(torch.allclose(t_gray[0], t_gray[1]))
        self.assertTrue(torch.allclose(t_gray[1], t_gray[2]))

        rgb = np.array([[[204, 51, 102], [51, 102, 204], [102, 204, 51]]], dtype=np.uint8)
        alpha = np.array([[[0], [128], [255]]], dtype=np.uint8)
        rgba = np.concatenate((rgb, alpha), axis=2)
        expected = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
        inputs = {'PIL': Image.fromarray(rgba), 'NumPy': rgba.astype(np.float32) / 255.0}
        for source, image in inputs.items():
            with self.subTest(source=source):
                torch.testing.assert_close(image_to_rgb_tensor(image), expected)

    def test_exact_window_divisor_conservation(self) -> None:
        for total_iters in (4000, 5000, 5003):
            batch4 = int(round(0.75 * total_iters))
            raw_b8 = int(round(0.88 * total_iters))
            batch8 = min(total_iters, batch4 + ((max(0, raw_b8 - batch4) // 4) * 4))
            weight_acc = 0.0
            for it in range(1, total_iters + 1):
                win_len, is_step = compute_exact_window_divisor(it, batch4, batch8, total_iters)
                weight_acc += 1.0 / float(win_len)
                if is_step:
                    self.assertAlmostEqual(weight_acc, 1.0, places=6, msg=f'Mismatch at it={it}/{total_iters}')
                    weight_acc = 0.0
            self.assertAlmostEqual(weight_acc, 0.0, places=6)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required for evaluation')
    def test_reusing_eval_output_replaces_gt_and_drops_stale_numbered_images(self) -> None:
        old_camera = SimpleNamespace(image_name='old.png', original_image=torch.zeros((3, 8, 8)))
        new_camera = SimpleNamespace(image_name='new.png', original_image=torch.ones((3, 8, 8)))
        bg = torch.zeros(3, device='cuda')
        with TemporaryDirectory() as work, patch(
            'kinegs.core.render_kinegs', return_value={'render': torch.zeros((3, 8, 8), device='cuda')}
        ) as render:
            out = Path(work) / 'eval'
            evaluate_kinegs(None, [old_camera, new_camera], bg, save_renders_dir=out, save_gt=True)
            unrelated = out / 'gt' / 'notes.png'
            unrelated.touch()
            result = evaluate_kinegs(None, [new_camera], bg, save_renders_dir=out, save_gt=True)
            with Image.open(out / 'gt' / '00000.png') as gt:
                self.assertEqual(gt.getpixel((0, 0)), (255, 255, 255))
            self.assertEqual(result['mean_psnr'], 0.0)
            self.assertTrue(unrelated.exists())
            for kind in ('renders', 'gt'):
                self.assertFalse((out / kind / '00001.png').exists())
            self.assertEqual(json.loads((out / 'manifest.json').read_text(encoding='utf-8')), [
                {'index': 0, 'file': '00000.png', 'camera': 'new.png'},
            ])
            render.side_effect = RuntimeError('render failed')
            with self.assertRaisesRegex(RuntimeError, 'render failed'):
                evaluate_kinegs(None, [old_camera], bg, save_renders_dir=out, save_gt=True)
            self.assertFalse((out / 'manifest.json').exists())

    def test_quaternion_hemisphere_alignment(self) -> None:
        q_ref = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
        q_neg = -q_ref.clone()
        aligned = align_quaternion_hemisphere(q_neg, q_ref)
        self.assertTrue(torch.allclose(aligned, q_ref))

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required for GPU GaussianModel invariants')
    def test_screen_pruning_uses_radii_from_before_cloning(self) -> None:
        pts = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]], dtype=np.float32)
        cfg = KineGSConfig()
        model = KineGSModel(max_sh_degree=1)
        model.create_from_pcd(PointCloud(pts, np.full_like(pts, 0.5), np.zeros_like(pts)), 10.0, cfg)
        with torch.no_grad():
            model._scaling.fill_(-6.0)
            model._opacity[1, 0] = -2.4
            model.max_radii2D[1] = 90.0
            model.denom.fill_(1.0)
            model.xyz_gradient_accum[0, 0] = 1.0

        model.densify_and_prune(
            max_screen_size=20, min_opacity=0.005, extent=10.0, cfg=cfg,
            metric_mask=torch.tensor([True, False, False, False], device='cuda'),
            pruning_score=torch.tensor([0.0, 1.0, 0.0, 0.0], device='cuda'),
            clamp_opacity_08=False,
        )
        self.assertCountEqual(model._xyz[:, 0].tolist(), [0, 0, 2, 3])
        self.assertEqual(torch.count_nonzero(model.max_radii2D).item(), 0)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required for GPU GaussianModel invariants')
    def test_eta3d_stationary_not_one_and_pruning_alignment(self) -> None:
        pts = np.array([[float(i), 0.0, 0.0] for i in range(6)], dtype=np.float32)
        cols = np.full((6, 3), 0.5, dtype=np.float32)
        cfg = KineGSConfig(iterations=5000, dense=0.001, grad_thresh=0.0, grad_abs_thresh=0.0)
        m = KineGSModel(max_sh_degree=1)
        m.create_from_pcd(PointCloud(points=pts, colors=cols, normals=np.zeros_like(pts)), 10.0, cfg)

        # Verify stationary / newborn points do NOT receive fake 1.0 in S_adm
        m.denom.fill_(10.0)
        m.xyz_gradient_accum.fill_(1.0)
        m.xyz_gradient_accum_abs.fill_(2.0)
        # Before 2 ticks: uniform 0.5 prior, NOT 1.0 -> with v_cov=1, alpha=0.1, eta_2d=0.5,
        # S_adm for newborn clone must equal 1 * 0.1 * 0.5 * 0.5 = 0.025 (and after 2 stationary ticks STILL <= 0.025)
        m.step_trajectory_tracker()
        m.step_trajectory_tracker()
        with torch.no_grad():
            m.peak_op.copy_(torch.tensor([0.5, 0.5, 0.5, 0.5, 0.5, 0.5], device='cuda'))
            disp = torch.norm(m._xyz.detach() - m.anchor_xyz, dim=1)
            path = m.path_accum + torch.norm(m._xyz.detach() - m.prev_xyz, dim=1)
            eps_step = max(float(getattr(m, '_lr_init', 1e-4)), 1e-7)
            eta3d = (disp + 0.5 * eps_step) / (path + eps_step)
            self.assertTrue(torch.allclose(eta3d, torch.full_like(eta3d, 0.5), atol=1e-5))
            _, p_score_init = m.compute_dual_triangle_physical_scores(
                1000, 1400, 10.0, cfg
            )
            self.assertEqual(int(p_score_init.shape[0]), 6)

        # Test pruning score alignment across clone + split deletion:
        # idx 0: oversized & semi-transparent (score=0.10 -> MUST survive)
        # idx 1: split parent (deleted during split, shifting idx 2..5 left!)
        # idx 2: oversized & semi-transparent (score=0.95 -> MUST be pruned even after index shift!)
        # idx 3: oversized & semi-transparent (score=0.85 -> MUST be pruned!)
        # idx 4: clone parent (small, gets cloned)
        # idx 5: normal opaque small point (MUST survive)
        with torch.no_grad():
            m._opacity.data.copy_(torch.tensor([[-3.0], [1.0], [-3.0], [-3.0], [1.0], [1.0]], device='cuda'))
            m._scaling.data.copy_(torch.tensor([
                [0.5, 0.5, 0.5],
                [0.1, 0.1, 0.1],
                [0.5, 0.5, 0.5],
                [0.5, 0.5, 0.5],
                [-5.0, -5.0, -5.0],
                [-5.0, -5.0, -5.0],
            ], device='cuda'))
            m.xyz_gradient_accum.zero_()
            m.xyz_gradient_accum_abs.zero_()
            m.xyz_gradient_accum[4] = 1.0
            m.xyz_gradient_accum_abs[1] = 1.0
            m.max_radii2D.zero_()
            # Store original tags in peak_op so split/clone children do not overwrite original ids
            m.peak_op.copy_(torch.tensor([100.0, 101.0, 102.0, 103.0, 104.0, 105.0], device='cuda'))

        p_scores = torch.tensor([0.10, 0.99, 0.95, 0.85, 0.01, 0.01], device='cuda')
        metric_mask = torch.tensor([False, True, False, False, True, False], device='cuda')

        m.densify_and_prune(
            max_screen_size=20,
            min_opacity=0.005,
            extent=10.0,
            cfg=cfg,
            metric_mask=metric_mask,
            pruning_score=p_scores,
            clamp_opacity_08=False,
        )
        # Expected:
        # 50% of 3 oversized {idx 0 (0.10), idx 2 (0.95), idx 3 (0.85)} = round(1.5) = 2 pruned -> 2 & 3 pruned; 0 survives!
        surviving_tags = sorted([int(round(v)) for v in m.peak_op.cpu().tolist()])
        self.assertIn(100, surviving_tags)
        self.assertNotIn(101, surviving_tags)
        self.assertNotIn(102, surviving_tags)
        self.assertNotIn(103, surviving_tags)
        self.assertIn(104, surviving_tags)
        self.assertIn(105, surviving_tags)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required for GPU compact recycle invariant')
    def test_compact_recycle_preserves_transmittance_and_prunes_dead_half(self) -> None:
        pts = np.array([[float(i), 0.0, 0.0] for i in range(20)], dtype=np.float32)
        cfg = KineGSConfig()
        model = KineGSModel(max_sh_degree=1)
        model.create_from_pcd(PointCloud(pts, np.full_like(pts, 0.5), np.zeros_like(pts)), 10.0, cfg)
        model.init_cuda_optimizer_state()
        with torch.no_grad():
            # 4 dead points (idx 0..3 with alpha < 0.02); 16 live points (idx 4..19 with alpha=0.75)
            model._opacity.data[:4].fill_(-5.0)
            model._opacity.data[4:].fill_(float(np.log(0.75 / 0.25)))
            model._scaling.data.fill_(float(np.log(0.2)))
            model.denom.fill_(5.0)
            model.max_radii2D.fill_(16.0)
            model.xyz_gradient_accum_abs.fill_(0.001)
            # Highest grad_abs targets at idx 4 and 5
            model.xyz_gradient_accum_abs[4] = 10.0
            model.xyz_gradient_accum_abs[5] = 8.0
            for opt in (model.optimizer, model.shoptimizer):
                for group in opt.param_groups:
                    st = opt.state[group['params'][0]]
                    st['exp_avg'].fill_(1.0)
                    st['exp_avg_sq'].fill_(2.0)

        n_rel, n_prn = model.compact_and_recycle_postfreeze(
            dead_op_thresh=0.02, max_reloc_frac=0.10, recycle_ratio=0.50,
        )
        # 4 dead points -> 2 recycled (50%), 2 permanently pruned (50%) -> final N = 18
        self.assertEqual(n_rel, 2)
        self.assertEqual(n_prn, 2)
        self.assertEqual(model.num_points, 18)
        # Exact transmittance conservation on split targets/children: (1 - alpha_new)^2 == 1 - 0.75 = 0.25 -> alpha_new = 0.5
        op_after = model.get_opacity.detach().squeeze(-1)
        torch.testing.assert_close(op_after[0], torch.tensor(0.5, device='cuda'), atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(op_after[1], torch.tensor(0.5, device='cuda'), atol=1e-4, rtol=1e-4)
        # Relocated slots must have zeroed Adam state; untouched live points keep state
        st_xyz = model.optimizer.state[model._xyz]
        self.assertEqual(float(st_xyz['exp_avg'][:2].abs().max().item()), 0.0)
        self.assertEqual(float(st_xyz['exp_avg_sq'][:2].abs().max().item()), 0.0)
        self.assertGreater(float(st_xyz['exp_avg_sq'][-1].abs().min().item()), 0.0)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required for PennyGS 32-bit short-key parity test')
    def test_penny_short_keys_matches_64bit_rasterization(self) -> None:
        pts = np.array([[0.0, 0.0, 2.0], [0.05, 0.0, 2.5], [-0.05, 0.02, 3.0], [0.0, -0.05, 4.0]], dtype=np.float32)
        cols = np.array([[0.9, 0.1, 0.1], [0.1, 0.9, 0.1], [0.1, 0.1, 0.9], [0.8, 0.8, 0.2]], dtype=np.float32)
        cfg = KineGSConfig()
        model = KineGSModel(max_sh_degree=1)
        model.create_from_pcd(PointCloud(pts, cols, np.zeros_like(pts)), 2.0, cfg)
        with torch.no_grad():
            model._opacity.fill_(0.5)
            model._scaling.fill_(float(np.log(0.15)))
        camera = KineGSCamera(0, 1, np.eye(3), np.zeros(3), 1.0, 1.0, torch.zeros(3, 64, 64), 'sk_test')
        bg = torch.zeros(3, device='cuda')
        out_64 = render_kinegs(camera, model, bg)['render']
        out_32 = render_kinegs(camera, model, bg, rasterizer_factory=KineGSRasterizer)['render']
        torch.testing.assert_close(out_32, out_64, atol=1e-5, rtol=1e-5)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required for fused closed-form SH MM parity test')
    def test_closed_form_sh_mm_cuda_matches_autograd_and_reduces_mse(self) -> None:
        from kinegs._closed_form_sh import compute_train_gt_variance, solve_closed_form_sh_pass
        torch.manual_seed(0)
        pts = np.array([
            [0.0, 0.0, 2.2], [0.18, 0.05, 2.5], [-0.15, -0.08, 2.8], [0.04, 0.14, 3.1],
        ], dtype=np.float32)
        cols = np.array([[0.3, 0.5, 0.7], [0.7, 0.2, 0.3], [0.2, 0.8, 0.4], [0.6, 0.6, 0.2]], dtype=np.float32)
        cfg = KineGSConfig()
        model = KineGSModel(max_sh_degree=3)
        model.create_from_pcd(PointCloud(pts, cols, np.zeros_like(pts)), 2.0, cfg)
        model.active_sh_degree = 3
        with torch.no_grad():
            model._opacity.fill_(0.8)
            model._scaling.fill_(float(np.log(0.22)))
            model._features_rest.normal_(0.0, 0.05)

        bg = torch.zeros(3, device='cuda')
        # Render synthetic ground truth with perturbed SH, then check CUDA accumulator vs exact autograd
        gt_model_dc = model._features_dc.detach().clone() + 0.35
        gt_model_sh = model._features_rest.detach().clone() + 0.04
        cams = []
        for idx, tx in enumerate((-0.4, 0.0, 0.4, 0.2)):
            cam = KineGSCamera(idx, idx + 1, np.eye(3), np.array([tx, 0.05 * (idx - 1.5), 0.0]), 1.0, 1.0,
                               torch.zeros(3, 64, 64), f'v{idx}')
            saved_dc, saved_sh = model._features_dc.data.clone(), model._features_rest.data.clone()
            with torch.no_grad():
                model._features_dc.data.copy_(gt_model_dc)
                model._features_rest.data.copy_(gt_model_sh)
                cam.original_image = render_kinegs(cam, model, bg, rasterizer_factory=KineGSRasterizer)['render'].detach().clone()
                model._features_dc.data.copy_(saved_dc)
                model._features_rest.data.copy_(saved_sh)
            cams.append(cam)

        # Compare fused CUDA (view_W, view_g, mse_sum) on cams[0] against exact PyTorch autograd
        n_pts = model.num_points
        A_cu = torch.zeros((136, n_pts), dtype=torch.float32, device='cuda')
        b_cu = torch.zeros((48, n_pts), dtype=torch.float32, device='cuda')
        W_sum_cu = torch.zeros(n_pts, dtype=torch.float32, device='cuda')
        mse_cu = torch.zeros(1, dtype=torch.float64, device='cuda')
        view_W = torch.empty(n_pts, dtype=torch.float32, device='cuda')
        view_g = torch.empty((n_pts, 3), dtype=torch.float32, device='cuda')
        g_buf = torch.empty(0, dtype=torch.uint8, device='cuda')
        b_buf = torch.empty(0, dtype=torch.uint8, device='cuda')
        i_buf = torch.empty(0, dtype=torch.uint8, device='cuda')

        cam0 = cams[0]
        accumulate_sh_mm_view(
            bg, model._xyz.detach().contiguous(), model.get_opacity.detach().contiguous(),
            model.get_scaling.detach().contiguous(), model.get_rotation.detach().contiguous(), 1.0,
            model._features_dc.detach().contiguous(), model._features_rest.detach().contiguous(), 3,
            cam0.world_view_transform.contiguous(), cam0.full_proj_transform.contiguous(),
            cam0.camera_center.contiguous(), 0.5, float(cam0.tanfovx), float(cam0.tanfovy),
            cam0.original_image.contiguous(), A_cu, b_cu, W_sum_cu, mse_cu, view_W, view_g, g_buf, b_buf, i_buf,
        )
        # Exact autograd reference on cam0
        img_ref = render_kinegs(cam0, model, bg, rasterizer_factory=KineGSRasterizer)['render']
        err_ref = cam0.original_image - img_ref.detach()
        mse_ref = float((err_ref * err_ref).sum(dtype=torch.float64).item())
        self.assertAlmostEqual(float(mse_cu.item()), mse_ref, places=4)

        # Full pass must strictly decrease multi-view MSE
        gt_var = compute_train_gt_variance(cams, cache_train_gt=True)
        mse_before = sum(
            float(((render_kinegs(c, model, bg, rasterizer_factory=KineGSRasterizer)['render'] - c.original_image) ** 2).mean().item())
            for c in cams
        ) / len(cams)
        solve_closed_form_sh_pass(
            model, cams, bg, 0.5, gt_var=gt_var,
            cache_train_gt=True,
        )
        mse_after = sum(
            float(((render_kinegs(c, model, bg, rasterizer_factory=KineGSRasterizer)['render'] - c.original_image) ** 2).mean().item())
            for c in cams
        ) / len(cams)
        self.assertLess(mse_after, mse_before * 0.5)


if __name__ == '__main__':
    unittest.main()
