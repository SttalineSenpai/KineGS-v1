# Copyright (c) 2026 KineGS contributors
# Use and redistribution terms are in LICENSE.

"""Fused CUDA All-View Closed-Form SH Majorization-Minimization (MM) Solver for KineGS.

Zero-magic-number dimensionally homogeneous Empirical Bayes Laplace-Beltrami normal equations:
    (A_i + lambda_eff * Lambda_LB + eps * I) Delta_f_i = b_i - lambda_eff * Lambda_LB * f_i^(t)
where:
    A_i = sum_k W_ik Y_ik Y_ik^T   (W_ik = sum_p T_ik(p) alpha_ik(p), exact MM majorizer [pixels])
    b_i = sum_k Y_ik g_ik^T        (g_ik = sum_p T_ik(p) alpha_ik(p) (I_gt - I_k))
    lambda_eb = MSE_train / Var(I_gt) = 1 - R^2_train  (dimensionless)
    wbar_scene = (sum_i W_i) / (M * N_active)          ([pixels / (Gaussian * view)])
    lambda_eff = lambda_eb * wbar_scene                ([pixels], exact dimensional match to A_i)
    Lambda_LB = diag(0, 2*1_3, 6*1_5, 12*1_7)          (exact spherical Laplacian eigenvalues on S^2).
"""
from __future__ import annotations

import math
from typing import Any

import torch
from diff_gaussian_rasterization_kinegs import accumulate_sh_mm_view

LB_EIGS_16 = (0.0,) + (2.0,) * 3 + (6.0,) * 5 + (12.0,) * 7


@torch.no_grad()
def compute_train_gt_variance(train_cams: list[Any], *, cache_train_gt: bool) -> float:
    """Compute exact global pixel variance Var(I_gt) across all training views."""
    gt_sum = 0.0
    gt_sq_sum = 0.0
    pix_tot = 0
    for cam in train_cams:
        gt = cam.original_image if (cache_train_gt and cam.original_image.is_cuda) else cam.original_image
        gt_sum += float(gt.sum(dtype=torch.float64).item())
        gt_sq_sum += float((gt * gt).sum(dtype=torch.float64).item())
        pix_tot += int(gt.numel())
    gt_mean = gt_sum / max(1, pix_tot)
    return max(1e-6, gt_sq_sum / max(1, pix_tot) - gt_mean * gt_mean)


@torch.no_grad()
def reset_sh_optimizer_momentum(model: Any) -> None:
    """Zero Adam first-moment exp_avg for f_dc & f_rest after closed-form SH update (keep exp_avg_sq)."""
    if model.optimizer is not None:
        for group in model.optimizer.param_groups:
            if group.get('name') == 'f_dc':
                st = model.optimizer.state.get(group['params'][0])
                if st is not None and 'exp_avg' in st:
                    st['exp_avg'].zero_()
    if model.shoptimizer is not None:
        for group in model.shoptimizer.param_groups:
            st = model.shoptimizer.state.get(group['params'][0])
            if st is not None and 'exp_avg' in st:
                st['exp_avg'].zero_()


@torch.no_grad()
def solve_closed_form_sh_pass(
    model: Any,
    train_cams: list[Any],
    bg_color: torch.Tensor,
    mult: float,
    *,
    gt_var: float,
    cache_train_gt: bool = True,
) -> dict[str, float]:
    """Run one fused-CUDA all-view MM accumulation pass + batched 16x16 Empirical-Bayes SH solve."""
    n_pts = model.num_points
    if n_pts == 0 or model.active_sh_degree < 3 or model._features_rest.shape[1] != 15:
        return {'lambda_eb': 0.0, 'train_psnr_before': 0.0, 'active_frac': 0.0}

    xyz = model._xyz.detach().contiguous()
    op = model.get_opacity.detach().contiguous()
    sc = model.get_scaling.detach().contiguous()
    rot = model.get_rotation.detach().contiguous()
    dc = model._features_dc.detach().contiguous()
    sh = model._features_rest.detach().contiguous()
    bg = bg_color.contiguous()

    A_triu = torch.zeros((136, n_pts), dtype=torch.float32, device='cuda')
    b_soa = torch.zeros((48, n_pts), dtype=torch.float32, device='cuda')
    W_sum = torch.zeros(n_pts, dtype=torch.float32, device='cuda')
    mse_sum = torch.zeros(1, dtype=torch.float64, device='cuda')
    view_W = torch.empty(n_pts, dtype=torch.float32, device='cuda')
    view_g = torch.empty((n_pts, 3), dtype=torch.float32, device='cuda')
    geom_buf = torch.empty(0, dtype=torch.uint8, device='cuda')
    bin_buf = torch.empty(0, dtype=torch.uint8, device='cuda')
    img_buf = torch.empty(0, dtype=torch.uint8, device='cuda')

    pix_tot = 0
    for cam in train_cams:
        gt = cam.original_image if (cache_train_gt and cam.original_image.is_cuda) else cam.original_image.cuda()
        if not gt.is_contiguous():
            gt = gt.contiguous()
        pix_tot += int(gt.numel())
        tanfovx = cam.tanfovx
        tanfovy = cam.tanfovy
        accumulate_sh_mm_view(
            bg, xyz, op, sc, rot, 1.0, dc, sh, int(model.active_sh_degree),
            cam.world_view_transform.contiguous(),
            cam.full_proj_transform.contiguous(),
            cam.camera_center.contiguous(),
            float(mult), tanfovx, tanfovy, gt,
            A_triu, b_soa, W_sum, mse_sum, view_W, view_g,
            geom_buf, bin_buf, img_buf,
        )

    mse_train = float(mse_sum.item()) / max(1, pix_tot)
    lambda_eb = mse_train / max(gt_var, 1e-6)
    del view_W, view_g, geom_buf, bin_buf, img_buf

    act_idx = torch.nonzero(W_sum > 1e-6, as_tuple=False).squeeze(-1)
    if act_idx.numel() == 0:
        return {
            'lambda_eb': round(lambda_eb, 6),
            'wbar_scene': 0.0,
            'lambda_eff': 0.0,
            'train_psnr_before': round(-10.0 * math.log10(max(mse_train, 1e-10)), 4),
            'active_frac': 0.0,
        }

    # Exact dimensional alignment: A_i has units [pixels], lambda_eb is dimensionless,
    # so multiplying by wbar_scene = sum(W_i) / (M * N_active) [pixels / (Gaussian * view)]
    # eliminates resolution/density mismatch across DTU (1554w), LLFF (1008w), and Mip360 (779-1297w).
    wbar_scene = float(W_sum[act_idx].sum().item()) / (float(max(1, len(train_cams))) * float(act_idx.numel()))
    lambda_eff = lambda_eb * wbar_scene

    f_curr = torch.cat((dc, sh), dim=1)  # (N, 16, 3)
    lb_diag = torch.tensor(LB_EIGS_16, dtype=torch.float32, device='cuda')
    reg_vec = (lambda_eff * lb_diag).view(1, 16)
    diag_add = torch.diag_embed(reg_vec + 1e-4)  # (1, 16, 16)
    tri_r, tri_c = torch.triu_indices(16, 16, device='cuda')

    chunk = 131072
    for s in range(0, act_idx.numel(), chunk):
        idx = act_idx[s : s + chunk]
        m = int(idx.numel())
        a_packed = A_triu[:, idx].transpose(0, 1)  # (m, 136)
        A_c = torch.empty((m, 16, 16), dtype=torch.float32, device='cuda')
        A_c[:, tri_r, tri_c] = a_packed
        A_c[:, tri_c, tri_r] = a_packed
        A_c.add_(diag_add)
        b_c = b_soa[:, idx].transpose(0, 1).contiguous().view(m, 16, 3) - reg_vec.unsqueeze(-1) * f_curr[idx]
        delta_f = torch.linalg.solve(A_c, b_c)
        f_new = f_curr[idx] + delta_f
        model._features_dc.data[idx] = f_new[:, 0:1, :]
        model._features_rest.data[idx] = f_new[:, 1:, :]

    del A_triu, b_soa, W_sum, f_curr
    return {
        'lambda_eb': round(lambda_eb, 6),
        'wbar_scene': round(wbar_scene, 4),
        'lambda_eff': round(lambda_eff, 6),
        'train_psnr_before': round(-10.0 * math.log10(max(mse_train, 1e-10)), 4),
        'active_frac': round(float(act_idx.numel()) / float(n_pts), 4),
    }
