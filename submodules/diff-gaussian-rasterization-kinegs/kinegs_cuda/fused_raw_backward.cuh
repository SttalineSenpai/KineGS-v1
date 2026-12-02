// Copyright (c) 2026 KineGS contributors. KineGS changes are licensed in LICENSE-KineGS.txt.
// Inherited 3DGS/FastGS formulas retain the applicable terms in LICENSE.md
// and LICENSE-FastGS.txt.
// The v1 trainer activates raw opacity, scale, and rotation during projection.
// Backward applies the activation derivatives with the rasterizer gradients
// and accumulates into caller-owned FP32 buffers. Floating-point accumulation
// order can differ from separate PyTorch activation and backward passes.
#pragma once

#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <glm/glm.hpp>
#include "auxiliary.h"
#include "backward.h"
#include "rasterizer_impl.h"

namespace kinegs_fused_raw {

__global__ void zeroVisibleScratchCUDA(
    int P,
    const int* __restrict__ radii,
    float4* __restrict__ dL_dmean2D,
    float4* __restrict__ dL_dconic,
    float* __restrict__ dL_dopacity,
    float* __restrict__ dL_dcolors)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= P || !(radii[idx] > 0)) return;
    dL_dmean2D[idx] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    dL_dconic[idx] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    dL_dopacity[idx] = 0.0f;
    dL_dcolors[3 * idx + 0] = 0.0f;
    dL_dcolors[3 * idx + 1] = 0.0f;
    dL_dcolors[3 * idx + 2] = 0.0f;
}

__global__ void fusedPreprocessRawAccumCUDA(
    int P, int D, int M,
    const float3* __restrict__ means,
    const int* __restrict__ radii,
    const float* __restrict__ dc,
    const float* __restrict__ shs,
    const bool* __restrict__ clamped,
    const glm::vec3* __restrict__ raw_scales,
    const glm::vec4* __restrict__ raw_rotations,
    const float scale_modifier,
    const float* __restrict__ cov3Ds,
    const float4* __restrict__ conic_opacity,
    const float* __restrict__ view_matrix,
    const float* __restrict__ proj_matrix,
    const float h_x, const float h_y,
    const float tan_fovx, const float tan_fovy,
    const float ewa_var,
    const glm::vec3* __restrict__ campos,
    const float4* __restrict__ dL_dmean2D,
    const float* __restrict__ dL_dconics,
    const float* __restrict__ dL_dopacity_act,
    const float* __restrict__ dL_dcolor,
    const bool overwrite_geom,
    const bool overwrite_sh,
    glm::vec3* __restrict__ grad_xyz,
    glm::vec3* __restrict__ grad_dc,
    glm::vec3* __restrict__ grad_sh,
    float* __restrict__ grad_opacity_raw,
    glm::vec3* __restrict__ grad_scales_raw,
    glm::vec4* __restrict__ grad_rot_raw)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= P || !(radii[idx] > 0)) return;

    // ------------------------------------------------------------------
    // 1. Inverse 2D covariance backward -> dcov[0..5] in registers + dmean_cov2d
    // ------------------------------------------------------------------
    const float* cov3D = cov3Ds + 6 * idx;
    const float3 mean = means[idx];
    const float3 dL_dconic = { dL_dconics[4 * idx], dL_dconics[4 * idx + 1], dL_dconics[4 * idx + 3] };

    float3 t = transformPoint4x3(mean, view_matrix);
    const float limx = 1.3f * tan_fovx;
    const float limy = 1.3f * tan_fovy;
    const float txtz = t.x / t.z;
    const float tytz = t.y / t.z;
    t.x = min(limx, max(-limx, txtz)) * t.z;
    t.y = min(limy, max(-limy, tytz)) * t.z;
    const float x_grad_mul = (txtz < -limx || txtz > limx) ? 0.0f : 1.0f;
    const float y_grad_mul = (tytz < -limy || tytz > limy) ? 0.0f : 1.0f;

    glm::mat3 J = glm::mat3(
        h_x / t.z, 0.0f, -(h_x * t.x) / (t.z * t.z),
        0.0f, h_y / t.z, -(h_y * t.y) / (t.z * t.z),
        0.0f, 0.0f, 0.0f);
    glm::mat3 W = glm::mat3(
        view_matrix[0], view_matrix[4], view_matrix[8],
        view_matrix[1], view_matrix[5], view_matrix[9],
        view_matrix[2], view_matrix[6], view_matrix[10]);
    glm::mat3 Vrk = glm::mat3(
        cov3D[0], cov3D[1], cov3D[2],
        cov3D[1], cov3D[3], cov3D[4],
        cov3D[2], cov3D[4], cov3D[5]);
    glm::mat3 T = W * J;
    glm::mat3 cov2D = glm::transpose(T) * glm::transpose(Vrk) * T;

    float a = cov2D[0][0] += ewa_var;
    float b = cov2D[0][1];
    float c = cov2D[1][1] += ewa_var;
    float denom = a * c - b * b;
    float dL_da = 0.0f, dL_db = 0.0f, dL_dc = 0.0f;
    float denom2inv = 1.0f / ((denom * denom) + 0.0000001f);

    float dcov[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (denom2inv != 0.0f) {
        dL_da = denom2inv * (-c * c * dL_dconic.x + 2.0f * b * c * dL_dconic.y + (denom - a * c) * dL_dconic.z);
        dL_dc = denom2inv * (-a * a * dL_dconic.z + 2.0f * a * b * dL_dconic.y + (denom - a * c) * dL_dconic.x);
        dL_db = denom2inv * 2.0f * (b * c * dL_dconic.x - (denom + 2.0f * b * b) * dL_dconic.y + a * b * dL_dconic.z);

        dcov[0] = (T[0][0] * T[0][0] * dL_da + T[0][0] * T[1][0] * dL_db + T[1][0] * T[1][0] * dL_dc);
        dcov[3] = (T[0][1] * T[0][1] * dL_da + T[0][1] * T[1][1] * dL_db + T[1][1] * T[1][1] * dL_dc);
        dcov[5] = (T[0][2] * T[0][2] * dL_da + T[0][2] * T[1][2] * dL_db + T[1][2] * T[1][2] * dL_dc);
        dcov[1] = 2.0f * T[0][0] * T[0][1] * dL_da + (T[0][0] * T[1][1] + T[0][1] * T[1][0]) * dL_db + 2.0f * T[1][0] * T[1][1] * dL_dc;
        dcov[2] = 2.0f * T[0][0] * T[0][2] * dL_da + (T[0][0] * T[1][2] + T[0][2] * T[1][0]) * dL_db + 2.0f * T[1][0] * T[1][2] * dL_dc;
        dcov[4] = 2.0f * T[0][2] * T[0][1] * dL_da + (T[0][1] * T[1][2] + T[0][2] * T[1][1]) * dL_db + 2.0f * T[1][1] * T[1][2] * dL_dc;
    }

    float dL_dT00 = 2.0f * (T[0][0] * Vrk[0][0] + T[0][1] * Vrk[0][1] + T[0][2] * Vrk[0][2]) * dL_da +
        (T[1][0] * Vrk[0][0] + T[1][1] * Vrk[0][1] + T[1][2] * Vrk[0][2]) * dL_db;
    float dL_dT01 = 2.0f * (T[0][0] * Vrk[1][0] + T[0][1] * Vrk[1][1] + T[0][2] * Vrk[1][2]) * dL_da +
        (T[1][0] * Vrk[1][0] + T[1][1] * Vrk[1][1] + T[1][2] * Vrk[1][2]) * dL_db;
    float dL_dT02 = 2.0f * (T[0][0] * Vrk[2][0] + T[0][1] * Vrk[2][1] + T[0][2] * Vrk[2][2]) * dL_da +
        (T[1][0] * Vrk[2][0] + T[1][1] * Vrk[2][1] + T[1][2] * Vrk[2][2]) * dL_db;
    float dL_dT10 = 2.0f * (T[1][0] * Vrk[0][0] + T[1][1] * Vrk[0][1] + T[1][2] * Vrk[0][2]) * dL_dc +
        (T[0][0] * Vrk[0][0] + T[0][1] * Vrk[0][1] + T[0][2] * Vrk[0][2]) * dL_db;
    float dL_dT11 = 2.0f * (T[1][0] * Vrk[1][0] + T[1][1] * Vrk[1][1] + T[1][2] * Vrk[1][2]) * dL_dc +
        (T[0][0] * Vrk[1][0] + T[0][1] * Vrk[1][1] + T[0][2] * Vrk[1][2]) * dL_db;
    float dL_dT12 = 2.0f * (T[1][0] * Vrk[2][0] + T[1][1] * Vrk[2][1] + T[1][2] * Vrk[2][2]) * dL_dc +
        (T[0][0] * Vrk[2][0] + T[0][1] * Vrk[2][1] + T[0][2] * Vrk[2][2]) * dL_db;

    float dL_dJ00 = W[0][0] * dL_dT00 + W[0][1] * dL_dT01 + W[0][2] * dL_dT02;
    float dL_dJ02 = W[2][0] * dL_dT00 + W[2][1] * dL_dT01 + W[2][2] * dL_dT02;
    float dL_dJ11 = W[1][0] * dL_dT10 + W[1][1] * dL_dT11 + W[1][2] * dL_dT12;
    float dL_dJ12 = W[2][0] * dL_dT10 + W[2][1] * dL_dT11 + W[2][2] * dL_dT12;

    float tz = 1.0f / t.z;
    float tz2 = tz * tz;
    float tz3 = tz2 * tz;
    float dL_dtx = x_grad_mul * -h_x * tz2 * dL_dJ02;
    float dL_dty = y_grad_mul * -h_y * tz2 * dL_dJ12;
    float dL_dtz = -h_x * tz2 * dL_dJ00 - h_y * tz2 * dL_dJ11 + (2.0f * h_x * t.x) * tz3 * dL_dJ02 + (2.0f * h_y * t.y) * tz3 * dL_dJ12;

    float3 dm_cov = transformVec4x3Transpose({ dL_dtx, dL_dty, dL_dtz }, view_matrix);
    glm::vec3 dmean_tot(dm_cov.x, dm_cov.y, dm_cov.z);

    // ------------------------------------------------------------------
    // 2. 2D screen-space mean projection backward
    // ------------------------------------------------------------------
    float4 m_hom = transformPoint4x4(mean, proj_matrix);
    float m_w = 1.0f / (m_hom.w + 0.0000001f);
    float mul1 = (proj_matrix[0] * mean.x + proj_matrix[4] * mean.y + proj_matrix[8] * mean.z + proj_matrix[12]) * m_w * m_w;
    float mul2 = (proj_matrix[1] * mean.x + proj_matrix[5] * mean.y + proj_matrix[9] * mean.z + proj_matrix[13]) * m_w * m_w;
    float4 dm2 = dL_dmean2D[idx];
    dmean_tot.x += (proj_matrix[0] * m_w - proj_matrix[3] * mul1) * dm2.x + (proj_matrix[1] * m_w - proj_matrix[3] * mul2) * dm2.y;
    dmean_tot.y += (proj_matrix[4] * m_w - proj_matrix[7] * mul1) * dm2.x + (proj_matrix[5] * m_w - proj_matrix[7] * mul2) * dm2.y;
    dmean_tot.z += (proj_matrix[8] * m_w - proj_matrix[11] * mul1) * dm2.x + (proj_matrix[9] * m_w - proj_matrix[11] * mul2) * dm2.y;

    // ------------------------------------------------------------------
    // 3. SH backward with direct in-place += accumulation into grad_dc / grad_sh
    // ------------------------------------------------------------------
    glm::vec3 dL_dRGB(dL_dcolor[3 * idx + 0], dL_dcolor[3 * idx + 1], dL_dcolor[3 * idx + 2]);
    if (clamped[3 * idx + 0]) dL_dRGB.x = 0.0f;
    if (clamped[3 * idx + 1]) dL_dRGB.y = 0.0f;
    if (clamped[3 * idx + 2]) dL_dRGB.z = 0.0f;

    if (overwrite_geom) {
        grad_dc[idx] = SH_C0 * dL_dRGB;
    } else {
        grad_dc[idx] += SH_C0 * dL_dRGB;
    }

    if (D > 0) {
        glm::vec3 pos(mean.x, mean.y, mean.z);
        glm::vec3 dir_orig = pos - *campos;
        glm::vec3 dir = dir_orig / glm::length(dir_orig);
        const glm::vec3* sh = reinterpret_cast<const glm::vec3*>(shs) + idx * M;
        glm::vec3* g_sh = grad_sh + idx * M;

        float x = dir.x, y = dir.y, z = dir.z;
        if (overwrite_sh) {
            g_sh[0] = (-SH_C1 * y) * dL_dRGB;
            g_sh[1] = (SH_C1 * z) * dL_dRGB;
            g_sh[2] = (-SH_C1 * x) * dL_dRGB;
        } else {
            g_sh[0] += (-SH_C1 * y) * dL_dRGB;
            g_sh[1] += (SH_C1 * z) * dL_dRGB;
            g_sh[2] += (-SH_C1 * x) * dL_dRGB;
        }

        glm::vec3 dRGBdx = -SH_C1 * sh[2];
        glm::vec3 dRGBdy = -SH_C1 * sh[0];
        glm::vec3 dRGBdz = SH_C1 * sh[1];

        if (D > 1) {
            float xx = x * x, yy = y * y, zz = z * z;
            float xy = x * y, yz = y * z, xz = x * z;

            if (overwrite_sh) {
                g_sh[3] = (SH_C2[0] * xy) * dL_dRGB;
                g_sh[4] = (SH_C2[1] * yz) * dL_dRGB;
                g_sh[5] = (SH_C2[2] * (2.0f * zz - xx - yy)) * dL_dRGB;
                g_sh[6] = (SH_C2[3] * xz) * dL_dRGB;
                g_sh[7] = (SH_C2[4] * (xx - yy)) * dL_dRGB;
            } else {
                g_sh[3] += (SH_C2[0] * xy) * dL_dRGB;
                g_sh[4] += (SH_C2[1] * yz) * dL_dRGB;
                g_sh[5] += (SH_C2[2] * (2.0f * zz - xx - yy)) * dL_dRGB;
                g_sh[6] += (SH_C2[3] * xz) * dL_dRGB;
                g_sh[7] += (SH_C2[4] * (xx - yy)) * dL_dRGB;
            }

            dRGBdx += SH_C2[0] * y * sh[3] + SH_C2[2] * 2.0f * -x * sh[5] + SH_C2[3] * z * sh[6] + SH_C2[4] * 2.0f * x * sh[7];
            dRGBdy += SH_C2[0] * x * sh[3] + SH_C2[1] * z * sh[4] + SH_C2[2] * 2.0f * -y * sh[5] + SH_C2[4] * 2.0f * -y * sh[7];
            dRGBdz += SH_C2[1] * y * sh[4] + SH_C2[2] * 2.0f * 2.0f * z * sh[5] + SH_C2[3] * x * sh[6];

            if (D > 2) {
                if (overwrite_sh) {
                    g_sh[8]  = (SH_C3[0] * y * (3.0f * xx - yy)) * dL_dRGB;
                    g_sh[9]  = (SH_C3[1] * xy * z) * dL_dRGB;
                    g_sh[10] = (SH_C3[2] * y * (4.0f * zz - xx - yy)) * dL_dRGB;
                    g_sh[11] = (SH_C3[3] * z * (2.0f * zz - 3.0f * xx - 3.0f * yy)) * dL_dRGB;
                    g_sh[12] = (SH_C3[4] * x * (4.0f * zz - xx - yy)) * dL_dRGB;
                    g_sh[13] = (SH_C3[5] * z * (xx - yy)) * dL_dRGB;
                    g_sh[14] = (SH_C3[6] * x * (xx - 3.0f * yy)) * dL_dRGB;
                } else {
                    g_sh[8]  += (SH_C3[0] * y * (3.0f * xx - yy)) * dL_dRGB;
                    g_sh[9]  += (SH_C3[1] * xy * z) * dL_dRGB;
                    g_sh[10] += (SH_C3[2] * y * (4.0f * zz - xx - yy)) * dL_dRGB;
                    g_sh[11] += (SH_C3[3] * z * (2.0f * zz - 3.0f * xx - 3.0f * yy)) * dL_dRGB;
                    g_sh[12] += (SH_C3[4] * x * (4.0f * zz - xx - yy)) * dL_dRGB;
                    g_sh[13] += (SH_C3[5] * z * (xx - yy)) * dL_dRGB;
                    g_sh[14] += (SH_C3[6] * x * (xx - 3.0f * yy)) * dL_dRGB;
                }

                dRGBdx += (
                    SH_C3[0] * sh[8] * 6.0f * xy +
                    SH_C3[1] * sh[9] * yz +
                    SH_C3[2] * sh[10] * -2.0f * xy +
                    SH_C3[3] * sh[11] * -6.0f * xz +
                    SH_C3[4] * sh[12] * (-3.0f * xx + 4.0f * zz - yy) +
                    SH_C3[5] * sh[13] * 2.0f * xz +
                    SH_C3[6] * sh[14] * 3.0f * (xx - yy));
                dRGBdy += (
                    SH_C3[0] * sh[8] * 3.0f * (xx - yy) +
                    SH_C3[1] * sh[9] * xz +
                    SH_C3[2] * sh[10] * (-3.0f * yy + 4.0f * zz - xx) +
                    SH_C3[3] * sh[11] * -6.0f * yz +
                    SH_C3[4] * sh[12] * -2.0f * xy +
                    SH_C3[5] * sh[13] * -2.0f * yz +
                    SH_C3[6] * sh[14] * -6.0f * xy);
                dRGBdz += (
                    SH_C3[1] * sh[9] * xy +
                    SH_C3[2] * sh[10] * 8.0f * yz +
                    SH_C3[3] * sh[11] * 3.0f * (2.0f * zz - xx - yy) +
                    SH_C3[4] * sh[12] * 8.0f * xz +
                    SH_C3[5] * sh[13] * (xx - yy));
            }
        }
        glm::vec3 dL_ddir(glm::dot(dRGBdx, dL_dRGB), glm::dot(dRGBdy, dL_dRGB), glm::dot(dRGBdz, dL_dRGB));
        float3 dm_sh = dnormvdv(float3{ dir_orig.x, dir_orig.y, dir_orig.z }, float3{ dL_ddir.x, dL_ddir.y, dL_ddir.z });
        dmean_tot.x += dm_sh.x;
        dmean_tot.y += dm_sh.y;
        dmean_tot.z += dm_sh.z;
    }

    if (overwrite_geom) {
        grad_xyz[idx] = dmean_tot;
    } else {
        grad_xyz[idx] += dmean_tot;
    }

    // ------------------------------------------------------------------
    // 4. Opacity logit chain rule (op already cached in conic_opacity[idx].w!)
    // ------------------------------------------------------------------
    const float op = conic_opacity[idx].w;
    const float g_op_val = dL_dopacity_act[idx] * op * (1.0f - op);
    if (overwrite_geom) {
        grad_opacity_raw[idx] = g_op_val;
    } else {
        grad_opacity_raw[idx] += g_op_val;
    }

    // ------------------------------------------------------------------
    // 5. 3D covariance + exp(log_scale) + F.normalize(rot) backward (fused!)
    // ------------------------------------------------------------------
    const glm::vec3 log_s = raw_scales[idx];
    const glm::vec3 sc(expf(log_s.x), expf(log_s.y), expf(log_s.z));
    const glm::vec4 r_raw = raw_rotations[idx];
    const float r_norm2 = r_raw.x * r_raw.x + r_raw.y * r_raw.y + r_raw.z * r_raw.z + r_raw.w * r_raw.w;
    const float inv_n = rsqrtf(fmaxf(r_norm2, 1e-24f));
    const glm::vec4 q = r_raw * inv_n;

    const float r = q.x, qx = q.y, qy = q.z, qz = q.w;
    glm::mat3 R = glm::mat3(
        1.0f - 2.0f * (qy * qy + qz * qz), 2.0f * (qx * qy - r * qz), 2.0f * (qx * qz + r * qy),
        2.0f * (qx * qy + r * qz), 1.0f - 2.0f * (qx * qx + qz * qz), 2.0f * (qy * qz - r * qx),
        2.0f * (qx * qz - r * qy), 2.0f * (qy * qz + r * qx), 1.0f - 2.0f * (qx * qx + qy * qy));

    glm::vec3 s = scale_modifier * sc;
    glm::mat3 S(1.0f);
    S[0][0] = s.x; S[1][1] = s.y; S[2][2] = s.z;
    glm::mat3 Mmat = S * R;

    glm::mat3 dL_dSigma = glm::mat3(
        dcov[0], 0.5f * dcov[1], 0.5f * dcov[2],
        0.5f * dcov[1], dcov[3], 0.5f * dcov[4],
        0.5f * dcov[2], 0.5f * dcov[4], dcov[5]);
    glm::mat3 dL_dM = 2.0f * Mmat * dL_dSigma;
    glm::mat3 Rt = glm::transpose(R);
    glm::mat3 dL_dMt = glm::transpose(dL_dM);

    // Log-scale chain rule: d(exp(log_s))/d(log_s) = exp(log_s) = sc
    glm::vec3 g_log_s(
        glm::dot(Rt[0], dL_dMt[0]) * s.x,
        glm::dot(Rt[1], dL_dMt[1]) * s.y,
        glm::dot(Rt[2], dL_dMt[2]) * s.z);
    if (overwrite_geom) {
        grad_scales_raw[idx] = g_log_s;
    } else {
        grad_scales_raw[idx] += g_log_s;
    }

    dL_dMt[0] *= s.x;
    dL_dMt[1] *= s.y;
    dL_dMt[2] *= s.z;

    glm::vec4 dL_dq;
    dL_dq.x = 2.0f * qz * (dL_dMt[0][1] - dL_dMt[1][0]) + 2.0f * qy * (dL_dMt[2][0] - dL_dMt[0][2]) + 2.0f * qx * (dL_dMt[1][2] - dL_dMt[2][1]);
    dL_dq.y = 2.0f * qy * (dL_dMt[1][0] + dL_dMt[0][1]) + 2.0f * qz * (dL_dMt[2][0] + dL_dMt[0][2]) + 2.0f * r * (dL_dMt[1][2] - dL_dMt[2][1]) - 4.0f * qx * (dL_dMt[2][2] + dL_dMt[1][1]);
    dL_dq.z = 2.0f * qx * (dL_dMt[1][0] + dL_dMt[0][1]) + 2.0f * r * (dL_dMt[2][0] - dL_dMt[0][2]) + 2.0f * qz * (dL_dMt[1][2] + dL_dMt[2][1]) - 4.0f * qy * (dL_dMt[2][2] + dL_dMt[0][0]);
    dL_dq.w = 2.0f * r * (dL_dMt[0][1] - dL_dMt[1][0]) + 2.0f * qx * (dL_dMt[2][0] + dL_dMt[0][2]) + 2.0f * qy * (dL_dMt[1][2] + dL_dMt[2][1]) - 4.0f * qz * (dL_dMt[1][1] + dL_dMt[0][0]);

    // F.normalize chain rule: dL/dr_raw = (dL/dq - q * dot(q, dL/dq)) * inv_n
    const float q_dot_g = q.x * dL_dq.x + q.y * dL_dq.y + q.z * dL_dq.z + q.w * dL_dq.w;
    const glm::vec4 g_rot = (r_norm2 < 1e-24f ? dL_dq : dL_dq - q * q_dot_g) * inv_n;
    if (overwrite_geom) {
        grad_rot_raw[idx] = g_rot;
    } else {
        grad_rot_raw[idx] += g_rot;
    }
}

}  // namespace kinegs_fused_raw

void RasterizeBackwardRawAccumCUDA(
    const torch::Tensor& background,
    const torch::Tensor& means3D,
    const torch::Tensor& radii,
    const torch::Tensor& raw_scales,
    const torch::Tensor& raw_rotations,
    const float scale_modifier,
    const torch::Tensor& viewmatrix,
    const torch::Tensor& projmatrix,
    const float tan_fovx,
    const float tan_fovy,
    const torch::Tensor& dL_dout_color,
    const torch::Tensor& dc,
    const torch::Tensor& sh,
    const int degree,
    const torch::Tensor& campos,
    const torch::Tensor& geomBuffer,
    const int R,
    const torch::Tensor& binningBuffer,
    const torch::Tensor& imageBuffer,
    const int bucket_capacity,
    const torch::Tensor& sampleBuffer,
    torch::Tensor& scratch_dL_dmean2D,
    torch::Tensor& scratch_dL_dconic,
    torch::Tensor& scratch_dL_dopacity,
    torch::Tensor& scratch_dL_dcolors,
    torch::Tensor& grad_xyz,
    torch::Tensor& grad_dc,
    torch::Tensor& grad_sh,
    torch::Tensor& grad_opacity_raw,
    torch::Tensor& grad_scales_raw,
    torch::Tensor& grad_rot_raw,
    const bool overwrite_geom,
    const bool overwrite_sh)
{
    const int P = static_cast<int>(means3D.size(0));
    if (P == 0 || bucket_capacity == 0) return;
    const int H = static_cast<int>(dL_dout_color.size(1));
    const int W = static_cast<int>(dL_dout_color.size(2));
    const int M = (sh.size(0) != 0) ? static_cast<int>(sh.size(1)) : 0;

    const c10::cuda::CUDAGuard guard(means3D.device());
    const auto current_stream = c10::cuda::getCurrentCUDAStream(means3D.get_device());
    TORCH_CHECK(current_stream == c10::cuda::getDefaultCUDAStream(means3D.get_device()),
                "KineGS fused training requires the default CUDA stream.");
    cudaStream_t stream = current_stream;

    char* geom_ptr = reinterpret_cast<char*>(geomBuffer.contiguous().data_ptr());
    char* bin_ptr = reinterpret_cast<char*>(binningBuffer.contiguous().data_ptr());
    char* img_ptr = reinterpret_cast<char*>(imageBuffer.contiguous().data_ptr());
    char* smp_ptr = reinterpret_cast<char*>(sampleBuffer.contiguous().data_ptr());

    CudaRasterizer::GeometryState geomState = CudaRasterizer::GeometryState::fromChunk(geom_ptr, P);
    CudaRasterizer::BinningState binningState = CudaRasterizer::BinningState::fromChunk(bin_ptr, R);
    const dim3 tile_grid((W + BLOCK_X - 1) / BLOCK_X, (H + BLOCK_Y - 1) / BLOCK_Y, 1);
    const dim3 block(BLOCK_X, BLOCK_Y, 1);
    CudaRasterizer::ImageState imgState = CudaRasterizer::ImageState::fromChunk(
        img_ptr, static_cast<size_t>(W) * H, tile_grid.x * tile_grid.y);
    CudaRasterizer::SampleState sampleState = CudaRasterizer::SampleState::fromChunk(smp_ptr, bucket_capacity);

    const int* radii_ptr = radii.contiguous().data_ptr<int>();
    const int blocks_p = (P + 255) / 256;

    // 1. Zero ONLY visible scratch entries (skips ~66% culled Gaussians)
    kinegs_fused_raw::zeroVisibleScratchCUDA<<<blocks_p, 256, 0, stream>>>(
        P,
        radii_ptr,
        reinterpret_cast<float4*>(scratch_dL_dmean2D.data_ptr<float>()),
        reinterpret_cast<float4*>(scratch_dL_dconic.data_ptr<float>()),
        scratch_dL_dopacity.data_ptr<float>(),
        scratch_dL_dcolors.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    // 2. Per-Gaussian tile backward render (reuses SprintGS warp-shuffle kernel)
    BACKWARD::render(
        tile_grid,
        block,
        imgState.ranges,
        binningState.point_list,
        W, H, R, bucket_capacity,
        imgState.bucket_offsets,
        sampleState.bucket_to_tile,
        sampleState.T,
        sampleState.ar,
        background.contiguous().data_ptr<float>(),
        geomState.means2D,
        geomState.conic_opacity,
        geomState.rgb,
        imgState.accum_alpha,
        imgState.n_contrib,
        imgState.max_contrib,
        imgState.pixel_colors,
        dL_dout_color.contiguous().data_ptr<float>(),
        reinterpret_cast<float4*>(scratch_dL_dmean2D.data_ptr<float>()),
        reinterpret_cast<float4*>(scratch_dL_dconic.data_ptr<float>()),
        scratch_dL_dopacity.data_ptr<float>(),
        scratch_dL_dcolors.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    // 3. Fused preprocess + raw activations + direct in-place += gradient accumulation
    const float focal_y = H / (2.0f * tan_fovy);
    const float focal_x = W / (2.0f * tan_fovx);
    kinegs_fused_raw::fusedPreprocessRawAccumCUDA<<<blocks_p, 256, 0, stream>>>(
        P, degree, M,
        reinterpret_cast<const float3*>(means3D.contiguous().data_ptr<float>()),
        radii_ptr,
        dc.contiguous().data_ptr<float>(),
        sh.contiguous().data_ptr<float>(),
        geomState.clamped,
        reinterpret_cast<const glm::vec3*>(raw_scales.contiguous().data_ptr<float>()),
        reinterpret_cast<const glm::vec4*>(raw_rotations.contiguous().data_ptr<float>()),
        scale_modifier,
        geomState.cov3D,
        geomState.conic_opacity,
        viewmatrix.contiguous().data_ptr<float>(),
        projmatrix.contiguous().data_ptr<float>(),
        focal_x, focal_y,
        tan_fovx, tan_fovy,
        0.3f,
        reinterpret_cast<const glm::vec3*>(campos.contiguous().data_ptr<float>()),
        reinterpret_cast<const float4*>(scratch_dL_dmean2D.data_ptr<float>()),
        scratch_dL_dconic.data_ptr<float>(),
        scratch_dL_dopacity.data_ptr<float>(),
        scratch_dL_dcolors.data_ptr<float>(),
        overwrite_geom,
        overwrite_sh,
        reinterpret_cast<glm::vec3*>(grad_xyz.data_ptr<float>()),
        reinterpret_cast<glm::vec3*>(grad_dc.data_ptr<float>()),
        reinterpret_cast<glm::vec3*>(grad_sh.data_ptr<float>()),
        grad_opacity_raw.data_ptr<float>(),
        reinterpret_cast<glm::vec3*>(grad_scales_raw.data_ptr<float>()),
        reinterpret_cast<glm::vec4*>(grad_rot_raw.data_ptr<float>()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
