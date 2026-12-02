# Copyright (c) 2026 KineGS contributors
# Use and redistribution terms are in LICENSE.

"""Direct CUDA BF16-SR Adam and group-deferred spherical harmonics."""
from functools import lru_cache

import torch

from ._cuda_extensions import load_cuda_extension


@lru_cache(maxsize=1)
def load_higs_kernels():
    load_cuda_extension('higs_adam')
    return torch.ops.kinegs_higs_adam


def build_higs_deferred_tables(
    max_steps: int,
    *,
    b1: float = 0.9,
    b2: float = 0.999,
    device: str = 'cuda',
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute HiGS Eq. (12) infinite-tail step-factor sums Phi_bar(a) and Psi_bar(a) in FP64."""
    import math
    n = max(int(max_steps) + 4, 16)
    rho = b1 / math.sqrt(b2)
    phi_tail = 0.0
    psi_tail = 0.0
    # 500 tail terms suffice to FP64 machine precision (rho^500 ~ 1e-23)
    for j in range(500, 0, -1):
        t = n + j
        inv_bc1 = 1.0 / (1.0 - (b1 ** t))
        sq_bc2 = math.sqrt(1.0 - (b2 ** t))
        phi_tail = rho * (sq_bc2 * inv_bc1 + phi_tail)
        psi_tail = b1 * (inv_bc1 + psi_tail)
    phi = [0.0] * (n + 1)
    psi = [0.0] * (n + 1)
    phi[n] = phi_tail
    psi[n] = psi_tail
    for a in range(n - 1, -1, -1):
        t = a + 1
        inv_bc1 = 1.0 / (1.0 - (b1 ** t))
        sq_bc2 = math.sqrt(1.0 - (b2 ** t))
        phi[a] = rho * (sq_bc2 * inv_bc1 + phi[a + 1])
        psi[a] = b1 * (inv_bc1 + psi[a + 1])
    return (
        torch.tensor(phi, dtype=torch.float32, device=device),
        torch.tensor(psi, dtype=torch.float32, device=device),
    )



def _seed(seed: int, group: int = 0) -> int:
    return (seed * 1000003 + group * 9176 + 17) & 0x7FFFFFFF


def step_geometry(optimizer, step: int, seed: int) -> None:
    step_kernel = load_higs_kernels().dense_bf16_sr_step_
    for index, group in enumerate(optimizer.param_groups):
        param = group['params'][0]
        state = optimizer.state[param]
        step_kernel(
            param.data, param.grad, state['exp_avg'], state['exp_avg_sq'],
            step, float(group['lr']), 0.9, 0.999, float(group['eps']), _seed(seed, index), True,
        )


class DeferredSH:
    """Keep visibility for pending gradients and a separate clock for settled SH."""

    def __init__(self, optimizer, max_steps: int, seed: int) -> None:
        self.optimizer = optimizer
        self.kernels = load_higs_kernels()
        self.seed = _seed(seed)
        self.phi, self.psi = build_higs_deferred_tables(max_steps)
        self.reset_groups(0)

    def reset_groups(self, step: int) -> None:
        param = self.optimizer.param_groups[0]['params'][0]
        groups = (param.shape[0] + 31) // 32
        self.visible = torch.zeros(groups, device=param.device, dtype=torch.uint8)
        self.last_step = torch.full((groups,), step, device=param.device, dtype=torch.int32)

    def mark(self, radii: torch.Tensor) -> None:
        self.kernels.mark_group_vis_(radii, self.visible)

    def step(self, step: int) -> None:
        group = self.optimizer.param_groups[0]
        param = group['params'][0]
        state = self.optimizer.state[param]
        self.kernels.deferred_sh_bf16_sr_step_(
            param.data, param.grad, state['exp_avg'], state['exp_avg_sq'],
            self.visible, self.last_step, self.phi, self.psi,
            step, float(group['lr']), 0.9, 0.999, float(group['eps']), self.seed, True,
        )

    def flush(self, step: int) -> None:
        # The current window may already have gradients. Flush earlier updates only.
        group = self.optimizer.param_groups[0]
        param = group['params'][0]
        state = self.optimizer.state[param]
        self.kernels.flush_sh_bf16_sr_(
            param.data, state['exp_avg'], state['exp_avg_sq'],
            self.last_step, self.phi, self.psi,
            step, float(group['lr']), 0.9, 0.999, float(group['eps']), self.seed,
        )
