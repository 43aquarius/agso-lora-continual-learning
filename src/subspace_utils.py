"""Subspace extraction and Alignment-Gated Selective Orthogonality (AGSO-LoRA) utilities."""

from typing import Dict, List, Optional
import torch


class SubspaceBank:
    """Stores orthonormal historical basis vectors U_hist per target LoRA A module."""

    def __init__(self, energy_threshold: float = 0.95, max_basis_dim: int = 64):
        self.energy_threshold = energy_threshold
        self.max_basis_dim = max_basis_dim
        self.bases: Dict[str, torch.Tensor] = {}  # module_name -> (d_in, k) orthonormal columns

    @torch.no_grad()
    def update_from_lora_a(self, module_name: str, lora_a_weight: torch.Tensor) -> None:
        """Append new task's LoRA-A row space into the historical orthonormal basis via SVD."""
        # lora_a_weight has shape (r, d_in); transpose -> (d_in, r)
        new_vecs = lora_a_weight.detach().float().t()
        if module_name in self.bases:
            combined = torch.cat([self.bases[module_name].to(new_vecs.device), new_vecs], dim=1)
        else:
            combined = new_vecs

        u, s, _ = torch.linalg.svd(combined, full_matrices=False)
        energy = torch.cumsum(s ** 2, dim=0) / (torch.sum(s ** 2) + 1e-12)
        k = int(torch.searchsorted(energy, torch.tensor(self.energy_threshold, device=s.device)).item()) + 1
        k = min(k, self.max_basis_dim, u.shape[1])
        self.bases[module_name] = u[:, :k].cpu()

    def o_lora_penalty(self, lora_a_params: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Standard O-LoRA strict orthogonality loss: sum ||A_curr @ U_hist||_F^2."""
        total_loss = torch.tensor(0.0)
        for name, param in lora_a_params.items():
            if name not in self.bases:
                continue
            u_hist = self.bases[name].to(device=param.device, dtype=param.dtype)
            if total_loss.device != param.device:
                total_loss = total_loss.to(param.device)
            proj = torch.matmul(param, u_hist)  # (r, k)
            total_loss = total_loss + torch.sum(proj ** 2)
        return total_loss

    @torch.no_grad()
    def project_grad_agso(
        self,
        module_name: str,
        grad_a: torch.Tensor,
        tau: float = 0.0,
        selective_mode: str = "agso",
    ) -> torch.Tensor:
        """Apply Alignment-Gated Selective Orthogonality (AGSO) to LoRA-A gradients.

        In gradient descent, the update is -eta * grad_a.
        For each historical basis direction u_j (column of U_hist):
          - Compute alignment between update direction (-grad_a) and u_j.
          - If alignment < tau (destructive interference), project out that u_j component.
          - If alignment >= tau (constructive transfer), preserve that component.
        """
        if module_name not in self.bases or grad_a is None:
            return grad_a

        orig_dtype = grad_a.dtype
        g = grad_a.float()  # (r, d_in)
        u_hist = self.bases[module_name].to(device=g.device, dtype=torch.float32)  # (d_in, k)

        if selective_mode == "strict":
            # Project out entire historical subspace
            proj = torch.matmul(torch.matmul(g, u_hist), u_hist.t())
            return (g - proj).to(orig_dtype)

        # AGSO: row-wise cosine alignment between update (-g) and each basis column u_j
        # coeffs[i, j] = <g_i, u_j>; update alignment = <-g_i, u_j> / (||g_i|| + eps)
        coeffs = torch.matmul(g, u_hist)  # (r, k)
        row_norms = torch.norm(g, dim=1, keepdim=True).clamp(min=1e-8)
        update_cos = -coeffs / row_norms  # (r, k), since ||u_j|| = 1

        # Gate = 1 where update conflicts with historical basis (cos < tau), 0 where aligned
        conflict_mask = (update_cos < tau).float()
        gated_coeffs = coeffs * conflict_mask
        proj_conflict = torch.matmul(gated_coeffs, u_hist.t())
        return (g - proj_conflict).to(orig_dtype)


def is_mid_layer(module_name: str, num_layers: int = 28, start_frac: float = 0.30, end_frac: float = 0.75) -> bool:
    """Check whether a HuggingFace module name belongs to the middle-third transformer layers."""
    parts = module_name.split(".")
    for i, part in enumerate(parts):
        if part == "layers" and i + 1 < len(parts) and parts[i + 1].isdigit():
            layer_idx = int(parts[i + 1])
            return int(num_layers * start_frac) <= layer_idx <= int(num_layers * end_frac)
    return False
