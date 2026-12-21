# OFoldX
# Copyright (C) 2026-Present  Valhalla Technology

# This file is part of OFoldX.

# OFoldX is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# any later version.

# OFoldX is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.

# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.

# For additional terms and clarifications, please refer to our License FAQ at:
# <https://ofoldx.valtech.ai/about/license-faq/>.

r"""Training objectives for BioEmu (SE(3) denoising score matching and PPFT fine-tuning)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import cast

import torch
from danling.tensors import NestedTensor
from torch import Tensor, nn

from ...errors import RequestRef, fail
from .model import (
    BioEmuInput,
    BioEmuModel,
    BioEmuScoreOutput,
    _CosineVpSde,
    _expand_time,
    _repeat_bioemu_input,
    _tensor_batch_size,
)

# Contact-score constants matching microsoft/bioemu/src/bioemu/training/foldedness.py.
_CONTACT_BETA: float = 5.0
_CONTACT_DELTA: float = 0.0
_CONTACT_LAMBDA: float = 1.2
_NM_TO_ANGSTROM: float = 10.0


class BioEmuLoss(nn.Module):
    r"""
    SE(3) denoising score-matching loss for BioEmu pretraining and MD fine-tuning.

    Args:
        pos_weight: Weight applied to the variance-weighted translation DSM loss.
        orientation_weight: Weight applied to the score-norm-weighted SO(3) DSM loss.
    """

    def __init__(self, *, pos_weight: float = 1.0, orientation_weight: float = 1.0) -> None:
        super().__init__()
        self.pos_weight = float(pos_weight)
        self.orientation_weight = float(orientation_weight)

    def forward(self, output: BioEmuScoreOutput, *, residue_mask: Tensor | None = None) -> Tensor:
        total, _ = bioemu_loss(
            output,
            residue_mask=residue_mask,
            pos_weight=self.pos_weight,
            orientation_weight=self.orientation_weight,
        )
        return total


def bioemu_loss(
    output: BioEmuScoreOutput,
    *,
    residue_mask: Tensor | None = None,
    pos_weight: float = 1.0,
    orientation_weight: float = 1.0,
) -> tuple[Tensor, dict[str, Tensor]]:
    r"""
    Compute BioEmu's SE(3) denoising score-matching objective and term diagnostics.

    BioEmu's score network outputs scaled translation scores ``s_pos * sigma_t`` (targeting
    ``-z`` for ``x_t = alpha_t * x_0 + sigma_t * z``) and scaled IGSO(3) tangent scores
    ``s_rot / lambda_rot(t)`` (targeting ``grad_R log p_t(R_t | R_0) / lambda_rot(t)``).
    Averaging squared errors on these scaled predictions is therefore exact variance-weighted
    translation DSM and score-norm-weighted SO(3) DSM.

    Args:
        output: Score output returned by ``BioEmuModel.forward(input, target=target)``.
        residue_mask: Optional valid-residue mask overriding ``output.residue_mask``.
        pos_weight: Multiplier on the translation DSM loss.
        orientation_weight: Multiplier on the SO(3) rotation DSM loss.

    Returns:
        Tuple ``(total_loss, diagnostics)`` with ``pos_loss`` and ``orientation_loss``.
    """
    target_pos = output.get("target_pos")
    target_rot = output.get("target_node_orientations")
    if target_pos is None or target_rot is None:
        fail(
            "value_invalid",
            RequestRef("output", "missing DSM targets"),
            expected="BioEmuModel.forward(input, target=target)",
        )
    mask = output.get("residue_mask") if residue_mask is None else residue_mask
    if mask is None:
        mask = torch.ones_like(output.pos[..., 0], dtype=torch.bool)
    pos_loss = _masked_vector_mse(output.pos, target_pos, mask)
    rot_loss = _masked_vector_mse(output.node_orientations, target_rot, mask)
    total = pos_weight * pos_loss + orientation_weight * rot_loss
    return total, {"pos_loss": pos_loss, "orientation_loss": rot_loss}


def ppft_foldedness_loss(
    *,
    model: BioEmuModel,
    input: BioEmuInput,
    contact_indices: Tensor | Sequence[Tensor],
    contact_distances_angstrom: Tensor | Sequence[Tensor],
    p_fold_target: Tensor | float,
    p_fold_thr: float | Sequence[float] | Tensor,
    steepness: float | Sequence[float] | Tensor,
    n_replications: int = 2,
    mid_t: float = 0.5,
    num_rollout_steps: int = 5,
    record_grad_steps: set[int] | None = None,
    generator: torch.Generator | None = None,
    contact_beta: float = _CONTACT_BETA,
    contact_delta: float = _CONTACT_DELTA,
    contact_lambda: float = _CONTACT_LAMBDA,
) -> Tensor:
    r"""
    Property-prediction fine-tuning (PPFT) foldedness loss matching ``microsoft/bioemu``.

    Performs a short DPM-Solver rollout from ``max_time=0.99`` down to ``mid_t``, followed
    by a differentiable single-step jump to ``x_0`` using BioEmu's translation score. For each
    system, computes the fraction of native contacts (FNC) across ``n_replications >= 2``
    sampled conformations, maps FNC to foldedness via ``sigmoid(2 * steepness * (fnc - thr))``,
    and returns the unbiased cross-pair estimator:

    .. math::

        \frac{1}{n (n - 1)} \sum_{i \neq j} (X_i - p^*)(X_j - p^*)
        = \frac{(\sum_i d_i)^2 - \sum_i d_i^2}{n (n - 1)}, \quad d_i = X_i - p^*.

    Args:
        model: BioEmu score model.
        input: Prepared dense or ragged batch of protein systems.
        contact_indices: Native contact residue index pairs ``(2, K)`` (or one per batch item).
        contact_distances_angstrom: Native contact CA-CA distances ``(K,)`` in angstroms
            (or one per batch item).
        p_fold_target: Experimental target mean foldedness probability ``p*``.
        p_fold_thr: FNC threshold corresponding to foldedness ``0.5``.
        steepness: Sigmoid steepness converting FNC to foldedness.
        n_replications: Number of independent rollout samples per system (must be ``>= 2``).
        mid_t: Intermediate diffusion time for the differentiable one-step jump to ``x_0``.
        num_rollout_steps: Number of DPM-Solver steps from ``0.99`` down to ``mid_t`` (``>= 2``).
        record_grad_steps: Optional DPM step indices retaining gradients during rollout.
        generator: Optional PyTorch generator for rollout sampling.
        contact_beta: Contact-score sigmoid inverse temperature (upstream ``5.0``).
        contact_delta: Contact distance offset in angstroms (upstream ``0.0``).
        contact_lambda: Native contact distance scale factor (upstream ``1.2``).

    Returns:
        Mean unbiased squared-mean-foldedness error across systems in the batch.
    """
    if n_replications < 2:
        fail("value_invalid", RequestRef("n_replications", str(n_replications)), expected=">= 2")
    if num_rollout_steps < 2:
        fail("value_invalid", RequestRef("num_rollout_steps", str(num_rollout_steps)), expected=">= 2")
    if not 0.0 < mid_t < 0.99:
        fail("value_invalid", RequestRef("mid_t", str(mid_t)), expected="(0, 0.99)")
    recorded = set() if record_grad_steps is None else set(record_grad_steps)
    parameter = next(model.parameters(), None)
    features = model._prepare_input(input, parameter)
    device = features.single_embeds.device
    dtype = features.single_embeds.dtype
    batch_size = _tensor_batch_size(features.single_embeds)

    x_mid = model.denoise(
        features,
        batch_size=n_replications,
        sampler="dpm",
        num_sampling_steps=num_rollout_steps,
        max_time=0.99,
        min_time=mid_t,
        record_grad_steps=recorded,
        generator=generator,
    )
    mid_pos = _flatten_sample_axis(x_mid.pos)
    mid_rot = _flatten_sample_axis(x_mid.node_orientations)
    expanded = _repeat_bioemu_input(features, n_replications)
    total_batch = batch_size * n_replications
    t_mid = _expand_time(torch.full((total_batch,), mid_t, device=device, dtype=dtype), total_batch)
    pos_output, _ = model._score_batch(expanded, mid_pos, mid_rot, t_mid)

    sdes = model._sdes_for_device(device, parameter)
    pos_sde = cast(_CosineVpSde, sdes["pos"])
    alpha_t, sigma_t = pos_sde.mean_coeff_and_std(mid_pos, t_mid)
    # pos_output = sigma_t * score_mid_t, so (x + sigma_t^2 * score) / alpha_t = (x + sigma_t * pos_output) / alpha_t.
    x0_pos = (mid_pos + sigma_t * pos_output) / alpha_t

    per_system_indices = (
        [contact_indices.to(device=device, dtype=torch.long)] * batch_size
        if isinstance(contact_indices, Tensor)
        else [item.to(device=device, dtype=torch.long) for item in contact_indices]
    )
    per_system_dists = (
        [contact_distances_angstrom.to(device=device, dtype=dtype)] * batch_size
        if isinstance(contact_distances_angstrom, Tensor)
        else [item.to(device=device, dtype=dtype) for item in contact_distances_angstrom]
    )
    target_vals = _as_per_system(p_fold_target, batch_size, device=device, dtype=dtype)
    thr_vals = _as_per_system(p_fold_thr, batch_size, device=device, dtype=dtype)
    steep_vals = _as_per_system(steepness, batch_size, device=device, dtype=dtype)

    losses: list[Tensor] = []
    for sys_idx in range(batch_size):
        start = sys_idx * n_replications
        stop = start + n_replications
        sys_pos = torch.stack([x0_pos[k] for k in range(start, stop)], dim=0)
        idx = per_system_indices[sys_idx]
        ref_dist = per_system_dists[sys_idx]
        sample_dist = torch.linalg.vector_norm(sys_pos[:, idx[0], :] - sys_pos[:, idx[1], :], dim=-1) * _NM_TO_ANGSTROM
        q_ij = torch.sigmoid(-contact_beta * (sample_dist - contact_lambda * (ref_dist.unsqueeze(0) + contact_delta)))
        fnc = q_ij.mean(dim=-1)
        foldedness = torch.sigmoid(2.0 * steep_vals[sys_idx] * (fnc - thr_vals[sys_idx]))
        diff = foldedness - target_vals[sys_idx]
        sum_diff = diff.sum(dim=0)
        estimator = (sum_diff.square() - diff.square().sum(dim=0)) / (n_replications * (n_replications - 1))
        losses.append(estimator)
    return torch.stack(losses, dim=0).mean()


def _masked_vector_mse(predicted: Tensor, target: Tensor, mask: Tensor) -> Tensor:
    r"""Mean squared error over valid residues for dense or nested ``(B, L, 3)`` tensors."""
    if isinstance(predicted, NestedTensor):
        items: list[Tensor] = []
        for p_i, t_i, m_i in zip(predicted.unbind(0), target.unbind(0), mask.unbind(0), strict=True):
            active = m_i.bool()
            if not bool(active.any()):
                items.append(p_i[..., :0, :].sum())
                continue
            err = (p_i - t_i).square().mean(dim=-1)
            items.append(err[active].mean())
        return torch.stack(items, dim=0).mean()
    active = mask.bool()
    err = (predicted - target).square().mean(dim=-1)
    per_item_count = active.sum(dim=-1)
    has_active = per_item_count > 0
    per_item = (err * active.to(err.dtype)).sum(dim=-1) / per_item_count.clamp_min(1).to(err.dtype)
    return torch.where(has_active, per_item, torch.zeros_like(per_item)).mean()


def _flatten_sample_axis(value: Tensor) -> Tensor:
    r"""Flatten ``(B, S, L, ...)`` dense or nested tensors into ``(B * S, L, ...)``."""
    if isinstance(value, NestedTensor):
        items = [sample for item in value.unbind(0) for sample in item.unbind(0)]
        return NestedTensor(
            items,
            ragged_dims=value.ragged_dims,
            batch_first=value.batch_first,
            padding_value=value.padding_value,
            mask_value=value.mask_value,
        )
    return value.reshape(value.shape[0] * value.shape[1], *value.shape[2:])


def _as_per_system(
    value: float | Sequence[float] | Tensor,
    batch_size: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> Tensor:
    r"""Normalize a scalar or length-``B`` parameter tensor onto ``(device, dtype)``."""
    if isinstance(value, Tensor):
        tensor = value.to(device=device, dtype=dtype).reshape(-1)
    elif isinstance(value, Sequence):
        tensor = torch.as_tensor(list(value), device=device, dtype=dtype).reshape(-1)
    else:
        tensor = torch.full((batch_size,), float(value), device=device, dtype=dtype)
    if tensor.numel() == 1 and batch_size > 1:
        tensor = tensor.expand(batch_size)
    if tensor.numel() != batch_size:
        fail("value_invalid", RequestRef("ppft_target", str(tuple(tensor.shape))), expected=batch_size)
    return tensor
