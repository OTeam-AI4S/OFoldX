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

r"""Shared coordinate-denoising objectives for diffusion structure models."""

from __future__ import annotations

import operator
from typing import cast

import torch
import torch.nn.functional as F
from danling.tensors import NestedTensor
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from ..geometry import weighted_rigid_align
from ..losses.cross_entropy import cross_entropy
from ..losses.smooth_lddt import oops_smooth_lddt_loss_with_counts
from ..reduction import weighted_mean
from .edm import edm_loss_weight


def resolved_atom_mask(
    coordinate_mask: Tensor,
    atom_mask: Tensor,
    coordinate_atom_index: Tensor,
) -> Tensor:
    r"""
    Gather resolved coordinates onto an explicit model atom axis.

    Args:
        coordinate_mask: Resolved-coordinate mask on the target coordinate axis.
        atom_mask: Valid rows on the model atom axis.
        coordinate_atom_index: Model-row to target-coordinate-row relation; ``-1``
            marks a row without coordinate truth.

    Returns:
        Boolean mask aligned with ``coordinate_atom_index``.
    """
    coordinate_atom_index = coordinate_atom_index.long()
    valid = coordinate_atom_index >= 0
    if coordinate_mask.shape[1] == 0:
        padded = torch.zeros(
            (*coordinate_mask.shape[:1], 1, *coordinate_mask.shape[2:]),
            dtype=torch.bool,
            device=coordinate_mask.device,
        )
        resolved = padded.gather(1, torch.where(valid, coordinate_atom_index + 1, 0))
        return resolved & valid & atom_mask.bool()
    resolved = coordinate_mask.gather(1, coordinate_atom_index.clamp_min(0)).bool()
    return resolved & valid & atom_mask.bool()


def edm_denoising_loss(
    predicted_coordinates: Tensor,
    augmented_target_coordinates: Tensor,
    noise_level: Tensor,
    resolved: Tensor,
    *,
    sigma_data: float,
    backend: str = "auto",
) -> Tensor:
    r"""
    Return the rigidly aligned, EDM-weighted mean coordinate error.

    Predicted and augmented target coordinates have shape ``(B, S, A, 3)``,
    noise levels ``(B, S)``, and the resolved atom mask ``(B, A)``.

    Atom counts vary between structures while the diffusion sample axis is an
    independent Monte Carlo axis.  The objective therefore averages resolved
    atoms within each ``(structure, sample)`` pair before averaging structures
    and samples.  This gives every structure and every corruption equal weight,
    independent of molecular size.
    """
    resolved = resolved.bool()
    sample_resolved = resolved.unsqueeze(-2)
    sample_mask = sample_resolved.unsqueeze(-1)
    coordinates = predicted_coordinates.where(sample_mask, 0.0)
    aligned_target = weighted_rigid_align(
        source=augmented_target_coordinates.where(sample_mask, 0.0),
        target=coordinates,
        weight=sample_resolved.to(coordinates),
        backend=backend,
    )
    squared_error = (coordinates - aligned_target.where(sample_mask, 0.0)).square().sum(dim=-1)
    weighted_error = squared_error * edm_loss_weight(noise_level, sigma_data).unsqueeze(-1)
    per_sample = weighted_mean(weighted_error, sample_resolved, backend=backend)
    return per_sample.mean()


def bond_loss(
    predicted_coordinates: Tensor,
    target_coordinates: Tensor,
    bond_atom_index: Tensor,
    bond_mask: Tensor,
) -> Tensor:
    r"""
    Return mean squared selected bond-length error per diffusion sample.

    Gather endpoints directly from the atom axis, so backward never creates an
    atom-by-bond tensor. Masked bonds may have unavailable coordinates or ``-1``
    endpoints; their geometry is zeroed before subtraction and norms. Both
    coordinate arguments retain gradients on scored endpoints. Arithmetic follows
    the ordinary promoted coordinate dtype.

    Args:
        predicted_coordinates: Predicted coordinates ``(B, S, A, 3)`` in angstroms.
        target_coordinates: Truth ``(B, 1, A, 3)`` shared across samples or
            sample-specific truth ``(B, S, A, 3)``, in angstroms.
        bond_atom_index: Model-row endpoint indices ``(B, E, 2)``. Every scored
            endpoint must index the atom axis.
        bond_mask: Scored-bond mask ``(B, E)``, shared across samples. Both
            endpoints of a scored bond must have finite coordinates.

    Returns:
        Mean squared error ``(B, S)`` in squared angstroms. Empty bond scopes
            report NaN with zero coordinate gradients.

    Raises:
        ValueError: If the target coordinate shape disagrees with predictions.
    """
    batch_size, num_samples, num_atoms, _ = predicted_coordinates.shape
    if target_coordinates.shape not in ((batch_size, 1, num_atoms, 3), predicted_coordinates.shape):
        raise ValueError("target_coordinates must have shape (B, 1, A, 3) or (B, S, A, 3)")
    dtype = torch.promote_types(predicted_coordinates.dtype, target_coordinates.dtype)
    bond_mask = bond_mask.bool()
    if num_atoms == 0:
        predicted_coordinates = F.pad(predicted_coordinates, (0, 0, 0, 1))
        target_coordinates = F.pad(target_coordinates, (0, 0, 0, 1))
        endpoint_index = torch.where(bond_mask[..., None], bond_atom_index.long() + 1, 0)
    else:
        endpoint_index = bond_atom_index.long().masked_fill(~bond_mask[..., None], 0)
    gather_index = endpoint_index.flatten(-2, -1).unsqueeze(-2).unsqueeze(-1)
    predicted_bond_coordinates = (
        predicted_coordinates.gather(2, gather_index.expand(-1, num_samples, -1, 3))
        .unflatten(-2, (-1, 2))
        .to(dtype)
        .masked_fill(~bond_mask[:, None, :, None, None], 0)
    )
    target_samples = target_coordinates.shape[1]
    target_bond_coordinates = (
        target_coordinates.gather(2, gather_index.expand(-1, target_samples, -1, 3))
        .unflatten(-2, (-1, 2))
        .to(dtype)
        .masked_fill(~bond_mask[:, None, :, None, None], 0)
    )
    predicted_length = torch.linalg.vector_norm(
        predicted_bond_coordinates[..., 0, :] - predicted_bond_coordinates[..., 1, :],
        dim=-1,
    )
    target_length = torch.linalg.vector_norm(
        target_bond_coordinates[..., 0, :] - target_bond_coordinates[..., 1, :],
        dim=-1,
    )
    errors = (predicted_length - target_length).square().masked_fill(~bond_mask[:, None, :], 0)
    return weighted_mean(errors, bond_mask[:, None, :].to(errors))


def smooth_lddt_loss(
    predicted_coordinates: Tensor,
    target_coordinates: Tensor,
    target_mask: Tensor,
    atom_is_nucleotide: Tensor,
    *,
    nucleic_acid_cutoff: float = 30.0,
    other_cutoff: float = 15.0,
    sample_chunk_size: int = 1,
    pair_chunk_size: int = 1048576,
    backend: str = "auto",
) -> Tensor:
    r"""
    Return smooth atom lDDT loss for each structure and diffusion sample.

    Score directed pairs of resolved model rows with distinct row indices and
    target distance strictly below the row atom's cutoff. Each pair contributes
    the mean of four sigmoids at distance-error thresholds 0.5, 1, 2 and 4
    angstroms. Normalize over all eligible pairs once per ``(B, S)``.
    Synthetic rows remain distinct even when they share coordinate truth.

    Coordinate subtraction and Euclidean norms avoid GEMM distance cancellation.
    Unresolved coordinates may contain NaNs and receive zero gradients. Resolved
    coordinates must be finite. Gradients flow through both coordinate arguments
    with pair selection treated as fixed. The eager backend checkpoints pair
    tiles for backward and computes in at least float32, matching OOps while
    preserving float64. Both return the promoted coordinate dtype.

    Args:
        predicted_coordinates: Predicted coordinates ``(B, S, A, 3)`` in angstroms.
        target_coordinates: Truth ``(B, 1, A, 3)`` shared across samples or
            sample-specific truth ``(B, S, A, 3)``, in angstroms.
        target_mask: Resolved model-row mask ``(B, A)``, shared across samples.
        atom_is_nucleotide: Nucleotide indicator ``(B, A)`` selecting row cutoffs.
        nucleic_acid_cutoff: Nucleotide neighborhood radius in angstroms.
        other_cutoff: Neighborhood radius for other atoms in angstroms.
        sample_chunk_size: Positive maximum samples per eager tile.
        pair_chunk_size: Positive maximum row-count times column-count per eager
            tile, excluding batch and sample multipliers.
        backend: Operator provider.

    Returns:
        Loss ``(B, S)``. Empty pair scopes report NaN with zero coordinate gradients.

    Raises:
        ValueError: If a chunk size is not positive or input shapes disagree.

    Examples:
        >>> coordinates = torch.zeros(1, 2, 2, 3)
        >>> resolved = torch.ones(1, 2, dtype=torch.bool)
        >>> loss = smooth_lddt_loss(coordinates, coordinates[:, :1], resolved, ~resolved)
        >>> loss.round(decimals=4)
        tensor([[0.1959, 0.1959]])
    """
    loss, _ = smooth_lddt_loss_with_counts(
        predicted_coordinates,
        target_coordinates,
        target_mask,
        atom_is_nucleotide,
        nucleic_acid_cutoff=nucleic_acid_cutoff,
        other_cutoff=other_cutoff,
        sample_chunk_size=sample_chunk_size,
        pair_chunk_size=pair_chunk_size,
        backend=backend,
    )
    return loss


def smooth_lddt_loss_with_counts(
    predicted_coordinates: Tensor,
    target_coordinates: Tensor,
    target_mask: Tensor,
    atom_is_nucleotide: Tensor,
    *,
    nucleic_acid_cutoff: float = 30.0,
    other_cutoff: float = 15.0,
    sample_chunk_size: int = 1,
    pair_chunk_size: int = 1048576,
    backend: str = "auto",
) -> tuple[Tensor, Tensor]:
    r"""Return per-sample losses and int64 directed-pair counts, both ``(B, S)``."""
    sample_chunk_size = operator.index(sample_chunk_size)
    pair_chunk_size = operator.index(pair_chunk_size)
    if sample_chunk_size < 1 or pair_chunk_size < 1:
        raise ValueError("sample_chunk_size and pair_chunk_size must be positive")
    if predicted_coordinates.ndim != 4 or predicted_coordinates.shape[-1] != 3:
        raise ValueError("predicted_coordinates must have shape (B, S, A, 3)")
    batch_size, num_samples, num_atoms, _ = predicted_coordinates.shape
    if target_coordinates.shape not in ((batch_size, 1, num_atoms, 3), predicted_coordinates.shape):
        raise ValueError("target_coordinates must have shape (B, 1, A, 3) or (B, S, A, 3)")
    if target_mask.shape != (batch_size, num_atoms) or atom_is_nucleotide.shape != target_mask.shape:
        raise ValueError("target_mask and atom_is_nucleotide must have shape (B, A)")

    dtype = torch.promote_types(predicted_coordinates.dtype, target_coordinates.dtype)
    # Empty slices retain a zero-gradient connection without reading masked NaNs.
    zero = predicted_coordinates[..., :0, :].sum(dim=(-2, -1)).to(dtype)
    zero = zero + target_coordinates[..., :0, :].sum(dim=(-2, -1)).to(dtype)
    if num_atoms == 0 or num_samples == 0:
        return zero + zero.new_full((), float("nan")), torch.zeros_like(zero, dtype=torch.long)

    oops_result = oops_smooth_lddt_loss_with_counts(
        predicted_coordinates,
        target_coordinates,
        target_mask,
        atom_is_nucleotide,
        nucleic_acid_cutoff=nucleic_acid_cutoff,
        other_cutoff=other_cutoff,
        dtype=dtype,
        backend=backend,
    )
    if oops_result is not None:
        return oops_result

    work_dtype = torch.promote_types(dtype, torch.float32)
    predicted_work = predicted_coordinates.to(work_dtype)
    target_work = target_coordinates.to(work_dtype)
    work_zero = zero.to(work_dtype)
    column_chunk_size = min(num_atoms, pair_chunk_size)
    row_chunk_size = max(1, pair_chunk_size // column_chunk_size)
    checkpoint_tiles = torch.is_grad_enabled() and (
        predicted_coordinates.requires_grad or target_coordinates.requires_grad
    )
    losses = []
    counts = []
    for sample_start in range(0, num_samples, sample_chunk_size):
        sample_stop = min(sample_start + sample_chunk_size, num_samples)
        predicted_samples = predicted_work[:, sample_start:sample_stop]
        target_samples = target_work if target_work.shape[1] == 1 else target_work[:, sample_start:sample_stop]
        score_sum = work_zero[:, sample_start:sample_stop]
        count = torch.zeros_like(score_sum, dtype=torch.long)
        for row_start in range(0, num_atoms, row_chunk_size):
            row_stop = min(row_start + row_chunk_size, num_atoms)
            for column_start in range(0, num_atoms, column_chunk_size):
                column_stop = min(column_start + column_chunk_size, num_atoms)
                arguments = (
                    predicted_samples[:, :, row_start:row_stop],
                    predicted_samples[:, :, column_start:column_stop],
                    target_samples[:, :, row_start:row_stop],
                    target_samples[:, :, column_start:column_stop],
                    target_mask[:, row_start:row_stop],
                    target_mask[:, column_start:column_stop],
                    atom_is_nucleotide[:, row_start:row_stop],
                    row_start,
                    column_start,
                    nucleic_acid_cutoff,
                    other_cutoff,
                )
                if checkpoint_tiles:
                    tile_score, tile_count = cast(
                        tuple[Tensor, Tensor],
                        checkpoint(
                            _smooth_lddt_tile,
                            *arguments,
                            use_reentrant=False,
                            preserve_rng_state=False,
                        ),
                    )
                else:
                    tile_score, tile_count = _smooth_lddt_tile(*arguments)
                score_sum = score_sum + tile_score
                count = count + tile_count
        value = (1.0 - score_sum / count.clamp_min(1)).to(dtype)
        losses.append(torch.where(count > 0, value, value.new_full((), float("nan"))))
        counts.append(count)
    return torch.cat(losses, dim=1), torch.cat(counts, dim=1)


def _smooth_lddt_tile(
    predicted_rows: Tensor,
    predicted_columns: Tensor,
    target_rows: Tensor,
    target_columns: Tensor,
    row_mask: Tensor,
    column_mask: Tensor,
    row_is_nucleotide: Tensor,
    row_start: int,
    column_start: int,
    nucleic_acid_cutoff: float,
    other_cutoff: float,
) -> tuple[Tensor, Tensor]:
    r"""Own all pair geometry and activations for one checkpointed rectangular tile."""
    dtype = torch.promote_types(predicted_rows.dtype, target_rows.dtype)
    row_mask = row_mask[:, None, :].bool()
    column_mask = column_mask[:, None, :].bool()
    predicted_rows = predicted_rows.to(dtype).masked_fill(~row_mask[..., None], 0)
    predicted_columns = predicted_columns.to(dtype).masked_fill(~column_mask[..., None], 0)
    target_rows = target_rows.to(dtype).masked_fill(~row_mask[..., None], 0)
    target_columns = target_columns.to(dtype).masked_fill(~column_mask[..., None], 0)
    row_index = torch.arange(row_start, row_start + predicted_rows.shape[-2], device=predicted_rows.device)
    column_index = torch.arange(
        column_start, column_start + predicted_columns.shape[-2], device=predicted_columns.device
    )
    pair_mask = row_mask.unsqueeze(-1) & column_mask.unsqueeze(-2)
    pair_mask = pair_mask & (row_index[:, None] != column_index[None, :]).expand(pair_mask.shape)
    target_displacement = target_rows.unsqueeze(-2) - target_columns.unsqueeze(-3)
    target_displacement = target_displacement.masked_fill(~pair_mask[..., None], 0)
    target_distance = torch.linalg.vector_norm(target_displacement, dim=-1)

    cutoff = torch.where(
        row_is_nucleotide.bool(),
        target_distance.new_tensor(nucleic_acid_cutoff),
        target_distance.new_tensor(other_cutoff),
    )[:, None, :, None]
    pair_mask = pair_mask & (target_distance < cutoff)
    predicted_displacement = predicted_rows.unsqueeze(-2) - predicted_columns.unsqueeze(-3)
    predicted_displacement = predicted_displacement.masked_fill(~pair_mask[..., None], 0)
    predicted_distance = torch.linalg.vector_norm(predicted_displacement, dim=-1)
    distance_error = (target_distance.masked_fill(~pair_mask, 0) - predicted_distance).abs()
    score = 0.25 * (
        torch.sigmoid(0.5 - distance_error)
        + torch.sigmoid(1.0 - distance_error)
        + torch.sigmoid(2.0 - distance_error)
        + torch.sigmoid(4.0 - distance_error)
    )
    score_sum = score.masked_fill(~pair_mask, 0).sum(dim=(-2, -1))
    count = pair_mask.sum(dim=(-2, -1)).expand_as(score_sum)
    return score_sum, count


def _masked_weighted_mean(values: Tensor, mask: Tensor, *, spatial_dims: tuple[int, ...]) -> Tensor:
    r"""Average ``values`` over ``mask`` along ``spatial_dims``, returning NaN on empty scopes."""
    active = mask.bool()
    count = active.sum(dim=spatial_dims)
    work_dtype = torch.promote_types(values.dtype, torch.float32)
    total = values.masked_fill(~active, 0).sum(dim=spatial_dims, dtype=work_dtype)
    mean = total / count.clamp_min(1)
    return torch.where(count > 0, mean, mean.new_full((), float("nan"))).to(values.dtype)


def _gather_points_single(
    coordinates: Tensor, mask: Tensor, indices: Tensor, valid_mask: Tensor
) -> tuple[Tensor, Tensor]:
    r"""Gather ``(N, 3)`` points from single-item ``(A, 3)`` coordinates with ``-1`` sentinels."""
    num_atoms = coordinates.shape[0]
    idx = indices.long()
    in_bounds = (idx >= 0) & (idx < num_atoms)
    safe_idx = idx.clamp(0, max(num_atoms - 1, 0))
    if num_atoms == 0:
        return coordinates.new_zeros((*idx.shape, 3)), torch.zeros_like(idx, dtype=torch.bool)
    gathered = coordinates.index_select(0, safe_idx.reshape(-1)).reshape(*idx.shape, 3)
    observed = mask.bool().index_select(0, safe_idx.reshape(-1)).reshape(idx.shape) & in_bounds & valid_mask.bool()
    return torch.where(observed.unsqueeze(-1), gathered, torch.zeros_like(gathered)), observed


def weighted_edm_mse_loss(
    predicted_coordinates: Tensor,
    augmented_target_coordinates: Tensor,
    noise_level: Tensor,
    resolved_mask: Tensor,
    *,
    atom_weight: Tensor | None = None,
    alignment_weight: Tensor | None = None,
    sigma_data: float = 16.0,
    rotational_alignment: bool = True,
    normalize_by_weight: bool = False,
    backend: str = "auto",
) -> Tensor:
    r"""
    Return per-sample rigidly aligned, weighted EDM coordinate MSE with shape ``(B, S)``.

    Args:
        predicted_coordinates: Denoised coordinates ``(B, S, A, 3)`` in angstroms.
        augmented_target_coordinates: Clean target coordinates ``(B, S, A, 3)`` or
            ``(B, 1, A, 3)`` in angstroms. Always detached before alignment and scoring.
        noise_level: Positive EDM noise standard deviations ``(B, S)``.
        resolved_mask: Boolean mask of resolved atoms ``(B, A)`` or ``(B, S, A)``.
        atom_weight: Optional nonnegative MSE weight per atom ``(B, A)`` or ``(B, S, A)``.
            Defaults to ones.
        alignment_weight: Optional nonnegative rigid-alignment weight per atom ``(B, A)``
            or ``(B, S, A)``. Defaults to ``atom_weight``.
        sigma_data: Positive EDM data scale used by the producing denoiser.
        rotational_alignment: When true, align target onto prediction with weighted Kabsch;
            otherwise apply a weighted centroid translation only.
        normalize_by_weight: When false (AF3 / OpenFold3 / Protenix / ODesign), divide by
            ``3 * resolved_count``. When true (Boltz / BoltzGen), divide by
            ``3 * sum(atom_weight * resolved)``.
        backend: Operator provider forwarded to ``weighted_rigid_align``.

    Returns:
        EDM-weighted MSE with shape ``(B, S)``; empty scopes report ``NaN`` with zero gradient.
    """
    dtype = torch.promote_types(predicted_coordinates.dtype, augmented_target_coordinates.dtype)
    dtype = torch.promote_types(dtype, noise_level.dtype)
    pred = predicted_coordinates.to(dtype)
    target = augmented_target_coordinates.detach().to(dtype)
    mask = resolved_mask.bool()
    if mask.ndim == pred.ndim - 2:
        mask = mask.unsqueeze(-2)
    mask = mask.expand_as(pred[..., 0])
    target = target.expand_as(pred)
    pred_clean = torch.where(mask.unsqueeze(-1), pred, torch.zeros_like(pred))
    target_clean = torch.where(mask.unsqueeze(-1), target, torch.zeros_like(target))

    if atom_weight is None:
        mse_w = mask.to(dtype)
    else:
        aw = atom_weight.to(dtype)
        if aw.ndim == pred.ndim - 2:
            aw = aw.unsqueeze(-2)
        mse_w = aw.expand_as(mask) * mask.to(dtype)

    if alignment_weight is None:
        align_w = mse_w
    else:
        alw = alignment_weight.to(dtype)
        if alw.ndim == pred.ndim - 2:
            alw = alw.unsqueeze(-2)
        align_w = alw.expand_as(mask) * mask.to(dtype)

    with torch.autocast(device_type=pred.device.type, enabled=False):
        if rotational_alignment:
            aligned_target = weighted_rigid_align(
                source=target_clean,
                target=pred_clean,
                weight=align_w,
                backend=backend,
            )
        else:
            w_sum = align_w.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            t_center = (target_clean * align_w.unsqueeze(-1)).sum(dim=-2, keepdim=True) / w_sum.unsqueeze(-1)
            p_center = (pred_clean * align_w.unsqueeze(-1)).sum(dim=-2, keepdim=True) / w_sum.unsqueeze(-1)
            aligned_target = (target_clean - t_center + p_center).detach()

    aligned_target = torch.where(mask.unsqueeze(-1), aligned_target, torch.zeros_like(aligned_target))
    squared_error = (pred_clean - aligned_target).square().sum(dim=-1)
    active = mask & (mse_w > 0)
    atom_count = active.sum(dim=-1)
    has_atoms = atom_count > 0
    if normalize_by_weight:
        denom = 3.0 * (mse_w * active.to(dtype)).sum(dim=-1).clamp_min(1e-8)
    else:
        denom = 3.0 * atom_count.clamp_min(1).to(dtype)
    per_sample = (squared_error * mse_w * active.to(dtype)).sum(dim=-1) / denom
    per_sample = torch.where(has_atoms, per_sample, torch.zeros_like(per_sample))
    sigma = torch.where(has_atoms, noise_level.to(dtype), torch.ones_like(noise_level, dtype=dtype))
    weighted = per_sample * edm_loss_weight(sigma, sigma_data)
    return torch.where(has_atoms, weighted, weighted.new_full((), float("nan")))


def distogram_loss(
    logits: Tensor,
    target_coordinates: Tensor,
    resolved_mask: Tensor,
    representative_atom_index: Tensor,
    token_mask: Tensor,
    *,
    min_distance: float = 2.3125,
    max_distance: float = 21.6875,
    exclude_diagonal: bool = True,
    backend: str = "auto",
) -> Tensor:
    r"""
    Return token-pair distogram cross-entropy with shape ``(B,)`` or ``(B, S)``.

    Accepts 4D ``(B, N, N, D)`` or 5D ``(B, S, N, N, D)`` logits (dense or ``NestedTensor``).
    Empty pair scopes report ``NaN`` with zero gradient.
    """
    num_bins = int(logits.shape[-1])
    has_sample_axis = logits.ndim == 5
    nested = isinstance(logits, NestedTensor) or isinstance(target_coordinates, NestedTensor)
    if nested:
        items_out: list[Tensor] = []
        for idx in range(logits.shape[0]):
            item_logits = logits[idx]
            item_coords = target_coordinates[idx]
            item_res = resolved_mask[idx].bool()
            item_rep = representative_atom_index[idx]
            item_tok = token_mask[idx].bool()
            with torch.no_grad():
                rep_coords, rep_mask = _gather_points_single(item_coords, item_res, item_rep, item_tok)
                dists = torch.cdist(rep_coords, rep_coords)
                bounds = torch.linspace(
                    min_distance, max_distance, num_bins - 1, dtype=dists.dtype, device=dists.device
                )
                labels = (dists.unsqueeze(-1) > bounds).sum(dim=-1).long()
                pair_mask = rep_mask[:, None] & rep_mask[None, :]
                if exclude_diagonal:
                    n = rep_mask.shape[0]
                    pair_mask = pair_mask & ~torch.eye(n, dtype=torch.bool, device=pair_mask.device)
            if has_sample_axis:
                s_mask = pair_mask.unsqueeze(0).expand(item_logits.shape[:-1])
                s_labels = labels.unsqueeze(0).expand(item_logits.shape[:-1])
                err = cross_entropy(item_logits.masked_fill(~s_mask.unsqueeze(-1), 0), s_labels, backend=backend)
                items_out.append(_masked_weighted_mean(err, s_mask, spatial_dims=(-2, -1)))
            else:
                err = cross_entropy(item_logits.masked_fill(~pair_mask.unsqueeze(-1), 0), labels, backend=backend)
                items_out.append(_masked_weighted_mean(err, pair_mask, spatial_dims=(-2, -1)))
        return torch.stack(items_out, dim=0)

    with torch.no_grad():
        batch_size = target_coordinates.shape[0]
        num_atoms = target_coordinates.shape[1]
        idx = representative_atom_index.long()
        in_bounds = (idx >= 0) & (idx < num_atoms)
        safe_idx = idx.clamp(0, max(num_atoms - 1, 0))
        if num_atoms == 0:
            rep_coords = target_coordinates.new_zeros((batch_size, idx.shape[1], 3))
            rep_mask = torch.zeros_like(idx, dtype=torch.bool)
        else:
            gather_idx = safe_idx.unsqueeze(-1).expand(-1, -1, 3)
            rep_coords = target_coordinates.gather(1, gather_idx)
            rep_mask = resolved_mask.bool().gather(1, safe_idx) & in_bounds & token_mask.bool()
            rep_coords = torch.where(rep_mask.unsqueeze(-1), rep_coords, torch.zeros_like(rep_coords))
        dists = torch.cdist(rep_coords, rep_coords)
        bounds = torch.linspace(min_distance, max_distance, num_bins - 1, dtype=dists.dtype, device=dists.device)
        labels = (dists.unsqueeze(-1) > bounds).sum(dim=-1).long()
        pair_mask = rep_mask.unsqueeze(-1) & rep_mask.unsqueeze(-2)
        if exclude_diagonal:
            n = rep_mask.shape[1]
            pair_mask = pair_mask & ~torch.eye(n, dtype=torch.bool, device=pair_mask.device).unsqueeze(0)
        if has_sample_axis:
            pair_mask = pair_mask.unsqueeze(1).expand(logits.shape[:-1])
            labels = labels.unsqueeze(1).expand(logits.shape[:-1])
    err = cross_entropy(logits.masked_fill(~pair_mask.unsqueeze(-1), 0), labels, backend=backend)
    return _masked_weighted_mean(err, pair_mask, spatial_dims=(-2, -1))


def resolved_confidence_loss(
    logits: Tensor,
    resolved_mask: Tensor,
    spatial_mask: Tensor,
    *,
    backend: str = "auto",
) -> Tensor:
    r"""
    Return per-sample resolved-state cross-entropy with shape ``(B, S)``.

    Uses canonical ``[unresolved, resolved]`` two-class logits ``(B, S, X, 2)``.
    """
    if isinstance(logits, NestedTensor):
        items_out: list[Tensor] = []
        for idx in range(logits.shape[0]):
            item_logits = logits[idx]
            item_res = resolved_mask[idx].bool().long()
            item_mask = spatial_mask[idx].bool()
            if item_res.ndim == item_logits.ndim - 2:
                item_res = item_res.unsqueeze(0)
            if item_mask.ndim == item_logits.ndim - 2:
                item_mask = item_mask.unsqueeze(0)
            item_res = item_res.expand(item_logits.shape[:-1])
            item_mask = item_mask.expand(item_logits.shape[:-1])
            err = cross_entropy(item_logits.masked_fill(~item_mask.unsqueeze(-1), 0), item_res, backend=backend)
            items_out.append(_masked_weighted_mean(err, item_mask, spatial_dims=(-1,)))
        return torch.stack(items_out, dim=0)

    labels = resolved_mask.bool().long()
    mask = spatial_mask.bool()
    if labels.ndim == logits.ndim - 2:
        labels = labels.unsqueeze(1)
    if mask.ndim == logits.ndim - 2:
        mask = mask.unsqueeze(1)
    labels = labels.expand(logits.shape[:-1])
    mask = mask.expand(logits.shape[:-1])
    err = cross_entropy(logits.masked_fill(~mask.unsqueeze(-1), 0), labels, backend=backend)
    return _masked_weighted_mean(err, mask, spatial_dims=(-1,))


def _single_plddt_bins(
    pred_coords: Tensor,
    true_coords: Tensor,
    resolved: Tensor,
    atom_mask: Tensor,
    rep_atom_index: Tensor,
    token_mask: Tensor,
    polymer_token_mask: Tensor | None,
    nucleotide_token_mask: Tensor | None,
    token_level: bool,
    num_bins: int,
    nucleic_acid_cutoff: float,
    other_cutoff: float,
) -> tuple[Tensor, Tensor]:
    r"""Build detached ``(S, X)`` pLDDT target bins and valid query mask for one structure."""
    device = pred_coords.device
    num_samples, num_atoms, _ = pred_coords.shape
    scored = resolved.bool() & atom_mask.bool()
    if scored.ndim == 1:
        scored = scored.unsqueeze(0).expand(num_samples, num_atoms)
    true_base = true_coords[0] if true_coords.ndim == 3 and true_coords.shape[0] == 1 else true_coords
    if true_base.ndim == 2:
        true_base = true_base.unsqueeze(0).expand(num_samples, num_atoms, 3)

    poly_mask = (
        torch.ones_like(token_mask, dtype=torch.bool) if polymer_token_mask is None else polymer_token_mask.bool()
    )
    nuc_mask = (
        torch.zeros_like(token_mask, dtype=torch.bool)
        if nucleotide_token_mask is None
        else nucleotide_token_mask.bool()
    )
    ref_valid = token_mask.bool() & poly_mask
    tok_valid = token_mask.bool()

    labels_list: list[Tensor] = []
    masks_list: list[Tensor] = []
    for s in range(num_samples):
        s_scored = scored[s]
        s_pred = torch.where(s_scored.unsqueeze(-1), pred_coords[s], torch.zeros_like(pred_coords[s]))
        s_true = torch.where(s_scored.unsqueeze(-1), true_base[s], torch.zeros_like(true_base[s]))
        t_rep, t_rep_mask = _gather_points_single(s_true, s_scored, rep_atom_index, ref_valid)
        p_rep, _ = _gather_points_single(s_pred, s_scored, rep_atom_index, ref_valid)
        if token_level:
            t_query, q_mask = _gather_points_single(s_true, s_scored, rep_atom_index, tok_valid)
            p_query, _ = _gather_points_single(s_pred, s_scored, rep_atom_index, tok_valid)
            q_atom_idx = rep_atom_index.long()
        else:
            t_query, p_query, q_mask = s_true, s_pred, s_scored
            q_atom_idx = torch.arange(num_atoms, device=device, dtype=torch.long)

        if t_query.shape[0] == 0 or t_rep.shape[0] == 0:
            labels_list.append(torch.zeros((t_query.shape[0],), device=device, dtype=torch.long))
            masks_list.append(torch.zeros((t_query.shape[0],), device=device, dtype=torch.bool))
            continue

        d_true = torch.cdist(t_query, t_rep)
        d_pred = torch.cdist(p_query, p_rep)
        diff_atom = q_atom_idx.unsqueeze(-1) != rep_atom_index.long().unsqueeze(0)
        cutoff = torch.where(nuc_mask, nucleic_acid_cutoff, other_cutoff).to(d_true.dtype).unsqueeze(0)
        pair_mask = q_mask.unsqueeze(-1) & t_rep_mask.unsqueeze(0) & diff_atom & (d_true < cutoff)
        err = (d_true - d_pred).abs()
        within = 0.25 * (
            (err < 0.5).to(d_true.dtype)
            + (err < 1.0).to(d_true.dtype)
            + (err < 2.0).to(d_true.dtype)
            + (err < 4.0).to(d_true.dtype)
        )
        pair_count = pair_mask.sum(dim=-1)
        lddt = (within * pair_mask.to(d_true.dtype)).sum(dim=-1) / pair_count.clamp_min(1)
        bins = torch.floor(lddt * num_bins).long().clamp(0, num_bins - 1)
        labels_list.append(bins)
        masks_list.append(q_mask & (pair_count > 0))
    return torch.stack(labels_list, dim=0), torch.stack(masks_list, dim=0)


def plddt_confidence_loss(
    logits: Tensor,
    predicted_coordinates: Tensor,
    target_coordinates: Tensor,
    resolved_mask: Tensor,
    atom_mask: Tensor,
    representative_atom_index: Tensor,
    token_mask: Tensor,
    *,
    polymer_token_mask: Tensor | None = None,
    nucleotide_token_mask: Tensor | None = None,
    token_level: bool = False,
    nucleic_acid_cutoff: float = 30.0,
    other_cutoff: float = 15.0,
    backend: str = "auto",
) -> Tensor:
    r"""
    Return per-sample categorical pLDDT cross-entropy with shape ``(B, S)``.

    Target lDDT scores are computed under ``torch.no_grad()`` against resolved polymer
    representative atoms using 15 Å / 30 Å (nucleotide) cutoffs. Empty scopes report ``NaN``.
    """
    num_bins = int(logits.shape[-1])
    batch_size = logits.shape[0]
    items_out: list[Tensor] = []
    for idx in range(batch_size):
        item_logits = logits[idx]
        with torch.no_grad():
            labels, mask = _single_plddt_bins(
                predicted_coordinates[idx].detach(),
                target_coordinates[idx].detach(),
                resolved_mask[idx],
                atom_mask[idx],
                representative_atom_index[idx],
                token_mask[idx],
                None if polymer_token_mask is None else polymer_token_mask[idx],
                None if nucleotide_token_mask is None else nucleotide_token_mask[idx],
                token_level,
                num_bins,
                nucleic_acid_cutoff,
                other_cutoff,
            )
        err = cross_entropy(item_logits.masked_fill(~mask.unsqueeze(-1), 0), labels, backend=backend)
        items_out.append(_masked_weighted_mean(err, mask, spatial_dims=(-1,)))
    return torch.stack(items_out, dim=0)


def _single_pde_bins(
    pred_coords: Tensor,
    true_coords: Tensor,
    resolved: Tensor,
    atom_mask: Tensor,
    rep_atom_index: Tensor,
    token_mask: Tensor,
    num_bins: int,
    max_distance: float,
    exclude_diagonal: bool,
) -> tuple[Tensor, Tensor]:
    r"""Build detached ``(S, N, N)`` PDE target bins and valid pair mask for one structure."""
    num_samples, num_atoms, _ = pred_coords.shape
    scored = resolved.bool() & atom_mask.bool()
    if scored.ndim == 1:
        scored = scored.unsqueeze(0).expand(num_samples, num_atoms)
    true_base = true_coords[0] if true_coords.ndim == 3 and true_coords.shape[0] == 1 else true_coords
    if true_base.ndim == 2:
        true_base = true_base.unsqueeze(0).expand(num_samples, num_atoms, 3)

    labels_list: list[Tensor] = []
    masks_list: list[Tensor] = []
    for s in range(num_samples):
        s_scored = scored[s]
        s_pred = torch.where(s_scored.unsqueeze(-1), pred_coords[s], torch.zeros_like(pred_coords[s]))
        s_true = torch.where(s_scored.unsqueeze(-1), true_base[s], torch.zeros_like(true_base[s]))
        t_rep, rep_mask = _gather_points_single(s_true, s_scored, rep_atom_index, token_mask.bool())
        p_rep, _ = _gather_points_single(s_pred, s_scored, rep_atom_index, token_mask.bool())
        err = (torch.cdist(t_rep, t_rep) - torch.cdist(p_rep, p_rep)).abs()
        bins = torch.floor(err * (num_bins / max_distance)).long().clamp(0, num_bins - 1)
        pair_mask = rep_mask[:, None] & rep_mask[None, :]
        if exclude_diagonal:
            pair_mask = pair_mask & ~torch.eye(rep_mask.shape[0], dtype=torch.bool, device=pair_mask.device)
        labels_list.append(bins)
        masks_list.append(pair_mask)
    return torch.stack(labels_list, dim=0), torch.stack(masks_list, dim=0)


def pde_confidence_loss(
    logits: Tensor,
    predicted_coordinates: Tensor,
    target_coordinates: Tensor,
    resolved_mask: Tensor,
    atom_mask: Tensor,
    representative_atom_index: Tensor,
    token_mask: Tensor,
    *,
    max_distance: float = 32.0,
    exclude_diagonal: bool = False,
    backend: str = "auto",
) -> Tensor:
    r"""
    Return per-sample categorical PDE cross-entropy with shape ``(B, S)``.

    Target errors are computed under ``torch.no_grad()`` over representative token atoms.
    """
    num_bins = int(logits.shape[-1])
    batch_size = logits.shape[0]
    items_out: list[Tensor] = []
    for idx in range(batch_size):
        item_logits = logits[idx]
        with torch.no_grad():
            labels, mask = _single_pde_bins(
                predicted_coordinates[idx].detach(),
                target_coordinates[idx].detach(),
                resolved_mask[idx],
                atom_mask[idx],
                representative_atom_index[idx],
                token_mask[idx],
                num_bins,
                max_distance,
                exclude_diagonal,
            )
        err = cross_entropy(item_logits.masked_fill(~mask.unsqueeze(-1), 0), labels, backend=backend)
        items_out.append(_masked_weighted_mean(err, mask, spatial_dims=(-2, -1)))
    return torch.stack(items_out, dim=0)


def _express_in_frames(
    a: Tensor,
    b: Tensor,
    c: Tensor,
    *,
    eps: float,
) -> Tensor:
    r"""Express each token center ``b_j`` in every token frame ``(a_i, b_i, c_i)`` (AF3 Alg. 29)."""
    w1 = a - b
    w2 = c - b
    w1 = w1 / torch.sqrt(w1.square().sum(dim=-1, keepdim=True) + eps)
    w2 = w2 / torch.sqrt(w2.square().sum(dim=-1, keepdim=True) + eps)
    e1 = w1 + w2
    e2 = w2 - w1
    e1 = e1 / torch.sqrt(e1.square().sum(dim=-1, keepdim=True) + eps)
    e2 = e2 / torch.sqrt(e2.square().sum(dim=-1, keepdim=True) + eps)
    e3 = torch.linalg.cross(e1, e2, dim=-1)
    d = b.unsqueeze(0) - b.unsqueeze(1)
    return torch.stack(
        (
            (e1.unsqueeze(1) * d).sum(dim=-1),
            (e2.unsqueeze(1) * d).sum(dim=-1),
            (e3.unsqueeze(1) * d).sum(dim=-1),
        ),
        dim=-1,
    )


def _single_pae_bins(
    pred_coords: Tensor,
    true_coords: Tensor,
    resolved: Tensor,
    atom_mask: Tensor,
    frame_atom_index: Tensor,
    frame_mask: Tensor,
    token_mask: Tensor,
    num_bins: int,
    max_distance: float,
    eps: float,
) -> tuple[Tensor, Tensor]:
    r"""Build detached ``(S, N, N)`` PAE target bins and valid pair mask for one structure."""
    num_samples, num_atoms, _ = pred_coords.shape
    scored = resolved.bool() & atom_mask.bool()
    if scored.ndim == 1:
        scored = scored.unsqueeze(0).expand(num_samples, num_atoms)
    true_base = true_coords[0] if true_coords.ndim == 3 and true_coords.shape[0] == 1 else true_coords
    if true_base.ndim == 2:
        true_base = true_base.unsqueeze(0).expand(num_samples, num_atoms, 3)

    f_idx = frame_atom_index.long()
    valid_token = token_mask.bool()
    valid_frame_base = frame_mask.bool() & valid_token

    labels_list: list[Tensor] = []
    masks_list: list[Tensor] = []
    for s in range(num_samples):
        s_scored = scored[s]
        s_pred = torch.where(s_scored.unsqueeze(-1), pred_coords[s], torch.zeros_like(pred_coords[s]))
        s_true = torch.where(s_scored.unsqueeze(-1), true_base[s], torch.zeros_like(true_base[s]))
        with torch.autocast(device_type=s_pred.device.type, enabled=False):
            s_pred_f = s_pred.to(torch.promote_types(s_pred.dtype, torch.float32))
            s_true_f = s_true.to(torch.promote_types(s_true.dtype, torch.float32))
            t_pts, t_obs = _gather_points_single(s_true_f, s_scored, f_idx, valid_token.unsqueeze(-1).expand_as(f_idx))
            p_pts, _ = _gather_points_single(s_pred_f, s_scored, f_idx, valid_token.unsqueeze(-1).expand_as(f_idx))
            t_frame_valid = valid_frame_base & t_obs.all(dim=-1)
            t_center_valid = valid_token & t_obs[:, 1]
            t_in_frame = _express_in_frames(t_pts[:, 0], t_pts[:, 1], t_pts[:, 2], eps=eps)
            p_in_frame = _express_in_frames(p_pts[:, 0], p_pts[:, 1], p_pts[:, 2], eps=eps)
            pae = torch.sqrt((p_in_frame - t_in_frame).square().sum(dim=-1) + eps)
        bins = torch.floor(pae * (num_bins / max_distance)).long().clamp(0, num_bins - 1)
        pair_mask = t_frame_valid[:, None] & t_center_valid[None, :]
        labels_list.append(bins)
        masks_list.append(pair_mask)
    return torch.stack(labels_list, dim=0), torch.stack(masks_list, dim=0)


def pae_confidence_loss(
    logits: Tensor,
    predicted_coordinates: Tensor,
    target_coordinates: Tensor,
    resolved_mask: Tensor,
    atom_mask: Tensor,
    frame_atom_index: Tensor,
    frame_mask: Tensor,
    token_mask: Tensor,
    *,
    max_distance: float = 32.0,
    eps: float = 1e-8,
    backend: str = "auto",
) -> Tensor:
    r"""
    Return per-sample categorical PAE cross-entropy with shape ``(B, S)``.

    Implements AlphaFold 3 Algorithms 29 and 30 under ``torch.no_grad()`` for target bins.
    """
    num_bins = int(logits.shape[-1])
    batch_size = logits.shape[0]
    items_out: list[Tensor] = []
    for idx in range(batch_size):
        item_logits = logits[idx]
        with torch.no_grad():
            labels, mask = _single_pae_bins(
                predicted_coordinates[idx].detach(),
                target_coordinates[idx].detach(),
                resolved_mask[idx],
                atom_mask[idx],
                frame_atom_index[idx],
                frame_mask[idx],
                token_mask[idx],
                num_bins,
                max_distance,
                eps,
            )
        err = cross_entropy(item_logits.masked_fill(~mask.unsqueeze(-1), 0), labels, backend=backend)
        items_out.append(_masked_weighted_mean(err, mask, spatial_dims=(-2, -1)))
    return torch.stack(items_out, dim=0)
