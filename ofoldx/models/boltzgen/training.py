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

r"""Training operations for boltzgen."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from danling.tensors import NestedTensor
from torch import Tensor

from ...functions.atom.coordinates import gather_observed_coordinates
from ...functions.diffusion.loss import resolved_atom_mask
from ..training import TrainingSpec, collate, resolved_structure_count
from .objective import (
    BoltzGenLoss,
    b_factor_loss,
    boltzgen_inverse_folding_design_mask,
    boltzgen_teacher_input,
    diffusion_loss,
    distogram_loss,
    residue_type_loss,
)

#: Default upstream BoltzGen composite loss weights (``boltzgen.yaml`` / ``boltzgen_small.yaml``).
_DIFFUSION_WEIGHT = 4.0
_DISTOGRAM_WEIGHT = 3e-2
_BFACTOR_WEIGHT = 1e-3
_RESIDUE_TYPE_WEIGHT = 3e-2


def _mean_finite(values: Tensor) -> Tensor:
    r"""Average finite elements; return a zero-grad zero when all scopes are empty."""
    finite = torch.isfinite(values)
    count = finite.sum()
    if count == 0:
        return values.new_zeros(()) * 0.0
    return values.masked_fill(~finite, 0.0).sum() / count


def _gather_token_centers_single(
    coords: Tensor,
    coord_mask: Tensor,
    coord_atom_index: Tensor,
    atom_mask: Tensor,
    token_center_atom_index: Tensor,
    token_mask: Tensor,
) -> tuple[Tensor, Tensor]:
    r"""Gather ``(K, N, 3)`` representative token coordinates and ``(N,)`` validity mask for one structure."""
    conformers = coords.shape[0]
    model_index = coord_atom_index.unsqueeze(0).expand(conformers, -1)
    model_mask = atom_mask.bool().unsqueeze(0).expand_as(model_index)
    atom_coords, atom_resolved = gather_observed_coordinates(
        coords,
        coord_mask.bool().unsqueeze(0).expand(coords.shape[:-1]),
        model_index,
        model_mask,
    )
    center_index = token_center_atom_index.long()
    center_idx_k = center_index.unsqueeze(0).expand(conformers, -1)
    tok_mask_k = token_mask.bool().unsqueeze(0).expand(conformers, -1)
    center_coords, center_valid = gather_observed_coordinates(atom_coords, atom_resolved, center_idx_k, tok_mask_k)
    return center_coords, center_valid.all(dim=0)


def _gather_token_centers(input: Any, target: Any) -> tuple[Tensor, Tensor]:
    r"""Gather token-center coordinates ``(B, K, N, 3)`` and mask ``(B, N)`` for distogram supervision."""
    nested = (
        isinstance(target.coordinates, NestedTensor)
        or isinstance(input.token_center_atom_index, NestedTensor)
        or isinstance(input.atom_mask, NestedTensor)
    )
    if nested:
        coords_list: list[Tensor] = []
        masks_list: list[Tensor] = []
        for idx in range(target.coordinates.shape[0]):
            c_i, m_i = _gather_token_centers_single(
                target.coordinates[idx],
                target.coordinate_mask[idx],
                target.coordinate_atom_index[idx],
                input.atom_mask[idx],
                input.token_center_atom_index[idx],
                input.token_mask[idx],
            )
            coords_list.append(c_i)
            masks_list.append(m_i)
        return (
            NestedTensor(coords_list, ragged_dims=(0, 1), batch_first=True, padding_value=0.0, mask_value=False),
            NestedTensor(masks_list, ragged_dims=(0,), batch_first=True, padding_value=0.0, mask_value=False),
        )
    batch_size, conformers = target.coordinates.shape[:2]
    model_index = target.coordinate_atom_index[:, None, :].expand(-1, conformers, -1)
    model_mask = input.atom_mask.bool()[:, None, :].expand_as(model_index)
    atom_coords, atom_resolved = gather_observed_coordinates(
        target.coordinates,
        target.coordinate_mask.bool()[:, None, :].expand(target.coordinates.shape[:-1]),
        model_index,
        model_mask,
    )
    center_index = input.token_center_atom_index[:, None, :].expand(-1, conformers, -1)
    tok_mask = input.token_mask.bool()[:, None, :].expand(-1, conformers, -1)
    center_coords, center_valid = gather_observed_coordinates(atom_coords, atom_resolved, center_index, tok_mask)
    return center_coords, center_valid.all(dim=1)


def _boltzgen_structure_loss(
    prediction: Any,
    input: Any,
    target: Any,
    *,
    sigma_data: float,
    diffusion_weight: float,
    distogram_weight: float,
    bfactor_weight: float,
    residue_type_weight: float,
    backend: str,
) -> Tensor:
    diff = diffusion_loss(
        prediction,
        input,
        target,
        sigma_data=sigma_data,
        backend=backend,
    )
    total = diffusion_weight * _mean_finite(diff.loss)
    if distogram_weight != 0.0:
        center_coords, center_mask = _gather_token_centers(input, target)
        disto = distogram_loss(prediction.distogram_logits, center_coords, center_mask)
        total = total + distogram_weight * _mean_finite(disto)
    if bfactor_weight != 0.0 and getattr(prediction, "b_factor_logits", None) is not None:
        bf = b_factor_loss(
            prediction.b_factor_logits,
            target.b_factor,
            target.b_factor_mask,
            input.token_mask,
        )
        total = total + bfactor_weight * _mean_finite(bf)
    if residue_type_weight != 0.0 and getattr(prediction, "residue_type_logits", None) is not None:
        res_mask = input.token_mask.bool()
        res_loss = residue_type_loss(prediction.residue_type_logits, target.residue_type, res_mask)
        total = total + residue_type_weight * _mean_finite(res_loss)
    return total


def collate_boltzgen_denoising(batch: list[Any]) -> dict[str, Any]:
    r"""
    Collate BoltzGen coordinate-denoising training examples.

    Args:
        batch: Sequence of prepared BoltzGen training examples.

    Returns:
        Collated training dictionary with ``input``, full target bundle, and ``loss_normalizer``.
    """
    input, target = collate(batch)
    resolved = resolved_atom_mask(
        target.coordinate_mask,
        input.atom_mask,
        target.coordinate_atom_index,
    )
    num_structures = resolved_structure_count(resolved)
    return {
        "input": {"input": input, "target": target},
        "target": {"input": input, "target": target, "resolved": resolved},
        "loss_normalizer": num_structures,
    }


def boltzgen_criterion(model: Any, processor: Any) -> Callable[[Any, Any], Tensor]:
    r"""Build BoltzGen's full upstream structure-training criterion."""
    sigma_data = float(model.config.denoiser.sigma_data)
    backend = model.backend

    def score(prediction: Any, target: Any) -> Tensor:
        if isinstance(target, dict):
            return _boltzgen_structure_loss(
                prediction,
                target["input"],
                target["target"],
                sigma_data=sigma_data,
                diffusion_weight=_DIFFUSION_WEIGHT,
                distogram_weight=_DISTOGRAM_WEIGHT,
                bfactor_weight=_BFACTOR_WEIGHT,
                residue_type_weight=0.0,
                backend=backend,
            )
        raise TypeError("BoltzGen structure criterion expects a collated dict target containing input and target")

    return score


def boltzgen_residue_type_criterion(model: Any, processor: Any) -> Callable[[Any, Any], Tensor]:
    r"""Build BoltzGen's joint structure and residue-type training criterion."""
    sigma_data = float(model.config.denoiser.sigma_data)
    backend = model.backend

    def score(prediction: Any, target: Any) -> Tensor:
        return _boltzgen_structure_loss(
            prediction,
            target["input"],
            target["target"],
            sigma_data=sigma_data,
            diffusion_weight=_DIFFUSION_WEIGHT,
            distogram_weight=_DISTOGRAM_WEIGHT,
            bfactor_weight=_BFACTOR_WEIGHT,
            residue_type_weight=_RESIDUE_TYPE_WEIGHT,
            backend=backend,
        )

    return score


def collate_boltzgen_inverse_folding(batch: list[Any]) -> dict[str, Any]:
    r"""
    Collate BoltzGen inverse-folding training examples.

    Args:
        batch: Sequence of prepared inverse-folding training examples.

    Returns:
        Collated training dictionary with ``input``, sequence ``target``, and designed-token ``loss_normalizer``.

    Raises:
        ValueError: If the batch has no known designed token to score.
    """
    features, target = collate(batch)
    mask = boltzgen_inverse_folding_design_mask(features) & target.mask
    count = int(mask.sum())
    if not count:
        raise ValueError("the batch has no known designed BoltzGen token to score")
    return {"input": features, "target": {"input": features, "target": target}, "loss_normalizer": count}


def inverse_folding_criterion(model, processor):
    r"""
    Build the residue-type cross-entropy criterion for BoltzGen inverse folding.

    Args:
        model: Target BoltzGen inverse-folding model being trained.
        processor: Paired processor (unused).

    Returns:
        A callable scoring predicted residue-type logits against the batch sequence target.
    """
    loss = BoltzGenLoss()

    def score(prediction, target):
        truth = target["target"]
        tokens = torch.where(truth.mask, truth.tokens, 0)
        residue_type = torch.nn.functional.one_hot(tokens, prediction.logits.shape[-1]).to(prediction.logits)
        return loss(prediction, target["input"], residue_type, target_mask=truth.mask)

    return score


TRAINING = TrainingSpec(collate_boltzgen_denoising, boltzgen_criterion, find_unused_parameters=True)
RESIDUE_TYPE_TRAINING = TrainingSpec(
    collate_boltzgen_denoising,
    boltzgen_residue_type_criterion,
    find_unused_parameters=True,
)
INVERSE_FOLDING_TRAINING = TrainingSpec(
    collate_boltzgen_inverse_folding, inverse_folding_criterion, teacher_input=boltzgen_teacher_input
)
