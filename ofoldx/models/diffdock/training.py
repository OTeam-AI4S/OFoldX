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

r"""Training operations for DiffDock-L."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from danling.tensors import NestedTensor
from torch import Tensor

from ..training import TrainingSpec, collate, resolved_atom_mask
from .score_norm import (
    lookup_so3_score_norm,
    lookup_torus_score_norm,
    so3_score_norm,
    torus_score_norm,
)


def _flat(value: Any) -> Tensor:
    if isinstance(value, NestedTensor):
        return value.values()
    return value.reshape(-1)


def _valid_targets(resolved: Any, device: torch.device, dtype: torch.dtype) -> Tensor:
    if isinstance(resolved, NestedTensor):
        flags = [bool(item.bool().any().item()) for item in resolved]
    else:
        flags = [bool(item) for item in resolved.bool().any(dim=-1).tolist()]
    if not flags or not all(flags):
        raise ValueError("every structure in the batch must have a resolved atom to score")
    return torch.ones(len(flags), device=device, dtype=dtype)


def diffdock_batch(batch: list[Any]) -> dict[str, Any]:
    r"""Prepare batch-first inputs and aligned ligand-atom targets for score matching."""
    input, target = collate(batch)
    resolved = resolved_atom_mask(target.coordinate_mask, input.ligand_atom_mask, input.ligand_atom_index)
    flags = (
        [bool(item.bool().any().item()) for item in resolved]
        if isinstance(resolved, NestedTensor)
        else [bool(item) for item in resolved.bool().any(dim=-1).tolist()]
    )
    if not flags or not all(flags):
        raise ValueError("every structure in the batch must have a resolved atom to score")
    return {
        "input": {"input": input, "target": target},
        "target": resolved,
        "loss_normalizer": len(batch),
    }


def diffdock_criterion(model: Any, processor: Any) -> Callable[[Any, Any], Tensor]:
    r"""Build the DiffDock denoising score-matching loss."""
    del processor
    score_module = getattr(model, "score_module", None)

    def criterion(prediction: Any, resolved: Any) -> Tensor:
        device = prediction.translation_scores.device
        dtype = prediction.translation_scores.dtype
        weights = _valid_targets(resolved, device=device, dtype=dtype)
        count = weights.sum().clamp_min(1.0)

        tr_sigma = prediction.translation_sigma.to(device=device, dtype=dtype).reshape(-1, 1)
        tr_losses = (
            (prediction.translation_scores - prediction.target_translation_scores).square() * tr_sigma.square()
        ).mean(dim=-1)
        tr_loss = (tr_losses * weights).sum() / count

        rot_sigma = prediction.rotation_sigma.to(device=device, dtype=dtype).reshape(-1)
        if score_module is not None and hasattr(score_module, "so3_score_norms"):
            rot_norm = lookup_so3_score_norm(rot_sigma, score_module.so3_score_norms)
        else:
            rot_norm = so3_score_norm(rot_sigma)
        rot_norm = rot_norm.to(device=device, dtype=dtype).reshape(-1, 1)
        rot_losses = (
            ((prediction.rotation_scores - prediction.target_rotation_scores) / rot_norm.clamp_min(1.0e-12))
            .square()
            .mean(dim=-1)
        )
        rot_loss = (rot_losses * weights).sum() / count

        torsion_prediction = _flat(prediction.torsion_scores)
        torsion_target = _flat(prediction.target_torsion_scores)
        torsion_sigma = _flat(prediction.torsion_sigma)
        if torsion_prediction.numel():
            if score_module is not None and hasattr(score_module, "torus_score_norms"):
                norms = lookup_torus_score_norm(torsion_sigma, score_module.torus_score_norms)
            else:
                norms = torus_score_norm(torsion_sigma)
            norms = norms.to(device=device, dtype=dtype).reshape(-1)
            tor_loss = ((torsion_prediction - torsion_target).square() / norms.clamp_min(1.0e-12)).mean()
        else:
            tor_loss = prediction.translation_scores.new_zeros(())
        return (tr_loss + rot_loss + tor_loss) / 3.0

    return criterion


TRAINING = TrainingSpec(
    diffdock_batch,
    diffdock_criterion,
    find_unused_parameters=True,
)
