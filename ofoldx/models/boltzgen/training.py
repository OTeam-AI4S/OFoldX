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

from typing import Any

import torch

from ...functions.diffusion.loss import resolved_atom_mask
from ..training import TrainingSpec, collate, denoising_criterion, resolved_structure_count
from .objective import BoltzGenLoss, boltzgen_inverse_folding_design_mask, boltzgen_teacher_input


def collate_boltzgen_denoising(batch: list[Any]) -> dict[str, Any]:
    r"""
    Collate BoltzGen coordinate-denoising training examples.

    Args:
        batch: Sequence of prepared BoltzGen training examples.

    Returns:
        Collated training dictionary with ``input``, resolved-atom ``target``, and ``loss_normalizer``.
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
        "target": resolved,
        "loss_normalizer": num_structures,
    }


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


TRAINING = TrainingSpec(collate_boltzgen_denoising, denoising_criterion, find_unused_parameters=True)
INVERSE_FOLDING_TRAINING = TrainingSpec(
    collate_boltzgen_inverse_folding, inverse_folding_criterion, teacher_input=boltzgen_teacher_input
)
