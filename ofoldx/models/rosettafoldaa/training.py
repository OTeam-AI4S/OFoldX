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

r"""Training operations for RoseTTAFold All-Atom."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from danling.tensors import NestedTensor
from torch import Tensor

from ..training import TrainingSpec, collate


def collate_rosettafoldaa(batch: list[Any]) -> dict[str, Any]:
    r"""Collate ``(features, target)`` RoseTTAFold All-Atom training examples."""
    features, target = collate(batch)
    if target is None:
        raise ValueError("RoseTTAFold All-Atom training requires a RosettaFoldAAStructureTarget")
    mask = target.coordinate_mask.bool() & target.token_mask.bool().unsqueeze(-1)
    if isinstance(mask, NestedTensor):
        normalizer = int(mask.values().sum().item())
    else:
        normalizer = int(mask.sum().item())
    if normalizer == 0:
        normalizer = 1
    return {"input": features, "target": target, "loss_normalizer": normalizer}


def rosettafoldaa_criterion(model: Any, processor: Any) -> Callable[[Any, Any], Tensor]:
    r"""Build the masked all-atom coordinate loss for RoseTTAFold All-Atom."""
    del model, processor

    def loss(output: Any, target: Any) -> Tensor:
        coordinates = output.coordinates if hasattr(output, "coordinates") else output[0]
        truth = target.coordinates
        mask = target.coordinate_mask.bool() & target.token_mask.bool().unsqueeze(-1)
        if isinstance(coordinates, NestedTensor) and isinstance(truth, NestedTensor):
            predicted_values = coordinates.values()
            target_values = truth.values()
            mask_values = mask.values()
            difference = torch.where(
                mask_values[..., None],
                predicted_values - target_values,
                torch.zeros_like(predicted_values),
            )
            return difference.square().sum() / mask_values.sum().clamp_min(1) / 3.0
        difference = torch.where(mask[..., None], coordinates - truth, torch.zeros_like(coordinates))
        return difference.square().sum() / mask.sum().clamp_min(1) / 3.0

    return loss


TRAINING = TrainingSpec(
    collate_rosettafoldaa,
    rosettafoldaa_criterion,
    find_unused_parameters=True,
)
