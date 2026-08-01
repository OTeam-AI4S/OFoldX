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

r"""Training operations for Boltz-1."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from torch import Tensor

from ...functions.diffusion.loss import resolved_atom_mask
from ..training import TrainingSpec, collate, resolved_structure_count
from .objective import Boltz1Loss


def collate_boltz1(batch: list[Any]) -> dict[str, Any]:
    r"""Collate Boltz-1 structure-prediction training examples."""
    input, target = collate(batch)
    resolved = resolved_atom_mask(target.coordinate_mask, input.atom_mask, input.atom_index)
    return {
        "input": {"input": input, "target": target},
        "target": {"input": input, "target": target, "resolved": resolved},
        "loss_normalizer": resolved_structure_count(resolved),
    }


def boltz1_criterion(model: Any, processor: Any) -> Callable[[Any, Any], Tensor]:
    r"""Build the composite Boltz-1 training criterion."""
    loss = Boltz1Loss(
        sigma_data=float(model.config.denoiser.sigma_data),
        backend=model.backend,
    )

    def criterion(prediction: Any, target: dict[str, Any]) -> Tensor:
        return loss(prediction, target["input"], target["target"], resolved=target["resolved"])

    return criterion


TRAINING = TrainingSpec(collate_boltz1, boltz1_criterion, find_unused_parameters=True)
