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

r"""Training operations for OpenDDE v1."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from torch import Tensor

from ...functions.diffusion.loss import resolved_atom_mask
from ..base import Model, Processor
from ..training import TrainingSpec, collate, resolved_structure_count
from .objective import OpenDDE1Loss


def collate_opendde1(batch: list[Any]) -> dict[str, Any]:
    r"""Form one OpenDDE v1 composite training batch."""
    input, target = collate(batch)
    resolved = resolved_atom_mask(target.coordinate_mask, input.residue.atom_mask, input.residue.atom_index)
    return {
        "input": {"input": input, "target": target},
        "target": {"input": input, "target": target},
        "loss_normalizer": resolved_structure_count(resolved),
    }


def opendde1_criterion(model: Model, processor: Processor) -> Callable[[Any, Any], Tensor]:
    r"""Build the composite OpenDDE v1 training objective."""
    del processor
    loss_fn = OpenDDE1Loss(
        sigma_data=float(model.config.denoiser.sigma_data),
        backend=model.backend,
    )

    def criterion(prediction: Any, batch_target: Mapping[str, Any]) -> Tensor:
        return loss_fn(prediction, batch_target["input"], batch_target["target"])

    return criterion


TRAINING = TrainingSpec(
    collate_opendde1,
    opendde1_criterion,
    find_unused_parameters=True,
)
