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

r"""Training operations for ofold."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from torch import Tensor

from ...functions.diffusion.loss import resolved_atom_mask
from ...modules.moe import update_moe_after_optimizer_step
from ..base import Model, Processor
from ..training import TrainingSpec, collate, resolved_structure_count
from .objective import OFoldLoss


def after_optimizer_step(model: Model, success: bool) -> None:
    r"""Update expert routing after an optimizer step."""
    update_moe_after_optimizer_step(model, success)


def ofold_batch(batch: list[Any]) -> dict[str, Any]:
    r"""Form one OFold composite training batch."""
    input, target = collate(batch)
    resolved = resolved_atom_mask(target.coordinate_mask, input.atom_mask, input.atom_index)
    return {
        "input": {"input": input, "target": target},
        "target": {"input": input, "target": target},
        "loss_normalizer": resolved_structure_count(resolved),
    }


def ofold_criterion(model: Model, processor: Processor) -> Callable[[Any, Any], Tensor]:
    r"""Build the composite OFold training objective."""
    del processor
    loss_fn = OFoldLoss(
        sigma_data=float(model.config.denoiser.sigma_data),
        backend=model.backend,
    )

    def criterion(prediction: Any, batch_target: Mapping[str, Any]) -> Tensor:
        return loss_fn(prediction, batch_target["input"], batch_target["target"])

    return criterion


TRAINING = TrainingSpec(
    ofold_batch,
    ofold_criterion,
    find_unused_parameters=True,
    after_optimizer_step=after_optimizer_step,
)
