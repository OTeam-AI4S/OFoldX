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

r"""Paper-based training operations for RFdiffusion.

Upstream ``RosettaCommons/RFdiffusion`` did not release training scripts; this
training specification wires the Watson et al. (2023) objective implemented in
:mod:`ofoldx.models.rfdiffusion.objective`.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast

from torch import Tensor

from ..training import TrainingSpec, collate
from .model import RfDiffusionInput, RfDiffusionOutput, RfDiffusionStructureTarget
from .objective import RfDiffusionLoss


def collate_rfdiffusion(batch: list[Any]) -> dict[str, Any]:
    r"""Collate processed ``(features, target)`` RFdiffusion training examples."""
    features, target = collate(batch)
    if target is None:
        raise ValueError("RFdiffusion training requires an RfDiffusionStructureTarget")
    pair = {"input": features, "target": target}
    return {"input": pair, "target": pair, "loss_normalizer": len(batch)}


def rfdiffusion_criterion(model: Any, processor: Any) -> Callable[[Any, Any], Tensor]:
    r"""Build the paper-based RFdiffusion training criterion."""
    del processor
    loss_fn = RfDiffusionLoss(backend=getattr(model, "backend", "auto"))

    def criterion(output: RfDiffusionOutput, target: Any) -> Tensor:
        if not isinstance(target, dict) or "input" not in target or "target" not in target:
            raise ValueError("RFdiffusion training target must contain input and target structure")
        return loss_fn(
            output,
            cast(RfDiffusionInput, target["input"]),
            cast(RfDiffusionStructureTarget, target["target"]),
        )

    return criterion


TRAINING = TrainingSpec(
    collate_rfdiffusion,
    rfdiffusion_criterion,
    find_unused_parameters=True,
)
