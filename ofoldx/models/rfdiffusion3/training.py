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

r"""Training operations for RFdiffusion3."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast

from torch import Tensor

from ..training import TrainingSpec, collate
from .model import RfDiffusion3Input, RfDiffusion3Output, RfDiffusion3StructureTarget
from .objective import RfDiffusion3Loss


def collate_rfdiffusion3(batch: list[Any]) -> dict[str, Any]:
    r"""Collate processed ``(features, target)`` RFdiffusion3 training examples."""
    features, target = collate(batch)
    if target is None:
        raise ValueError("RFdiffusion3 training requires an RfDiffusion3StructureTarget")
    pair = {"input": features, "target": target}
    return {"input": pair, "target": pair, "loss_normalizer": len(batch)}


def rfdiffusion3_criterion(model: Any, processor: Any) -> Callable[[Any, Any], Tensor]:
    r"""Build the RFdiffusion3 EDM diffusion and sequence training criterion."""
    del processor
    sigma_data = float(getattr(getattr(model, "diffusion_module", None), "sigma_data", 16.0))
    loss_fn = RfDiffusion3Loss(sigma_data=sigma_data, backend=getattr(model, "backend", "auto"))

    def criterion(output: RfDiffusion3Output, target: Any) -> Tensor:
        if not isinstance(target, dict) or "input" not in target or "target" not in target:
            raise ValueError("RFdiffusion3 training target must contain input and target structure")
        return loss_fn(
            output,
            cast(RfDiffusion3Input, target["input"]),
            cast(RfDiffusion3StructureTarget, target["target"]),
        )

    return criterion


TRAINING = TrainingSpec(
    collate_rfdiffusion3,
    rfdiffusion3_criterion,
    find_unused_parameters=True,
)
