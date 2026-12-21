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

r"""Paper-based training operations for RFdiffusion All-Atom.

Upstream ``RosettaCommons/RFdiffusion`` did not release training scripts for
RFdiffusionAA; this training specification wires the Krishna et al. (2024)
objective implemented in :mod:`ofoldx.models.rfdiffusionaa.objective`.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast

from torch import Tensor

from ..training import TrainingSpec, collate
from .model import RfDiffusionAAInput, RfDiffusionAAOutput, RfDiffusionAAStructureTarget
from .objective import RfDiffusionAALoss


def collate_rfdiffusionaa(batch: list[Any]) -> dict[str, Any]:
    r"""Collate processed ``(features, target)`` RFdiffusionAA training examples."""
    features, target = collate(batch)
    if target is None:
        raise ValueError("RFdiffusionAA training requires an RfDiffusionAAStructureTarget")
    pair = {"input": features, "target": target}
    return {"input": pair, "target": pair, "loss_normalizer": len(batch)}


def rfdiffusionaa_criterion(model: Any, processor: Any) -> Callable[[Any, Any], Tensor]:
    r"""Build the paper-based RFdiffusionAA training criterion."""
    del processor
    loss_fn = RfDiffusionAALoss(backend=getattr(model, "backend", "auto"))

    def criterion(output: RfDiffusionAAOutput, target: Any) -> Tensor:
        if not isinstance(target, dict) or "input" not in target or "target" not in target:
            raise ValueError("RFdiffusionAA training target must contain input and target structure")
        return loss_fn(
            output,
            cast(RfDiffusionAAInput, target["input"]),
            cast(RfDiffusionAAStructureTarget, target["target"]),
        )

    return criterion


TRAINING = TrainingSpec(
    collate_rfdiffusionaa,
    rfdiffusionaa_criterion,
    find_unused_parameters=True,
)
