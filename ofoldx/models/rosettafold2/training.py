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

r"""Training operations for RoseTTAFold2."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast

from torch import Tensor

from ..training import TrainingSpec, collate
from .model import RosettaFold2Input, RosettaFold2Output, RosettaFold2StructureTarget
from .objective import RosettaFold2Loss


def collate_rosettafold2(batch: list[Any]) -> dict[str, Any]:
    r"""Collate processed ``(features, target)`` RoseTTAFold2 examples."""
    features, target = collate(batch)
    if target is None:
        raise ValueError("RoseTTAFold2 training requires a RosettaFold2StructureTarget")
    pair = {"input": features, "target": target}
    return {"input": features, "target": pair, "loss_normalizer": len(batch)}


def rosettafold2_criterion(model: Any, processor: Any) -> Callable[[Any, Any], Tensor]:
    r"""Build the nine-term RoseTTAFold2 multitask training criterion."""
    del processor
    loss_fn = RosettaFold2Loss(backend=getattr(model, "backend", "auto"))
    converter = getattr(model, "coordinate_converter", None)

    def criterion(output: RosettaFold2Output, target: Any) -> Tensor:
        if not isinstance(target, dict) or "input" not in target or "target" not in target:
            raise ValueError("RoseTTAFold2 training target must contain input and target structure")
        return loss_fn(
            output,
            cast(RosettaFold2Input, target["input"]),
            cast(RosettaFold2StructureTarget, target["target"]),
            coordinate_converter=converter,
        )

    return criterion


TRAINING = TrainingSpec(
    collate_rosettafold2,
    rosettafold2_criterion,
    find_unused_parameters=True,
)
