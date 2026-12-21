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
from typing import Any, cast

from torch import Tensor

from ..training import TrainingSpec, collate
from .model import RosettaFoldAAInput, RosettaFoldAAOutput, RosettaFoldAAStructureTarget
from .objective import RosettaFoldAALoss


def collate_rosettafoldaa(batch: list[Any]) -> dict[str, Any]:
    r"""Collate ``(features, target)`` RoseTTAFold All-Atom training examples."""
    features, target = collate(batch)
    if target is None:
        raise ValueError("RoseTTAFold All-Atom training requires a RosettaFoldAAStructureTarget")
    pair = {"input": features, "target": target}
    return {"input": features, "target": pair, "loss_normalizer": len(batch)}


def rosettafoldaa_criterion(model: Any, processor: Any) -> Callable[[Any, Any], Tensor]:
    r"""Build the RoseTTAFold All-Atom multitask training criterion."""
    del processor
    loss_fn = RosettaFoldAALoss(backend=getattr(model, "backend", "auto"))
    trunk = getattr(model, "trunk", None)
    converter = getattr(trunk, "coordinate_converter", None)
    all_atom_mask = getattr(trunk, "all_atom_mask", None)
    lj_parameters = getattr(trunk, "lennard_jones_parameters", None)
    lj_correction_parameters = getattr(trunk, "lennard_jones_correction_parameters", None)
    num_bonds = getattr(trunk, "num_bonds", None)

    def criterion(output: RosettaFoldAAOutput, target: Any) -> Tensor:
        if not isinstance(target, dict) or "input" not in target or "target" not in target:
            raise ValueError("RoseTTAFold All-Atom training target must contain input and target structure")
        return loss_fn(
            output,
            cast(RosettaFoldAAInput, target["input"]),
            cast(RosettaFoldAAStructureTarget, target["target"]),
            coordinate_converter=converter,
            all_atom_mask=all_atom_mask,
            lj_parameters=lj_parameters,
            lj_correction_parameters=lj_correction_parameters,
            num_bonds=num_bonds,
        )

    return criterion


TRAINING = TrainingSpec(
    collate_rosettafoldaa,
    rosettafoldaa_criterion,
    find_unused_parameters=True,
)
