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

r"""Training operations for odesign."""

from __future__ import annotations

from typing import Any

from ..training import TrainingSpec, collate
from .objective import ODesignLoss


def collate_odesign(batch: list[Any]) -> dict[str, Any]:
    r"""Collate ODesign inputs and targets and verify that at least one generated atom is scored."""
    input, target = collate(batch)
    scored = target.coordinate_mask.bool() & input.atom_mask.bool() & ~input.fixed_coordinate_mask.bool()
    if not bool(scored.any()):
        raise ValueError("the batch has no resolved generated atom to score")
    pair = {"input": input, "target": target}
    return {"input": pair, "target": pair, "loss_normalizer": len(batch)}


def criterion(model, processor):
    r"""Build the ODesign loss criterion from the model configuration and backend."""
    loss = ODesignLoss(
        sigma_data=float(model.config.denoiser.sigma_data),
        num_distogram_bins=int(model.config.pairwise.num_distogram_bins),
        backend=model.backend,
    )
    return lambda output, target: loss(output, target["input"], target["target"])


TRAINING = TrainingSpec(collate_odesign, criterion)
