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

r"""Training operations for rosettafold3."""

from __future__ import annotations

from typing import Any

from ...functions.diffusion.loss import resolved_atom_mask
from ..training import TrainingSpec, collate, resolved_structure_count
from .objective import RosettaFold3Loss


def collate_rosettafold3(batch: list[Any]) -> dict[str, Any]:
    r"""Collate RoseTTAFold3 inputs and targets with full auxiliary supervision enabled."""
    input, target = collate(batch)
    resolved = resolved_atom_mask(target.coordinate_mask, input.atom_mask, input.atom_index)
    pair = {"input": input, "target": target}
    return {"input": pair, "target": pair, "loss_normalizer": resolved_structure_count(resolved)}


def criterion(model, processor):
    r"""Build the RoseTTAFold3 loss criterion from the model configuration and backend."""
    del processor
    loss = RosettaFold3Loss(
        sigma_data=float(model.config.denoiser.sigma_data),
        min_distogram_distance=float(model.config.distogram.first_break),
        max_distogram_distance=float(model.config.distogram.last_break),
        backend=model.backend,
    )
    return lambda output, target: loss(output, target["input"], target["target"])


TRAINING = TrainingSpec(collate_rosettafold3, criterion, find_unused_parameters=True)
