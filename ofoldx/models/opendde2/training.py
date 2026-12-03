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

r"""Training operations for OpenDDE v2."""

from __future__ import annotations

from typing import Any

from ...modules.diffusion.loss import resolved_atom_mask
from ...training import TrainingSpec, _resolved_structure_count, collate, denoising_criterion


def collate_opendde2(batch: list[Any]) -> dict[str, Any]:
    r"""Form one OpenDDE v2 coordinate-denoising training batch."""
    input, target = collate(batch)
    resolved = resolved_atom_mask(target.coordinate_mask, input.residue.atom_mask, input.residue.atom_index)
    return {
        "input": {"input": input, "target": target},
        "target": resolved,
        "loss_normalizer": _resolved_structure_count(resolved),
    }


TRAINING = TrainingSpec(
    collate_opendde2,
    denoising_criterion,
    find_unused_parameters=True,
    forward={"compute_auxiliary_heads": False},
)
