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

r"""Training operations for rhofold."""

from __future__ import annotations

from typing import Any

from ..training import TrainingSpec, collate
from .objective import RhoFoldLoss


def collate_rhofold(batch: list[Any]) -> dict[str, Any]:
    r"""Collate processed RhoFold+ inputs and RNA structure targets into one model batch."""
    features, target = collate(batch)
    if target is None:
        raise ValueError("RhoFold+ training requires prepared RhoFoldStructureTarget supervision")
    return {"input": features, "target": target, "loss_normalizer": len(batch)}


def criterion(model, processor):
    r"""Build the RhoFold+ training loss matching ``model.config`` and ``model.backend``."""
    del processor
    recycling = model.config.recycling_embedder
    return RhoFoldLoss(
        min_bin=float(recycling.min_bin),
        max_bin=float(recycling.max_bin),
        backend=model.backend,
    )


TRAINING = TrainingSpec(collate_rhofold, criterion, target_source="structure")
