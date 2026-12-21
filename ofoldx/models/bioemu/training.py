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

r"""Training operations for bioemu."""

from __future__ import annotations

from typing import Any

from danling.tensors import NestedTensor

from ..training import TrainingSpec, collate
from .objective import BioEmuLoss


def collate_bioemu(batch: list[Any]) -> dict[str, Any]:
    r"""Collate BioEmu inputs and frame targets and verify at least one residue is scored per system."""
    input, target = collate(batch)
    if isinstance(input.residue_mask, NestedTensor):
        counts = [
            int((m_i.bool() & t_i.bool()).sum())
            for m_i, t_i in zip(input.residue_mask.unbind(0), target.residue_mask.unbind(0), strict=True)
        ]
        if any(count == 0 for count in counts):
            raise ValueError("every structure in the batch must have an observed backbone frame to score")
    else:
        valid = input.residue_mask.bool() & target.residue_mask.bool()
        if bool((valid.sum(dim=-1) == 0).any()):
            raise ValueError("every structure in the batch must have an observed backbone frame to score")
    return {
        "input": {"input": input, "target": target},
        "target": target,
        "loss_normalizer": len(batch),
    }


def criterion(model: Any, processor: Any):
    r"""Build the BioEmu SE(3) denoising score-matching criterion."""
    loss = BioEmuLoss()
    return lambda output, target: loss(output)


TRAINING = TrainingSpec(collate_bioemu, criterion, find_unused_parameters=True)
