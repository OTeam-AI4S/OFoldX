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

r"""Training operations for bioemu2."""

from __future__ import annotations

from typing import Any

from danling.tensors import NestedTensor

from ..training import TrainingSpec, collate
from .objective import BioEmu2Loss


def collate_bioemu2(batch: list[Any]) -> dict[str, Any]:
    r"""Collate BioEmu2 inputs and targets and verify every system has a resolved atom."""
    input, target = collate(batch)
    if isinstance(input.atom_mask, NestedTensor):
        counts = [
            int((m_i.bool() & t_i.bool()).sum())
            for m_i, t_i in zip(input.atom_mask.unbind(0), target.coordinate_mask.unbind(0), strict=True)
        ]
        if any(count == 0 for count in counts):
            raise ValueError("every structure in the batch must have a resolved atom to score")
    else:
        resolved = input.atom_mask.bool() & target.coordinate_mask.bool()
        if bool((resolved.sum(dim=-1) == 0).any()):
            raise ValueError("every structure in the batch must have a resolved atom to score")
    pair = {"input": input, "target": target}
    return {"input": pair, "target": pair, "loss_normalizer": len(batch)}


def criterion(model: Any, processor: Any):
    r"""Build the BioEmu2 EDM denoising criterion from the model config and backend."""
    loss = BioEmu2Loss(
        sigma_data=float(model.config.edm_schedule.sigma_data),
        backend=model.backend,
    )
    return lambda output, target: loss(output, target["input"], target["target"])


TRAINING = TrainingSpec(collate_bioemu2, criterion, find_unused_parameters=True)
