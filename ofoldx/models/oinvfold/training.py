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

r"""Training operations for OInvFold."""

from __future__ import annotations

from typing import Any

from ...training import TrainingSpec, collate
from .objective import OInvFoldLoss


def collate_oinvfold(batch: list[Any]) -> dict[str, Any]:
    r"""Collate packed OInvFold polymer training examples."""
    features, target = collate(batch, packed=True)
    count = int((features.design_mask.bool() & target.mask).sum())
    if not count:
        raise ValueError("the batch has no known designed polymer node to score")
    return {"input": features, "target": {"input": features, "target": target}, "loss_normalizer": count}


def criterion(model, processor):
    r"""Score the designed polymer sequence predictions."""
    loss = OInvFoldLoss()
    return lambda output, target: loss(output, target["target"], mask=target["input"].design_mask)


TRAINING = TrainingSpec(collate_oinvfold, criterion)
