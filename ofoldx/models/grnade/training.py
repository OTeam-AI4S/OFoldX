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

r"""Training operations for gRNAde."""

from __future__ import annotations

from typing import Any

import torch

from ...data.tokenization import STANDARD_RNA_TOKEN_IDS
from ...training import TrainingSpec, collate
from ..targets import sequence_teacher_input
from .objective import GrnadeLoss


def collate_grnade(batch: list[Any]) -> dict[str, Any]:
    r"""Collate packed gRNAde RNA training examples."""
    features, target = collate(batch, packed=True)
    classes = torch.tensor(STANDARD_RNA_TOKEN_IDS, device=target.tokens.device)
    known_design = features.design_mask.bool() & target.mask & torch.isin(target.tokens, classes)
    count = int(known_design.sum())
    if not count:
        raise ValueError("the batch has no canonical designed RNA residue to score")
    return {"input": features, "target": {"input": features, "target": target}, "loss_normalizer": count}


def criterion(model, processor):
    r"""Score the canonical designed RNA sequence predictions."""
    loss = GrnadeLoss(backend=model.backend)
    return lambda output, target: loss(output, target["target"], mask=target["input"].design_mask)


TRAINING = TrainingSpec(collate_grnade, criterion, teacher_input=sequence_teacher_input)
