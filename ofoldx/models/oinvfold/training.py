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

from danling.tensors import NestedTensor

from ..training import TrainingSpec, collate
from .model import OInvFoldLigandInput
from .objective import OInvFoldLoss


def collate_oinvfold(batch: list[Any]) -> dict[str, Any]:
    r"""Collate OInvFold polymer training examples."""
    features, target = collate(batch)
    design_mask = (
        features.design_mask.values() if isinstance(features.design_mask, NestedTensor) else features.design_mask
    )
    target_mask = target.mask.values() if isinstance(target.mask, NestedTensor) else target.mask
    count = int((design_mask.bool() & target_mask).sum())
    if not count:
        raise ValueError("the batch has no known designed polymer node to score")
    return {"input": features, "target": {"input": features, "target": target}, "loss_normalizer": count}


def collate_oinvfold_ligand(batch: list[Any]) -> dict[str, Any]:
    r"""Collate OInvFold ligand training examples."""
    if len(batch) == 1:
        features, target = batch[0]
    else:
        inputs = [item[0] for item in batch]
        targets = [item[1] for item in batch]
        graph = collate([item.graph for item in inputs])
        coordinates = collate([item.coordinates for item in inputs], ragged_dims=(0,), batched=False)
        slot_ids = tuple(slot_id for item in inputs for slot_id in item.slot_ids)
        biases = [item.slot_logit_bias for item in inputs]
        if any(bias is not None for bias in biases):
            if any(bias is None for bias in biases):
                raise ValueError("a batch must use consistent optional slot_logit_bias fields")
            slot_logit_bias = collate(biases, ragged_dims=(0,), batched=False)
        else:
            slot_logit_bias = None
        features = OInvFoldLigandInput(  # type: ignore[call-arg]
            graph=graph,
            context=None,
            slot_ids=slot_ids,
            coordinates=coordinates,
            slot_logit_bias=slot_logit_bias,
            batch_size=[],
        )
        target = collate(targets)
    target_mask = target.mask.values() if isinstance(target.mask, NestedTensor) else target.mask
    count = int(target_mask.sum())
    if not count:
        raise ValueError("the batch has no known ligand atom to score")
    return {"input": features, "target": {"input": features, "target": target}, "loss_normalizer": count}


def criterion(model, processor):
    r"""Score the designed polymer sequence predictions."""
    loss = OInvFoldLoss()
    return lambda output, target: loss(output, target["target"], mask=target["input"].design_mask)


def ligand_criterion(model, processor):
    r"""Score ligand atom-element predictions against known target classes."""
    loss = OInvFoldLoss()
    return lambda output, target: loss(output, target["target"])


TRAINING = TrainingSpec(collate_oinvfold, criterion)
LIGAND_TRAINING = TrainingSpec(collate_oinvfold_ligand, ligand_criterion)
