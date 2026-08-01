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

r"""Training operations for MPNN Packer."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from torch import Tensor

from ..training import TrainingSpec, collate
from .objective import MpnnPackerLoss


def collate_mpnn_packer(batch: list[Any]) -> dict[str, Any]:
    r"""Collate MPNN Packer side-chain packing training examples."""
    input, target = collate(batch)
    num_residues = int((input.pack_mask.bool() & input.residue_mask.bool()).sum())
    if not num_residues:
        raise ValueError("the batch has no valid packed residue to score")
    return {
        "input": {
            "input": input,
            "atom14_coordinates": target.atom14_coordinates,
            "atom14_mask": target.atom14_mask,
        },
        "target": {"input": input, "target": target},
        "loss_normalizer": num_residues,
    }


def mpnn_packer_criterion(model: Any, processor: Any) -> Callable[[Any, Any], Tensor]:
    r"""Build the von Mises mixture chi-angle NLL criterion for MPNN Packer."""
    loss = MpnnPackerLoss(backend=model.backend).to(device=next(model.parameters()).device)

    def criterion(prediction: Any, target: dict[str, Any]) -> Tensor:
        return loss(prediction, target["input"], target["target"])

    return criterion


TRAINING = TrainingSpec(collate_mpnn_packer, mpnn_packer_criterion)
