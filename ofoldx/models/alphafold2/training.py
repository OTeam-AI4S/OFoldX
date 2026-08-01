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

r"""Training operations for alphafold2."""

from __future__ import annotations

from typing import Any

from ..training import TrainingSpec, collate
from .objective import AlphaFold2Loss, AlphaFold2MaskedMsaLoss


def collate_alphafold2_masked_msa(batch: list[Any]) -> dict[str, Any]:
    r"""
    Collate processed AlphaFold 2 examples for masked-MSA-only training.

    Raises:
        ValueError: If an external ``target`` is supplied rather than constructed from the input alignment.
    """
    features, target = collate(batch)
    if target is not None:
        raise ValueError("masked-MSA supervision is constructed by the model from its input alignment")
    return {"input": features, "target": None, "loss_normalizer": len(batch)}


def masked_msa_criterion(model, processor):
    r"""Build the masked-MSA-only training loss module matching ``model.backend``."""
    del processor
    return AlphaFold2MaskedMsaLoss(backend=model.backend)


def collate_alphafold2(batch: list[Any]) -> dict[str, Any]:
    r"""Collate processed AlphaFold 2 inputs and structure targets into one model batch."""
    features, target = collate(batch)
    if target is None:
        raise ValueError("AlphaFold 2 structure training requires prepared AlphaFold2StructureTarget supervision")
    return {"input": features, "target": target, "loss_normalizer": len(batch)}


def criterion(model, processor):
    r"""Build the composite AlphaFold 2 structure training loss matching ``model.backend``."""
    del processor
    pae_cfg = getattr(getattr(model.config, "heads", None), "predicted_aligned_error", None)
    max_pae_bin = float(pae_cfg.max_error_bin) if pae_cfg is not None else 31.0
    return AlphaFold2Loss(max_pae_bin=max_pae_bin, backend=model.backend)


MASKED_MSA_TRAINING = TrainingSpec(
    collate_alphafold2_masked_msa,
    masked_msa_criterion,
    target_source="objective",
    find_unused_parameters=True,
)
TRAINING = TrainingSpec(
    collate_alphafold2,
    criterion,
    target_source="structure",
    find_unused_parameters=True,
)
