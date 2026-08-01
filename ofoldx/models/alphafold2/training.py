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

from ...training import TrainingSpec, collate
from .objective import AlphaFold2MaskedMsaLoss


def collate_alphafold2(batch: list[Any]) -> dict[str, Any]:
    r"""
    Collate processed AlphaFold 2 training examples into one model batch.

    Args:
        batch: Sequence of prepared training examples without external supervision targets.

    Returns:
        Collated training dictionary with ``input``, ``target=None``, and ``loss_normalizer``.

    Raises:
        ValueError: If an external ``target`` is supplied rather than constructed from the input alignment.
    """
    features, target = collate(batch)
    if target is not None:
        raise ValueError("masked-MSA supervision is constructed by the model from its input alignment")
    return {"input": features, "target": None, "loss_normalizer": len(batch)}


def criterion(model, processor):
    r"""
    Build the masked-MSA training loss module matching ``model.backend``.

    Args:
        model: Target AlphaFold 2 model being trained.
        processor: Paired processor (unused).

    Returns:
        An [`AlphaFold2MaskedMsaLoss`][] configured with ``model.backend``.
    """
    return AlphaFold2MaskedMsaLoss(backend=model.backend)


TRAINING = TrainingSpec(collate_alphafold2, criterion, target_source="objective", find_unused_parameters=True)
