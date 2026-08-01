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

r"""Training operations for esmfold2."""

from __future__ import annotations

from typing import Any

from ..training import TrainingSpec, collate
from .objective import EsmFold2ExperimentalLoss, EsmFold2Loss


def collate_esmfold2(batch: list[Any]) -> dict[str, Any]:
    r"""Collate processed ESMFold2 inputs and structure targets into one model batch."""
    features, target = collate(batch)
    if target is None:
        raise ValueError("ESMFold2 training requires prepared EsmFold2StructureTarget supervision")
    return {"input": features, "target": target, "loss_normalizer": len(batch)}


def criterion(model, processor):
    r"""Build the ESMFold2 training loss matching ``model.config`` and ``model.backend``."""
    del processor
    sigma_data = float(model.config.diffusion_structure_head.denoiser.sigma_data)
    return EsmFold2Loss(sigma_data=sigma_data, backend=model.backend)


def experimental_criterion(model, processor):
    r"""Build the experimental ESMFold2 distogram loss matching ``model.config`` and ``model.backend``."""
    del processor
    conf = model.config.confidence
    return EsmFold2ExperimentalLoss(
        min_distogram_bin=float(conf.min_distance),
        max_distogram_bin=float(conf.max_distance),
        backend=model.backend,
    )


TRAINING = TrainingSpec(collate_esmfold2, criterion, target_source="structure", find_unused_parameters=True)
EXPERIMENTAL_TRAINING = TrainingSpec(
    collate_esmfold2,
    experimental_criterion,
    target_source="structure",
    find_unused_parameters=True,
)
