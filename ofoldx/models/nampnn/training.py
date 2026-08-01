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

r"""Training operations for NA-MPNN."""

from __future__ import annotations

from functools import partial

from ...training import TrainingSpec, sequence_batch
from ..targets import sequence_teacher_input
from .objective import NaMpnnLoss


def criterion(model, processor):
    r"""Score polymer-conditioned sequence predictions."""
    loss = NaMpnnLoss(shared_nucleic_tokens=processor.config.shared_nucleic_tokens)

    def score(prediction, target):
        features, truth = target["input"], target["target"]
        return loss(
            prediction,
            truth,
            polymer_type_index=features.polymer_type_index,
            mask=features.residue_mask.bool() & features.design_mask.bool(),
        )

    return score


TRAINING = TrainingSpec(sequence_batch, criterion, teacher_input=partial(sequence_teacher_input, use_residue_mask=True))
