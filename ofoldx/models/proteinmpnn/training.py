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

r"""Training operations for ProteinMPNN."""

from __future__ import annotations

from functools import partial

import torch
from danling.tensors import NestedTensor

from ...modules.mpnn import MpnnSequenceLoss
from ...training import TrainingSpec, sequence_batch
from ..targets import require_output_classes, sequence_teacher_input


def criterion(model, processor):
    r"""Score the sequence classes represented by the model."""
    loss = MpnnSequenceLoss(backend=model.backend)

    def score(prediction, target):
        features, truth = target["input"], target["target"]
        logits, classes = prediction.logits, truth.tokens
        mask = features.residue_mask.bool() & features.design_mask.bool() & truth.mask
        if isinstance(logits, NestedTensor):
            logits, classes, mask = logits.values(), classes.values(), mask.values()
        classes = torch.where(mask, classes, 0)
        trained = model.trained_classes
        require_output_classes(trained, classes, mask)
        position = torch.cumsum(trained, dim=0) - 1
        return loss(logits[..., trained], torch.where(mask, position[classes], 0), mask)

    return score


TRAINING = TrainingSpec(sequence_batch, criterion, teacher_input=partial(sequence_teacher_input, use_residue_mask=True))
