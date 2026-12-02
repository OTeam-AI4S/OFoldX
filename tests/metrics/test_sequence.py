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

r"""Behavior of ofoldx.metrics.sequence."""

from __future__ import annotations

import math

import pytest
import torch

from ofoldx.metrics import (
    amino_acid_fractions,
    sequence_alignment_score,
    sequence_hydrophobicity,
    sequence_isoelectric_point,
    sequence_nll,
    sequence_recovery,
)


class TestSequenceMetrics:
    def test_recovery_and_chains(self) -> None:
        assert sequence_recovery("AC:DF", "AC:DE") == pytest.approx(0.75)
        assert sequence_recovery("AX", "AX") == pytest.approx(1.0)
        assert math.isnan(sequence_recovery("XX", "XX"))

    def test_fractions_and_chemistry(self) -> None:
        fractions = amino_acid_fractions("aa:ggx")
        assert fractions["ALA"] == pytest.approx(0.4)
        assert fractions["GLY"] == pytest.approx(0.4)
        assert sequence_hydrophobicity("WWW") > sequence_hydrophobicity("KKK")
        assert sequence_isoelectric_point("KKKR") > sequence_isoelectric_point("DDDE")
        assert math.isnan(sequence_isoelectric_point(""))

    def test_alignment_score(self) -> None:
        assert sequence_alignment_score("ACDEF", "ACDEF") == pytest.approx(1.0)
        assert 0.0 < sequence_alignment_score("ACDEF", "ACDF") < 1.0

    def test_negative_log_likelihood(self) -> None:
        log_probs = torch.zeros((4, 8)).log_softmax(dim=-1)
        targets = torch.tensor([0, 1, 2, 99])
        mask = torch.tensor([True, True, True, False])
        assert sequence_nll(log_probs, targets, mask).item() == pytest.approx(math.log(8.0))
