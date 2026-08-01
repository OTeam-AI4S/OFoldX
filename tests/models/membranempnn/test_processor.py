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

r"""Behavior of ofoldx.models.membranempnn.processor."""

from __future__ import annotations

import pytest

from ofoldx.data.molecular import ComponentRef
from ofoldx.data.tokenization import TOKEN_INDEX
from ofoldx.errors import InvalidRequestError
from ofoldx.models.conditions import TiedResidueIdentities
from ofoldx.models.membranempnn import MembraneMpnnInput, MembraneMpnnProcessor, MembraneMpnnProcessorConfig


class TestMembraneMpnnProcessor:
    @pytest.mark.parametrize(
        ("labels", "expected"),
        [(2, [2, 2, 2]), ({ComponentRef("A", 1): 1}, [0, 1, 0])],
        ids=["scalar", "per-residue"],
    )
    def test_assigns_row_labels(self, peptide, labels, expected):
        prepared = MembraneMpnnProcessor(MembraneMpnnProcessorConfig(label_mode="per_residue")).prepare_input(
            peptide("ALA", "GLY", "LYS"), membrane_labels=labels
        )
        assert isinstance(prepared.features, MembraneMpnnInput)
        assert prepared.features.membrane_labels.tolist() == [expected]

    def test_refuses_unknown_residue(self, peptide):
        with pytest.raises(InvalidRequestError, match="request_invalid_positions"):
            MembraneMpnnProcessor(MembraneMpnnProcessorConfig(label_mode="per_residue")).prepare_input(
                peptide("ALA"), membrane_labels={ComponentRef("B", 0): 1}
            )

    def test_defaults_tied_weights(self, peptide):
        pair = (ComponentRef("A", 0), ComponentRef("A", 1))
        prepared = MembraneMpnnProcessor(MembraneMpnnProcessorConfig(label_mode="per_residue")).prepare_input(
            peptide("ALA", "GLY"), conditions=(TiedResidueIdentities((pair,)),), tied_weights={pair[0]: 0.5}
        )
        assert prepared.features.tied_weights.tolist() == [[0.5, 1.0]]

    def test_prepares_sequence_target(self, peptide):
        source = peptide("ALA", "GLY", "LYS")
        truth = peptide("GLY", "ALA", "SER")
        processor = MembraneMpnnProcessor(MembraneMpnnProcessorConfig(label_mode="per_residue"))
        prepared, target = processor.prepare(source, target=truth, membrane_labels=2)
        assert prepared.features.membrane_labels.tolist() == [[2, 2, 2]]
        assert target.tokens.tolist() == [[TOKEN_INDEX[token] for token in "GAS"]]
        assert target.mask.all()

    @pytest.mark.parametrize("mode", ["global", "per_residue"])
    @pytest.mark.parametrize("value", [1.5, float("nan"), float("inf"), -1, 3])
    def test_refuses_invalid_labels(self, peptide, mode, value):
        processor = MembraneMpnnProcessor(MembraneMpnnProcessorConfig(label_mode=mode))
        with pytest.raises(InvalidRequestError, match="membrane_labels"):
            processor.prepare_input(peptide("ALA", "GLY"), membrane_labels=value)
        if mode == "per_residue":
            with pytest.raises(InvalidRequestError, match="membrane_labels"):
                processor.prepare_input(peptide("ALA", "GLY"), membrane_labels={ComponentRef("A", 0): value})

    def test_requires_binary_global_label(self, peptide):
        processor = MembraneMpnnProcessor(MembraneMpnnProcessorConfig(label_mode="global"))
        structure = peptide("ALA", "GLY")
        assert processor.prepare_input(structure, membrane_labels=1.0).features.membrane_labels.tolist() == [[1, 1]]
        for invalid_label in (2, {ComponentRef("A", 0): 1}):
            with pytest.raises(InvalidRequestError, match="membrane_labels"):
                processor.prepare_input(structure, membrane_labels=invalid_label)

    def test_refuses_missing_mode(self, peptide):
        with pytest.raises(InvalidRequestError, match="label_mode"):
            MembraneMpnnProcessor().prepare_input(peptide("ALA"))
