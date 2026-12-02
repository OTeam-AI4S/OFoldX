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

r"""Behavior of ofoldx.models.ofoldna.processor."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from ofoldx.chemistry.construction import PolymerSequence, Recipe, build_system
from ofoldx.data.structure import Structure
from ofoldx.errors import InvalidRequestError
from ofoldx.models.ofoldna.config import OFoldNAProcessorConfig
from ofoldx.models.ofoldna.processor import OFoldNAProcessor


@pytest.fixture
def assembly(library):
    entities = {
        "P": PolymerSequence("polypeptide(L)", ("ALA",)),
        "R": PolymerSequence("polyribonucleotide", ("A",) * 5),
        "D": PolymerSequence("polydeoxyribonucleotide", ("DA",) * 3),
    }
    system, _, _ = build_system(Recipe(entities, {"A": "P", "B": "R", "C": "D"}), library)
    return Structure.unobserved(system)


@pytest.fixture
def processor():
    return OFoldNAProcessor(OFoldNAProcessorConfig(augment_reference_positions=False), dtype=torch.float64)


class TestOFoldNAProcessor:
    def test_default_config(self):
        class CustomConfig(OFoldNAProcessorConfig):
            max_templates: int = 2

        class CustomProcessor(OFoldNAProcessor):
            config_class = CustomConfig

        assert CustomProcessor().config.max_templates == 2

    def test_dot_bracket_evidence(self, processor, assembly):
        prepared = processor.prepare_input(assembly, secondary_structure={"B": "(...)", "C": "..."})
        features = prepared.features
        assert features.secondary_structure_mask.tolist() == [[[False] + [True] * 8]]
        matrix = features.secondary_structure[0, 0]
        assert matrix.dtype == torch.float64
        assert matrix[1, 5] == matrix[5, 1] == 1
        assert matrix[1, 2] == matrix[6, 7] == 0
        assert matrix[1, 6] == -1
        assert matrix[0, 1] == 0

    def test_masked_evidence(self, processor, assembly):
        values = torch.full((2, 9, 9), torch.nan)
        values[0, 1:3, 1:3] = torch.tensor([[0.0, -1.0], [0.25, 0.0]])
        values[1, 6, 6] = 0
        mask = torch.zeros(2, 9, dtype=torch.bool)
        mask[0, 1:3] = True
        mask[1, 6] = True
        features = processor.prepare_input(assembly, secondary_structure=values, secondary_structure_mask=mask).features
        assert torch.equal(features.secondary_structure_mask, mask.unsqueeze(0))
        assert features.secondary_structure[0, 0, 1, 2] == -1
        assert features.secondary_structure[0, 0, 2, 1] == 0.25
        assert features.secondary_structure[0, 1, 6, 6] == 0
        assert features.secondary_structure[0, 0, 1, 3] == 0
        assert torch.isnan(values[0, 1, 3])

    def test_missing_and_invalid_evidence(self, processor, assembly):
        features = processor.prepare_input(assembly).features
        assert features.secondary_structure is None
        assert features.secondary_structure_mask is None
        with pytest.raises(InvalidRequestError):
            processor.prepare_input(assembly, secondary_structure="(...)")
        with pytest.raises(InvalidRequestError):
            processor.prepare_input(assembly, secondary_structure={"B": "..."})

    def test_training_target(self, processor, peptide):
        structure = peptide("ALA", "GLY")
        arrays = structure.build()
        arrays.columns["coordinates"] += [15, -4, 8]
        target = Structure.from_arrays(structure.system, arrays)
        _, labels = processor.prepare(structure, target=target, generator=np.random.default_rng(1016))

        assert labels.coordinates.shape == (1, len(structure.coordinates), 3)
        mask = labels.coordinate_mask[0].numpy()
        np.testing.assert_allclose(labels.coordinates[0][mask].numpy(), target.coordinates[mask])

    def test_tfg_guidance_and_cropper(self, processor, assembly):
        assert processor.prepare_input(assembly, tfg_guidance=True).features.tfg_features is not None
        with pytest.raises(InvalidRequestError):
            processor.prepare_input(assembly, cropper=object())
