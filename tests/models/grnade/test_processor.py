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

"""Behavior of ofoldx.models.grnade.processor."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from ofoldx.data.molecular import AtomSite
from ofoldx.data.structure import CoordinateEvidence, Structure, replace_coordinates
from ofoldx.data.tokenization import TOKEN_INDEX
from ofoldx.errors import InvalidRequestError
from ofoldx.models.grnade import GrnadeProcessor, GrnadeProcessorConfig, GrnadeV032Processor, GrnadeV032ProcessorConfig

FEATURES = ("node_scalar_features", "node_vector_features", "edge_scalar_features", "edge_vector_features")


def translated(structure, shift):
    every = np.ones(len(structure.coordinates), dtype=bool)
    atoms = np.flatnonzero(structure.coordinate_mask)
    moved = structure.coordinates[atoms] + np.asarray(shift)
    return replace_coordinates(structure, atoms, moved, scope=every, evidence=CoordinateEvidence.OBSERVED)[0]


class TestPrepare:
    @pytest.mark.parametrize(
        "processor_type, config_type, num_rbf, edge_size",
        [
            (GrnadeProcessor, GrnadeProcessorConfig, 0, 10),
            (GrnadeProcessor, GrnadeProcessorConfig, 4, 22),
            (GrnadeV032Processor, GrnadeV032ProcessorConfig, 0, 9),
            (GrnadeV032Processor, GrnadeV032ProcessorConfig, 4, 21),
        ],
    )
    def test_configured_graph(self, rna, processor_type, config_type, num_rbf, edge_size):
        structure = rna(3)
        processor = processor_type(config_type(num_rbf=num_rbf, positional_embedding_size=6))
        for use_coordinates in (True, False):
            features = processor.prepare_input(structure, use_coordinates=use_coordinates).features
            assert features.edge_scalar_features.shape[-1] == edge_size

    def test_rows_and_slots(self, rna):
        structure = rna(3)
        prepared = GrnadeProcessor(dtype=torch.float64).prepare_input(structure)
        names = structure.system.text("atom", structure.system.atom_symbol[prepared.context.slots.atom])
        assert names.tolist() == ["P", "C4'", "N9"] * 3
        assert prepared.features.sequence_tokens.tolist() == [TOKEN_INDEX["RNA_A"]] * 3
        assert prepared.context.scope.rule == "none"

    def test_rigid_translation(self, rna):
        structure = rna(3)
        processor = GrnadeProcessor(dtype=torch.float64)
        first = processor.prepare_input(structure).features
        second = processor.prepare_input(translated(structure, [31.0, -17.0, 9.0])).features
        for name in FEATURES:
            torch.testing.assert_close(getattr(first, name), getattr(second, name), atol=1e-10, rtol=1e-10)
        torch.testing.assert_close(first.edge_index, second.edge_index)

    def test_secondary_structure_pair(self, rna):
        structure = rna(3)
        processor = GrnadeProcessor()
        unpaired = processor.prepare_input(structure).features
        paired = processor.prepare_input(structure, secondary_structure="(.)").features
        assert not torch.equal(paired.edge_scalar_features, unpaired.edge_scalar_features)

    def test_conformation_mask(self, rna):
        source = rna(3)
        missing = Structure.unobserved(source.system)
        features = GrnadeProcessor().prepare_input((source, missing), secondary_structure="(.)").features
        assert features.conformation_mask[:, 0].all()
        assert not features.conformation_mask[:, 1].any()

    def test_conformations_differ(self, rna):
        with pytest.raises(InvalidRequestError, match="value_invalid"):
            GrnadeProcessor().prepare_input((rna(3), rna(2)))

    def test_from_model(self, make_model):
        model = make_model(132)
        processor = GrnadeProcessor.from_model(model, dtype=torch.float64)
        assert processor.dtype == torch.float64
        v032_model = make_model(131)
        v032_processor = GrnadeV032Processor.from_model(
            v032_model,
            config=GrnadeV032ProcessorConfig(num_conformations=2),
            dtype=torch.float64,
        )
        assert v032_processor.config.num_conformations == 2
        with pytest.raises(InvalidRequestError, match="value_invalid"):
            GrnadeProcessor.from_model(v032_model)


class TestV032:
    def test_unobserved_row_dropped(self, rna, unobserve):
        structure = rna(3)
        atom = int(structure.system.atom_index([AtomSite("A", 1, "C4'")])[0])
        processor = GrnadeV032Processor(GrnadeV032ProcessorConfig(num_conformations=2), dtype=torch.float64)
        prepared = processor.prepare_input(unobserve(structure, atom), generator=np.random.default_rng(1016))
        assert prepared.features.component_index.tolist() == [0, 2]
        assert prepared.features.conformation_mask.shape == (2, 2)


class TestSequenceTarget:
    @pytest.mark.parametrize("processor", [GrnadeProcessor, GrnadeV032Processor])
    def test_target_keeps_source_sequence(self, rna, polymers, processor):
        source = rna(3)
        truth = Structure.unobserved(polymers(("A", "R", ("G", "A", "U"))))
        processor = processor()
        prepared, target = processor.prepare(source, target=truth)
        assert target.tokens.tolist() == [TOKEN_INDEX["RNA_" + token] for token in "GAU"]
        assert target.mask.all()
        assert prepared.features.sequence_tokens.tolist() == [TOKEN_INDEX["RNA_A"]] * 3
        assert prepared.context.structure is source
