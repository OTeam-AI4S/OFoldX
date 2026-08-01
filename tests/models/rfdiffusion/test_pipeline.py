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

r"""Behavior of ofoldx.models.rfdiffusion.pipeline."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from ofoldx.data.molecular import AtomSite, ComponentRef
from ofoldx.data.structure import CoordinateEvidence
from ofoldx.models.conditions import ExistingSpan, GeneratedSegment
from ofoldx.models.rfdiffusion import (
    RfDiffusionConfig,
    RfDiffusionModel,
    RfDiffusionPipeline,
    RfDiffusionPlacements,
    RfDiffusionProcessor,
    RfDiffusionSamplingOutput,
)


@pytest.fixture
def designer() -> RfDiffusionPipeline:
    with torch.device("meta"):
        model = RfDiffusionModel(RfDiffusionConfig())
    return RfDiffusionPipeline(model=model, processor=RfDiffusionProcessor())


@pytest.fixture
def candidate(designer, peptide, library):
    r"""One motif row and one generated row, decoded from a sample whose rows are distinct integers."""
    placement = RfDiffusionPlacements(
        {"chain": {"motif": ExistingSpan("A", 0, 1), "new": GeneratedSegment("protein", 1, 1)}}
    )
    prepared = designer.processor.prepare_input(peptide("ALA", "GLY"), placement=placement, library=library)
    rows = len(prepared.features.motif_mask[0])
    output = RfDiffusionSamplingOutput(
        coordinates=torch.arange(rows * 14 * 3, dtype=torch.float32).reshape(rows, 14, 3),
        plddt_fraction=torch.full((rows,), 0.5 + 2**-30, dtype=torch.float64),
        batch_size=[],
    )
    return prepared, designer.decode_candidate(prepared, output, {})


class TestRfDiffusionPipeline:
    @pytest.mark.parametrize(
        "bind",
        (lambda: {"seed": 1016}, lambda: {"generator": torch.Generator().manual_seed(1016)}),
        ids=("seed", "torch"),
    )
    def test_draws_reproducible_lengths(self, designer, peptide, library, bind):
        placement = RfDiffusionPlacements(
            {"chain": {"motif": ExistingSpan("A", 0, 1), "new": GeneratedSegment("protein", 1, 4)}}
        )

        def draw():
            prepared = designer.prepare(peptide("ALA"), placement=placement, library=library, **bind())
            return tuple(
                len(designer.prepare_candidate(prepared)[0].context.structure.system.component_symbol) for _ in range(3)
            )

        lengths = draw()
        assert lengths == draw()
        assert all(2 <= length <= 5 for length in lengths)

    def test_writes_generated_backbone(self, candidate):
        prepared, decoded = candidate
        system = prepared.context.structure.system
        chain = str(system.text("instance", system.instance_symbol)[0])
        nitrogen = int(system.atom_index([AtomSite(chain, 1, "N")])[0])
        assert decoded.structure.coordinate_mask[nitrogen]
        assert decoded.structure.coordinates[nitrogen].tolist() == [42.0, 43.0, 44.0]
        assert decoded.structure.coordinate_evidence[nitrogen] == CoordinateEvidence.GENERATED

    def test_leaves_sidechain_unplaced(self, candidate):
        prepared, decoded = candidate
        system = prepared.context.structure.system
        chain = str(system.text("instance", system.instance_symbol)[0])
        carbon = int(system.atom_index([AtomSite(chain, 1, "CG")])[0])
        assert not decoded.structure.coordinate_mask[carbon]

    def test_motif_keeps_observation(self, candidate):
        prepared, decoded = candidate
        system = prepared.context.structure.system
        chain = str(system.text("instance", system.instance_symbol)[0])
        alpha = int(system.atom_index([AtomSite(chain, 0, "CA")])[0])
        assert decoded.structure.coordinate_evidence[alpha] == CoordinateEvidence.OBSERVED
        np.testing.assert_allclose(decoded.structure.coordinates[alpha], prepared.context.structure.coordinates[alpha])

    def test_assigns_plddt_axis(self, candidate):
        _, decoded = candidate
        system = decoded.structure.system
        chain = str(system.text("instance", system.instance_symbol)[0])
        assert decoded.metrics["plddt"].axis == (ComponentRef(chain, 0), ComponentRef(chain, 1))
        expected = (0.5 + 2**-30) * 100
        np.testing.assert_array_equal(decoded.metrics["plddt"].values, [expected, expected])
        assert decoded.scores["mean_plddt"].value == expected
