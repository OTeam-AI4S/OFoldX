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

r"""Behavior of ofoldx.models.pxdesign.pipeline."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from ofoldx.data.structure import CoordinateEvidence
from ofoldx.errors import InvalidRequestError
from ofoldx.models.pxdesign import (
    PxDesignBackbonePipeline,
    PxDesignConfig,
    PxDesignModel,
    PxDesignProcessor,
    PxDesignSamplingOutput,
    from_binder,
    generated_components,
)


@pytest.fixture
def pipeline() -> PxDesignBackbonePipeline:
    with torch.device("meta"):
        model = PxDesignModel(PxDesignConfig())
    return PxDesignBackbonePipeline(model=model, processor=PxDesignProcessor(dtype=torch.float64))


@pytest.fixture
def prepared(pipeline, peptide, design_library):
    placement = from_binder(2, [("A", [(0, 2)])])
    return pipeline.prepare(peptide("ALA", "GLY", "LYS"), placement=placement, library=design_library)


def samples(prepared, count: int = 2) -> PxDesignSamplingOutput:
    tokens = prepared.features.residue_index.shape[-1]
    atoms = len(prepared.context.slots.atom)
    return PxDesignSamplingOutput(
        single=torch.zeros(1, tokens, 1, dtype=torch.float64),
        pair=torch.zeros(1, tokens, tokens, 1, dtype=torch.float64),
        coordinates=torch.arange(count * atoms * 3, dtype=torch.float64).reshape(1, count, atoms, 3),
        batch_size=[1],
    )


class TestPxDesignBackbonePipeline:
    def test_generated_components(self, pipeline, peptide, design_library):
        pipeline.to(dtype=torch.bfloat16)
        prepared = pipeline.prepare(
            peptide("ALA", "GLY", "LYS"), placement=from_binder(2, [("A", [(0, 2)])]), library=design_library
        )
        np.testing.assert_array_equal(generated_components(prepared), [3, 4])

    def test_writes_generated_backbone(self, pipeline, prepared):
        output = samples(prepared)
        result = pipeline.postprocess(prepared, output)
        assert len(result.candidates) == 2
        structure = result.candidates[1]
        atom = prepared.context.slots.atom
        generated = np.isin(atom, np.flatnonzero(prepared.context.scope.atoms))
        atoms = atom[generated]
        np.testing.assert_array_equal(structure.coordinates[atoms], output.coordinates[0, 1].numpy()[generated])
        assert (structure.coordinate_evidence[atoms] == CoordinateEvidence.GENERATED).all()

        outside = ~prepared.context.scope.atoms
        np.testing.assert_array_equal(structure.coordinates[outside], prepared.context.structure.coordinates[outside])
        assert (structure.coordinate_evidence[outside] == prepared.context.structure.coordinate_evidence[outside]).all()

        system = structure.system
        names = system.text("atom", system.atom_symbol[result.unwritten[1]]).tolist()
        assert names and not {"N", "CA", "C", "O"} & set(names)

    def test_requires_target_structure(self, pipeline, design_library):
        placement = from_binder(1, [("A", [(0, 1)])])
        with pytest.raises(InvalidRequestError, match="request_invalid_positions"):
            pipeline.prepare(placement=placement, library=design_library)
