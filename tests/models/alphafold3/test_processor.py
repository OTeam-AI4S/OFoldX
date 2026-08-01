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

"""Behavior of ofoldx.models.alphafold3.processor."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from ofoldx.data.molecular import AtomSite, MolecularSystem
from ofoldx.data.projection import project_arrays
from ofoldx.data.structure import Structure, StructureArrays
from ofoldx.data.tokenization import TOKEN_INDEX
from ofoldx.errors import InsufficientInformationError, InvalidRequestError
from ofoldx.models.alphafold3 import AlphaFold3Processor, AlphaFold3ProcessorConfig
from ofoldx.msa import MSA, MsaCollection
from ofoldx.provenance import Basis, Resolution, state
from ofoldx.templates import Template, TemplateAlignment, chain_coordinates

_GAP = TOKEN_INDEX["-"]


@pytest.fixture
def pool():
    """``pool(*rows)``: the MSA pool of entity ``P`` whose unpaired rows are ``rows`` (the first is the query)."""

    def build(*rows: str) -> MSA:
        counts = np.zeros((len(rows), len(rows[0])), dtype=np.uint32)
        return MSA("P", rows, counts, rows[:1], counts[:1])

    return build


@pytest.fixture
def template(peptide):
    """``template(*components)``: ``peptide(*components)`` as author chain ``T``, aligned position by position onto
    entity ``P``."""

    def build(*components: str) -> Template:
        structure = peptide(*components)
        arrays = structure.build()
        arrays.columns["instance_author_chain"][:] = 0
        arrays.columns["instance_author_chain_state"][:] = state(Resolution.KNOWN, Basis.DECLARED)
        source = Structure.from_arrays(
            structure.system, StructureArrays({**arrays.symbols, "chain": ("T",)}, arrays.columns)
        )
        pairs = tuple((k, k) for k in range(len(components)))
        return Template(chain_coordinates(source, ["T"]), (TemplateAlignment("P", None, "T", pairs),))

    return build


class TestPrepare:
    def test_prediction_scope(self, peptide):
        structure = peptide("ALA", "GLY")
        prepared = AlphaFold3Processor().prepare_input(structure)
        system = structure.system
        assert prepared.context.scope.rule == "all" and prepared.context.scope.frame == "new"
        assert "OXT" in system.text("atom", system.atom_symbol[prepared.context.slots.atom]).tolist()
        assert not (system.atomic_number[prepared.context.slots.atom] == 1).any()

    def test_ion_has_no_frame(self, peptide):
        prepared = AlphaFold3Processor().prepare_input(peptide("ALA", "GLY", ligands=("ZN",)))
        assert prepared.features.frame_mask[0].tolist() == [True, True, False]

    def test_ligand_reads_gaps(self, peptide):
        rows = AlphaFold3Processor().prepare_input(peptide("ALA", "GLY", ligands=("ACT",))).features.msa_tokens[0]
        assert rows[0, :2].tolist() == [TOKEN_INDEX["A"], TOKEN_INDEX["G"]]
        assert (rows[:, 2:] == _GAP).all()

    def test_msa_depth_limit(self, peptide, pool):
        structure = peptide(*["ALA"] * 5)
        alignment = pool("AAAAA", "GAAAA")
        processor = AlphaFold3Processor(AlphaFold3ProcessorConfig(max_msa_depth=1))
        assert processor.prepare_input(structure, msa={"A": alignment}).features.msa_tokens.shape[-2] == 1

        plan = MsaCollection((alignment,), np.array([[0], [1]]), np.array([[True], [False]]))
        with pytest.raises(InvalidRequestError, match="msa_plan_too_deep"):
            processor.prepare_input(structure, msa=plan)

    @pytest.mark.parametrize("explicit_plan", [False, True], ids=["mapping", "plan"])
    def test_short_chain_query_only(self, peptide, pool, explicit_plan):
        alignment = pool("AG", "GG")
        msa = (
            MsaCollection((alignment,), np.array([[0], [1]]), np.array([[True], [False]]))
            if explicit_plan
            else {"A": alignment}
        )
        rows = AlphaFold3Processor().prepare_input(peptide("ALA", "GLY"), msa=msa).features.msa_tokens[0]
        assert rows[0].tolist() == [TOKEN_INDEX["A"], TOKEN_INDEX["G"]]
        assert len(rows) == (2 if explicit_plan else 1)
        assert (rows[1:] == _GAP).all()

    @pytest.mark.parametrize("length, expected", [(4, False), (5, True)])
    def test_template_coverage(self, peptide, template, length, expected):
        components = ("ALA", "GLY", "ALA", "GLY", "ALA")[:length]
        evidence = template(*components)
        processor = AlphaFold3Processor(AlphaFold3ProcessorConfig(max_templates=1, template_distogram={"num_bins": 3}))
        features = processor.prepare_input(
            peptide(*components), templates=(evidence, evidence)
        ).features.template_features
        assert features.distogram.shape == (1, 1, length, length, 3)
        assert features.backbone_frame_mask.any().item() == expected

    def test_unknown_polymer_type_refused(self, peptide):
        structure = peptide("ALA", "GLY")
        arrays = structure.system.build()
        arrays.columns["entity_polymer_type"][0] = -1
        arrays.columns["entity_polymer_type_state"][0] = state(Resolution.UNKNOWN, Basis.NONE)
        unknown = Structure.from_arrays(MolecularSystem.from_arrays(arrays), structure.build())
        with pytest.raises(InsufficientInformationError, match="prepare_unknown_feature"):
            AlphaFold3Processor().prepare_input(unknown)

    def test_crop_needs_generator(self, peptide):
        with pytest.raises(InvalidRequestError, match="request_invalid_generator"):
            AlphaFold3Processor().prepare_input(peptide("ALA"), cropper=lambda *args, **kwargs: None)


class TestPreparationInterface:
    def test_reordered_target(self, peptide):
        structure = peptide("ALA", copies=2)
        coordinates = structure.coordinates + [20, 30, 40]
        observations = structure.build()
        observations.columns["coordinates"][:] = coordinates
        system, observations, _ = project_arrays(
            structure.system.build(), observations, np.array([1, 0]), np.ones(len(coordinates), dtype=bool)
        )
        truth = Structure.from_arrays(MolecularSystem.from_arrays(system), observations)

        prepared, target = AlphaFold3Processor().prepare(structure, target=truth)

        assert prepared.context.structure is structure
        atoms = structure.system.atom_index([AtomSite("A", 0, "CA"), AtomSite("B", 0, "CA")])
        assert target.coordinate_mask[0, atoms].all()
        torch.testing.assert_close(target.coordinates[0, atoms], torch.from_numpy(coordinates[atoms]))

    @pytest.mark.parametrize(
        ("cropped", "expected_mask"), [(False, [True, True]), (True, [True, False])], ids=["full", "cropped"]
    )
    def test_target_mask(self, peptide, cropped, expected_mask):
        structure = peptide("ALA", "GLY")

        def first_residue(structure, layout, *, required, generator):
            keep = np.zeros(len(layout.token_component), dtype=bool)
            keep[0] = True
            return keep

        _, target = AlphaFold3Processor().prepare(
            structure,
            target=structure,
            cropper=first_residue if cropped else None,
            generator=np.random.default_rng(1016),
        )

        atoms = structure.system.atom_index([AtomSite("A", 0, "CA"), AtomSite("A", 1, "CA")])
        assert target.coordinates.shape == (1, len(structure.coordinates), 3)
        assert target.coordinate_mask[0, atoms].tolist() == expected_mask

    def test_target_precision(self, peptide):
        structure = peptide("ALA", "GLY")
        processor = AlphaFold3Processor(dtype=torch.float16)
        prepared = processor.prepare_input(structure)
        excluded = prepared.context.slots.unaddressed
        arrays = structure.build()
        arrays.columns["coordinates"][structure.coordinate_mask] += 100_000
        arrays.columns["coordinates"][excluded] = 1e300
        truth = Structure.from_arrays(structure.system, arrays)

        target = processor.prepare_target(truth, prepared=prepared)

        assert target.coordinates.dtype == torch.float64
        assert not target.coordinate_mask[0, excluded].any()
        assert torch.isfinite(target.coordinates).all()
        mask = target.coordinate_mask[0]
        torch.testing.assert_close(target.coordinates[0, mask], torch.from_numpy(truth.coordinates.copy())[mask])
