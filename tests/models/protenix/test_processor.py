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

"""Behavior of ofoldx.models.protenix.processor."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from ofoldx.data.molecular import AtomSite, ComponentRef
from ofoldx.data.structure import Structure, StructureArrays
from ofoldx.data.tokenization import TOKEN_INDEX
from ofoldx.errors import InvalidRequestError, StructureRef
from ofoldx.models.protenix import (
    ProtenixAtomContact,
    ProtenixConstraintProcessor,
    ProtenixProcessor,
    ProtenixProcessorConfig,
    ProtenixStructureConditionProcessor,
    ProtenixTokenContact,
)
from ofoldx.msa import MSA, MsaCollection
from ofoldx.provenance import Basis, Resolution, state
from ofoldx.templates import Template, TemplateAlignment, chain_coordinates


@pytest.fixture
def processor():
    return ProtenixProcessor(ProtenixProcessorConfig(augment_reference_positions=False), dtype=torch.float64)


def pool(*rows: str) -> MSA:
    r"""A pool of entity ``P``: the query, then each unpaired row."""
    counts = np.zeros((len(rows), len(rows[0])), dtype=np.uint32)
    return MSA("P", rows, counts, rows[:1], counts[:1])


def plan(*rows: str) -> MsaCollection:
    r"""An exact plan over one pool of entity ``P``: its paired query, then each unpaired row."""
    paired = np.zeros((len(rows), 1), dtype=bool)
    paired[0] = True
    return MsaCollection((pool(*rows),), np.arange(len(rows))[:, None], paired)


def test_default_config():
    class CustomConfig(ProtenixProcessorConfig):
        seed: int = 1013

    class CustomProcessor(ProtenixProcessor):
        config_class = CustomConfig

    assert CustomProcessor().config.seed == 1013


class TestPrepare:
    def test_prediction_scope(self, processor, peptide):
        prepared = processor.prepare_input(peptide("ALA", "GLY", ligands=("ACT",)))
        assert prepared.context.scope.rule == "all" and prepared.context.scope.frame == "new"

    def test_leaving_atom_included(self, processor, peptide):
        structure = peptide("ALA", "GLY")
        prepared = processor.prepare_input(structure)
        names = structure.system.text("atom", structure.system.atom_symbol[prepared.context.slots.atom]).tolist()
        assert "OXT" in names

    def test_crop_needs_generator(self, processor, peptide):
        with pytest.raises(InvalidRequestError, match="request_invalid_generator"):
            processor.prepare_input(peptide("ALA"), cropper=lambda *args, **kwargs: None)


class TestMsa:
    def test_msa_depth_limit(self, peptide):
        structure = peptide(*["ALA"] * 5)
        processor = ProtenixProcessor(ProtenixProcessorConfig(max_msa_depth=1))
        prepared = processor.prepare_input(structure, msa={"A": pool("AAAAA", "GAAAA")})
        assert prepared.features.msa_tokens.shape[-2] == 1

        with pytest.raises(InvalidRequestError, match="msa_plan_too_deep"):
            processor.prepare_input(structure, msa=plan("AAAAA", "GAAAA"))

    @pytest.mark.parametrize("explicit_plan", [False, True], ids=["mapping", "plan"])
    def test_short_chain_query_only(self, processor, peptide, explicit_plan):
        msa = plan("AA", "GA") if explicit_plan else {"A": pool("AA", "GA", "CA")}
        rows = processor.prepare_input(peptide("ALA", "ALA"), msa=msa).features.msa_tokens[0]
        assert rows[0].tolist() == [TOKEN_INDEX["A"]] * 2
        assert len(rows) == (2 if explicit_plan else 1)
        assert (rows[1:] == TOKEN_INDEX["-"]).all()

    def test_msa_token_aliases(self, processor, peptide):
        features = processor.prepare_input(peptide(*["ALA"] * 5), msa=plan("AAAAA", "BZUJO")).features
        assert features.msa_tokens[0, 1].tolist() == [TOKEN_INDEX[letter] for letter in "DECXX"]


class TestTemplates:
    def test_template_limit(self, peptide):
        structure = peptide(*["GLY"] * 5)
        arrays = structure.build()
        arrays.columns["instance_author_chain"][:] = 0
        arrays.columns["instance_author_chain_state"][:] = state(Resolution.KNOWN, Basis.DECLARED)
        source = Structure.from_arrays(
            structure.system, StructureArrays({**arrays.symbols, "chain": ("T",)}, arrays.columns)
        )
        alignment = TemplateAlignment("P", None, "T", tuple((i, i) for i in range(5)))
        evidence = Template(chain_coordinates(source, ["T"]), (alignment,))
        processor = ProtenixProcessor(ProtenixProcessorConfig(max_templates=1, template_distogram={"num_bins": 3}))
        features = processor.prepare_input(structure, templates=(evidence, evidence)).features.template_features
        assert features.distogram.shape == (1, 4, 5, 5, 3)
        assert features.backbone_frame_mask[0].any(dim=(-2, -1)).tolist() == [True, False, False, False]


class TestConstraints:
    def test_atom_contact(self, peptide):
        structure = peptide("ALA", "GLY")
        contact = ProtenixAtomContact(AtomSite("A", 0, "N"), AtomSite("A", 0, "CA"), 4.0)
        prepared = ProtenixConstraintProcessor(dtype=torch.float64).prepare_input(structure, atom_contacts=(contact,))
        layout = prepared.context.slots.layout
        first, second = layout.atom_token[structure.system.atom_index([contact.atom_a, contact.atom_b])]
        assert first != second  # the named residue is tokenized per atom
        assert prepared.features.atom_contact[0, first, second].tolist() == [4.0, 0.0]

    @pytest.mark.parametrize("kind", ["atom_contacts", "token_contacts"])
    def test_excluded_hydrogen(self, peptide, kind):
        structure = peptide("ALA", "ALA")
        hydrogen = AtomSite("A", 0, "HB3")
        atom = int(structure.system.atom_index([hydrogen])[0])
        contact = (
            ProtenixAtomContact(hydrogen, AtomSite("A", 1, "CA"), 4.0)
            if kind == "atom_contacts"
            else ProtenixTokenContact(hydrogen, ComponentRef("A", 1), 4.0)
        )
        with pytest.raises(InvalidRequestError) as error:
            ProtenixConstraintProcessor().prepare_input(structure, **{kind: (contact,)})
        assert error.value.code == "request_invalid_positions"
        assert error.value.refs == (StructureRef(atom=atom),)
        assert error.value.detail["argument"] == kind
        assert error.value.detail["reason"] == "atom_not_tokenized"


class TestTfg:
    def test_ligand_geometry(self, processor, peptide):
        prepared = processor.prepare_input(peptide("ALA", ligands=("ACT",)), tfg_guidance=True)
        features = prepared.features.tfg_features
        ligand = prepared.context.slots.layout.token_component[prepared.context.slots.token] == 1
        assert ligand[features.pairwise_distance_index.cpu().numpy()].all()
        assert features.planar_improper_index.numel() > 0


@pytest.mark.parametrize(
    "processor_type",
    [ProtenixProcessor, ProtenixStructureConditionProcessor, ProtenixConstraintProcessor],
)
def test_training_target(peptide, processor_type):
    structure = peptide("ALA", "GLY")
    arrays = structure.build()
    arrays.columns["coordinates"] += [15, -4, 8]
    target = Structure.from_arrays(structure.system, arrays)
    processor = processor_type(dtype=torch.float64)
    _, labels = processor.prepare(structure, target=target, generator=np.random.default_rng(1016))

    assert labels.coordinates.shape == (1, len(structure.coordinates), 3)
    assert not labels.resolution_mask.any()
    mask = labels.coordinate_mask[0]
    torch.testing.assert_close(labels.coordinates[0, mask], torch.from_numpy(target.coordinates.copy())[mask])
