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

r"""Behavior of ofoldx.models.boltz2.processor."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from ofoldx.chemistry.construction import Molecule, PolymerSequence, Recipe, build_system
from ofoldx.chemistry.definitions import define_component
from ofoldx.data.molecular import AtomSite, ComponentRef, DefinitionScope
from ofoldx.data.tokenization import TOKEN_INDEX, TOKENS
from ofoldx.errors import InvalidRequestError
from ofoldx.models.boltz2 import Boltz2AffinityProcessorConfig, Boltz2Contact, Boltz2Model, Boltz2Template
from ofoldx.models.boltz2.processor import (
    Boltz2AffinityProcessor,
    Boltz2Processor,
    standardize_boltz2_affinity_smiles,
)
from ofoldx.msa import MSA
from ofoldx.provenance import Basis, Resolution, state
from tests.chemistry.builders import make_items


class TestPrepare:
    def test_prediction_scope(self, peptide):
        prepared = Boltz2Processor().prepare_input(peptide("ALA", "GLY", ligands=("ACT",)))
        assert prepared.context.scope.rule == "all" and prepared.context.scope.frame == "new"
        assert prepared.features.residue_type_features.shape[-1] == len(TOKENS)

    def test_modified_residue_token(self, peptide):
        input = Boltz2Processor().prepare_input(peptide("ALA", "MSE", "GLY")).features
        assert input.modified[0].tolist() == [0, 1, 0]
        assert input.residue_type_features[0].argmax(-1).tolist() == [TOKEN_INDEX[token] for token in "AMG"]

    def test_unknown_method_refused(self, peptide):
        with pytest.raises(InvalidRequestError, match="value_invalid"):
            Boltz2Processor().prepare_input(peptide("ALA"), method="cryo")

    def test_crop_needs_generator(self, peptide):
        with pytest.raises(InvalidRequestError, match="request_invalid_generator"):
            Boltz2Processor().prepare_input(peptide("ALA"), cropper=lambda *args, **kwargs: None)

    def test_training_target(self, peptide):
        processor = Boltz2Processor(dtype=torch.float64)
        structure = peptide("ALA", "GLY")
        _, target = processor.prepare(structure, target=structure, generator=np.random.default_rng(1016))
        assert target.coordinates.shape == (1, 1, len(structure.coordinates), 3)
        assert target.chain_span.tolist() == [[[0, len(structure.coordinates)]]]


class TestTemplates:
    def test_one_row_per_template(self, peptide, template):
        structure = peptide("ALA", "GLY")
        value = template(structure, "A", (None, ((0, 0), (1, 1))))
        input = (
            Boltz2Processor().prepare_input(structure, templates=(value, Boltz2Template(value, force=True))).features
        )
        assert input.template_mask.shape == (1, 2, 2)
        assert input.template_force[0].tolist() == [False, True]
        assert input.template_frame_mask[0].bool().all()

    def test_reused_chain_frames(self, peptide, template):
        structure = peptide("ALA", "GLY", copies=2)
        value = template(structure, "A", (None, ((0, 0), (1, 1))))
        frames = Boltz2Processor().prepare_input(structure, templates=(value,)).features.template_visibility_index[0, 0]
        assert frames[0] == frames[1] and frames[2] == frames[3] and frames[0] != frames[2]

    def test_self_template_row(self, peptide):
        input = Boltz2Processor().prepare_input(peptide("ALA", "GLY"), self_template=(ComponentRef("A", 1),)).features
        assert input.template_mask[0, 0].tolist() == [0, 1]

    def test_unforced_template_refused(self, boltz2_config, peptide, template):
        config = boltz2_config()
        config.template = None
        processor = Boltz2Processor.from_model(Boltz2Model(config))
        structure = peptide("GLY", "ALA")
        evidence = template(structure, "A", (None, ((0, 0), (1, 1))))
        with pytest.raises(InvalidRequestError, match="templates"):
            processor.prepare_input(structure, templates=(evidence,))
        forced = processor.prepare_input(structure, templates=(Boltz2Template(evidence, force=True),)).features
        assert forced.template_force[0].tolist() == [True]


class TestConditions:
    def test_forced_contact(self, peptide):
        structure = peptide("ALA", "GLY", ligands=("ACT",))
        contact = Boltz2Contact(ComponentRef("A", 0), AtomSite("B", 0, "C"), force=True)
        prepared = Boltz2Processor().prepare_input(structure, contacts=(contact,))
        token = int(prepared.context.slots.layout.atom_token[structure.system.atom_index([contact.endpoint_b])[0]])
        targeted = prepared.features.contact_conditioning[0, 0, token]
        untargeted = prepared.features.contact_conditioning[0, 1, token]
        assert not torch.equal(targeted, untargeted)
        assert prepared.features.contact_pair_index.shape[-1] > 0

    def test_residue_atom_refused(self, peptide):
        contact = Boltz2Contact(AtomSite("A", 0, "CA"), ComponentRef("A", 1))
        with pytest.raises(InvalidRequestError, match="request_invalid_positions"):
            Boltz2Processor().prepare_input(peptide("ALA", "GLY"), contacts=(contact,))


class TestAffinity:
    def test_ligand_tokens(self, peptide):
        structure = peptide("ALA", "GLY", ligands=("ACT",))
        prepared = Boltz2AffinityProcessor().prepare_input(structure)
        components = prepared.context.slots.layout.token_component
        assert prepared.features.affinity_token_mask[0].tolist() == (components == 2).tolist()
        assert prepared.features.affinity_mw is not None

    def test_crop_budget(self, peptide):
        config = Boltz2AffinityProcessorConfig(max_polymer_tokens=2, neighborhood_size=1)
        structure = peptide(*(["GLY"] * 12), ligands=("ACT",))
        ligand_mask = Boltz2AffinityProcessor(config).prepare_input(structure).features.affinity_token_mask
        assert ligand_mask.any()
        assert (~ligand_mask).sum() == 2

    def test_query_row_profile(self, peptide):
        msa = {"A": MSA("P", ("AG", "GA"), np.zeros((2, 2), dtype=np.uint32), ("AG",), np.zeros((1, 2), np.uint32))}
        input = Boltz2AffinityProcessor().prepare_input(peptide("ALA", "GLY", ligands=("ACT",)), msa=msa).features
        assert input.msa_profile[0, 0, TOKEN_INDEX["A"]] == 0.5
        assert input.affinity_msa_profile[0, 0, TOKEN_INDEX["A"]] == 1

    def test_ambiguous_ligand_refused(self, peptide):
        with pytest.raises(InvalidRequestError, match="request_invalid_positions"):
            Boltz2AffinityProcessor().prepare_input(peptide("ALA", ligands=("ACT", "ACT")))

    def test_ligand_definition(self):
        ligand = standardize_boltz2_affinity_smiles("OCC.[Na+]")
        ethanol = standardize_boltz2_affinity_smiles("CCO")

        assert ligand.component_id == "LIG1"
        assert sorted(ligand.atom_names) == sorted(ethanol.atom_names)

    def test_metalloligand_affinity_scope(self, library, placed):
        def build_mos(mo_charge: object):
            mos = define_component(
                make_items(
                    {"id": "MOS", "type": "NON-POLYMER"},
                    atoms={
                        "atom_id": ("MO", "S", "O1", "O2", "H1"),
                        "type_symbol": ("MO", "S", "O", "O", "H"),
                        "charge": (mo_charge, -1, -2, -2, 0),
                        "pdbx_aromatic_flag": ("N",) * 5,
                        "pdbx_leaving_atom_flag": ("N",) * 5,
                        "pdbx_stereo_config": ("N",) * 5,
                        "pdbx_model_Cartn_x_ideal": (0.202, -0.758, -1.175, 0.840, -1.979),
                        "pdbx_model_Cartn_y_ideal": (0.135, 0.633, 0.674, 1.666, 0.612),
                        "pdbx_model_Cartn_z_ideal": (-0.296, 1.813, -1.050, -0.367, 1.721),
                    },
                    bonds={
                        "atom_id_1": ("MO", "MO", "MO", "S"),
                        "atom_id_2": ("S", "O1", "O2", "H1"),
                        "value_order": ("SING", "DOUB", "DOUB", "SING"),
                        "pdbx_aromatic_flag": ("N",) * 4,
                        "pdbx_stereo_config": ("N",) * 4,
                    },
                ),
                scope=DefinitionScope.ARCHIVE,
            )
            recipe = Recipe(
                {"P": PolymerSequence("polypeptide(L)", ("ALA", "GLY")), "L": Molecule(("MOS",))},
                {"A": "P", "B": "L"},
            )
            system, _, _ = build_system(recipe, library, components={"MOS": mos})
            return placed(system)

        unknown_mos = build_mos("?")
        mo = int(unknown_mos.system.atom_index([AtomSite("B", 0, "MO")])[0])
        prepared, target = Boltz2Processor(dtype=torch.float64).prepare(unknown_mos, target=unknown_mos)
        assert target.coordinates.shape[-2:] == (len(unknown_mos.coordinates), 3)
        mo_slot = int(np.flatnonzero(prepared.context.slots.atom == mo)[0])
        assert float(prepared.features.atom_features[0, mo_slot, 3]) == 0.0
        assert prepared.context.structure.system.formal_charge_state[mo] == state(Resolution.UNKNOWN, Basis.REFERENCE)
        assert prepared.context.record.records.counts() == {"encoding_loss": 1, "prepare_unknown_metal_charge": 1}

        affinity_prepared = Boltz2AffinityProcessor().prepare_input(unknown_mos)
        assert affinity_prepared.features.affinity_mw is None

        known_mos = build_mos(0)
        assert Boltz2Processor().prepare_input(known_mos).context.record.records.counts() == {"encoding_loss": 1}
        assert Boltz2AffinityProcessor().prepare_input(known_mos).features.affinity_mw is None
