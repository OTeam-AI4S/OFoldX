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

r"""Behavior of ofoldx.models.odesign.pipeline."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from ofoldx.chemistry.construction import PolymerSequence, Recipe, RecipeBond, build_system
from ofoldx.data.molecular import AtomSite, BondKind, ComponentRef
from ofoldx.data.structure import CoordinateEvidence, Structure
from ofoldx.errors import InvalidRequestError, UnsupportedError
from ofoldx.models.conditions import AllowedResidueIdentities
from ofoldx.models.design import PositionSelection
from ofoldx.models.grnade import GrnadeConfig, GrnadeModel, GrnadePipeline, GrnadeProcessor
from ofoldx.models.ligandmpnn import LigandMpnnConfig, LigandMpnnModel, LigandMpnnPipeline, LigandMpnnProcessor
from ofoldx.models.odesign import (
    ODesignBackbonePipeline,
    ODesignDnaPipeline,
    ODesignLigandCoordinatePipeline,
    ODesignLigandProcessor,
    ODesignProcessor,
    ODesignProcessorConfig,
    ODesignProteinPipeline,
    ODesignRnaPipeline,
)
from ofoldx.models.oinvfold import (
    OInvFoldPolymerConfig,
    OInvFoldPolymerModel,
    OInvFoldPolymerPipeline,
    OInvFoldPolymerProcessor,
    OInvFoldPolymerProcessorConfig,
)
from ofoldx.models.proteinmpnn import ProteinMpnnConfig, ProteinMpnnModel, ProteinMpnnPipeline, ProteinMpnnProcessor

FIRST = PositionSelection(components=(ComponentRef("A", 0),))


@pytest.fixture
def nucleic_backbone(odesign_model) -> ODesignBackbonePipeline:
    processor = ODesignProcessor(ODesignProcessorConfig(artifact="nucleic_acid_rigid"))
    return ODesignBackbonePipeline(model=odesign_model, processor=processor)


@pytest.fixture
def rna_pipeline(nucleic_backbone) -> ODesignRnaPipeline:
    config = GrnadeConfig(
        node_hidden_scalar_size=8,
        node_hidden_vector_size=2,
        edge_hidden_scalar_size=8,
        edge_hidden_vector_size=2,
        num_blocks=1,
        dropout=0.0,
    )
    inverse_folder = GrnadePipeline(model=GrnadeModel(config).eval(), processor=GrnadeProcessor())
    return ODesignRnaPipeline(backbone=nucleic_backbone, inverse_folder=inverse_folder)


def inverse_folder(modality: str) -> OInvFoldPolymerPipeline:
    config = OInvFoldPolymerConfig(
        modality=modality, hidden_size=16, decoder_hidden_size=32, num_encoder_blocks=1, num_virtual_atoms=2
    )
    return OInvFoldPolymerPipeline(
        model=OInvFoldPolymerModel(config).eval(),
        processor=OInvFoldPolymerProcessor(OInvFoldPolymerProcessorConfig(modality=modality)),
    )


def sample(component, prepared):
    output = component.forward(
        prepared, num_samples=2, num_sampling_steps=1, generator=torch.Generator().manual_seed(1016)
    )
    return component.postprocess(prepared, output)


class TestODesignBackbonePipeline:
    def test_preserves_fixed_atoms(self, odesign_model, peptide):
        source = peptide("ALA", "GLY")
        fixed = AtomSite("A", 1, "CA")
        processor = ODesignProcessor(ODesignProcessorConfig(artifact="protein_rigid"))
        component = ODesignBackbonePipeline(model=odesign_model, processor=processor)
        prepared = component.prepare(source, design=FIRST, fixed_atoms=(fixed,))
        index = source.system.atom_index((fixed,))[0]
        for prediction in sample(component, prepared):
            np.testing.assert_array_equal(prediction.structure.coordinates[index], source.coordinates[index])

    @pytest.mark.parametrize(("polymer", "unknown"), [("polyribonucleotide", "N"), ("polydeoxyribonucleotide", "DN")])
    def test_reports_unbound_linkers(self, nucleic_backbone, library, polymer, unknown):
        recipe = Recipe({"R": PolymerSequence(polymer, (unknown, unknown))}, {"A": "R"})
        system, _, _ = build_system(recipe, library)
        prepared = nucleic_backbone.prepare(Structure.unobserved(system))

        for prediction in sample(nucleic_backbone, prepared):
            assert tuple(prediction.unbound_linkers) == (ComponentRef("A", 0), ComponentRef("A", 1))
            assert len(prediction.structure.coordinates) == len(system.atom_symbol)


class TestODesignLigandCoordinatePipeline:
    def test_returns_requested_slots(self, odesign_model, peptide):
        component = ODesignLigandCoordinatePipeline(model=odesign_model, processor=ODesignLigandProcessor())
        prepared = component.prepare(peptide("ALA", "GLY"), generated_atoms=3)
        samples, _ = sample(component, prepared)
        assert len(samples) == 2
        for prediction in samples:
            assert prediction.slot_ids == ("0", "1", "2")
            assert np.isfinite(prediction.coordinates).all()


class TestODesignPolymerPipeline:
    @pytest.mark.parametrize("options", [{"num_seeds": 0}, {"seeds": ()}])
    def test_refuses_empty_seeds(self, rna_pipeline, library, options):
        recipe = Recipe({"R": PolymerSequence("polyribonucleotide", ("A", "U"))}, {"A": "R"})
        system, _, _ = build_system(recipe, library)
        with pytest.raises(InvalidRequestError, match="seeds"):
            rna_pipeline.design(Structure.unobserved(system), library=library, **options)

    @pytest.mark.parametrize("selected", [("B",), ("A", "B")])
    def test_designs_selected_chains(self, rna_pipeline, library, placed, selected):
        recipe = Recipe({"R": PolymerSequence("polyribonucleotide", ("A", "U"))}, {"A": "R", "B": "R"})
        system, _, _ = build_system(recipe, library)
        source = placed(system)
        fixed = AtomSite("B", 0, "C1'")
        result = rna_pipeline(
            source,
            design=PositionSelection(instances=selected),
            fixed_atoms=(fixed,),
            num_sampling_steps=1,
            seed=1016,
            library=library,
        )
        (candidate,) = result.candidates
        assert len(candidate.records) == len(selected)
        target = candidate.structure
        original_atom = source.system.atom_index((fixed,))[0]
        target_atom = target.system.atom_index((fixed,))[0]
        np.testing.assert_array_equal(target.coordinates[target_atom], source.coordinates[original_atom])

    def test_assigns_dna_linkers(self, nucleic_backbone, library):
        pipeline = ODesignDnaPipeline(backbone=nucleic_backbone, inverse_folder=inverse_folder("dna"))
        recipe = Recipe({"R": PolymerSequence("polydeoxyribonucleotide", ("DN", "DN"))}, {"A": "R"})
        system, _, _ = build_system(recipe, library)
        result = pipeline(Structure.unobserved(system), num_sampling_steps=1, seed=1016, library=library)
        target = result.candidates[0].structure
        identities = target.system.text("component", target.system.component_symbol)
        for position, identity in enumerate(identities):
            name = "N9" if identity in ("DA", "DG") else "N1"
            atom = target.system.atom_index((AtomSite("A", position, name),))[0]
            assert atom >= 0
            assert target.coordinate_evidence[atom] == CoordinateEvidence.GENERATED

    def test_rejects_wrong_modality(self, nucleic_backbone):
        with pytest.raises(InvalidRequestError, match="value_invalid"):
            ODesignDnaPipeline(backbone=nucleic_backbone, inverse_folder=inverse_folder("protein"))

    @pytest.mark.parametrize("same_chain", [False, True])
    def test_handles_modified_rna_context(self, rna_pipeline, library, inosine_components, placed, same_chain):
        if same_chain:
            recipe = Recipe({"R": PolymerSequence("polyribonucleotide", ("A", "I"))}, {"A": "R"})
            design = FIRST
        else:
            recipe = Recipe(
                {
                    "R": PolymerSequence("polyribonucleotide", ("A", "U")),
                    "I": PolymerSequence("polyribonucleotide", ("I",)),
                },
                {"A": "I", "B": "R"},
            )
            design = PositionSelection(instances=("B",))
        system, _, _ = build_system(recipe, library, inosine_components)
        source = placed(system)
        options = {"design": design, "num_sampling_steps": 1, "seed": 1016, "library": library}
        if same_chain:
            with pytest.raises(UnsupportedError, match="model_capacity"):
                rna_pipeline(source, **options)
        else:
            (candidate,) = rna_pipeline(source, **options).candidates
            target = candidate.structure.system
            assert target.text("component", target.component_symbol)[0] == "I"

    def test_rejects_disulfide_break(self, odesign_model, library, placed):
        class AlanineDesigner(ProteinMpnnPipeline):
            def design(self, structure, **options):
                condition = AllowedResidueIdentities((ComponentRef("A", 0),), frozenset({"ALA"}))
                return super().design(structure, conditions=(condition,), **options)

        bond = RecipeBond(AtomSite("A", 0, "SG"), AtomSite("B", 0, "SG"), 1, BondKind.COVALENT, (("HG",), ("HG",)))
        recipe = Recipe({"P": PolymerSequence("polypeptide(L)", ("CYS", "CYS"))}, {"A": "P", "B": "P"}, (bond,))
        system, _, _ = build_system(recipe, library)
        processor = ODesignProcessor(ODesignProcessorConfig(artifact="protein_rigid"))
        backbone = ODesignBackbonePipeline(model=odesign_model, processor=processor)
        config = ProteinMpnnConfig(
            hidden_size=8, num_encoder_blocks=1, num_decoder_blocks=1, num_neighbors=2, dropout=0.0
        )
        model = ProteinMpnnModel(config).eval()
        protein = AlanineDesigner(model=model, processor=ProteinMpnnProcessor.from_model(model))
        with torch.device("meta"):
            ligand = LigandMpnnPipeline(model=LigandMpnnModel(LigandMpnnConfig()), processor=LigandMpnnProcessor())
        pipeline = ODesignProteinPipeline(
            backbone=backbone, protein_inverse_folder=protein, ligand_inverse_folder=ligand
        )

        with pytest.raises(UnsupportedError, match="design_breaks_connection"):
            pipeline(
                placed(system),
                design=FIRST,
                fixed_atoms=(AtomSite("A", 0, "CA"),),
                num_sampling_steps=1,
                seed=1016,
                library=library,
            )
