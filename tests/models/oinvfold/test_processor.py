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

r"""Behavior of ofoldx.models.oinvfold.processor."""

from __future__ import annotations

from contextlib import nullcontext
from functools import partial

import numpy as np
import pytest
import torch

from ofoldx.data.crop import continuous_crop
from ofoldx.data.molecular import ComponentRef
from ofoldx.data.structure import Structure
from ofoldx.data.tokenization import TOKEN_INDEX
from ofoldx.errors import InvalidRequestError, UnsupportedError
from ofoldx.models.design import PositionSelection
from ofoldx.models.oinvfold import OInvFoldLigandProcessor, OInvFoldPolymerProcessor, OInvFoldPolymerProcessorConfig
from ofoldx.modules.functional import radial_basis


def nucleic_processor(modality: str) -> OInvFoldPolymerProcessor:
    return OInvFoldPolymerProcessor(OInvFoldPolymerProcessorConfig(modality=modality))


class TestOInvFoldPolymerProcessor:
    def test_encodes_protein_rows(self, peptide):
        prepared = OInvFoldPolymerProcessor().prepare_input(peptide("ALA", "MSE", "GLY", ligands=("ACT",)))
        assert prepared.features.sequence_tokens.tolist() == [TOKEN_INDEX[token] for token in "AMG"]
        assert prepared.features.design_mask.all()
        assert prepared.context.scope.rule == "none"
        assert prepared.context.record.records.counts()["encoding_loss"] == 1

    def test_excludes_free_residue(self, peptide):
        prepared = OInvFoldPolymerProcessor().prepare_input(peptide("ALA", "GLY", ligands=("GLY",)))
        assert prepared.features.component_index.tolist() == [0, 1]

    def test_applies_design_selection(self, peptide):
        selection = PositionSelection(components=(ComponentRef("A", 1),))
        prepared = OInvFoldPolymerProcessor().prepare_input(peptide("ALA", "GLY", "ALA"), design=selection)
        assert prepared.features.design_mask.tolist() == [False, True, False]

    def test_refuses_multiple_instances(self, chains):
        with pytest.raises(InvalidRequestError, match="request_invalid_positions"):
            OInvFoldPolymerProcessor().prepare_input(chains("polypeptide(L)", "ALA", "GLY", instances=("A", "B")))

    def test_crop_keeps_designed(self, peptide):
        selection = PositionSelection(components=(ComponentRef("A", 3),))
        prepared = OInvFoldPolymerProcessor().prepare_input(
            peptide("ALA", "GLY", "ALA", "GLY"),
            design=selection,
            cropper=partial(continuous_crop, max_tokens=2),
            generator=np.random.default_rng(1016),
        )
        assert len(prepared.features.design_mask) == 2
        assert prepared.features.component_index[prepared.features.design_mask].tolist() == [3]

    def test_selects_glycosidic_nitrogen(self, chains):
        prepared = nucleic_processor("dna").prepare_input(chains("polydeoxyribonucleotide", "DA", "DA"))
        system = prepared.context.structure.system
        names = system.text("atom", system.atom_symbol[prepared.context.slots.atom]).tolist()
        assert names.count("N9") == 2
        assert "N1" not in names

    @pytest.mark.parametrize(
        ("modality", "polymer_type", "components", "tokens"),
        [
            ("dna", "polyribonucleotide", ("A", "U"), ("DNA_A", "DNA_T")),
            ("rna", "polydeoxyribonucleotide", ("DA", "DT"), ("RNA_A", "RNA_U")),
        ],
    )
    def test_maps_modality_columns(self, chains, modality, polymer_type, components, tokens):
        prepared = nucleic_processor(modality).prepare_input(chains(polymer_type, *components))
        assert prepared.features.sequence_tokens.tolist() == [TOKEN_INDEX[token] for token in tokens]

    def test_refuses_single_row(self, peptide):
        with pytest.raises(UnsupportedError, match="model_capacity"):
            OInvFoldPolymerProcessor().prepare_input(peptide("ALA"))

    @pytest.mark.parametrize(
        ("modality", "polymer_type", "components"),
        [
            ("protein", "polypeptide(L)", ("ALA", "GLY", "SER")),
            ("dna", "polydeoxyribonucleotide", ("DA", "DC", "DG")),
            ("rna", "polyribonucleotide", ("A", "C", "G")),
        ],
    )
    def test_global_edge_identity_transforms(self, chains, modality, polymer_type, components):
        processor = OInvFoldPolymerProcessor(OInvFoldPolymerProcessorConfig(modality=modality), dtype=torch.float64)
        graph = processor.prepare_input(chains(polymer_type, *components)).features.graph
        num_global_edges = graph.global_edge_index.shape[1]
        expected_rotations = torch.eye(3, dtype=torch.float64).unsqueeze(0).expand(num_global_edges, -1, -1)
        expected_translations = torch.zeros((num_global_edges, 3), dtype=torch.float64)
        expected_rbf = radial_basis(
            torch.zeros(num_global_edges, dtype=torch.float64), lower_bound=0.0, upper_bound=50.0, num_bins=16
        )
        torch.testing.assert_close(graph.global_edge_rotations, expected_rotations, atol=0.0, rtol=0.0)
        torch.testing.assert_close(graph.global_edge_translations, expected_translations, atol=0.0, rtol=0.0)
        torch.testing.assert_close(graph.global_edge_rbf, expected_rbf, atol=0.0, rtol=0.0)

    @pytest.mark.parametrize(
        "device",
        [
            "cpu",
            pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")),
        ],
    )
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
    def test_preserves_graph_precision(self, chains, device, dtype):
        structure = chains("polydeoxyribonucleotide", "DA", "DC", "DG")
        processor = OInvFoldPolymerProcessor(OInvFoldPolymerProcessorConfig(modality="dna"), dtype=dtype, device=device)
        context = torch.autocast(device, dtype=dtype) if dtype in (torch.float16, torch.bfloat16) else nullcontext()
        with context:
            graph = processor.prepare_input(structure).features.graph
        assert graph.node_features.shape[0] == 3
        for values in (graph.node_features, graph.edge_features):
            assert values.dtype == dtype
            assert torch.isfinite(values).all()

    @pytest.mark.parametrize("modality", ["dna", "rna"])
    def test_maps_nucleic_target_modality(self, chains, polymers, modality):
        source = chains("polyribonucleotide", "A", "A")
        truth = Structure.unobserved(polymers(("A", "R", ("DG", "DA"))))
        processor = nucleic_processor(modality)
        prepared, target = processor.prepare(source, target=truth)
        prefix = "DNA_" if modality == "dna" else "RNA_"
        assert target.tokens.tolist() == [TOKEN_INDEX[prefix + token] for token in "GA"]
        assert target.mask.all()
        assert prepared.features.sequence_tokens.tolist() == [TOKEN_INDEX[prefix + "A"]] * 2

    def test_masks_partial_truth(self, peptide):
        source, truth = peptide("ALA", "GLY", "LYS"), peptide("GLY", "ALA")
        processor = OInvFoldPolymerProcessor()
        prepared, target = processor.prepare(source, target=truth)
        assert target.mask.tolist() == [True, True, False]
        assert target.tokens[-1] == TOKEN_INDEX["<unk>"]
        assert prepared.features.sequence_tokens.tolist() == [TOKEN_INDEX[token] for token in "AGK"]


class TestOInvFoldLigandProcessor:
    def test_extracts_instance_atoms(self, peptide):
        prepared = OInvFoldLigandProcessor().prepare_input(peptide("ALA", "GLY", ligands=("ACT",)))
        system = prepared.context.structure.system
        ligand = system.component_atom_ptr[2:4]
        assert len(prepared.features.slot_ids) == ligand[1] - ligand[0]
        assert all(slot.startswith("B:0:") for slot in prepared.features.slot_ids)

    def test_refuses_ambiguous_instance(self, peptide):
        with pytest.raises(InvalidRequestError, match="value_invalid"):
            OInvFoldLigandProcessor().prepare_input(peptide("ALA", "GLY", ligands=("ACT", "ACT")))

    def test_validates_numeric_range(self):
        points = torch.tensor([[1e100, 0, 0], [0, 1e100, 0], [0, 0, 1e100]], dtype=torch.float64)
        with pytest.raises(UnsupportedError, match="model_numeric"):
            OInvFoldLigandProcessor().prepare_input(points, slot_ids=("a", "b", "c"))

    def test_global_edge_relative_transforms(self):
        points = torch.tensor(
            [[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 5.0]],
            dtype=torch.float64,
        )
        graph = OInvFoldLigandProcessor(dtype=torch.float64).prepare_input(points, slot_ids=("0", "1", "2", "3")).graph
        centroid = points.mean(dim=0)
        expected_distances = (points - centroid).norm(dim=-1)
        edge_distances = graph.global_edge_translations.norm(dim=-1)
        half = graph.global_edge_index.shape[1] // 2
        torch.testing.assert_close(edge_distances[:half], expected_distances.repeat(3))
        torch.testing.assert_close(edge_distances[half:], expected_distances.repeat(3))
        expected_rbf = radial_basis(edge_distances, lower_bound=0.0, upper_bound=50.0, num_bins=16)
        torch.testing.assert_close(graph.global_edge_rbf, expected_rbf)
        assert not torch.allclose(
            graph.global_edge_rotations,
            torch.eye(3, dtype=torch.float64).unsqueeze(0).expand_as(graph.global_edge_rotations),
        )

    @pytest.mark.parametrize(
        "device",
        [
            "cpu",
            pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")),
        ],
    )
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
    def test_propagates_coordinate_gradients(self, device, dtype, peptide):
        points = torch.tensor(
            [[0.0, 0.0, 0.0], [1.2, 0.1, 0.2], [2.0, 1.0, 0.4], [0.2, 1.8, 0.7]],
            device=device,
            dtype=torch.float64,
            requires_grad=True,
        )
        slots = ("0", "1", "2", "3")
        context_structure = peptide("ALA", "GLY")
        autocast = torch.autocast(device, dtype=dtype) if dtype in (torch.float16, torch.bfloat16) else nullcontext()
        with autocast:
            inputs = OInvFoldLigandProcessor(dtype=dtype, device=device).prepare_input(
                points, slot_ids=slots, context=context_structure
            )
        assert inputs.slot_ids == slots
        graph = inputs.graph
        assert graph.node_features.dtype == dtype
        assert graph.edge_features.dtype == dtype
        loss = graph.node_features.float().sum() + graph.edge_features.float().sum()
        assert torch.isfinite(loss)
        (gradient,) = torch.autograd.grad(loss, points)
        assert torch.isfinite(gradient).all()

    def test_refuses_ligand_supervision(self, peptide):
        structure = peptide("ALA", "GLY", ligands=("ACT",))
        processor = OInvFoldLigandProcessor()
        with pytest.raises(UnsupportedError, match="model_capacity"):
            processor.prepare(structure, target=structure)
