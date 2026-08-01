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

r"""Behavior of ofoldx.models.odesign.objective."""

from __future__ import annotations

from contextlib import nullcontext

import numpy as np
import pytest
import torch

from ofoldx.chemistry.construction import PolymerSequence, Recipe, build_system
from ofoldx.data.molecular import AtomSite, ComponentRef, MonomerType
from ofoldx.data.structure import CoordinateEvidence, Structure
from ofoldx.models.design import PositionSelection
from ofoldx.models.odesign import (
    ODesignLigandProcessor,
    ODesignLoss,
    ODesignOutput,
    ODesignProcessor,
    ODesignProcessorConfig,
    odesign_loss,
    weighted_denoising_loss,
)


@pytest.fixture
def task(peptide):
    processor = ODesignProcessor()
    prepared, truth = processor.prepare(
        peptide("ALA", "GLY"),
        target=peptide("ALA", "GLY"),
        design=PositionSelection(components=(ComponentRef("A", 0),)),
        fixed_atoms=(AtomSite("A", 1, "CA"),),
    )
    return prepared.features, truth


def displaced(features, target) -> ODesignOutput:
    r"""One denoising output half an angstrom off the truth, with flat pair logits."""
    batch, tokens = features.token_mask.shape
    return ODesignOutput(
        single=target.coordinates.new_zeros((batch, tokens, 16)),
        pair=target.coordinates.new_zeros((batch, tokens, tokens, 8)),
        coordinates=(target.coordinates + 0.5)[:, None].clone().requires_grad_(),
        distogram_logits=target.coordinates.new_zeros((batch, tokens, tokens, 4)),
        token_bond_logits=target.coordinates.new_zeros((batch, tokens, tokens, 2)),
        noise_level=target.coordinates.new_ones((batch, 1)),
        batch_size=[batch],
    )


class TestWeightedDenoisingLoss:
    @pytest.mark.parametrize(
        "device",
        [
            "cpu",
            pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")),
        ],
    )
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
    def test_ignores_fixed_atoms(self, task, device, dtype):
        features, target = (value.to(device) for value in task)
        output = displaced(features, target)
        output.coordinates = output.coordinates.to(dtype).detach().requires_grad_()
        context = torch.autocast(device, dtype=dtype) if dtype in (torch.float16, torch.bfloat16) else nullcontext()
        with context:
            loss = weighted_denoising_loss(output, features, target)
        (gradient,) = torch.autograd.grad(loss, output.coordinates)
        fixed = features.fixed_coordinate_mask[0]
        assert bool(torch.isfinite(loss))
        assert bool(torch.isfinite(gradient).all())
        assert not bool(gradient[0, 0][fixed].any())
        assert bool(gradient[0, 0][~fixed].any())

    @pytest.mark.parametrize("observed", [True, False])
    def test_scores_observed_linkers(self, library, placed, observed):
        source_system, _, _ = build_system(
            Recipe({"R": PolymerSequence("polyribonucleotide", ("N", "N"))}, {"A": "R"}), library
        )
        target_system, _, _ = build_system(
            Recipe({"R": PolymerSequence("polyribonucleotide", ("A", "C"))}, {"A": "R"}), library
        )
        target = placed(target_system)
        atom = int(target_system.atom_index([AtomSite("A", 0, "N9")])[0])
        if not observed:
            arrays = target.build()
            arrays.columns["coordinates"][atom] = 0
            arrays.columns["coordinate_evidence"][atom] = CoordinateEvidence.NONE
            target = Structure.from_arrays(target_system, arrays)
        processor = ODesignProcessor(ODesignProcessorConfig(artifact="nucleic_acid_rigid"))
        prepared, truth = processor.prepare(Structure.unobserved(source_system), target=target)
        slots = prepared.context.slots
        row = int(np.flatnonzero((slots.token == 0) & (slots.atom < 0))[0])
        coordinates = truth.coordinates[:, None].expand(-1, 2, -1, -1).clone()
        coordinates[0, :, row] += torch.tensor([1.0, 2.0, 3.0])
        coordinates.requires_grad_()
        token_count = prepared.features.token_mask.shape[-1]
        output = ODesignOutput(
            single=torch.zeros(1, token_count, 16),
            pair=torch.zeros(1, token_count, token_count, 8),
            coordinates=coordinates,
            distogram_logits=torch.zeros(1, token_count, token_count, 4),
            token_bond_logits=torch.zeros(1, token_count, token_count, 2),
            noise_level=torch.ones(1, 2),
            batch_size=[1],
        )
        loss = weighted_denoising_loss(output, prepared.features, truth)
        (gradient,) = torch.autograd.grad(loss, coordinates)
        assert bool(torch.isfinite(loss))
        assert bool((gradient[0, :, row].abs().sum(dim=-1) > 0).all()) is observed

    def test_ignores_unobserved_target(self, task):
        features, truth = task
        truth.coordinate_mask.zero_()
        output = displaced(features, truth)
        loss = weighted_denoising_loss(output, features, truth)
        (gradient,) = torch.autograd.grad(loss, output.coordinates)
        assert torch.isnan(loss)
        assert not gradient.any()


class TestODesignLoss:
    def test_nan_for_inapplicable_terms(self, task):
        features, target = task
        output = displaced(features, target)
        total, losses = odesign_loss(output, features, target, num_distogram_bins=4)
        module_total = ODesignLoss(num_distogram_bins=4)(output, features, target)
        torch.testing.assert_close(module_total, total)
        assert bool(torch.isfinite(total))
        assert bool(torch.isnan(losses["covalent_bond_distance_loss"]))
        assert bool(torch.isnan(losses["token_bond_loss"]))

    def test_scores_ligand_bonds(self, peptide):
        prepared, target = ODesignLigandProcessor().prepare(
            peptide("ALA", "GLY"),
            target=peptide("ALA", "GLY", ligands=("ACT",)),
            generated_target_instance_ids=("B",),
        )
        features = prepared.features
        _, losses = odesign_loss(displaced(features, target), features, target, num_distogram_bins=4)
        assert torch.isfinite(losses["token_bond_loss"])

    def test_partitions_batched_terms(self, peptide):
        prepared, target = ODesignLigandProcessor().prepare(
            peptide("ALA", "GLY"),
            target=peptide("ALA", "GLY", ligands=("ACT",)),
            generated_target_instance_ids=("B",),
        )
        features = prepared.features
        partial = target.clone()
        observed_ligand = target.coordinate_mask.bool() & features.atom_monomer.eq(MonomerType.NONE)
        atom = observed_ligand[0].nonzero()[0, 0]
        partial.coordinate_mask[observed_ligand] = False
        partial.coordinate_mask[0, atom] = True
        scale = target.coordinates.new_tensor(1.1, requires_grad=True)

        def evaluate(item, truth):
            output = displaced(item, truth)
            output.coordinates = output.coordinates.detach() * scale
            return odesign_loss(output, item, truth, num_distogram_bins=4)

        full, full_terms = evaluate(features, target)
        sparse, sparse_terms = evaluate(features, partial)
        for example in (features, target, partial):
            example.auto_batch_size_(batch_dims=1)
        batch, terms = evaluate(torch.cat((features, features)), torch.cat((target, partial)))
        name = "covalent_bond_distance_loss"
        assert full_terms[name] > 0
        assert sparse_terms[name].isnan()
        torch.testing.assert_close(terms[name], full_terms[name])
        expected = (full + sparse) / 2
        torch.testing.assert_close(batch, expected)
        torch.testing.assert_close(torch.autograd.grad(batch, scale)[0], torch.autograd.grad(expected, scale)[0])
