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

r"""Behavior of ofoldx.models.training."""

from __future__ import annotations

import pytest
import torch

from ofoldx.data.structure import Structure
from ofoldx.data.tokenization import TOKENS
from ofoldx.errors import InvalidRequestError
from ofoldx.models.alphafold3 import AlphaFold3Config, AlphaFold3Model, AlphaFold3Processor, AlphaFold3TemplateFeatures
from ofoldx.models.opendde1 import OpenDDE1Config, OpenDDE1Model, OpenDDE1Processor
from ofoldx.models.proteinmpnn import ProteinMpnnConfig, ProteinMpnnInput, ProteinMpnnModel
from ofoldx.models.protenix import ProtenixProcessor, ProtenixTemplateFeatures
from ofoldx.models.targets import SequenceTarget
from ofoldx.models.training import collate, coordinate_batch, denoising_criterion, sequence_batch
from ofoldx.modules.mpnn import MpnnSequenceLoss


def protein_input(
    length: int,
    *,
    ca_only: bool = False,
    tied_group_ids: tuple[int, ...] | None = None,
    design_mask: tuple[bool, ...] | None = None,
) -> ProteinMpnnInput:
    if tied_group_ids is None:
        tied_group_ids = tuple(range(length))
    if design_mask is None:
        design_mask = (True,) * length
    return ProteinMpnnInput(  # type: ignore[call-arg]
        backbone_coordinates=torch.randn(1, length, 3) if ca_only else torch.randn(1, length, 4, 3),
        sequence_tokens=(torch.arange(length).remainder(20) + TOKENS.index("A")).unsqueeze(0),
        residue_mask=torch.ones(1, length, dtype=torch.bool),
        residue_index=torch.arange(length).unsqueeze(0),
        chain_index=torch.zeros(1, length, dtype=torch.int64),
        design_mask=torch.tensor(design_mask, dtype=torch.bool).unsqueeze(0),
        component_index=torch.arange(length).unsqueeze(0),
        tied_group_ids=torch.tensor(tied_group_ids).unsqueeze(0),
        batch_size=[],
    )


def sequence_sample(features: ProteinMpnnInput, *, tokens=None, mask=None):
    return features, SequenceTarget(
        features.sequence_tokens.clone() if tokens is None else tokens,
        torch.ones_like(features.sequence_tokens, dtype=torch.bool) if mask is None else mask,
    )


class TestCollate:
    @pytest.mark.parametrize(
        ("processor", "template_type"),
        [
            (AlphaFold3Processor, AlphaFold3TemplateFeatures),
            (ProtenixProcessor, ProtenixTemplateFeatures),
        ],
        ids=["alphafold3", "protenix"],
    )
    @pytest.mark.parametrize("with_templates", [False, True])
    def test_ragged_structure_inputs(self, peptide, processor, template_type, with_templates) -> None:
        inputs = [
            processor().prepare_input(peptide(*components)).features for components in (("ALA", "GLY"), ("GLY",) * 3)
        ]
        if with_templates:
            for item in inputs:
                length = item.token_mask.shape[-1]
                item.template_features = template_type(
                    distogram=torch.randn(1, 4, length, length, 39),
                    pseudo_beta_mask=torch.rand(1, 4, length, length) > 0.5,
                    residue_type_ids=torch.randint(32, (1, 4, length)),
                    unit_vector=torch.randn(1, 4, length, length, 3),
                    backbone_frame_mask=torch.rand(1, 4, length, length) > 0.5,
                    batch_size=[1],
                )
        batch = collate(inputs)
        assert [len(tokens) for tokens in batch.token_mask] == [2, 3]
        for index, item in enumerate(inputs):
            torch.testing.assert_close(batch.reference_positions[index], item.reference_positions[0])
            if with_templates:
                torch.testing.assert_close(
                    batch.template_features.residue_type_ids[index], item.template_features.residue_type_ids[0]
                )
                torch.testing.assert_close(
                    batch.template_features.unit_vector[index], item.template_features.unit_vector[0]
                )

    def test_inconsistent_optional_rejected(self) -> None:
        with pytest.raises(ValueError, match="consistent optional fields"):
            collate([None, torch.ones(1, 2)])


class TestSequenceBatch:
    def test_ragged_sequence_batch(self) -> None:
        samples = [sequence_sample(protein_input(length)) for length in (2, 3)]
        batch = sequence_batch(samples)

        features = batch["input"]
        target = batch["target"]["target"]
        for index, (original, truth) in enumerate(samples):
            torch.testing.assert_close(features.sequence_tokens[index], original.sequence_tokens[0])
            torch.testing.assert_close(features.backbone_coordinates[index], original.backbone_coordinates[0])
            torch.testing.assert_close(target.tokens[index], truth.tokens[0])
        assert batch["loss_normalizer"] == 5

    def test_separate_sequence_truth(self) -> None:
        features = protein_input(3)
        original = features.sequence_tokens.clone()
        backbone = features.backbone_coordinates.clone()
        tokens = original.flip(-1)
        mask = torch.tensor([[True, False, True]])
        batch = sequence_batch([sequence_sample(features, tokens=tokens, mask=mask)])

        torch.testing.assert_close(batch["input"].sequence_tokens, original)
        torch.testing.assert_close(batch["input"].backbone_coordinates, backbone)
        torch.testing.assert_close(features.sequence_tokens, original)
        torch.testing.assert_close(features.backbone_coordinates, backbone)
        torch.testing.assert_close(batch["target"]["target"].tokens, tokens)
        torch.testing.assert_close(batch["target"]["target"].mask, mask)
        assert batch["loss_normalizer"] == 2

    def test_empty_designable_rejected(self) -> None:
        sample = sequence_sample(protein_input(2, design_mask=(False, False)))
        with pytest.raises(ValueError, match="no known designable residue"):
            sequence_batch([sample])

    @pytest.mark.parametrize(("device", "ca_only"), [("cpu", False), ("cuda", False), ("cuda", True)])
    def test_ragged_forward_backward(self, device: str, ca_only: bool) -> None:
        if device == "cuda" and not torch.cuda.is_available():
            pytest.skip("requires CUDA")
        inputs = (
            protein_input(3, ca_only=ca_only, tied_group_ids=(0, 1, 0), design_mask=(True, True, False)).to(device),
            protein_input(
                5, ca_only=ca_only, tied_group_ids=(0, 1, 2, 1, 3), design_mask=(True, True, True, False, True)
            ).to(device),
        )
        model = ProteinMpnnModel(
            ProteinMpnnConfig(
                {
                    "hidden_size": 8,
                    "num_encoder_blocks": 1,
                    "num_decoder_blocks": 1,
                    "num_neighbors": 4,
                    "dropout": 0.0,
                    "ca_only": ca_only,
                }
            )
        ).to(device)
        batch = sequence_batch([sequence_sample(item) for item in inputs])
        features = batch["input"]
        target = batch["target"]["target"]
        output = model(features, coordinate_noise=0.05, generator=torch.Generator(device=device).manual_seed(1016))
        mask = features.residue_mask & features.design_mask & target.mask
        loss = MpnnSequenceLoss(label_smoothing=0.0)(output.logits, target.tokens, mask)

        assert [logits.shape for logits in output.logits] == [(3, len(TOKENS)), (5, len(TOKENS))]
        assert torch.isfinite(loss)
        loss.backward()
        gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
        assert gradients and all(torch.isfinite(gradient).all() for gradient in gradients)

    @pytest.mark.parametrize("bad_coeff", [-0.5, 1.5, float("nan"), float("inf")])
    def test_sample_rejects_invalid_pssm_coefficients(self, bad_coeff: float) -> None:
        model = ProteinMpnnModel(
            ProteinMpnnConfig(
                {"hidden_size": 8, "num_encoder_blocks": 1, "num_decoder_blocks": 1, "num_neighbors": 3, "dropout": 0.0}
            )
        ).eval()
        features = protein_input(3)
        features.pssm_probabilities = torch.full((1, 3, len(TOKENS)), 1.0 / len(TOKENS))
        features.pssm_coefficients = torch.tensor([[0.5, bad_coeff, 1.0]])
        with pytest.raises(InvalidRequestError, match="pssm_coefficients"):
            model.sample(features, pssm_mixture=0.5)


class TestCoordinateBatch:
    def test_resolved_atom_mask(self, peptide) -> None:
        processor = AlphaFold3Processor()
        samples = []
        for components in (("ALA", "GLY"), ("GLY", "ALA", "GLY")):
            structure = peptide(*components)
            prepared, target = processor.prepare(structure, target=structure)
            samples.append((prepared.features, target))

        batch = coordinate_batch(samples)

        assert batch["loss_normalizer"] == 2
        assert [int(resolved.sum()) for resolved in batch["target"]] == [
            int(sample[0].atom_mask.sum()) for sample in samples
        ]

    def test_unresolved_structure_rejected(self, peptide) -> None:
        processor = AlphaFold3Processor()
        structure = peptide("ALA", "GLY")
        unobserved = Structure.unobserved(structure.system)
        prepared, target = processor.prepare(structure, target=unobserved)

        with pytest.raises(ValueError, match="resolved atom to score"):
            coordinate_batch([(prepared.features, target)])

    def test_ragged_forward_backward(self, peptide) -> None:
        model = (
            AlphaFold3Model(
                AlphaFold3Config(
                    single_size=16,
                    pair_size=8,
                    num_recycles=1,
                    template={"hidden_size": 8, "num_blocks": 1},
                    trunk={"num_pairformer_blocks": 1, "num_msa_stages": 1},
                    denoiser={
                        "token_hidden_size": 16,
                        "num_token_encoder_blocks": 1,
                        "num_token_encoder_attention_heads": 4,
                        "num_atom_encoder_blocks": 1,
                        "num_atom_decoder_blocks": 1,
                    },
                    confidence={"num_pairformer_blocks": 1},
                )
            )
            .set_backend("eager")
            .train()
        )
        processor = AlphaFold3Processor.from_model(model)
        samples = [
            processor.prepare(structure, target=structure)
            for structure in (peptide("ALA", "GLY"), peptide("ALA", "GLY", "SER"))
        ]
        batch = coordinate_batch([(prepared.features, target) for prepared, target in samples])
        output = model(**batch["input"], compute_auxiliary_heads=False)
        loss = denoising_criterion(model, processor)(output, batch["target"])
        assert torch.isfinite(loss)
        loss.backward()
        assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())

    @torch.no_grad()
    def test_ragged_variable_msa_depth(self, peptide) -> None:
        model = (
            OpenDDE1Model(
                OpenDDE1Config(
                    single_size=16,
                    pair_size=8,
                    atom_token_size=16,
                    diffusion_pair_size=8,
                    num_recycles=1,
                    trunk={
                        "num_pairformer_blocks": 1,
                        "num_pair_attention_heads": 4,
                        "triangle_attention_head_size": 4,
                        "num_msa_stages": 1,
                    },
                    template={"hidden_size": 8, "num_blocks": 1, "num_distogram_bins": 3},
                    structural_tokens={"num_refiner_blocks": 1, "num_pair_attention_heads": 4},
                    denoiser={
                        "num_token_encoder_blocks": 1,
                        "num_atom_encoder_blocks": 1,
                        "num_atom_decoder_blocks": 1,
                    },
                    confidence={"num_pairformer_blocks": 1, "num_pair_attention_heads": 4},
                )
            )
            .set_backend("eager")
            .eval()
        )
        processor = OpenDDE1Processor.from_model(model)
        samples = []
        for structure in (peptide("ALA", "GLY"), peptide("ALA", "GLY", "LYS")):
            prepared, target = processor.prepare(structure, target=structure)
            samples.append((prepared.features, target))
        residue = samples[1][0].residue
        residue.msa_tokens = torch.cat([residue.msa_tokens.roll(i, -1) for i in range(3)], dim=1)
        residue.msa_deletion_counts = torch.arange(3).view(1, 3, 1).expand_as(residue.msa_tokens)
        actual = model(*collate(samples), generator=torch.Generator().manual_seed(1016))
        for pair, sample in zip(actual.pair, samples, strict=True):
            expected = model(*sample, generator=torch.Generator().manual_seed(1016))
            torch.testing.assert_close(pair, expected.pair[0])
