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

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from ofoldx.data.tokenization import TOKENS
from ofoldx.models.alphafold3 import AlphaFold3Processor, AlphaFold3TemplateFeatures
from ofoldx.models.boltzgen.training import collate_boltzgen_denoising, collate_boltzgen_inverse_folding
from ofoldx.models.odesign.training import collate_odesign
from ofoldx.models.proteinmpnn import ProteinMpnnConfig, ProteinMpnnInput, ProteinMpnnModel
from ofoldx.models.protenix import ProtenixProcessor, ProtenixTemplateFeatures
from ofoldx.models.targets import SequenceTarget
from ofoldx.modules.mpnn import MpnnSequenceLoss
from ofoldx.training import collate, sequence_batch


def _protein_input(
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


def _sequence_sample(input, *, tokens=None, mask=None):
    return input, SequenceTarget(
        input.sequence_tokens.clone() if tokens is None else tokens,
        torch.ones_like(input.sequence_tokens, dtype=torch.bool) if mask is None else mask,
    )


def test_collate_sequence_ragged() -> None:
    samples = [_sequence_sample(_protein_input(length)) for length in (2, 3)]
    batch = sequence_batch(samples)

    input = batch["input"]
    target = batch["target"]["target"]
    for index, (original, truth) in enumerate(samples):
        torch.testing.assert_close(input.sequence_tokens[index], original.sequence_tokens[0])
        torch.testing.assert_close(input.backbone_coordinates[index], original.backbone_coordinates[0])
        torch.testing.assert_close(target.tokens[index], truth.tokens[0])
    assert batch["loss_normalizer"] == 5


@pytest.mark.parametrize(("device", "ca_only"), [("cpu", False), ("cuda", False), ("cuda", True)])
def test_ragged_training(device: str, ca_only: bool) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    inputs = (
        _protein_input(
            3,
            ca_only=ca_only,
            tied_group_ids=(0, 1, 0),
            design_mask=(True, True, False),
        ).to(device),
        _protein_input(
            5,
            ca_only=ca_only,
            tied_group_ids=(0, 1, 2, 1, 3),
            design_mask=(True, True, True, False, True),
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
    batch = sequence_batch([_sequence_sample(input) for input in inputs])
    features = batch["input"]
    target = batch["target"]["target"]
    output = model(
        features,
        coordinate_noise=0.05,
        generator=torch.Generator(device=device).manual_seed(1016),
    )
    mask = features.residue_mask & features.design_mask & target.mask
    loss = MpnnSequenceLoss(label_smoothing=0.0)(output.logits, target.tokens, mask)

    assert [logits.shape for logits in output.logits] == [(3, len(TOKENS)), (5, len(TOKENS))]
    assert torch.isfinite(loss)
    loss.backward()
    gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
    assert gradients and all(torch.isfinite(gradient).all() for gradient in gradients)


def test_collate_boltzgen_denoising_mask() -> None:
    input = SimpleNamespace(
        atom_mask=torch.tensor([[True, True, True, True]]),
        atom_index=torch.full((1, 4), -1),
    )
    target = SimpleNamespace(
        coordinate_mask=torch.tensor([[True, False, True, True]]),
        coordinate_atom_index=torch.tensor([[2, 0, -1, 1]]),
    )

    batch = collate_boltzgen_denoising([(input, target)])

    assert torch.equal(batch["target"], torch.tensor([[True, True, False, False]]))
    assert batch["loss_normalizer"] == 1


def test_boltzgen_inverse_folding_mask() -> None:
    input = SimpleNamespace(
        token_mask=torch.tensor([[True, True, True, False]]),
        token_resolved_mask=torch.tensor([[True, False, True, True]]),
        design_mask=torch.tensor([[True, True, False, True]]),
    )
    tokens = torch.tensor([[TOKENS.index(token) for token in "ACDE"]])
    mask = torch.tensor([[True, False, True, True]])
    target = SequenceTarget(tokens.clone(), mask.clone())

    batch = collate_boltzgen_inverse_folding([(input, target)])

    torch.testing.assert_close(batch["target"]["target"].tokens, tokens)
    torch.testing.assert_close(batch["target"]["target"].mask, mask)
    assert batch["loss_normalizer"] == 1


def test_collate_odesign_mask() -> None:
    input = SimpleNamespace(
        atom_mask=torch.tensor([[True, True, True, False]]),
        fixed_coordinate_mask=torch.tensor([[True, False, False, False]]),
    )
    target = SimpleNamespace(coordinate_mask=torch.tensor([[True, True, False, True]]))

    batch = collate_odesign([(input, target)])

    assert batch["loss_normalizer"] == 1


def test_collate_odesign_empty() -> None:
    input = SimpleNamespace(
        atom_mask=torch.tensor([[True, True]]),
        fixed_coordinate_mask=torch.tensor([[True, False]]),
    )
    target = SimpleNamespace(coordinate_mask=torch.tensor([[True, False]]))

    with pytest.raises(ValueError, match="no resolved generated atom"):
        collate_odesign([(input, target)])


@pytest.mark.parametrize(
    "processor, collate, features",
    [
        (AlphaFold3Processor, collate, AlphaFold3TemplateFeatures),
        (ProtenixProcessor, collate, ProtenixTemplateFeatures),
    ],
    ids=["alphafold3", "protenix"],
)
@pytest.mark.parametrize("with_templates", [False, True])
def test_structure_inputs_ragged(peptide, processor, collate, features, with_templates) -> None:
    inputs = [processor().prepare_input(peptide(*components)).features for components in (("ALA", "GLY"), ("GLY",) * 3)]
    if with_templates:
        for input in inputs:
            length = input.token_mask.shape[-1]
            input.template_features = features(
                distogram=torch.randn(1, 4, length, length, 39),
                pseudo_beta_mask=torch.rand(1, 4, length, length) > 0.5,
                residue_type_ids=torch.randint(32, (1, 4, length)),
                unit_vector=torch.randn(1, 4, length, length, 3),
                backbone_frame_mask=torch.rand(1, 4, length, length) > 0.5,
                batch_size=[1],
            )
    batch = collate(inputs)
    assert [len(tokens) for tokens in batch.token_mask] == [2, 3]
    for index, input in enumerate(inputs):
        torch.testing.assert_close(batch.reference_positions[index], input.reference_positions[0])
        if with_templates:
            torch.testing.assert_close(
                batch.template_features.residue_type_ids[index], input.template_features.residue_type_ids[0]
            )
            torch.testing.assert_close(
                batch.template_features.unit_vector[index], input.template_features.unit_vector[0]
            )


def test_separate_sequence_truth() -> None:
    input = _protein_input(3)
    original = input.sequence_tokens.clone()
    backbone = input.backbone_coordinates.clone()
    tokens = original.flip(-1)
    mask = torch.tensor([[True, False, True]])
    batch = sequence_batch([_sequence_sample(input, tokens=tokens, mask=mask)])

    torch.testing.assert_close(batch["input"].sequence_tokens, original)
    torch.testing.assert_close(batch["input"].backbone_coordinates, backbone)
    torch.testing.assert_close(input.sequence_tokens, original)
    torch.testing.assert_close(input.backbone_coordinates, backbone)
    torch.testing.assert_close(batch["target"]["target"].tokens, tokens)
    torch.testing.assert_close(batch["target"]["target"].mask, mask)
    assert batch["loss_normalizer"] == 2
