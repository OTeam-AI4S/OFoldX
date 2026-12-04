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

"""Behavior of ofoldx.models.ofold.model."""

from types import SimpleNamespace

import pytest
import torch

from ofoldx.errors import InvalidRequestError
from ofoldx.models.ofold import (
    OFoldConfig,
    OFoldModel,
    OFoldMoEConfig,
    OFoldProcessor,
    OFoldProcessorConfig,
    OFoldTfgGuidance,
)
from ofoldx.models.ofold.model import OFoldExperts, OFoldMoETransition
from ofoldx.modules.transition import Transition
from ofoldx.training import coordinate_batch
from tests.modules import require_oops


@pytest.mark.parametrize("padded", [False, True], ids=["dense", "padded"])
def test_routed_transition_compiles(padded):
    config = OFoldMoEConfig(num_experts=4, top_k=2, hidden_divisor=2)
    layer = OFoldMoETransition(Transition(8, backend="eager"), config, "token").eval()
    hidden = torch.randn(1, 5, 8)
    groups = torch.tensor([[0, 1, 2, 3, 1]])
    mask = torch.tensor([[True, False, True, True, False]]) if padded else None
    if mask is not None:
        hidden = hidden.masked_fill(~mask.unsqueeze(-1), float("nan"))
        groups = groups.masked_fill(~mask, -9)
    routing = SimpleNamespace(token=groups, token_mask=mask, collect_stats=False)

    with torch.no_grad():
        if mask is None:
            expected = layer(hidden, routing=routing)
        else:
            compact = SimpleNamespace(token=groups[mask].unsqueeze(0), token_mask=None, collect_stats=False)
            expected = torch.zeros_like(hidden)
            expected[mask] = layer(hidden[mask].unsqueeze(0), routing=compact).squeeze(0)
        actual = torch.compile(layer, backend="aot_eager", fullgraph=True)(hidden, routing=routing)

    torch.testing.assert_close(actual, expected)


def test_float64_expert_routing():
    config = OFoldMoEConfig(num_experts=2, top_k=1, hidden_divisor=1)
    layer = OFoldExperts(1, 1, config, groups=1, activation="relu").double().eval()
    delta = 2.0**-25
    hidden = torch.ones((1, 1), dtype=torch.float64)
    groups = torch.zeros(1, dtype=torch.long)

    with torch.no_grad():
        # Both scores tie in Float32. Float64 selects the second expert.
        layer.router.weight.copy_(hidden.new_tensor([[1.0], [1.0 + delta]]))
        for expert, output_weight in zip((*layer.experts, layer.shared_expert), (1.0, 2.0 + delta, delta), strict=True):
            expert.input_projection.weight.fill_(1.0)
            expert.intermediate_projection.weight.fill_(1.0)
            expert.output_projection.weight.fill_(output_weight)
        actual = layer(hidden, groups, None)

    torch.testing.assert_close(actual, hidden.new_tensor([[2.0 + 2 * delta]]), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("moe", [None, {"num_experts": 4, "top_k": 2, "hidden_divisor": 2}])
@pytest.mark.parametrize(
    "device,backend",
    [
        ("cpu", "eager"),
        pytest.param("cuda", "oops", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")),
    ],
)
def test_training(peptide, moe, device, backend):
    if backend == "oops":
        require_oops("routed_swiglu", "moe_dispatch", "moe_combine", "grouped_mm")
    config = OFoldConfig(
        single_size=16,
        pair_size=8,
        moe=moe,
        num_recycles=1,
        template={"hidden_size": 8, "num_blocks": 1, "num_distogram_bins": 3},
        trunk={"num_pairformer_blocks": 1, "num_msa_stages": 2},
        denoiser={
            "num_token_encoder_blocks": 1,
            "num_token_encoder_attention_heads": 1,
            "atom_hidden_size": 8,
            "atom_pair_hidden_size": 4,
            "token_hidden_size": 16,
            "num_atom_encoder_blocks": 1,
            "num_atom_encoder_attention_heads": 1,
            "num_atom_decoder_blocks": 1,
            "num_atom_decoder_attention_heads": 1,
            "num_query_atoms": 32,
            "num_key_atoms": 128,
        },
        confidence={"num_pairformer_blocks": 1},
    )
    model = OFoldModel(config).to(device).train().set_backend(backend)
    model.gradient_checkpointing_enable()
    processor = OFoldProcessor.from_model(model, device=device)
    structures = (peptide("ALA", "GLY"), peptide("ALA", "GLY", "SER"))
    samples = []
    for structure in structures:
        prepared, target = processor.prepare(structure, target=structure)
        samples.append((prepared.features, target))
    batch = coordinate_batch(samples)
    result = model(**batch["input"], compute_auxiliary_heads=False)
    assert torch.isfinite(result.coordinates).all()
    result.coordinates.sum().backward()


def test_processor_tfg_guidance_and_cropper(peptide):
    structure = peptide("ALA", "GLY")
    processor = OFoldProcessor(OFoldProcessorConfig(augment_reference_positions=False, min_evidence_chain_length=6))
    assert processor.config.min_evidence_chain_length == 6
    assert processor.prepare_input(structure, tfg_guidance=True).features.tfg_features is not None
    with pytest.raises(InvalidRequestError):
        processor.prepare_input(structure, cropper=object())


@pytest.mark.parametrize("moe", [None, {"num_experts": 2, "top_k": 1, "hidden_divisor": 2}])
def test_tfg_sampling(peptide, moe):
    config = OFoldConfig(
        single_size=16,
        pair_size=8,
        moe=moe,
        num_recycles=1,
        template={"hidden_size": 8, "num_blocks": 1, "num_distogram_bins": 3},
        trunk={"num_pairformer_blocks": 1, "num_msa_stages": 1},
        denoiser={
            "num_token_encoder_blocks": 1,
            "num_token_encoder_attention_heads": 1,
            "atom_hidden_size": 8,
            "atom_pair_hidden_size": 4,
            "token_hidden_size": 16,
            "num_atom_encoder_blocks": 1,
            "num_atom_encoder_attention_heads": 1,
            "num_atom_decoder_blocks": 1,
            "num_atom_decoder_attention_heads": 1,
            "num_query_atoms": 32,
            "num_key_atoms": 128,
        },
        confidence={"num_pairformer_blocks": 1},
    )
    model = OFoldModel(config).eval().set_backend("eager")
    features = OFoldProcessor.from_model(model).prepare_input(peptide("ALA", "GLY"), tfg_guidance=True).features
    guidance = OFoldTfgGuidance(
        rho=0.025,
        num_inner_steps=1,
        num_projection_inner_steps=1,
        num_projection_outer_steps=1,
    )
    output = model.sample(
        features,
        num_samples=1,
        num_sampling_steps=1,
        tfg_guidance=guidance,
        generator=torch.Generator().manual_seed(1016),
    )
    assert torch.isfinite(output.coordinates).all()
