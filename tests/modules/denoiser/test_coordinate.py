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

from dataclasses import replace
from typing import cast

import pytest
import torch
from danling.tensors import NestedTensor

from ofoldx.modules.denoiser import CoordinateDenoiser
from ofoldx.modules.diffusion import (
    CoordinateDenoiseContext,
    CoordinateDenoisingInput,
    CoordinateEdmSampler,
    EdmScheduler,
)
from ofoldx.modules.embedding.position import RelativePositionBuckets, generate_relative_position_features


def _coordinate_denoiser(backend: str = "eager") -> CoordinateDenoiser:
    return CoordinateDenoiser(
        num_encoder_blocks=1,
        num_encoder_attention_heads=2,
        sigma_data=1.0,
        atom_hidden_size=8,
        atom_pair_hidden_size=4,
        token_hidden_size=8,
        single_size=4,
        pair_size=3,
        token_feature_size=2,
        atom_feature_size=5,
        num_atom_encoder_blocks=1,
        num_atom_encoder_attention_heads=2,
        num_atom_decoder_blocks=1,
        num_atom_decoder_attention_heads=2,
        num_query_atoms=2,
        num_key_atoms=4,
        backend=backend,
    )


def _coordinate_context(
    model: CoordinateDenoiser,
    *,
    batch: int,
    atoms: int = 4,
    tokens: int = 2,
) -> CoordinateDenoiseContext:
    reference_positions = torch.randn(batch, atoms, 3)
    atom_mask = torch.ones(batch, atoms, dtype=torch.bool)
    local_geometry = model.windowing(
        reference_positions,
        torch.zeros(batch, atoms, dtype=torch.long),
        atom_mask,
    )
    token_index = torch.arange(tokens).expand(batch, tokens)
    relative_features = generate_relative_position_features(
        residue_index=token_index,
        chain_index=torch.zeros_like(token_index),
        entity_index=torch.zeros_like(token_index),
        symmetry_index=torch.zeros_like(token_index),
        token_index=token_index,
        dtype=torch.float32,
    )
    return CoordinateDenoiseContext(
        atom_features=torch.randn(batch, atoms, 5),
        atom_to_token=torch.div(
            torch.arange(atoms) * tokens,
            atoms,
            rounding_mode="floor",
        ).expand(batch, atoms),
        token_embedding=torch.randn(batch, tokens, 2),
        single=torch.randn(batch, tokens, 4),
        conditioning_single=torch.randn(batch, tokens, 4),
        conditioning_pair=torch.randn(batch, tokens, tokens, 3),
        relative_features=relative_features,
        reference_positions=reference_positions,
        reference_charges=torch.randn(batch, atoms, 1),
        reference_mask=atom_mask,
        atom_mask=atom_mask,
        local_geometry=local_geometry,
    )


def _coordinate_inputs(
    model: CoordinateDenoiser,
    *,
    batch: int,
    samples: int,
    atoms: int = 4,
    tokens: int = 2,
    requires_grad: bool = False,
) -> CoordinateDenoisingInput:
    context = _coordinate_context(model, batch=batch, atoms=atoms, tokens=tokens)
    return context.to_denoising_input(
        noisy_coordinates=torch.randn(batch, samples, atoms, 3, requires_grad=requires_grad),
        noise_level=torch.linspace(0.5, 1.0, samples).expand(batch, samples),
    )


@pytest.fixture(autouse=True)
def reset_compiler_cache() -> None:
    # Independent denoiser configurations must not share Dynamo's recompile budget.
    torch.compiler.reset()


class TestCoordinateDenoiser:
    def test_compiled_sampling(self) -> None:
        model = _coordinate_denoiser().eval()
        context = _coordinate_context(model, batch=1)
        sampler = CoordinateEdmSampler(scheduler=EdmScheduler(max_noise_level=1.0, min_noise_level=0.1))
        model.compile(backend="aot_eager", fullgraph=True)

        with torch.no_grad():
            coordinates = sampler(
                model.prepare(context),
                context=context,
                num_samples=2,
                num_sampling_steps=2,
                generator=torch.Generator().manual_seed(1016),
            )

        assert coordinates.shape == (1, 2, 4, 3)
        assert torch.isfinite(coordinates).all()

    def test_unavailable_noisy_gradients(self) -> None:
        model = _coordinate_denoiser()
        inputs = _coordinate_inputs(model, batch=1, samples=2)
        mask = torch.tensor([[True, True, False, True]])
        coordinates = inputs.noisy_coordinates.detach().clone()
        coordinates[..., 2, :] = float("nan")
        coordinates.requires_grad_()
        inputs = replace(
            inputs,
            atom_mask=mask,
            noisy_coordinates=coordinates,
            local_geometry=model.windowing(
                inputs.reference_positions, torch.zeros_like(mask, dtype=torch.long), mask, inputs.reference_mask
            ),
        )
        output = model(inputs)
        assert torch.isfinite(output).all()
        gradient = torch.autograd.grad(output.square().sum(), coordinates)[0]
        assert torch.isfinite(gradient).all()
        torch.testing.assert_close(gradient[..., 2, :], torch.zeros(1, 2, 3))

    def test_forward(self) -> None:
        torch.manual_seed(1016)
        model = _coordinate_denoiser()
        inputs = _coordinate_inputs(model, batch=1, samples=2, requires_grad=True)

        output = model(inputs)
        output.square().mean().backward()

        assert output.shape == (1, 2, 4, 3)
        assert torch.isfinite(output).all()
        assert inputs.noisy_coordinates.grad is not None
        assert torch.isfinite(inputs.noisy_coordinates.grad).all()

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="OOps atom kernels require CUDA")
    @pytest.mark.parametrize("compiled", [False, True], ids=["eager", "fullgraph"])
    def test_ragged_gradients(self, compiled: bool) -> None:
        pytest.importorskip("oops")
        torch.manual_seed(1016)
        device = torch.device("cuda")
        atom_lengths = (4, 6)
        token_lengths = (2, 3)
        samples = 2
        model = _coordinate_denoiser(backend="auto").to(device)
        reference_positions = NestedTensor(
            [torch.randn(atoms, 3, device=device) for atoms in atom_lengths],
        )
        atom_mask = NestedTensor(
            [torch.ones(atoms, dtype=torch.bool, device=device) for atoms in atom_lengths],
        )
        reference_space_id = NestedTensor(
            [torch.zeros(atoms, dtype=torch.long, device=device) for atoms in atom_lengths],
        )
        local_geometry = model.windowing(reference_positions, reference_space_id, atom_mask)
        atom_to_token = NestedTensor(
            [
                torch.arange(atoms, device=device).mul(tokens).div(atoms, rounding_mode="floor")
                for atoms, tokens in zip(atom_lengths, token_lengths, strict=True)
            ],
        )
        relative_features = RelativePositionBuckets(
            residue_bucket=NestedTensor(
                [torch.full((tokens, tokens), 32, dtype=torch.long, device=device) for tokens in token_lengths],
                ragged_dims=(0, 1),
            ),
            token_bucket=NestedTensor(
                [torch.full((tokens, tokens), 32, dtype=torch.long, device=device) for tokens in token_lengths],
                ragged_dims=(0, 1),
            ),
            same_entity=NestedTensor(
                [torch.ones(tokens, tokens, dtype=torch.bool, device=device) for tokens in token_lengths],
                ragged_dims=(0, 1),
            ),
            chain_bucket=NestedTensor(
                [torch.full((tokens, tokens), 2, dtype=torch.long, device=device) for tokens in token_lengths],
                ragged_dims=(0, 1),
            ),
            residue_size=66,
            chain_size=6,
            dtype=torch.float32,
        )
        noisy_leaves = [torch.randn(samples, atoms, 3, device=device, requires_grad=True) for atoms in atom_lengths]
        inputs = CoordinateDenoisingInput(
            atom_features=NestedTensor(
                [torch.randn(atoms, 5, device=device) for atoms in atom_lengths],
            ),
            atom_to_token=atom_to_token,
            token_embedding=NestedTensor(
                [torch.randn(tokens, 2, device=device) for tokens in token_lengths],
            ),
            single=NestedTensor(
                [torch.randn(tokens, 4, device=device) for tokens in token_lengths],
            ),
            conditioning_single=NestedTensor(
                [torch.randn(tokens, 4, device=device) for tokens in token_lengths],
            ),
            conditioning_pair=NestedTensor(
                [torch.randn(tokens, tokens, 3, device=device) for tokens in token_lengths],
                ragged_dims=(0, 1),
            ),
            relative_features=relative_features,
            noise_level=torch.tensor([[0.5, 1.0], [0.6, 1.1]], device=device),
            reference_positions=reference_positions,
            reference_charges=NestedTensor(
                [torch.randn(atoms, 1, device=device) for atoms in atom_lengths],
            ),
            reference_mask=atom_mask,
            atom_mask=atom_mask,
            noisy_coordinates=NestedTensor(noisy_leaves, ragged_dims=(1,)),
            local_geometry=local_geometry,
        )

        def run(denoising_input, values):
            denoising_input = replace(
                denoising_input,
                noisy_coordinates=denoising_input.noisy_coordinates.packed_like(values),
            )
            return model(denoising_input)

        if compiled:
            noisy_values = cast(NestedTensor, inputs.noisy_coordinates).values().detach().requires_grad_()
            compiled_run = torch.compile(run, backend="aot_eager", fullgraph=True, dynamic=True)
            output = compiled_run(inputs, noisy_values)
        else:
            output = model(inputs)

        assert isinstance(output, NestedTensor)
        assert output.element_sizes().tolist() == [[2, 4, 3], [2, 6, 3]]
        output_values = output.values()
        assert torch.isfinite(output_values).all()
        output_values.square().mean().backward()
        if compiled:
            assert noisy_values.grad is not None and torch.isfinite(noisy_values.grad).all()
        else:
            assert all(leaf.grad is not None and torch.isfinite(leaf.grad).all() for leaf in noisy_leaves)
