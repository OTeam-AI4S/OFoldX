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

r"""Behaviour of ofoldx.modules.denoiser.coordinate: coordinate denoising, ragged batches, and loop passes."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch
from danling.tensors import NestedTensor

from ofoldx.modules.denoiser.coordinate import CoordinateDenoiser
from ofoldx.modules.diffusion import (
    CoordinateDenoiseContext,
    CoordinateDenoisingInput,
    CoordinateEdmSampler,
    EdmScheduler,
)
from ofoldx.modules.embedding.position import (
    RelativePositionBuckets,
    generate_relative_position_features,
)

DTYPES = [torch.float16, torch.bfloat16, torch.float32, torch.float64]


def make_denoiser(
    *,
    backend: str = "eager",
    loop_sigma_threshold: float | None = None,
    loop_eval_passes: int = 2,
) -> CoordinateDenoiser:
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
        loop_sigma_threshold=loop_sigma_threshold,
        loop_eval_passes=loop_eval_passes,
        backend=backend,
    )


def make_context(
    model: CoordinateDenoiser,
    *,
    batch: int = 1,
    atoms: int = 4,
    tokens: int = 2,
    dtype: torch.dtype = torch.float32,
) -> CoordinateDenoiseContext:
    reference_positions = torch.randn(batch, atoms, 3, dtype=dtype)
    atom_mask = torch.ones(batch, atoms, dtype=torch.bool)
    local_geometry = model.windowing(reference_positions, torch.zeros(batch, atoms, dtype=torch.long), atom_mask)
    token_index = torch.arange(tokens).expand(batch, tokens)
    relative_features = generate_relative_position_features(
        residue_index=token_index,
        chain_index=torch.zeros_like(token_index),
        entity_index=torch.zeros_like(token_index),
        symmetry_index=torch.zeros_like(token_index),
        token_index=token_index,
        dtype=dtype,
    )
    return CoordinateDenoiseContext(
        atom_features=torch.randn(batch, atoms, 5, dtype=dtype),
        atom_to_token=torch.div(torch.arange(atoms) * tokens, atoms, rounding_mode="floor").expand(batch, atoms),
        token_embedding=torch.randn(batch, tokens, 2, dtype=dtype),
        single=torch.randn(batch, tokens, 4, dtype=dtype),
        conditioning_single=torch.randn(batch, tokens, 4, dtype=dtype),
        conditioning_pair=torch.randn(batch, tokens, tokens, 3, dtype=dtype),
        relative_features=relative_features,
        reference_positions=reference_positions,
        reference_charges=torch.randn(batch, atoms, 1, dtype=dtype),
        reference_mask=atom_mask,
        atom_mask=atom_mask,
        local_geometry=local_geometry,
    )


@pytest.fixture(autouse=True)
def reset_compiler_cache() -> None:
    torch.compiler.reset()


class TestCoordinateDenoiser:
    @pytest.mark.parametrize("dtype", DTYPES)
    def test_forward_and_gradients(self, dtype: torch.dtype) -> None:
        torch.manual_seed(1016)
        model = make_denoiser().to(dtype=dtype)
        context = make_context(model, batch=1, dtype=dtype)
        noisy = torch.randn(1, 2, 4, 3, dtype=dtype, requires_grad=True)
        inputs = context.to_denoising_input(
            noisy_coordinates=noisy,
            noise_level=torch.tensor([[0.5, 1.0]], dtype=dtype),
        )

        output = model(inputs)
        assert output.shape == (1, 2, 4, 3) and output.dtype == dtype
        assert torch.isfinite(output).all()

        output.float().square().mean().backward()
        assert noisy.grad is not None and torch.isfinite(noisy.grad).all()

    def test_unavailable_noisy_gradients(self) -> None:
        model = make_denoiser()
        context = make_context(model, batch=1)
        mask = torch.tensor([[True, True, False, True]])
        coordinates = torch.randn(1, 2, 4, 3)
        coordinates[..., 2, :] = float("nan")
        coordinates.requires_grad_()
        inputs = replace(
            context.to_denoising_input(noisy_coordinates=coordinates, noise_level=torch.tensor([[0.5, 1.0]])),
            atom_mask=mask,
            local_geometry=model.windowing(
                context.reference_positions,
                torch.zeros_like(mask, dtype=torch.long),
                mask,
                context.reference_mask,
            ),
        )

        output = model(inputs)
        assert torch.isfinite(output).all()
        gradient = torch.autograd.grad(output.square().sum(), coordinates)[0]
        assert torch.isfinite(gradient).all()
        torch.testing.assert_close(gradient[..., 2, :], torch.zeros(1, 2, 3))

    def test_compiled_edm_sampling(self) -> None:
        model = make_denoiser().eval()
        context = make_context(model, batch=1)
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
        assert coordinates.shape == (1, 2, 4, 3) and torch.isfinite(coordinates).all()

    def test_ragged_nested_gradients(self) -> None:
        torch.manual_seed(1016)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        atom_lengths, token_lengths, samples = (4, 6), (2, 3), 2
        model = make_denoiser(backend="auto").to(device)
        reference_positions = NestedTensor([torch.randn(a, 3, device=device) for a in atom_lengths])
        atom_mask = NestedTensor([torch.ones(a, dtype=torch.bool, device=device) for a in atom_lengths])
        spaces = NestedTensor([torch.zeros(a, dtype=torch.long, device=device) for a in atom_lengths])
        local_geometry = model.windowing(reference_positions, spaces, atom_mask)
        atom_to_token = NestedTensor(
            [
                torch.arange(a, device=device).mul(t).div(a, rounding_mode="floor")
                for a, t in zip(atom_lengths, token_lengths, strict=True)
            ]
        )
        relative_features = RelativePositionBuckets(
            residue_bucket=NestedTensor(
                [torch.full((t, t), 32, dtype=torch.long, device=device) for t in token_lengths], ragged_dims=(0, 1)
            ),
            token_bucket=NestedTensor(
                [torch.full((t, t), 32, dtype=torch.long, device=device) for t in token_lengths], ragged_dims=(0, 1)
            ),
            same_entity=NestedTensor(
                [torch.ones(t, t, dtype=torch.bool, device=device) for t in token_lengths], ragged_dims=(0, 1)
            ),
            chain_bucket=NestedTensor(
                [torch.full((t, t), 2, dtype=torch.long, device=device) for t in token_lengths], ragged_dims=(0, 1)
            ),
            residue_size=66,
            chain_size=6,
            dtype=torch.float32,
        )
        noisy_leaves = [torch.randn(samples, a, 3, device=device, requires_grad=True) for a in atom_lengths]
        inputs = CoordinateDenoisingInput(
            atom_features=NestedTensor([torch.randn(a, 5, device=device) for a in atom_lengths]),
            atom_to_token=atom_to_token,
            token_embedding=NestedTensor([torch.randn(t, 2, device=device) for t in token_lengths]),
            single=NestedTensor([torch.randn(t, 4, device=device) for t in token_lengths]),
            conditioning_single=NestedTensor([torch.randn(t, 4, device=device) for t in token_lengths]),
            conditioning_pair=NestedTensor(
                [torch.randn(t, t, 3, device=device) for t in token_lengths], ragged_dims=(0, 1)
            ),
            relative_features=relative_features,
            noise_level=torch.tensor([[0.5, 1.0], [0.6, 1.1]], device=device),
            reference_positions=reference_positions,
            reference_charges=NestedTensor([torch.randn(a, 1, device=device) for a in atom_lengths]),
            reference_mask=atom_mask,
            atom_mask=atom_mask,
            noisy_coordinates=NestedTensor(noisy_leaves, ragged_dims=(1,)),
            local_geometry=local_geometry,
        )

        output = model(inputs)
        assert isinstance(output, NestedTensor)
        assert output.element_sizes().tolist() == [[2, 4, 3], [2, 6, 3]]
        assert torch.isfinite(output.values()).all()
        output.values().square().mean().backward()
        assert all(leaf.grad is not None and torch.isfinite(leaf.grad).all() for leaf in noisy_leaves)

    def test_loop_sigma_threshold(self) -> None:
        torch.manual_seed(1016)
        model = make_denoiser(loop_sigma_threshold=16.0, loop_eval_passes=3)
        train_context = make_context(model, batch=1)
        train_input = train_context.to_denoising_input(
            noisy_coordinates=torch.randn(1, 2, 4, 3),
            noise_level=torch.tensor([[20.0, 24.0]]),
        )
        optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
        optimizer.zero_grad()
        model(train_input, num_loop_passes=2).square().mean().backward()
        optimizer.step()

        model.eval()
        compiled = torch.compile(model, backend="aot_eager", fullgraph=True)
        context = make_context(model, batch=1)
        noisy = torch.randn(1, 2, 4, 3)
        low_input = context.to_denoising_input(noisy_coordinates=noisy, noise_level=torch.tensor([[2.0, 4.0]]))
        high_input = context.to_denoising_input(noisy_coordinates=noisy, noise_level=torch.tensor([[20.0, 24.0]]))

        with torch.no_grad():
            torch.testing.assert_close(model(low_input, num_loop_passes=1), model(low_input, num_loop_passes=3))
            torch.testing.assert_close(compiled(low_input, num_loop_passes=3), model(low_input, num_loop_passes=3))
            assert not torch.allclose(model(high_input, num_loop_passes=1), model(high_input, num_loop_passes=3))
            torch.testing.assert_close(compiled(high_input, num_loop_passes=3), model(high_input, num_loop_passes=3))

            sampler = CoordinateEdmSampler(
                scheduler=EdmScheduler(sigma_data=1.0, min_noise_level=0.5, max_noise_level=40.0),
                churn_rate=0.0,
            )
            sampled = sampler(
                model.prepare(context),
                context=context,
                num_samples=1,
                num_sampling_steps=4,
                generator=torch.Generator().manual_seed(1016),
            )
            assert torch.isfinite(sampled).all()
