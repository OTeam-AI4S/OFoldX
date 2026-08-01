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

r"""Behaviour of ofoldx.modules.diffusion.sampling: EDM coordinate samplers, chunking, and target augmentation."""

from __future__ import annotations

import pytest
import torch

from ofoldx.functions.embedding.position import generate_relative_position_features
from ofoldx.modules.atom import LocalAtomWindowing
from ofoldx.modules.diffusion.sampling import (
    CoordinateDenoiseContext,
    CoordinateEdmSampler,
    HeunCoordinateEdmSampler,
    UnaugmentedCoordinateEdmSampler,
    denoise_coordinates,
)
from ofoldx.modules.diffusion.schedule import EdmScheduler
from ofoldx.modules.diffusion.types import CoordinateDenoisingInput

DTYPES = [torch.float16, torch.bfloat16, torch.float32, torch.float64]


def make_context(
    batch_size: int = 1,
    *,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> CoordinateDenoiseContext:
    reference_positions = torch.zeros(batch_size, 5, 3, device=device, dtype=dtype)
    single = torch.zeros(batch_size, 3, 6, device=device, dtype=dtype)
    pair = torch.zeros(batch_size, 3, 3, 4, device=device, dtype=dtype)
    return CoordinateDenoiseContext(
        atom_features=torch.zeros(batch_size, 5, 5, device=device, dtype=dtype),
        atom_to_token=torch.tensor([[0, 0, 1, 2, 2]], device=device).expand(batch_size, -1),
        reference_positions=reference_positions,
        reference_charges=torch.zeros(batch_size, 5, 1, device=device, dtype=dtype),
        reference_mask=torch.ones(batch_size, 5, dtype=torch.bool, device=device),
        atom_mask=torch.ones(batch_size, 5, dtype=torch.bool, device=device),
        token_embedding=torch.zeros(batch_size, 3, 8, device=device, dtype=dtype),
        single=single,
        conditioning_single=single,
        conditioning_pair=pair,
        relative_features=generate_relative_position_features(
            residue_index=torch.arange(3, device=device).expand(batch_size, -1),
            chain_index=torch.zeros(batch_size, 3, dtype=torch.long, device=device),
            entity_index=torch.zeros(batch_size, 3, dtype=torch.long, device=device),
            symmetry_index=torch.zeros(batch_size, 3, dtype=torch.long, device=device),
            token_index=torch.arange(3, device=device).expand(batch_size, -1),
            dtype=dtype,
        ),
        local_geometry=LocalAtomWindowing(2, 4)(
            reference_positions,
            torch.zeros(batch_size, 5, dtype=torch.long, device=device),
            torch.ones(batch_size, 5, dtype=torch.bool, device=device),
        ),
    )


def make_sampler(sampler_cls: type[CoordinateEdmSampler] = UnaugmentedCoordinateEdmSampler) -> CoordinateEdmSampler:
    return sampler_cls(
        scheduler=EdmScheduler(max_noise_level=1.0, min_noise_level=0.1),
        churn_rate=0.0,
        step_scale=1.0,
    )


def zero_denoiser(inputs: CoordinateDenoisingInput) -> torch.Tensor:
    return torch.zeros_like(inputs.noisy_coordinates)


def identity_denoiser(inputs: CoordinateDenoisingInput) -> torch.Tensor:
    return inputs.noisy_coordinates


@pytest.fixture
def context() -> CoordinateDenoiseContext:
    return make_context()


class TestCoordinateDenoiseContext:
    def test_builds_step_input(self, context: CoordinateDenoiseContext) -> None:
        coordinates = torch.randn(1, 2, 5, 3)
        step_input = context.to_denoising_input(coordinates, torch.ones(1, 2))
        assert isinstance(step_input, CoordinateDenoisingInput)
        torch.testing.assert_close(step_input.noisy_coordinates, coordinates)


class TestCoordinateEdmSampler:
    @pytest.mark.parametrize("sampler_cls", [UnaugmentedCoordinateEdmSampler, HeunCoordinateEdmSampler])
    def test_fixed_point_and_broadcast(self, context: CoordinateDenoiseContext, sampler_cls: type) -> None:
        initial = torch.ones(1, 5, 3)
        sampler = make_sampler(sampler_cls)
        output = sampler(
            identity_denoiser,
            context=context,
            num_samples=2,
            num_sampling_steps=2,
            initial_coordinates=initial,
            generator=torch.Generator().manual_seed(1016),
        )
        assert output.shape == (1, 2, 5, 3) and torch.isfinite(output).all()
        if sampler_cls is UnaugmentedCoordinateEdmSampler:
            assert torch.equal(output[:, 0], initial) and torch.equal(output[:, 1], initial)

    @pytest.mark.parametrize("dtype", DTYPES)
    def test_seed_and_chunking(self, dtype: torch.dtype) -> None:
        typed_context = make_context(dtype=dtype)
        sampler = CoordinateEdmSampler()
        unchunked = sampler(
            zero_denoiser,
            context=typed_context,
            num_samples=4,
            num_sampling_steps=2,
            generator=torch.Generator().manual_seed(1016),
        )
        chunked = sampler(
            zero_denoiser,
            context=typed_context,
            num_samples=4,
            num_sampling_steps=2,
            sample_chunk_size=2,
            generator=torch.Generator().manual_seed(1016),
        )
        assert unchunked.dtype == dtype and torch.isfinite(unchunked).all()
        assert torch.equal(chunked, unchunked)

    @pytest.mark.parametrize("explicit_initial", [False, True], ids=["reference", "initial"])
    def test_schedule_uses_coordinate_dtype(self, explicit_initial: bool) -> None:
        context = make_context(dtype=torch.float32 if explicit_initial else torch.float64)
        context.token_embedding = context.token_embedding.bfloat16()
        initial = context.reference_positions.double() if explicit_initial else None

        def denoise(inputs: CoordinateDenoisingInput) -> torch.Tensor:
            assert inputs.noise_level.dtype == inputs.noisy_coordinates.dtype == torch.float64
            return inputs.noisy_coordinates

        output = make_sampler()(
            denoise,
            context=context,
            num_sampling_steps=2,
            initial_coordinates=initial,
            generator=torch.Generator().manual_seed(1016),
        )
        assert output.dtype == torch.float64

    def test_conditioning_preserves_fixed_atoms(self) -> None:
        batch_context = make_context(batch_size=2)
        fixed = torch.arange(30, dtype=torch.float32).reshape(2, 5, 3)
        sample_mask = torch.tensor(
            [[[True, False, True, False, True], [False, True, False, True, False]]] * 2,
            dtype=torch.bool,
        )
        output = make_sampler()(
            identity_denoiser,
            context=batch_context,
            num_samples=2,
            num_sampling_steps=1,
            sample_chunk_size=1,
            initial_coordinates=torch.zeros(2, 5, 3),
            condition_coordinates=fixed,
            condition_mask=sample_mask,
        )
        assert torch.equal(output[sample_mask], fixed.unsqueeze(1).expand_as(output)[sample_mask])
        assert torch.count_nonzero(output[~sample_mask]) == 0

        augmented = make_sampler(CoordinateEdmSampler)(
            identity_denoiser,
            context=batch_context,
            num_samples=2,
            num_sampling_steps=3,
            sample_chunk_size=1,
            initial_coordinates=fixed,
            condition_coordinates=fixed,
            condition_mask=sample_mask,
            generator=torch.Generator().manual_seed(1016),
        )
        torch.testing.assert_close(
            torch.cdist(augmented, augmented),
            torch.cdist(fixed, fixed).unsqueeze(1).expand(-1, 2, -1, -1),
            rtol=1e-4,
            atol=1e-4,
        )

    @pytest.mark.parametrize("dtype", DTYPES)
    def test_target_augmentation_masking(self, dtype: torch.dtype) -> None:
        coords = torch.randn(2, 4, 3, dtype=dtype)
        coords[:, -1] = float("nan")
        coords.requires_grad_()
        atom_mask = torch.tensor([[True, True, True, False], [True, True, True, False]])

        output = CoordinateEdmSampler().augment_target(
            coords,
            num_samples=3,
            atom_mask=atom_mask,
            generator=torch.Generator().manual_seed(1016),
        )
        assert output.dtype == dtype and output.shape == (2, 3, 4, 3) and torch.isfinite(output).all()
        torch.testing.assert_close(output[:, :, -1], torch.zeros(2, 3, 3, dtype=dtype))
        grad = torch.autograd.grad(output.float().square().sum(), coords)[0]
        assert torch.isfinite(grad).all() and torch.count_nonzero(grad[:, -1]) == 0

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            (
                {"num_samples": 2, "num_sampling_steps": 1, "initial_coordinates": torch.zeros(1, 3, 3)},
                "initial_coordinates",
            ),
            ({"num_samples": 0}, "num_samples"),
            ({"sample_chunk_size": 0}, "sample_chunk_size"),
        ],
    )
    def test_rejects_invalid_arguments(self, context: CoordinateDenoiseContext, kwargs: dict, match: str) -> None:
        with pytest.raises(ValueError, match=match):
            CoordinateEdmSampler()(identity_denoiser, context=context, **kwargs)


class TestDenoiseCoordinates:
    def test_chunked_denoising(self) -> None:
        batch_context = make_context(batch_size=2)
        noisy = torch.randn(2, 5, 5, 3)
        noise_level = torch.randn(2, 5)

        def run(chunk_size: int | None) -> tuple[torch.Tensor, torch.Tensor]:
            coords = noisy.clone().requires_grad_()
            out = denoise_coordinates(
                lambda inp: 0.5 * inp.noisy_coordinates + inp.noise_level[..., None, None],
                context=batch_context,
                noisy_coordinates=coords,
                noise_level=noise_level,
                sample_chunk_size=chunk_size,
            )
            return out, torch.autograd.grad(out.square().sum(), coords)[0]

        for actual, expected in zip(run(2), run(None), strict=True):
            torch.testing.assert_close(actual, expected)

    def test_rejects_nonpositive_chunk(self) -> None:
        with pytest.raises(ValueError, match="sample_chunk_size must be positive"):
            denoise_coordinates(
                identity_denoiser,
                context=make_context(),
                noisy_coordinates=torch.randn(1, 2, 5, 3),
                noise_level=torch.randn(1, 2),
                sample_chunk_size=0,
            )
