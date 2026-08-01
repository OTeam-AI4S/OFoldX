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

r"""Behaviour of ofoldx.modules.diffusion.loss: EDM coordinate, bond-length, and smooth lDDT objectives."""

from __future__ import annotations

import pytest
import torch
from danling.tensors import NestedTensor

from ofoldx.modules.diffusion.loss import (
    bond_loss,
    edm_denoising_loss,
    resolved_atom_mask,
    smooth_lddt_loss,
    smooth_lddt_loss_with_counts,
)
from ofoldx.modules.diffusion.types import CoordinateDenoisingOutput

DTYPES = [torch.float16, torch.bfloat16, torch.float32, torch.float64]


def make_ragged_output(atom_lengths: tuple[int, ...] = (4, 7)) -> tuple[CoordinateDenoisingOutput, NestedTensor]:
    generator = torch.Generator().manual_seed(1016)
    targets = NestedTensor([torch.randn(2, n, 3, generator=generator) for n in atom_lengths], ragged_dims=(1,))
    coordinates = NestedTensor([t + 0.1 * torch.randn(t.shape, generator=generator) for t in targets], ragged_dims=(1,))
    resolved = NestedTensor([torch.arange(n).remainder(3) != 2 for n in atom_lengths], ragged_dims=(0,))
    output = CoordinateDenoisingOutput(
        coordinates=coordinates,
        augmented_target_coordinates=targets,
        noise_level=torch.tensor([[0.5, 1.0], [0.75, 1.25]]),
    )
    return output, resolved


class TestResolvedAtomMask:
    def test_gathers_valid_correspondences(self) -> None:
        coord_mask = torch.tensor([[True, False, True]])
        atom_mask = torch.tensor([[True, True, False, True]])
        atom_index = torch.tensor([[0, 1, 2, -1]])
        assert torch.equal(
            resolved_atom_mask(coord_mask, atom_mask, atom_index),
            torch.tensor([[True, False, False, False]]),
        )
        empty_coord_mask = torch.zeros((2, 0), dtype=torch.bool)
        assert torch.equal(
            resolved_atom_mask(empty_coord_mask, torch.ones((2, 3), dtype=torch.bool), torch.full((2, 3), -1)),
            torch.zeros((2, 3), dtype=torch.bool),
        )


class TestEdmDenoisingLoss:
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_excluded_and_empty_gradients(self, dtype: torch.dtype) -> None:
        generator = torch.Generator().manual_seed(1016)
        target = torch.randn(1, 1, 5, 3, generator=generator, dtype=dtype)
        coords = (target + 0.2 * torch.randn(1, 1, 5, 3, generator=generator, dtype=dtype)).requires_grad_()
        resolved = torch.tensor([[True, True, True, True, False]])
        with torch.no_grad():
            target[:, :, 4] = torch.nan
            coords[:, :, 4] = torch.nan

        output = CoordinateDenoisingOutput(
            coordinates=coords,
            augmented_target_coordinates=target,
            noise_level=torch.ones(1, 1, dtype=dtype),
        )
        loss = edm_denoising_loss(output, resolved, sigma_data=16.0)
        assert torch.isfinite(loss)
        grad = torch.autograd.grad(loss, coords)[0]
        assert torch.isfinite(grad).all()
        torch.testing.assert_close(grad[:, :, 4], torch.zeros_like(grad[:, :, 4]))

        empty_coords = torch.full((1, 1, 4, 3), torch.nan, dtype=dtype, requires_grad=True)
        empty_out = CoordinateDenoisingOutput(
            coordinates=empty_coords,
            augmented_target_coordinates=torch.full_like(empty_coords, torch.nan),
            noise_level=torch.ones(1, 1, dtype=dtype),
        )
        empty_loss = edm_denoising_loss(empty_out, torch.zeros(1, 4, dtype=torch.bool), sigma_data=16.0)
        assert torch.isnan(empty_loss)
        torch.testing.assert_close(torch.autograd.grad(empty_loss, empty_coords)[0], torch.zeros_like(empty_coords))

    def test_ragged_matches_dense_rows(self) -> None:
        prediction, resolved = make_ragged_output((4, 7))
        actual = edm_denoising_loss(prediction, resolved, sigma_data=16.0)
        expected = torch.stack(
            [
                edm_denoising_loss(
                    CoordinateDenoisingOutput(
                        coordinates=c.unsqueeze(0),
                        augmented_target_coordinates=t.unsqueeze(0),
                        noise_level=prediction.noise_level[idx : idx + 1],
                    ),
                    m.unsqueeze(0),
                    sigma_data=16.0,
                )
                for idx, (c, t, m) in enumerate(
                    zip(prediction.coordinates, prediction.augmented_target_coordinates, resolved, strict=True)
                )
            ]
        ).mean()
        torch.testing.assert_close(actual, expected)

    def test_ragged_compiled_backward(self) -> None:
        template, resolved = make_ragged_output((4, 7))
        layout = template.coordinates
        assert isinstance(layout, NestedTensor)
        eager_vals = layout.values().detach().requires_grad_()
        comp_vals = eager_vals.detach().clone().requires_grad_()

        def objective(vals: torch.Tensor) -> torch.Tensor:
            out = CoordinateDenoisingOutput(
                coordinates=layout.packed_like(vals),
                augmented_target_coordinates=template.augmented_target_coordinates,
                noise_level=template.noise_level,
            )
            return edm_denoising_loss(out, resolved, sigma_data=16.0)

        eager_loss = objective(eager_vals)
        compiled_loss = torch.compile(objective, backend="aot_eager", fullgraph=True, dynamic=True)(comp_vals)
        eager_loss.backward()
        compiled_loss.backward()
        torch.testing.assert_close(compiled_loss, eager_loss)
        torch.testing.assert_close(comp_vals.grad, eager_vals.grad)


class TestBondLoss:
    @pytest.mark.parametrize("dtype", DTYPES)
    @pytest.mark.parametrize("target_samples", [1, 2])
    def test_dense_bonds_and_gradients(self, dtype: torch.dtype, target_samples: int) -> None:
        prediction = torch.tensor(
            [
                [
                    [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 3.0, 0.0]],
                    [[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [3.0, 4.0, 0.0]],
                ]
            ],
            dtype=dtype,
            requires_grad=True,
        )
        target = (
            torch.tensor([[[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 2.0, 0.0]]]], dtype=dtype)
            .repeat(1, target_samples, 1, 1)
            .requires_grad_()
        )
        actual = bond_loss(prediction, target, torch.tensor([[[0, 1], [1, 2]]]), torch.ones(1, 2, dtype=torch.bool))
        assert actual.dtype == dtype
        torch.testing.assert_close(actual, prediction.new_tensor([[1.0, 4.0]]))

        grads = torch.autograd.grad(actual.float().sum(), (prediction, target))
        assert all(torch.isfinite(g).all() for g in grads)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    @pytest.mark.parametrize("empty", [False, True])
    def test_excludes_masked_unknown_bonds(self, dtype: torch.dtype, empty: bool) -> None:
        prediction = torch.tensor(
            [[[[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [float("nan"), float("nan"), float("nan")]]]],
            dtype=dtype,
            requires_grad=True,
        )
        target = prediction.detach().clone()
        target[:, :, 1, 0] = 1.0
        target.requires_grad_()

        actual = bond_loss(
            prediction,
            target,
            torch.tensor([[[0, 1], [0, 2], [-1, -1]]]),
            torch.tensor([[not empty, False, False]]),
        )
        if empty:
            assert torch.isnan(actual).all()
        else:
            torch.testing.assert_close(actual, torch.ones_like(actual))
        for grad in torch.autograd.grad(actual.sum(), (prediction, target)):
            assert torch.isfinite(grad).all()
            torch.testing.assert_close(grad[:, :, 2], torch.zeros_like(grad[:, :, 2]))

        if empty:
            zero_pred = torch.empty((1, 2, 0, 3), dtype=dtype, requires_grad=True)
            zero_target = torch.empty((1, 1, 0, 3), dtype=dtype, requires_grad=True)
            zero_loss = bond_loss(
                zero_pred,
                zero_target,
                torch.tensor([[[-1, -1]]]),
                torch.zeros((1, 1), dtype=torch.bool),
            )
            assert zero_loss.shape == (1, 2) and torch.isnan(zero_loss).all()
            for grad in torch.autograd.grad(zero_loss.sum(), (zero_pred, zero_target)):
                assert grad.shape[-2] == 0

    def test_ragged_bonds_parity(self) -> None:
        generator = torch.Generator().manual_seed(1016)
        preds = [torch.randn(2, n, 3, generator=generator, requires_grad=True) for n in (3, 4)]
        targets = [torch.randn(1, n, 3, generator=generator, requires_grad=True) for n in (3, 4)]
        endpoints = [torch.tensor([[0, 1]]), torch.tensor([[0, 1], [1, 2], [2, 3]])]
        masks = [torch.ones(len(idx), dtype=torch.bool) for idx in endpoints]

        actual = bond_loss(
            NestedTensor(preds, ragged_dims=(1,)),
            NestedTensor(targets, ragged_dims=(1,)),
            NestedTensor(endpoints, ragged_dims=(0,)),
            NestedTensor(masks, ragged_dims=(0,)),
        )
        expected = torch.cat(
            [
                bond_loss(p.unsqueeze(0), t.unsqueeze(0), e.unsqueeze(0), m.unsqueeze(0))
                for p, t, e, m in zip(preds, targets, endpoints, masks, strict=True)
            ]
        )
        torch.testing.assert_close(actual, expected)
        grads = torch.autograd.grad(actual.sum(), (*preds, *targets))
        assert all(torch.isfinite(g).all() for g in grads)


class TestSmoothLddtLoss:
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    @pytest.mark.parametrize(
        "device",
        ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))],
    )
    def test_ragged_lddt_parity(self, dtype: torch.dtype, device: str) -> None:
        generator = torch.Generator().manual_seed(1016)
        preds = [torch.randn(2, n, 3, generator=generator, dtype=dtype).to(device).requires_grad_() for n in (3, 5)]
        targets = [torch.randn(1, n, 3, generator=generator, dtype=dtype).to(device).requires_grad_() for n in (3, 5)]
        masks = [torch.ones(n, dtype=torch.bool, device=device) for n in (3, 5)]

        actual = smooth_lddt_loss(
            NestedTensor(preds, ragged_dims=(1,)),
            NestedTensor(targets, ragged_dims=(1,)),
            NestedTensor(masks, ragged_dims=(0,)),
            NestedTensor([~m for m in masks], ragged_dims=(0,)),
            pair_chunk_size=6,
        )
        expected = torch.cat(
            [
                smooth_lddt_loss(p.unsqueeze(0), t.unsqueeze(0), m.unsqueeze(0), (~m).unsqueeze(0))
                for p, t, m in zip(preds, targets, masks, strict=True)
            ]
        )
        torch.testing.assert_close(actual, expected)
        grads = torch.autograd.grad(actual.sum(), (*preds, *targets))
        assert all(torch.isfinite(g).all() for g in grads)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
    @pytest.mark.parametrize(
        "backend",
        [
            "eager",
            "auto",
            pytest.param("oops", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")),
        ],
    )
    def test_exact_large_counts(self, dtype: torch.dtype, backend: str) -> None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        generator = torch.Generator().manual_seed(1016)
        base_target = 0.5 * torch.randn(1, 1, 4099, 3, generator=generator).to(device)
        base_target[:, :, 4096] = torch.tensor([20.0, 0.0, 0.0], device=device)
        base_target[:, :, 4097] = torch.tensor([50.0, 0.0, 0.0], device=device)
        base_target[:, :, 4098] = torch.tensor([70.0, 0.0, 0.0], device=device)
        base_pred = (base_target + 0.25 * torch.randn(1, 1, 4099, 3, generator=generator).to(device)).requires_grad_()
        is_nucleotide = torch.zeros(1, 4099, device=device, dtype=torch.bool)
        is_nucleotide[:, 4096:4098] = True
        mask = torch.ones_like(is_nucleotide)

        ref_loss, ref_counts = smooth_lddt_loss_with_counts(
            base_pred, base_target, mask, is_nucleotide, pair_chunk_size=4194304, backend="eager"
        )
        ref_grad = torch.autograd.grad(ref_loss.sum(), base_pred)[0]

        prediction = base_pred.detach().to(dtype).requires_grad_()
        target = base_target.to(dtype)
        loss, counts = smooth_lddt_loss_with_counts(
            prediction, target, mask, is_nucleotide, pair_chunk_size=4194304, backend=backend
        )
        grad = torch.autograd.grad(loss.float().sum(), prediction)[0]
        assert int(counts.item()) == int(ref_counts.item()) == 2**24 + 1
        assert loss.dtype == dtype and torch.isfinite(loss).all() and torch.isfinite(grad).all()
        torch.testing.assert_close(loss.float(), ref_loss, atol=1e-2, rtol=1e-2)
        assert (grad.float() - ref_grad).norm() <= 3e-2 * ref_grad.norm()
