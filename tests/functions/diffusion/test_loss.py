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

r"""Behaviour of ofoldx.functions.diffusion.loss: EDM coordinate, bond-length, and smooth lDDT objectives."""

from __future__ import annotations

import pytest
import torch

from ofoldx.functions.diffusion.loss import (
    bond_loss,
    edm_denoising_loss,
    resolved_atom_mask,
    smooth_lddt_loss,
    smooth_lddt_loss_with_counts,
)


class TestResolvedAtomMask:
    def test_gathers_valid_correspondences(self) -> None:
        coord_mask = torch.tensor([[True, False, True]])
        atom_mask = torch.tensor([[True, True, False, True]])
        atom_index = torch.tensor([[0, 1, 2, -1]])
        assert torch.equal(
            resolved_atom_mask(coord_mask, atom_mask, atom_index),
            torch.tensor([[True, False, False, False]]),
        )


class TestEdmDenoisingLoss:
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_masked_loss_and_gradients(self, dtype: torch.dtype) -> None:
        generator = torch.Generator().manual_seed(1016)
        target = torch.randn(1, 1, 5, 3, generator=generator, dtype=dtype)
        coords = (target + 0.2 * torch.randn(1, 1, 5, 3, generator=generator, dtype=dtype)).requires_grad_()
        resolved = torch.tensor([[True, True, True, True, False]])
        with torch.no_grad():
            target[:, :, 4] = torch.nan
            coords[:, :, 4] = torch.nan

        loss = edm_denoising_loss(coords, target, torch.ones(1, 1, dtype=dtype), resolved, sigma_data=16.0)
        assert torch.isfinite(loss)
        grad = torch.autograd.grad(loss, coords)[0]
        assert torch.isfinite(grad).all()
        torch.testing.assert_close(grad[:, :, 4], torch.zeros_like(grad[:, :, 4]))


class TestBondLoss:
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_masked_bonds_and_gradients(self, dtype: torch.dtype) -> None:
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
            torch.tensor([[True, False, False]]),
        )
        torch.testing.assert_close(actual, torch.ones_like(actual))
        for grad in torch.autograd.grad(actual.sum(), (prediction, target)):
            assert torch.isfinite(grad).all()
            torch.testing.assert_close(grad[:, :, 2], torch.zeros_like(grad[:, :, 2]))


class TestSmoothLddtLoss:
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_loss_counts_and_gradients(self, dtype: torch.dtype, device: str) -> None:
        generator = torch.Generator().manual_seed(1016)
        target = torch.randn(1, 1, 6, 3, generator=generator, dtype=dtype).to(device)
        noise = torch.randn(1, 2, 6, 3, generator=generator, dtype=dtype).to(device)
        prediction = (target + 0.1 * noise).requires_grad_()
        mask = torch.tensor([[True, True, True, True, True, False]], device=device)
        is_nucleotide = torch.tensor([[False, False, False, True, True, False]], device=device)

        loss = smooth_lddt_loss(prediction, target, mask, is_nucleotide)
        loss_with_counts, counts = smooth_lddt_loss_with_counts(prediction, target, mask, is_nucleotide)
        assert loss.shape == (1, 2) and loss.dtype == dtype
        torch.testing.assert_close(loss, loss_with_counts)
        assert (counts > 0).all()

        grad = torch.autograd.grad(loss.sum(), prediction)[0]
        assert torch.isfinite(grad).all()
        torch.testing.assert_close(grad[:, :, 5], torch.zeros_like(grad[:, :, 5]))
