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

r"""Behavior of ofoldx.metrics.interface."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import Tensor

from ofoldx.metrics import (
    binding_site_adherence,
    binding_site_adherence_curve,
    dockq,
    interchain_clash_count,
)


class TestDockQ:
    def test_rigid_invariance(self, rigid_transform: tuple[Tensor, Tensor]) -> None:
        rotation, translation = rigid_transform
        coords = torch.tensor(
            [
                [0.0, 0.0, 0.0],
                [1.5, 0.0, 0.0],
                [0.0, 1.5, 0.0],
                [0.0, 0.0, 4.0],
                [1.5, 0.0, 4.0],
                [0.0, 1.5, 4.0],
            ],
            dtype=torch.float64,
        )
        transformed = coords @ rotation.T + translation
        result = dockq(
            transformed,
            coords,
            residue_index=torch.tensor([0, 0, 1, 0, 0, 1]),
            chain_index=torch.tensor([0, 0, 0, 1, 1, 1]),
            backbone_mask=torch.ones(6, dtype=torch.bool),
            receptor_chain=0,
            ligand_chain=1,
        )
        assert result.dockq.item() == pytest.approx(1.0)
        assert result.fnat.item() == pytest.approx(1.0)
        assert result.irmsd.item() == pytest.approx(0.0, abs=1e-12)
        assert result.lrmsd.item() == pytest.approx(0.0, abs=1e-12)

    def test_interchain_clashes(self) -> None:
        coords = torch.tensor([[0.0, 0.0, 0.0], [0.8, 0.0, 0.0], [5.0, 0.0, 0.0]])
        count = interchain_clash_count(coords, torch.tensor([0, 1, 1]), receptor_chain=0, ligand_chain=1, cutoff=1.0)
        assert int(count.item()) == 1


class TestBindingSiteAdherence:
    def test_cutoff_curve(self) -> None:
        binder = np.array([[0.0, 0.0, 0.0]])
        sites = np.array([[2.0, 0.0, 0.0], [5.0, 0.0, 0.0]])
        assert binding_site_adherence(binder, sites, cutoff=6.0) == pytest.approx(1.0)
        curve = binding_site_adherence_curve(binder, sites, cutoffs=(3.0, 6.0))
        assert curve == {3.0: pytest.approx(0.5), 6.0: pytest.approx(1.0)}
