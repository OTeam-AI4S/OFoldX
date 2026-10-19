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

r"""Bond order, chain connectivity and atom-frame input contracts."""

import torch

from ofoldx.chemistry.payload import ChemistryProfile
from ofoldx.chemistry.profile import get_chem_data
from ofoldx.chemistry.topology import atom_frames, bond_distances, bond_graph, same_chain_from_bonds, torsion_masks


class TestBondInputs:
    def test_chain_links(self) -> None:
        bonds = torch.tensor([[0, 4, 0], [0, 0, 0], [0, 5, 0]])
        inf = float("inf")
        expected = torch.tensor([[0, 1, inf], [1, 0, inf], [inf, inf, 0]])
        torch.testing.assert_close(bond_distances(bonds), expected)
        torch.testing.assert_close(same_chain_from_bonds(bonds), torch.ones_like(bonds))

    def test_frame_offsets(self) -> None:
        bonds = torch.tensor([[0, 1, 0, 0], [1, 0, 0, 0], [0, 2, 0, 0], [0, 0, 0, 0]])
        rows = torch.full((4,), get_chem_data(ChemistryProfile.ALL_ATOM_CIF_TRP).aa2num["C"], dtype=torch.long)
        frames = atom_frames(rows, bond_graph(bonds))
        offsets = torch.tensor([[0, 1, 2], [-1, 0, 1], [-2, -1, 0], [0, 0, 0]])
        torch.testing.assert_close(frames, torch.stack((offsets, torch.ones_like(offsets)), dim=-1))


class TestTorsionMasks:
    def test_equal_fragment_direction(self) -> None:
        edges = torch.tensor([[0, 1, 1, 2, 2, 3], [1, 0, 2, 1, 3, 2]])
        selected, fragments = torsion_masks(edges, num_nodes=5)
        torch.testing.assert_close(edges[:, selected], torch.tensor([[2], [1]]))
        torch.testing.assert_close(fragments, torch.tensor([[True, True, False, False, False]]))

    def test_ring_with_disconnected_pair(self) -> None:
        edges = torch.tensor([[0, 1, 1, 2, 2, 0, 3, 4], [1, 0, 2, 1, 0, 2, 4, 3]])
        selected, fragments = torsion_masks(edges, num_nodes=5)
        assert not selected.any()
        assert fragments.shape == (0, 5)
