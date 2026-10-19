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

r"""Behaviour of ofoldx.templates.coordinates: the chain projection."""

from __future__ import annotations

import pickle
from dataclasses import replace

import numpy as np
import pytest
import torch

from ofoldx.data.molecular import MolecularSystem
from ofoldx.data.structure import Structure
from ofoldx.data.tokenization import TOKENS
from ofoldx.errors import InsufficientInformationError
from ofoldx.templates import PolymerCoordinates, chain_coordinates
from ofoldx.templates.coordinates import center_template


class TestChainCoordinates:
    def test_snapshot_owns_coordinates(self, structure):
        original = chain_coordinates(structure, ["X"]).chains["X"]
        coordinates = original.coordinates.copy()
        snapshot = replace(original, coordinates=coordinates)
        coordinates[:] = 0
        assert snapshot.gather([0], ["CA"])[0].tolist() == [[[1.0, 2.0, 3.0]]]

    def test_projects_every_position(self, structure):
        chain = chain_coordinates(structure, ["X"]).chains["X"]
        assert chain.component_ids == ("MET", "LYS", "GLY")
        assert [TOKENS[t] for t in chain.token_class] == ["M", "K", "G"]
        coordinates, present = chain.gather([2, 0], ["CA", None])
        assert present.tolist() == [[False, False], [True, False]]
        assert coordinates[1, 0].tolist() == [1.0, 2.0, 3.0]

    def test_label_namespace(self, structure):
        assert list(chain_coordinates(structure, ["B"], namespace="label").chains) == ["B"]

    def test_unknown_chain(self, structure, invalid):
        invalid(chain_coordinates, structure, ["Z"], code="projection_invalid")

    def test_ambiguous_author_chain(self, make_structure):
        with pytest.raises(InsufficientInformationError) as caught:
            chain_coordinates(make_structure(chains=(0, 0, 1)), ["X"])
        assert caught.value.code == "template_chain_ambiguous"

    def test_parents_are_the_definitions(self, structure):  # never the occurrence's annotation
        arrays = structure.system.build()
        c = arrays.columns
        arrays.symbols["parent"] = ("ALA", "GLY")
        for name, code in (("component_definition_parent", 0), ("component_parent", 1)):
            c[f"{name}_ptr"] = (np.arange(len(c[f"{name}_ptr"])) >= 2).astype(np.int64)
            c[name] = np.array([code], dtype=np.int32)
        annotated = Structure.from_arrays(MolecularSystem.from_arrays(arrays), structure.build())
        assert chain_coordinates(annotated, ["X"]).chains["X"].parent_component_ids == ((), ("ALA",), ())


class TestPolymerCoordinates:
    def test_snapshot_owns_chains(self, structure):
        chains = dict(chain_coordinates(structure, ["X"]).chains)
        coordinates = PolymerCoordinates(chains)
        chains.clear()
        assert list(coordinates.chains) == ["X"]

    def test_snapshot_pickle(self, structure):
        snapshot = chain_coordinates(structure, ["X"])
        expected, present = snapshot.chains["X"].gather([0], ["CA"])
        restored = pickle.loads(pickle.dumps(snapshot)).chains["X"]
        actual, mask = restored.gather([0], ["CA"])
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(mask, present)
        assert not restored.coordinates.flags.writeable


class TestCenterTemplate:
    def test_nearest_same_chain(self) -> None:
        coordinates = torch.zeros(5, 3, 3, dtype=torch.float64)
        coordinates[[0, 2], 1, 0] = coordinates.new_tensor([1.0, 5.0])
        chains = torch.tensor([0, 0, 1, 1, 2])
        observed = torch.zeros(5, 3, dtype=torch.bool)
        observed[0] = True
        observed[2, 1] = True
        result = center_template(coordinates, observed, atom_tokens=chains == 1, same_chain=chains[:, None] == chains)
        torch.testing.assert_close(result[:, 1, 0], coordinates.new_tensor([-2.0, -2.0, 2.0, 2.0, 0.0]))

    def test_partial_backbone_translation(self) -> None:
        coordinates = torch.zeros(3, 4, 3, dtype=torch.float64)
        coordinates[:, 1, 0] = coordinates.new_tensor([10.0, 11.0, 14.0])
        observed = torch.ones(3, 4, dtype=torch.bool)
        observed[1, 0] = observed[2, 3] = False
        result = center_template(coordinates, observed)
        torch.testing.assert_close(result[:, 1, 0], coordinates.new_tensor([-2.0, -1.0, 2.0]))
        torch.testing.assert_close(result[2, 3], result[2, 1])
        shifted = coordinates + observed[..., None] * coordinates.new_tensor([100.0, -60.0, 8.0])
        torch.testing.assert_close(center_template(shifted, observed), result)

    def test_no_anchors(self) -> None:
        coordinates = torch.arange(18, dtype=torch.float64).reshape(2, 3, 3)
        observed = torch.zeros(2, 3, dtype=torch.bool)
        torch.testing.assert_close(center_template(coordinates, observed), coordinates)
        observed[1, 0] = True
        expected = coordinates.clone()
        expected[1, 0] = 0
        torch.testing.assert_close(center_template(coordinates, observed), expected)
