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

import numpy as np
import pytest
import torch

from ofoldx.bench.chain_contact_scores import build_chain_contact_scores
from ofoldx.bench.chain_mapping import select_chain_mappings
from ofoldx.data.molecular import AtomSite
from ofoldx.data.structure import CoordinateEvidence, Structure, replace_coordinates
from ofoldx.metrics.residue_lddt import residue_lddt_from_coordinates

_CHAIN_CENTERS = (
    (-4.0, 1.0, 2.0),
    (3.0, -3.0, 1.0),
    (10.0, -2.0, 2.0),
    (5.0, 6.0, 4.0),
    (-2.0, -6.0, 8.0),
    (11.0, 5.0, 1.0),
    (1.0, 4.0, 9.0),
    (-7.0, -4.0, 2.0),
)
_BACKBONE = np.array([[-0.4, -0.2, 0.6], [2.8, 0.9, 1.1], [0.3, 2.3, -1.5], [-1.6, 2.5, 0.8]])


@pytest.fixture
def homomer(polymers):
    def build(copies, *, coincident=False, changed_chain=None):
        labels = tuple("ABCDEFGH"[:copies])
        chains = [
            (chain, "P", ("ALA",) * 4) if chain != changed_chain else (chain, "V", ("VAL", "ALA", "ALA", "ALA"))
            for chain in labels
        ]
        chains.extend((("R", "Q", ("SER",) * 4), ("L", "X", ("ACT",)), ("M", "X", ("ACT",))))
        system = polymers(*chains)

        sites = [AtomSite(chain, i, name) for chain, _, seq in chains for i in range(len(seq)) for name in ("CA", "CB")]
        names = np.array([site.atom for site in sites])
        components = system.text("component", system.component_symbol).repeat(2)
        coordinates = []
        for i in range(copies + 1):
            center = (0.0, 0.0, -2.0) if i == copies or coincident else _CHAIN_CENTERS[i]
            ca = _BACKBONE + center
            cb = ca + [0.3, 0.4, 0.6]
            coordinates.append(np.stack((ca, cb), axis=1).reshape(-1, 3))
        coordinates.append(np.array([[1.0, 2.0, 3.0], [2.0, 2.0, 3.0], [6.0, -2.0, 1.0], [7.0, -2.0, 1.0]]))
        xyz = np.concatenate(coordinates)
        reference, _ = replace_coordinates(
            Structure.unobserved(system),
            system.atom_index(sites),
            xyz,
            scope=np.ones(len(sites), dtype=bool),
            evidence=CoordinateEvidence.OBSERVED,
        )
        return reference, sites, names, components, labels, torch.from_numpy(xyz)

    return build


@pytest.mark.parametrize("copies", [5, 8])
def test_chain_mapping_searches_homomers_above_original_permutation_cap(homomer, copies):
    reference, sites, names, components, labels, xyz = homomer(copies)
    indices = {chain: torch.tensor([site.instance == chain for site in sites]) for chain in (*labels, "R", "L", "M")}
    model_xyz = xyz.repeat(2, 1, 1)
    expected = [
        dict(zip(labels, labels[1:] + labels[:1], strict=True)),
        dict(zip(labels, labels[2:] + labels[:2], strict=True)),
    ]
    for model, mapping in zip(model_xyz, expected, strict=True):
        for target_chain, model_chain in mapping.items():
            model[indices[model_chain]] = xyz[indices[target_chain]]
        model[indices["L"]] += 1.0
        model[indices["M"]] -= 1.0

    coordinates = torch.cat((xyz.unsqueeze(0), model_xyz))
    mapped, choices = select_chain_mappings(
        reference, sites, names, components, np.zeros(len(sites), dtype=bool), coordinates
    )

    assert choices == expected
    fixed = indices["R"] | indices["L"] | indices["M"]
    torch.testing.assert_close(mapped[1:, ~fixed], xyz[~fixed].expand(2, -1, -1))
    torch.testing.assert_close(mapped[:, fixed], coordinates[:, fixed])


def test_chain_mapping_keeps_label_identity_on_tied_homomer(homomer):
    reference, sites, names, components, _, xyz = homomer(5, coincident=True)
    coordinates = torch.stack((xyz, xyz + 6.0))
    mapped, choices = select_chain_mappings(
        reference, sites, names, components, np.zeros(len(sites), dtype=bool), coordinates
    )

    assert choices == [{}]
    torch.testing.assert_close(mapped, coordinates)


@pytest.mark.parametrize("copies", [4, 5])
def test_chain_mapping_pins_only_candidate_chains_with_different_residue_identity(homomer, copies):
    reference, sites, names, components, labels, xyz = homomer(copies)
    changed, *_ = homomer(copies, changed_chain="A")
    masks = {chain: torch.tensor([site.instance == chain for site in sites]) for chain in labels}
    model = xyz.clone()
    last = labels[-1]
    unrestricted = {"A": last, last: "A", "B": "C", "C": "B"}
    for target_chain, model_chain in unrestricted.items():
        model[masks[model_chain]] = xyz[masks[target_chain]]
    coordinates = torch.stack((xyz, model, model))

    mapped, choices = select_chain_mappings(
        reference,
        sites,
        names,
        components,
        np.zeros(len(sites), dtype=bool),
        coordinates,
        model_structures=[changed, reference],
    )

    assert choices == [{"B": "C", "C": "B"}, unrestricted]
    torch.testing.assert_close(mapped[1, masks["A"]], model[masks["A"]])
    torch.testing.assert_close(mapped[1, masks["B"] | masks["C"]], xyz[masks["B"] | masks["C"]])
    torch.testing.assert_close(mapped[2], xyz)


def test_nucleic_contact_cache_matches_lddt_with_unequal_chains_and_missing_anchors():
    references = (
        torch.tensor([[0, 0, 0], [7, 0, 0], [38, 0, 0], [torch.nan, 0, 0]], dtype=torch.float64),
        torch.tensor([[16, 0, 0], [43, 0, 0]], dtype=torch.float64),
    )
    models = tuple(chain.repeat(2, 2, 1, 1) for chain in references)
    models[0][..., 3, :] = 3.0
    models[0][0, 1, 1, :] = torch.nan
    models[0][1, 1, 0, 0] += 1.5
    models[1][..., 1, 0, 0] += 3.0
    assignments = torch.tensor([[[0, 0], [1, 0], [0, 1], [1, 1]]] * 2)
    batch = torch.arange(len(assignments))[:, None]
    combined = torch.cat([chain[batch, assignments[..., i]] for i, chain in enumerate(models)], dim=-2)
    reference = torch.cat(references)
    expected = residue_lddt_from_coordinates(reference, combined, torch.arange(len(reference)), cutoff=30.0)
    scorer = build_chain_contact_scores(references, models, nucleic=True)

    assert expected[0, 1] == pytest.approx(2 / 3)
    torch.testing.assert_close(scorer(assignments), expected, rtol=0, atol=0)
