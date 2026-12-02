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

from collections.abc import Callable

import pytest
import torch
from torch import Tensor

from ofoldx.metrics.interface import dockq
from ofoldx.metrics.ligand import lddt_lp_from_coordinates, ligand_rmsd_from_coordinates
from ofoldx.metrics.structure import aligned_rmsd_from_coordinates


def _dockq_score(reference: Tensor, predicted: Tensor) -> Tensor:
    residues = torch.arange(6)
    chains = residues // 3
    backbone = torch.ones_like(chains, dtype=torch.bool)
    return dockq(reference, predicted, residues, chains, backbone, receptor_chain=0, ligand_chain=1).dockq


def _ligand_score(reference: Tensor, predicted: Tensor) -> Tensor:
    return ligand_rmsd_from_coordinates(reference[:3], predicted[:3], reference[3:], predicted[3:])


def _lp_score(reference: Tensor, predicted: Tensor) -> Tensor:
    return lddt_lp_from_coordinates(reference, predicted, torch.arange(6))


@pytest.fixture(
    params=[aligned_rmsd_from_coordinates, _ligand_score, _dockq_score, _lp_score],
    ids=["rmsd", "ligand-rmsd", "dockq", "lddt-lp"],
)
def coordinate_metric(request: pytest.FixtureRequest) -> Callable[[Tensor, Tensor], Tensor]:
    return request.param


@pytest.mark.parametrize(
    ("reference_dtype", "predicted_dtype", "result_dtype"),
    [
        (torch.int64, torch.int64, torch.float32),
        (torch.float16, torch.bfloat16, torch.float32),
        (torch.float32, torch.float64, torch.float64),
    ],
)
def test_coordinate_metrics_share_dtype_rules(
    coordinate_metric: Callable[[Tensor, Tensor], Tensor],
    paired_coordinates: Tensor,
    reference_dtype: torch.dtype,
    predicted_dtype: torch.dtype,
    result_dtype: torch.dtype,
) -> None:
    predicted = paired_coordinates.clone()
    predicted[-1, -1] += 1
    actual = coordinate_metric(paired_coordinates.to(reference_dtype), predicted.to(predicted_dtype))
    expected = coordinate_metric(paired_coordinates.to(result_dtype), predicted.to(result_dtype))
    assert actual.dtype == result_dtype
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.bool, torch.complex64])
def test_coordinate_metrics_reject_nonreal_coordinate_types(
    coordinate_metric: Callable[[Tensor, Tensor], Tensor], paired_coordinates: Tensor, dtype: torch.dtype
) -> None:
    with pytest.raises(TypeError, match="real"):
        coordinate_metric(paired_coordinates.float(), paired_coordinates.to(dtype))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
def test_coordinate_metrics_require_one_coordinate_device(
    coordinate_metric: Callable[[Tensor, Tensor], Tensor], paired_coordinates: Tensor
) -> None:
    with pytest.raises(ValueError, match="same device"):
        coordinate_metric(paired_coordinates.float(), paired_coordinates.to(device="cuda", dtype=torch.float32))
