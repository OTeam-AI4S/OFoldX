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

r"""Component and atom correspondences for FoldBench structures."""

import numpy as np

from ..data.structure import Structure
from ..data.tokenization import Encoding, token_classes
from ..provenance import known


def polymer_components_compatible(
    reference: Structure,
    expected_rows: np.ndarray,
    prediction: Structure,
    actual_rows: np.ndarray,
) -> bool:
    """Compare component identities on an already matched declared position axis.

    A differing component matches only when one side is the other side's
    canonical CCD parent. Distinct modifications of the same parent retain
    their separate identities.
    """
    if expected_rows.shape != actual_rows.shape:
        return False
    ref, model = reference.system, prediction.system
    different = ref.text("component", ref.component_symbol[expected_rows]) != model.text(
        "component", model.component_symbol[actual_rows]
    )
    if not different.any():
        return True

    expected = expected_rows[different]
    actual = actual_rows[different]
    ref_classes, model_classes = token_classes(ref), token_classes(model)
    ref_encoding = ref_classes.encoding[expected]
    model_encoding = model_classes.encoding[actual]
    parent_match = ((ref_encoding == Encoding.PARENT) & (model_encoding == Encoding.EXACT)) | (
        (ref_encoding == Encoding.EXACT) & (model_encoding == Encoding.PARENT)
    )
    return bool((parent_match & (ref_classes.token[expected] == model_classes.token[actual])).all())


def coordinates_on_axis(structure: Structure, indices: np.ndarray, *, elements: np.ndarray | None = None) -> np.ndarray:
    """Return observed coordinates for a reference atom axis, with NaN for absent atoms.

    Negative indices mark unmatched atom names. When reference elements are
    supplied, only known equal elements contribute coordinates.
    """
    present = indices >= 0
    selected = indices[present]
    observed = structure.coordinate_mask[selected]
    if elements is not None:
        system = structure.system
        observed &= known(system.atomic_number_state[selected]) & (system.atomic_number[selected] == elements[present])
    present[present] = observed
    coordinates = np.full((len(indices), 3), np.nan, dtype=np.float64)
    coordinates[present] = structure.coordinates[indices[present]]
    return coordinates
