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

r"""Backbone secondary-structure assignment, agreement, and binding-site adherence."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray


def backbone_secondary_structure(
    backbone: NDArray,
    peptide_bond_index: NDArray,
    donor_mask: NDArray[np.bool_],
) -> NDArray:
    r"""
    Assign simplified DSSP ``L/H/E`` states in the supplied peptide graph.

    ``backbone[N, 4, 3]`` contains observed N/CA/C/O coordinates. Directed
    ``peptide_bond_index[2, E]`` connects each carbonyl residue to its successor;
    disconnected and circular chains retain their actual topology. ``donor_mask``
    excludes proline and any other residue without an amide hydrogen. Missing
    predecessors have no inferred donor H. All carbonyls remain acceptors.

    Uses the Kabsch--Sander electrostatic hydrogen-bond equation and PyDSSP's
    three/four/five-turn and bridge definitions, expressed through real peptide
    neighbors instead of array offsets. Beta bridges can cross chain boundaries.
    This is the simplified three-state operation, not a complete mkdssp program.
    """
    backbone = np.asarray(backbone)
    if backbone.dtype.kind in "iu":
        backbone = backbone.astype(np.float64)
    num_residues = len(backbone)
    if not num_residues:
        return np.empty(0, dtype="U1")
    source, target = np.asarray(peptide_bond_index)
    if len(np.unique(source)) != len(source) or len(np.unique(target)) != len(target):
        raise ValueError("secondary structure requires a nonbranching peptide backbone")
    previous = np.full(num_residues, -1, dtype=np.int64)
    following = np.full(num_residues, -1, dtype=np.int64)
    previous[target] = source
    following[source] = target
    nitrogen, alpha_carbon, carbon, oxygen = np.moveaxis(backbone, 1, 0)
    # Kabsch & Sander (1983), doi:10.1002/bip.360221211; PyDSSP (MIT,
    # Copyright (c) 2022 Shintaro Minami) provides the inspected turn conventions:
    # e251a43ff8622fe0a555313b1567edce45e789e8, pydssp_numpy.py.
    with np.errstate(divide="ignore", invalid="ignore"):
        cn = nitrogen - carbon[np.maximum(previous, 0)]
        ca_n = nitrogen - alpha_carbon
        nh = cn / np.linalg.norm(cn, axis=-1, keepdims=True) + ca_n / np.linalg.norm(ca_n, axis=-1, keepdims=True)
        hydrogen = nitrogen + 1.01 * nh / np.linalg.norm(nh, axis=-1, keepdims=True)
        on = np.linalg.norm(oxygen[:, None] - nitrogen[None, :], axis=-1)
        ch = np.linalg.norm(carbon[:, None] - hydrogen[None, :], axis=-1)
        oh = np.linalg.norm(oxygen[:, None] - hydrogen[None, :], axis=-1)
        cn_distance = np.linalg.norm(carbon[:, None] - nitrogen[None, :], axis=-1)
        energy = (0.084 * 332) * (1 / on + 1 / ch - 1 / oh - 1 / cn_distance)
    hydrogen_bond = (energy < -0.5) & ((previous >= 0) & np.asarray(donor_mask, dtype=np.bool_))[None, :]

    paths = np.full((num_residues, 7), -1, dtype=np.int64)
    paths[:, 0] = np.arange(num_residues)
    for step in range(1, 7):
        preceding = paths[:, step - 1]
        paths[:, step] = np.where(preceding >= 0, following[np.maximum(preceding, 0)], -1)
    # The carbonyl and its next two peptide successors do not form scored bonds.
    for step in range(3):
        valid = paths[:, step] >= 0
        hydrogen_bond[np.arange(num_residues)[valid], paths[valid, step]] = False

    def contacts(acceptor: NDArray, donor: NDArray) -> NDArray:
        return hydrogen_bond[np.maximum(acceptor, 0), np.maximum(donor, 0)] & (acceptor >= 0) & (donor >= 0)

    helix = np.zeros(num_residues, dtype=np.bool_)
    alpha_helix = np.zeros(num_residues, dtype=np.bool_)
    for turn_length in (4, 3, 5):
        turn = contacts(np.arange(num_residues), paths[:, turn_length])
        starts = turn & (following >= 0) & turn[np.maximum(following, 0)]
        if turn_length != 4:
            # Four-turn helices take priority over overlapping three/five turns.
            starts &= ~alpha_helix[np.maximum(paths[:, 1], 0)] & ~alpha_helix[np.maximum(paths[:, 2], 0)]
        selected = paths[starts, 1 : turn_length + 1]
        helix[selected[selected >= 0]] = True
        if turn_length == 4:
            alpha_helix = helix.copy()

    row, column = np.arange(num_residues)[:, None], np.arange(num_residues)[None, :]
    previous_row, previous_column = previous[:, None], previous[None, :]
    following_row, following_column = following[:, None], following[None, :]
    parallel = (contacts(previous_row, column) & contacts(column, following_row)) | (
        contacts(previous_column, row) & contacts(row, following_column)
    )
    antiparallel = (contacts(row, column) & contacts(column, row)) | (
        contacts(previous_row, following_column) & contacts(previous_column, following_row)
    )
    strand = (parallel | antiparallel).any(axis=-1)
    return np.where(helix, "H", np.where(strand, "E", "L"))


def secondary_structure_fractions(assignments: Mapping[Any, str] | Sequence[str]) -> dict[str, float]:
    r"""
    Return loop, helix, and sheet fractions for ``L/H/E`` assignments.

    Examples:
        >>> from ofoldx.metrics import secondary_structure_fractions
        >>> secondary_structure_fractions("HHEL")
        {'loop': 0.25, 'helix': 0.5, 'sheet': 0.25}
    """
    values = tuple(assignments.values()) if isinstance(assignments, Mapping) else tuple(assignments)
    if not values:
        return {"loop": float("nan"), "helix": float("nan"), "sheet": float("nan")}
    return {
        "loop": values.count("L") / len(values),
        "helix": values.count("H") / len(values),
        "sheet": values.count("E") / len(values),
    }


def secondary_structure_agreement(
    predicted: Sequence[str],
    reference: Sequence[str | int | None],
) -> dict[str, float]:
    r"""
    Return shared per-class precision, recall, Jaccard intersection over union, and overall accuracy.

    Predictions and reference labels share a residue axis. ``None`` and integer
    zero entries are ignored. Integer labels ``1``, ``2``, and ``3`` mean ``L``,
    ``H``, and ``E``.
    """
    predicted_array = np.asarray(tuple(predicted))
    normalized_reference: list[str | None] = []
    for value in reference:
        if value is None or value == 0:
            normalized_reference.append(None)
        elif value == 1:
            normalized_reference.append("L")
        elif value == 2:
            normalized_reference.append("H")
        elif value == 3:
            normalized_reference.append("E")
        else:
            normalized_reference.append(str(value))
    reference_array = np.asarray(normalized_reference, dtype=object)
    if predicted_array.shape != reference_array.shape:
        raise ValueError("Secondary structure predictions and reference labels must share a residue axis")
    reference_mask = np.fromiter((value is not None for value in reference_array), dtype=np.bool_)
    names = ("loop", "helix", "sheet")
    labels = ("L", "H", "E")
    metrics: dict[str, float] = {}
    num_true_positives_total = 0
    for label, name in zip(labels, names, strict=True):
        num_true_positives = int(np.sum((predicted_array == label) & (reference_array == label)))
        num_false_positives = int(np.sum((predicted_array == label) & (reference_array != label) & reference_mask))
        num_false_negatives = int(np.sum((predicted_array != label) & (reference_array == label)))
        metrics[f"precision_{name}"] = (
            num_true_positives / (num_true_positives + num_false_positives)
            if num_true_positives + num_false_positives
            else float("nan")
        )
        metrics[f"recall_{name}"] = (
            num_true_positives / (num_true_positives + num_false_negatives)
            if num_true_positives + num_false_negatives
            else float("nan")
        )
        metrics[f"jaccard_{name}"] = (
            num_true_positives / (num_true_positives + num_false_positives + num_false_negatives)
            if num_true_positives + num_false_positives + num_false_negatives
            else float("nan")
        )
        num_true_positives_total += num_true_positives
    metrics["accuracy_overall"] = (
        num_true_positives_total / int(np.sum(reference_mask)) if np.any(reference_mask) else float("nan")
    )
    return metrics
