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

r"""
Training crops over a ``TokenLayout`` (protocol and policies kept from the earlier ``data/crop.py``; a numpy
``Generator`` instead of a torch one; masks instead of index tensors).

A crop keeps whole component groups (every token of a component or none). ``required`` tokens pull in their whole
groups; ``anchor`` tokens, when given, guarantee that the crop holds at least one of them. Geometric policies read token
positions from the structure's coordinates where their evidence is not ``NONE``.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from functools import partial
from typing import Protocol

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from ..errors import RequestRef, fail
from .structure import Structure
from .tokenization import TokenLayout, select_tokens
from .validation import check_mask, pointer_to_index

_BLOCK = 1 << 20  # pairwise-distance elements per block


class Cropper(Protocol):
    r"""A configured crop policy over one token axis: the mask of the tokens it keeps."""

    def __call__(
        self,
        structure: Structure,
        layout: TokenLayout,
        *,
        required: NDArray[np.bool_] | None,
        generator: np.random.Generator,
    ) -> NDArray[np.bool_]: ...


def crop_token_layout(
    structure: Structure,
    layout: TokenLayout,
    cropper: Cropper,
    *,
    required: NDArray[np.bool_] | None = None,
    generator: np.random.Generator,
) -> TokenLayout:
    r"""Apply one configured crop policy."""
    return select_tokens(layout, cropper(structure, layout, required=required, generator=generator))


def resolved_token_mask(structure: Structure, layout: TokenLayout) -> NDArray[np.bool_]:
    r"""Tokens holding at least one atom whose coordinates are not ``NONE``."""
    count = len(layout.token_component)
    owner = pointer_to_index(layout.token_atom_ptr)
    return np.bincount(owner[structure.coordinate_mask[layout.token_atoms]], minlength=count) > 0


def continuous_crop(
    structure: Structure,
    layout: TokenLayout,
    *,
    max_tokens: int,
    required: NDArray[np.bool_] | None = None,
    anchor: NDArray[np.bool_] | None = None,
    generator: np.random.Generator,
) -> NDArray[np.bool_]:
    r"""Contiguous token-axis neighbourhoods: required tokens seed their instances, other instances a random token."""
    required, anchor, limit, group, sizes = _state(layout, max_tokens, required, anchor)
    if limit == len(group):
        return np.ones(limit, dtype=bool)
    base = _add_group(
        required.copy(),
        np.ones_like(required) if anchor is None else anchor,
        group,
        sizes,
        limit,
        "anchor",
        generator=generator,
    )
    instance = _token_instance(structure, layout)
    tokens = np.arange(len(base))
    scores = np.full(len(base), np.inf)
    for value in np.unique(instance):
        members = tokens[instance == value]
        seeds = members[base[members]]
        if not len(seeds):
            seeds = members[[generator.integers(len(members))]]
        scores[members] = np.abs(members[:, None] - seeds[None, :]).min(axis=1)
    return _complete(base, scores, limit, group, sizes, generator)


def spatial_crop(
    structure: Structure,
    layout: TokenLayout,
    *,
    max_tokens: int,
    required: NDArray[np.bool_] | None = None,
    anchor: NDArray[np.bool_] | None = None,
    generator: np.random.Generator,
) -> NDArray[np.bool_]:
    r"""The tokens nearest to a random resolved token (one from ``anchor`` and ``required`` when given)."""
    required, anchor, limit, group, sizes = _state(layout, max_tokens, required, anchor)
    if limit == len(group):
        return np.ones(limit, dtype=bool)
    coordinates, resolved = _token_coordinates(structure, layout)
    if not resolved.any():
        fail("value_invalid", RequestRef("structure", "no resolved token"), invariant="spatial")
    base = required.copy()
    if anchor is not None and not (base & anchor).any():
        remaining = limit - int(base.sum())
        joint = anchor & resolved & (sizes[group] <= remaining)
        if joint.any():
            anchor = joint
        elif not (base & resolved).any():
            resolved_groups = np.zeros(len(sizes), dtype=bool)
            resolved_groups[group[resolved]] = True
            cost = sizes + np.where(resolved_groups, 0, sizes[resolved_groups].min())
            anchor = anchor & (cost[group] <= remaining)
        base = _add_group(base, anchor, group, sizes, limit, "anchor", generator=generator)
    base = _add_group(base, resolved, group, sizes, limit, "resolved", generator=generator)
    scores = _spatial_scores(coordinates, resolved, np.flatnonzero(base & resolved))
    return _complete(base, scores, limit, group, sizes, generator)


def interface_crop(
    structure: Structure,
    layout: TokenLayout,
    *,
    max_tokens: int,
    interface_cutoff: float = 15.0,
    required: NDArray[np.bool_] | None = None,
    anchor: NDArray[np.bool_] | None = None,
    generator: np.random.Generator,
) -> NDArray[np.bool_]:
    r"""
    Around a random resolved contact that fits the token budget with the required and anchor groups.

    Without a fitting contact between distinct instances within ``interface_cutoff``, use ``spatial_crop``.
    """
    required_mask, anchor, limit, group, sizes = _state(layout, max_tokens, required, anchor)
    if limit == len(group):
        return np.ones(limit, dtype=bool)
    coordinates, resolved = _token_coordinates(structure, layout)
    instance = _token_instance(structure, layout)
    tokens = np.flatnonzero(resolved)
    contacts = _contact_pairs(coordinates, tokens, tokens, interface_cutoff, instance=instance)
    selected, _ = _sample_contact(contacts, required_mask, anchor, group, sizes, limit, generator)
    if selected is None:
        return spatial_crop(
            structure, layout, max_tokens=max_tokens, required=required_mask, anchor=anchor, generator=generator
        )
    base = required_mask | np.isin(group, group[selected])
    if anchor is not None:
        base = _add_group(base, anchor, group, sizes, limit, "anchor", generator=generator)
    scores = _spatial_scores(coordinates, resolved, np.flatnonzero(base))
    return _complete(base, scores, limit, group, sizes, generator)


def instance_anchored_crop(
    structure: Structure,
    layout: TokenLayout,
    *,
    cropper,
    instances: Sequence[str],
    required: NDArray[np.bool_] | None = None,
    anchor: NDArray[np.bool_] | None = None,
    generator: np.random.Generator,
) -> NDArray[np.bool_]:
    r"""A configured policy (accepting ``anchor``) whose anchors are restricted to the named instances."""
    if instances:
        restricted = np.isin(_token_instance(structure, layout), structure.system.instance_index(list(instances)))
        anchor = restricted if anchor is None else restricted & check_mask("anchor", anchor, len(restricted))
    return cropper(structure, layout, required=required, anchor=anchor, generator=generator)


def interface_anchored_crop(
    structure: Structure,
    layout: TokenLayout,
    *,
    cropper,
    instances: Sequence[str],
    interface_cutoff: float = 15.0,
    required: NDArray[np.bool_] | None = None,
    anchor: NDArray[np.bool_] | None = None,
    generator: np.random.Generator,
) -> NDArray[np.bool_]:
    r"""
    A configured policy that must keep one resolved contact between the two named instances.

    A built-in policy bound with ``functools.partial`` samples among contacts that fit its token budget.
    For an opaque policy, sample among contacts with the smallest combined cost.
    """
    if len(instances) != 2 or instances[0] == instances[1]:
        fail("value_invalid", RequestRef("instances", ",".join(instances)), invariant="two_distinct")
    max_tokens = None
    if isinstance(cropper, partial) and cropper.func in (continuous_crop, spatial_crop, interface_crop):
        max_tokens = cropper.keywords.get("max_tokens")
    count = len(layout.token_component)
    required_groups, anchor, limit, group, sizes = _state(
        layout, count if max_tokens is None else max_tokens, required, anchor
    )
    left, right = structure.system.instance_index(list(instances))
    coordinates, resolved = _token_coordinates(structure, layout)
    instance = _token_instance(structure, layout)
    first, second = (np.flatnonzero(resolved & (instance == value)) for value in (left, right))
    contacts = _contact_pairs(coordinates, first, second, interface_cutoff)
    selected, contact_found = _sample_contact(contacts, required_groups, anchor, group, sizes, max_tokens, generator)
    if selected is None:
        if contact_found:
            fail("value_invalid", RequestRef("max_tokens", str(limit)), invariant="interface_fits")
        fail(
            "value_invalid", RequestRef("instances", ",".join(instances)), invariant="contact", cutoff=interface_cutoff
        )
    required = np.zeros(count, dtype=bool) if required is None else np.array(required, dtype=bool, copy=True)
    required[selected] = True
    return cropper(structure, layout, required=required, anchor=anchor, generator=generator)


def _contact_pairs(
    coordinates, first, second, cutoff, *, instance=None
) -> Iterator[tuple[NDArray[np.int64], NDArray[np.int64]]]:
    r"""Yield contacts in bounded row blocks, counting each inter-instance pair once for a single token set."""
    if not len(first) or not len(second) or cutoff < 0:
        return
    if instance is not None and np.all(instance[first] == instance[first[0]]):
        return
    target = cKDTree(coordinates[second])
    # Keep the original row blocks so that a seeded reservoir makes the same draws.
    step = max(1, _BLOCK // len(second))
    # The tree compares squared radii. Apply the inclusive cutoff to distances, including rounded ties.
    radius = np.nextafter(float(cutoff), np.inf)
    for start in range(0, len(first), step):
        source = first[start : start + step]
        tree = cKDTree(coordinates[source], balanced_tree=False)
        hits = tree.sparse_distance_matrix(target, radius, output_type="ndarray")
        rows, columns = source[hits["i"]], second[hits["j"]]
        keep = hits["v"] <= cutoff
        if instance is not None:
            keep &= (rows < columns) & (instance[rows] != instance[columns])
        if keep.any():
            yield rows[keep], columns[keep]


def _sample_contact(contacts, required, anchor, group, sizes, max_tokens, generator):
    r"""Sample uniformly over feasible contacts, or the cheapest contacts for an opaque cropper."""
    base = int(required.sum())
    token_cost = np.where(required, 0, sizes[group])
    anchored = None
    if anchor is not None and not (required & anchor).any():
        anchor_groups = np.zeros(len(sizes), dtype=bool)
        anchor_groups[group[anchor]] = True
        extra = sizes[anchor_groups].min()
        anchored = anchor_groups[group]

    selected, seen = None, 0
    found = False
    limit = len(group) if max_tokens is None else max_tokens
    for left, right in contacts:
        found = True
        costs = base + token_cost[left] + token_cost[right]
        if anchored is not None:
            costs += np.where(anchored[left] | anchored[right], 0, extra)
        if max_tokens is None and (cost := int(costs.min())) < limit:
            selected, seen, limit = None, 0, cost
        fits = costs <= limit
        count = np.count_nonzero(fits)
        if not count:
            continue
        seen += count
        offset = int(generator.integers(seen))
        if offset < count:
            # Recover the row-major draw without sorting the tree's output.
            keys = left[fits] * len(group) + right[fits]
            keys.partition(offset)
            selected = np.array(divmod(keys[offset], len(group)))
    return selected, found


def _token_instance(structure: Structure, layout: TokenLayout) -> NDArray[np.int64]:
    pointer = structure.system.instance_component_ptr
    return np.searchsorted(pointer, layout.token_component, side="right") - 1


def _token_coordinates(structure: Structure, layout: TokenLayout) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    r"""Per token: its centre atom's coordinates when present, else the mean of its present atoms; and presence."""
    count = len(layout.token_component)
    owner = pointer_to_index(layout.token_atom_ptr)
    present = structure.coordinate_mask[layout.token_atoms]
    sums = np.zeros((count, 3))
    np.add.at(sums, owner[present], structure.coordinates[layout.token_atoms[present]])
    counts = np.bincount(owner[present], minlength=count)
    resolved = counts > 0
    coordinates = np.where(resolved[:, None], sums / np.maximum(counts, 1)[:, None], 0.0)
    centre = layout.token_centre_atom
    centred = structure.coordinate_mask[centre]
    coordinates[centred] = structure.coordinates[centre[centred]]
    return coordinates, resolved


def _state(layout: TokenLayout, max_tokens: int, required, anchor):
    r"""Component groups, the required tokens grown to whole groups, and the token limit (``required`` must fit)."""
    count = len(layout.token_component)
    _, group, sizes = np.unique(layout.token_component, return_inverse=True, return_counts=True)
    required = np.zeros(count, dtype=bool) if required is None else check_mask("required", required, count)
    required_groups = np.zeros(len(sizes), dtype=bool)
    required_groups[group[required]] = True
    required = required_groups[group]
    limit = min(max_tokens, count)
    if int(required.sum()) > limit:
        fail("value_invalid", RequestRef("required", str(int(required.sum()))), invariant="fits", limit=limit)
    if anchor is not None:
        anchor = check_mask("anchor", anchor, count)
        if not anchor.any():
            fail("value_invalid", RequestRef("anchor", "no candidate token"))
    return required, anchor, limit, group, sizes


def _add_group(base, candidates, group, sizes, limit, argument, *, generator):
    if (base & candidates).any():
        return base
    groups = np.zeros(len(sizes), dtype=bool)
    groups[group[candidates]] = True
    groups &= sizes <= limit - int(base.sum())
    feasible = np.flatnonzero(candidates & groups[group])
    if not len(feasible):
        fail("value_invalid", RequestRef(argument, "groups"), invariant="fits", limit=limit)
    chosen = group[feasible[generator.integers(len(feasible))]]
    return base | (group == chosen)


def _complete(base, scores, limit, group, sizes, generator) -> NDArray[np.bool_]:
    selected = np.zeros(len(sizes), dtype=bool)
    selected[group[base]] = True
    remaining = limit - int(sizes[selected].sum())
    if remaining:
        candidates = generator.permutation(np.flatnonzero(~selected))
        best = np.full(len(sizes), np.inf)
        np.minimum.at(best, group, scores)
        for candidate in candidates[np.argsort(best[candidates], kind="stable")]:
            if sizes[candidate] <= remaining:
                selected[candidate] = True
                remaining -= int(sizes[candidate])
                if not remaining:
                    break
    return selected[group]


def _distances(left: NDArray[np.float64], right: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.sqrt(((left[:, None, :] - right[None, :, :]) ** 2).sum(axis=-1))


def _spatial_scores(coordinates, resolved, seeds) -> NDArray[np.float64]:
    seeds = seeds[resolved[seeds]]
    scores = np.full(len(coordinates), np.inf)
    rows = np.flatnonzero(resolved)
    step = max(1, _BLOCK // max(len(seeds), 1))
    for start in range(0, len(rows), step):
        block = rows[start : start + step]
        scores[block] = _distances(coordinates[block], coordinates[seeds]).min(axis=1)
    return scores
