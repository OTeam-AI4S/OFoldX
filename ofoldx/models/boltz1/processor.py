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

r"""Input preparation for Boltz-1."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Self, cast

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from ...chemistry.rdkit import ConstraintFeatures, constraint_features
from ...data.crop import Cropper, crop_token_layout
from ...data.molecular import ELEMENTS, AtomFate, BondKind, EntityType, MolecularSystem, MonomerType
from ...data.structure import Structure
from ...data.tokenization import CLASS_MONOMER, TOKEN_INDEX, TOKENS, Encoding, TokenLayout, token_classes
from ...data.validation import pointer_to_index
from ...errors import InsufficientInformationError, RequestRef, UnsupportedError, fail
from ...functions.geometry import quaternion_to_rotation, rotate_vectors
from ...msa import MSA, MsaCollection, MsaRows, msa_rows, pair_msas
from ...provenance import Records, known
from ..base import Model, Processor
from ..layout import (
    UPSTREAM_STANDARD_WITH_MSE,
    LayoutTable,
    model_tokens,
    nonstandard_unknown_tokens,
    normalized_atom_identities,
    slot_map,
    token_frames,
    token_layout,
    token_representatives,
)
from ..preparation import (
    GatingPolicy,
    PreparationContext,
    PreparationRecord,
    PreparedInput,
    RegenerationScope,
    SlotMap,
    component_records,
    gate,
    missing_reference,
    reference_conformer_features,
)
from ..processing import preparation_generator, project_model_coordinates, project_model_features
from ..targets import StructureTarget, SymmetryPolicy, TruthState, prepare_target
from .config import Boltz1AtomFeaturesConfig, Boltz1ProcessorConfig
from .model import Boltz1Input, Boltz1Model, Boltz1Pocket, Boltz1PocketClass, Boltz1StructureTarget

_PROTEIN, _RNA, _DNA = MonomerType.PROTEIN, MonomerType.RNA, MonomerType.DNA
_NUCLEIC_FRAME = ("C1'", "C3'", "C4'")

BOLTZ1_LAYOUT = LayoutTable(
    family="boltz1",
    monomer_types={_PROTEIN: 0, _DNA: 1, _RNA: 2},
    residue_slots=None,
    monomer_slots=None,
    hydrogens="exclude",
    per_atom_components="nonstandard",
    exclude_designated_leaving=True,
    centre_atom={_PROTEIN: "CA", _DNA: "C1'", _RNA: "C1'"},
    frame_atoms={_PROTEIN: ("N", "CA", "C"), _DNA: _NUCLEIC_FRAME, _RNA: _NUCLEIC_FRAME},
    representative={
        TOKEN_INDEX[token]: name
        for token, name in (("G", "CA"), ("RNA_A", "C4"), ("RNA_G", "C4"), ("DNA_A", "C4"), ("DNA_G", "C4"))
    },
    representative_default={_PROTEIN: "CB", _DNA: "C2", _RNA: "C2"},
    exclude_water=True,
    standard_components=UPSTREAM_STANDARD_WITH_MSE,
)
BOLTZ1_GATING = GatingPolicy(
    required_states=frozenset({"atomic_number"}),
    allow_unknown_element=True,
    allow_unresolved_protonation=True,
    allow_unresolved_attachments=True,
)
BOLTZ1_SYMMETRY = SymmetryPolicy(components="all", resonance=True, pin_unobserved=False)

_NONPOLYMER = 3


class Boltz1Processor(Processor):
    r"""
    Prepare structures for Boltz-1.

    Args:
        config: Input-processing configuration. Defaults to a new instance of ``config_class``.
        device: Device of the prepared tensors. ``None`` selects CPU.
        dtype: Floating-point dtype of the prepared tensors. ``None`` selects ``torch.float32``.
        seed: Optional override for the reference-conformer seed.

    Notes:
        Retains the supplied configuration instance when ``seed`` is ``None``.
        Copies a supplied configuration before applying an explicit seed.

        Reference conformers and observed coordinates have independent availability.

        The token relation records positive chemical-edge presence and discards edge kind, role, order, and
        direction. It establishes neither covalence nor known absence. Reference-conformer operations that cannot
        represent directed coordination report an unsupported capability.
    """

    config_class = Boltz1ProcessorConfig
    config: Boltz1ProcessorConfig

    def __init__(
        self,
        config: Boltz1ProcessorConfig | None = None,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        seed: int | None = None,
    ) -> None:
        if config is None:
            config = self.config_class()
        elif seed is not None:
            config = config.copy()
        if seed is not None:
            config.seed = seed
        self.config = config
        super().__init__(device=device, dtype=dtype)

    @classmethod
    def from_model(
        cls,
        model: Boltz1Model,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> Self:
        r"""
        Construct a processor with input features matching the model.

        Args:
            model: Model whose configuration determines the input feature layout.
            device: Device of the prepared tensors. ``None`` selects CPU.
            dtype: Floating-point dtype of the prepared tensors. ``None`` selects ``torch.float32``.

        Returns:
            A processor with the matching input feature layout.
        """
        config = cls.config_class(atom_features=model.config.atom_features.dict())
        return cls(config, device=device, dtype=dtype)

    def validate_model_input_layout(self, model: Model) -> None:
        r"""Require the processor and model to agree on the input feature layout."""
        config = cast(Boltz1Model, model).config
        if self.config.atom_features != config.atom_features:
            fail(
                "value_invalid",
                RequestRef("atom_features", str(self.config.atom_features.dict())),
                model_atom_features=config.atom_features.dict(),
            )

    def prepare_input(
        self,
        structure: Structure,
        *,
        msa: Mapping[str, MSA] | MsaCollection | None = None,
        pocket: Boltz1Pocket | None = None,
        cropper: Cropper | None = None,
        generator: torch.Generator | np.random.Generator | None = None,
    ) -> PreparedInput[Boltz1Input]:
        r"""
        Prepare model features from one structure.

        Args:
            structure: Structure to fold. The structure supplies its own chemistry.
            msa: MSA pools by instance, an exact plan, or ``None``. When cropping with MSA evidence, supply pools.
            pocket: Optional binder-to-pocket condition.
            cropper: Optional training crop. Requires a NumPy generator.
            generator: PyTorch or NumPy generator for preparation.

        Returns:
            The prepared model input and its target correspondence. The regeneration scope covers every target atom in
                a new coordinate frame.
        """
        system = structure.system
        layout = token_layout(system, BOLTZ1_LAYOUT)
        if cropper is not None:
            if not isinstance(generator, np.random.Generator):
                fail("request_invalid_generator", RequestRef("generator", str(generator)), expected="NumPy generator")
            required = _pocket_required(system, layout, pocket)
            layout = crop_token_layout(structure, layout, cropper, required=required, generator=generator)
        slots = slot_map(system, layout, BOLTZ1_LAYOUT)
        accepted = gate(structure, slots, BOLTZ1_GATING)
        references, charges, sources, reference_records = reference_conformer_features(
            structure, slots, embed=missing_reference(system), seed=self.seed
        )
        constraints = _scope_constraints(system, slots)
        tokens, losses = model_tokens(system, layout)
        tokens = nonstandard_unknown_tokens(system, layout, tokens, BOLTZ1_LAYOUT, atomized_unknown="X")
        rows = _msa_rows(msa, system, layout, cropped=cropper is not None, max_msa_depth=self.config.max_msa_depth)
        torch_generator = preparation_generator(generator)
        features = _features(
            structure,
            slots,
            tokens,
            references,
            charges,
            constraints,
            rows,
            pocket,
            atom_features_config=self.config.atom_features,
            generator=torch_generator,
            device=self.device,
            dtype=self.dtype,
        )
        conformers = np.zeros(len(system.component_symbol), dtype=np.uint8)
        bound = slots.atom >= 0
        conformers[pointer_to_index(system.component_atom_ptr)[slots.atom[bound]]] = sources[bound]
        return PreparedInput(
            features,
            PreparationContext(
                structure,
                slots,
                RegenerationScope.all(system),
                PreparationRecord(
                    Records.concat((component_records("encoding_loss", losses.component), accepted, reference_records)),
                    conformers,
                ),
                spec=self.preparation_spec,
            ),
        )

    def prepare_target(
        self,
        target: Structure,
        *,
        prepared: PreparedInput[Boltz1Input],
    ) -> Boltz1StructureTarget:
        r"""
        Align coordinate truth to an existing prepared input.

        Args:
            target: Independent truth in the task's Cartesian frame.
            prepared: Input features and correspondence returned by `prepare_input`.

        Returns:
            The coordinate target with measured coordinates in ``float64`` precision.
                This step uses the existing input correspondence.
        """
        self._validate_prepared(prepared)
        truth = prepare_target(
            prepared,
            target,
            symmetry=BOLTZ1_SYMMETRY,
        )
        return self._target_tensors(prepared, truth)

    @property
    def seed(self) -> int:
        r"""Seed used to embed missing reference conformers."""
        return self.config.seed

    @seed.setter
    def seed(self, seed: int) -> None:
        self.config.seed = seed

    def _target_tensors(self, prepared: PreparedInput[Boltz1Input], target: StructureTarget) -> Boltz1StructureTarget:
        r"""Build the canonical coordinate target, chain spans, and slot-axis symmetry groups."""
        system = prepared.context.structure.system
        atom_ptr = system.component_atom_ptr[system.instance_component_ptr]
        observed = torch.from_numpy(target.truth == TruthState.OBSERVED)
        coordinates = torch.from_numpy(target.coordinates.copy())
        group_atoms, permutations = _symmetry_groups(prepared.context.slots, target)
        return Boltz1StructureTarget(  # type: ignore[call-arg]
            coordinates=project_model_coordinates(coordinates, observed, feature="Boltz1 target coordinates")
            .to(self.device)
            .unsqueeze(0),
            coordinate_mask=observed.to(self.device).unsqueeze(0),
            chain_span=torch.from_numpy(np.stack((atom_ptr[:-1], atom_ptr[1:]), axis=1)).to(self.device).unsqueeze(0),
            chain_equivalence_index=torch.from_numpy(system.instance_entity.astype(np.int64))
            .to(self.device)
            .unsqueeze(0),
            symmetry_atom_index=group_atoms.to(self.device).unsqueeze(0),
            symmetry_permutation=permutations.to(self.device).unsqueeze(0),
            batch_size=[1],
        )


def _symmetry_groups(slots: SlotMap, target: StructureTarget) -> tuple[Tensor, Tensor]:
    r"""
    The symmetry candidates on the slot axis: ``[G, W]`` slot indices and ``[G, P, W]`` permutations, identity
    first, ``-1`` padded; a candidate that moves a slot atom onto an atom without a slot is dropped.
    """
    candidates = target.symmetry
    slot_of = np.full(len(target.truth), -1, dtype=np.int64)
    slot_of[slots.atom[slots.atom >= 0]] = np.flatnonzero(slots.atom >= 0)
    groups: list[tuple[list[int], list[list[int]]]] = []
    for g in range(len(candidates.component)):
        atoms = candidates.atoms[candidates.atoms_ptr[g] : candidates.atoms_ptr[g + 1]]
        rows = candidates.permutation[candidates.permutation_ptr[g] : candidates.permutation_ptr[g + 1]]
        rows = rows.reshape(-1, len(atoms))
        visible = slot_of[atoms] >= 0
        if visible.sum() < 2:
            continue
        identity = slot_of[atoms[visible]].tolist()
        found = [identity]
        for row in rows:
            mapped = row[visible]
            if set(mapped.tolist()) == set(atoms[visible].tolist()):
                candidate = slot_of[mapped].tolist()
                if candidate not in found:
                    found.append(candidate)
        if len(found) > 1:
            groups.append((identity, found))
    width = max((len(identity) for identity, _ in groups), default=0)
    count = max((len(found) for _, found in groups), default=0)
    group_atoms = torch.full((len(groups), width), -1, dtype=torch.long)
    permutations = torch.full((len(groups), count, width), -1, dtype=torch.long)
    for g, (identity, found) in enumerate(groups):
        group_atoms[g, : len(identity)] = torch.tensor(identity)
        permutations[g, : len(found), : len(identity)] = torch.tensor(found)
    return group_atoms, permutations


def _pocket_required(system: MolecularSystem, layout: TokenLayout, pocket: Boltz1Pocket | None) -> NDArray[np.bool_]:
    r"""The tokens a crop must keep: every token of the binder instance and of the pocket residues."""
    required = np.zeros(len(layout.token_component), dtype=bool)
    if pocket is None:
        return required
    binder, components = _pocket_indices(system, pocket)
    token_instance = pointer_to_index(system.instance_component_ptr)[layout.token_component]
    return (token_instance == binder) | np.isin(layout.token_component, components)


def _pocket_indices(system: MolecularSystem, pocket: Boltz1Pocket) -> tuple[int, NDArray[np.int64]]:
    binder = int(system.instance_index([pocket.binder])[0])
    if binder < 0:
        fail("request_invalid_positions", RequestRef("pocket.binder", pocket.binder))
    components = system.component_index(list(pocket.pocket))
    if (components < 0).any():
        missing = pocket.pocket[int(np.flatnonzero(components < 0)[0])]
        fail("request_invalid_positions", RequestRef("pocket.pocket", str(missing)))
    return binder, components


def _pocket_feature(
    system: MolecularSystem,
    layout: TokenLayout,
    pocket: Boltz1Pocket | None,
    *,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    r"""
    A ``(N, 4)`` one-hot: every token of the binder instance BINDER, the named pocket residues POCKET, the rest
    UNSELECTED; ``pocket=None`` gives every token UNSPECIFIED.
    """
    count = len(layout.token_component)
    labels = np.full(count, Boltz1PocketClass.UNSPECIFIED, dtype=np.int64)
    if pocket is not None:
        binder, components = _pocket_indices(system, pocket)
        absent = components[~np.isin(components, layout.token_component)]
        if len(absent):
            fail("request_invalid_positions", RequestRef("pocket.pocket", str(system.component_refs(absent[:1])[0])))
        token_instance = pointer_to_index(system.instance_component_ptr)[layout.token_component]
        labels[:] = Boltz1PocketClass.UNSELECTED
        labels[np.isin(layout.token_component, components)] = Boltz1PocketClass.POCKET
        labels[token_instance == binder] = Boltz1PocketClass.BINDER
    return torch.nn.functional.one_hot(torch.from_numpy(labels), len(Boltz1PocketClass)).to(dtype=dtype)


def _msa_rows(
    msa: Mapping[str, MSA] | MsaCollection | None,
    system: MolecularSystem,
    layout: TokenLayout,
    *,
    cropped: bool,
    max_msa_depth: int,
) -> MsaRows | None:
    r"""Pair MSA pools or read a supplied row plan within the depth limit."""
    if msa is None:
        return None
    plan: MsaCollection | None
    if isinstance(msa, MsaCollection):
        if cropped:
            fail("msa_plan_with_crop", RequestRef("msa", "MsaCollection"))
        if msa.row_pairing.shape[0] > max_msa_depth:
            fail("msa_plan_too_deep", RequestRef("msa", str(msa.row_pairing.shape[0])), limit=max_msa_depth)
        plan = msa
    else:
        plan = pair_msas(msa, system, layout, max_rows=max_msa_depth)
    return None if plan is None else msa_rows(plan, system, layout)


def _constraint_scopes(system: MolecularSystem, slots: SlotMap) -> list[NDArray[np.int64]]:
    r"""
    The atom sets Boltz-1 derives steering constraints for: each non-polymer instance, and each non-standard polymer
    component other than MSE (standard residues and MSE are constraint-free upstream), that holds a slot atom and
    projects to RDKit on its own — every claim True, connections complete, no edge or external connection leaving it.
    """
    s = system.arrays()
    count, instances = len(s["component_symbol"]), len(s["instance_symbol"])
    atom_component = pointer_to_index(s["component_atom_ptr"])
    component_instance = pointer_to_index(s["instance_component_ptr"])
    entity = s["instance_entity"][component_instance]
    polymer = known(s["entity_type_state"][entity]) & (s["entity_type"][entity] == EntityType.POLYMER)
    standard = token_classes(system).encoding == Encoding.EXACT
    standard |= system.text("component", s["component_symbol"]) == "MSE"
    unit = np.where(polymer, np.arange(count), count + component_instance)
    complete = s["component_topology_complete"] & s["component_heavy_atoms_complete"]
    complete &= system.component_hydrogens_complete & s["instance_connections_complete"][component_instance]
    atom_unit = unit[atom_component]
    first, second = s["edge_index"].astype(np.int64)
    crossing = atom_unit[first] != atom_unit[second]
    leaving = np.zeros(count + instances, dtype=bool)
    leaving[atom_unit[first[crossing]]] = leaving[atom_unit[second[crossing]]] = True
    leaving[atom_unit[s["external_atom"].astype(np.int64)]] = True
    blocked = np.zeros(count + instances, dtype=bool)
    blocked[unit[~complete | (polymer & standard)]] = True
    atom_known = (
        known(s["atomic_number_state"])
        & known(s["formal_charge_state"])
        & known(s["implicit_hydrogens_state"])
        & (s["atom_fate"] != AtomFate.UNDETERMINED)
    )
    blocked[atom_unit[~atom_known]] = True
    used = np.zeros(count + instances, dtype=bool)
    used[atom_unit[slots.atom[slots.atom >= 0]]] = True
    scopes = np.flatnonzero(used & ~leaving & ~blocked)
    return [np.flatnonzero(atom_unit == u) for u in scopes.tolist()]


def _scope_constraints(system: MolecularSystem, slots: SlotMap) -> list[ConstraintFeatures]:
    r"""Derive steering constraints for each candidate scope that projects cleanly to RDKit."""
    constraints: list[ConstraintFeatures] = []
    for atoms in _constraint_scopes(system, slots):
        try:
            constraints.append(constraint_features(system, atoms))
        except (InsufficientInformationError, UnsupportedError):
            continue
    return constraints


def _atom_names(system: MolecularSystem, atoms: NDArray[np.int64]) -> list[str]:
    r"""Atom names in four characters; a longer or non-printable name becomes its element and a per-instance count."""
    norm_names, norm_numbers = normalized_atom_identities(system, atoms, mse_to_met=True)
    names = norm_names.tolist()
    instance = pointer_to_index(system.instance_component_ptr)[
        pointer_to_index(system.component_atom_ptr)[atoms]
    ].tolist()
    elements = norm_numbers.tolist()
    counts: dict[tuple[int, str], int] = {}
    encoded = []
    for name, owner, number in zip(names, instance, elements):
        if len(name) > 4 or any(not 32 <= ord(character) < 96 for character in name):
            element = ELEMENTS[number].upper()
            counts[owner, element] = counts.get((owner, element), 0) + 1
            name = f"{element}{counts[owner, element]}"
        encoded.append(name)
    return encoded


def _steering(
    system: MolecularSystem, slots: SlotMap, constraints: list[ConstraintFeatures], dtype: torch.dtype
) -> dict[str, Tensor]:
    r"""Constraint features on the slot axis, covalent connections between instances and same-entity chain pairs."""
    s = system.arrays()
    slot_of = np.full(len(s["atom_symbol"]), -1, dtype=np.int64)
    slot_of[slots.atom[slots.atom >= 0]] = np.flatnonzero(slots.atom >= 0)

    def rows(index: NDArray[np.int64], *flags: NDArray) -> tuple[Tensor, ...]:
        mapped = slot_of[index]
        keep = (mapped >= 0).all(axis=1)
        return (torch.from_numpy(mapped[keep].T.copy()), *(torch.from_numpy(flag[keep].copy()) for flag in flags))

    def joined(name: str, width: int) -> NDArray:
        parts = [getattr(c, name) for c in constraints]
        return np.concatenate(parts) if parts else np.zeros((0, width) if width else 0)

    pairs, bond, angle, lower, upper = rows(
        joined("pairs", 2).astype(np.int64),
        joined("bond_pair", 0).astype(bool),
        joined("angle_pair", 0).astype(bool),
        joined("lower", 0).astype(np.float64),
        joined("upper", 0).astype(np.float64),
    )
    chiral, positive = rows(joined("chiral", 4).astype(np.int64), joined("chiral_positive", 0).astype(bool))
    stereo, trans = rows(joined("stereobond", 4).astype(np.int64), joined("stereo_trans", 0).astype(bool))
    (planar,) = rows(joined("planar", 6).astype(np.int64))
    component_instance = pointer_to_index(s["instance_component_ptr"])
    atom_instance = component_instance[pointer_to_index(s["component_atom_ptr"])]
    first, second = s["edge_index"].astype(np.int64)
    covalent = known(s["bond_kind_state"]) & (s["bond_kind"] == BondKind.COVALENT)
    between = covalent & (atom_instance[first] != atom_instance[second])
    between &= (slot_of[first] >= 0) & (slot_of[second] >= 0)
    connected_chains = np.stack((atom_instance[first[between]], atom_instance[second[between]]))
    connected_atoms = np.stack((slot_of[first[between]], slot_of[second[between]]))
    active = np.unique(atom_instance[slots.atom[slots.atom >= 0]])
    entity = s["instance_entity"]
    left, right = np.triu_indices(len(active), 1)
    same = entity[active[left]] == entity[active[right]]
    symmetric = np.stack((active[left][same], active[right][same]))
    return {
        "geometry_pair_index": pairs,
        "geometry_bond_mask": bond,
        "geometry_angle_mask": angle,
        "geometry_upper_bounds": upper.to(dtype),
        "geometry_lower_bounds": lower.to(dtype),
        "chiral_atom_index": chiral,
        "chiral_atom_positive": positive,
        "stereobond_index": stereo,
        "stereobond_trans": trans,
        "planar_bond_index": planar,
        "connected_chain_index": torch.from_numpy(connected_chains.astype(np.int64)),
        "connected_atom_index": torch.from_numpy(connected_atoms.astype(np.int64)),
        "symmetric_chain_index": torch.from_numpy(symmetric.astype(np.int64)),
    }


def _token_bonds(system: MolecularSystem, layout: TokenLayout, *, dtype: torch.dtype = torch.float32) -> Tensor:
    r"""
    ``[N, N]``: 1 between two tokens a KNOWN covalent edge joins (upstream's per-atom component bonds and covalent
    connections), except polymer junctions — an edge from one component's next port to another's previous port in the
    same instance — which upstream never lists.
    """
    s = system.arrays()
    first, second = s["edge_index"].astype(np.int64)
    component = pointer_to_index(s["component_atom_ptr"])
    left, right = component[first], component[second]
    port = s["component_port"].astype(np.int64)
    junction = ((port[left, 1] == first) & (port[right, 0] == second)) | (
        (port[left, 0] == first) & (port[right, 1] == second)
    )
    instance = pointer_to_index(s["instance_component_ptr"])
    junction &= (left != right) & (instance[left] == instance[right])
    covalent = known(s["bond_kind_state"]) & (s["bond_kind"] == BondKind.COVALENT)
    a, b = layout.atom_token[first], layout.atom_token[second]
    linked = covalent & ~junction & (a >= 0) & (b >= 0) & (a != b)
    bonds = torch.zeros(len(layout.token_component), len(layout.token_component), dtype=dtype)
    bonds[torch.from_numpy(a[linked]), torch.from_numpy(b[linked])] = 1
    bonds[torch.from_numpy(b[linked]), torch.from_numpy(a[linked])] = 1
    return bonds


def _msa_features(
    rows: MsaRows | None, tokens: NDArray[np.int64], *, dtype: torch.dtype = torch.float32
) -> dict[str, Tensor]:
    r"""Build MSA classes, transformed deletion values, pairing flags, profiles, and mean deletion values."""
    calc_dtype = torch.promote_types(dtype, torch.float32)
    if rows is None:
        token = torch.from_numpy(tokens[None].copy())
        has_deletion = torch.zeros((1, len(tokens)), dtype=torch.bool)
        deletion_value = torch.zeros((1, len(tokens)), dtype=dtype)
        paired = torch.ones((1, len(tokens)), dtype=dtype)
        deletion_mean = torch.zeros(len(tokens), dtype=dtype)
    else:
        token = torch.from_numpy(rows.token.astype(np.int64))
        np_dtype = np.float64 if calc_dtype == torch.float64 else np.float32
        deletions = torch.from_numpy(rows.deletions.astype(np_dtype))
        raw_deletion_value = (math.pi / 2) * torch.atan(deletions / 3)
        has_deletion = torch.from_numpy(rows.deletions > 0)
        deletion_value = raw_deletion_value.to(dtype=dtype)
        paired = torch.from_numpy(rows.paired).to(dtype=dtype)
        deletion_mean = raw_deletion_value.mean(dim=0).to(dtype=dtype)
    return {
        "msa_tokens": token,
        "has_deletion": has_deletion,
        "deletion_value": deletion_value,
        "msa_paired": paired,
        "msa_mask": torch.ones_like(token, dtype=torch.bool),
        "msa_profile": torch.nn.functional.one_hot(token, len(TOKENS)).to(dtype=calc_dtype).mean(dim=0).to(dtype=dtype),
        "deletion_mean": deletion_mean,
    }


def _features(
    structure: Structure,
    slots: SlotMap,
    tokens: NDArray[np.int64],
    references: NDArray[np.float64],
    charges: NDArray[np.int8],
    constraints: list[ConstraintFeatures],
    rows: MsaRows | None,
    pocket: Boltz1Pocket | None,
    *,
    atom_features_config: Boltz1AtomFeaturesConfig,
    device: torch.device,
    dtype: torch.dtype,
    generator: torch.Generator | None,
) -> Boltz1Input:
    r"""The Boltz-1 tensors of one prepared task (upstream featurisation over the slot axis)."""
    system = structure.system
    s = system.arrays()
    layout = slots.layout
    atom = slots.atom
    num_atoms, num_tokens = len(atom), len(layout.token_component)
    atom_component = pointer_to_index(s["component_atom_ptr"])
    component_instance = pointer_to_index(s["instance_component_ptr"])
    token_instance = component_instance[layout.token_component]
    entity = s["instance_entity"]
    instance_polymer = known(s["entity_type_state"][entity]) & (s["entity_type"][entity] == EntityType.POLYMER)
    residue_index = np.where(
        instance_polymer[token_instance], layout.token_component - s["instance_component_ptr"][token_instance], 0
    )
    copy = system.instance_entity_ordinal
    monomer = CLASS_MONOMER[layout.token_class]
    molecule_type = np.array(
        [BOLTZ1_LAYOUT.monomer_types.get(MonomerType(m), _NONPOLYMER) for m in monomer.tolist()], dtype=np.int64
    )
    slot_of = np.full(len(s["atom_symbol"]), -1, dtype=np.int64)
    slot_of[atom] = np.arange(num_atoms)

    pos_dtype = torch.promote_types(dtype, torch.float32)
    reference_positions = (
        torch.from_numpy(references.copy())
        if pos_dtype == torch.float64
        else torch.from_numpy(references.astype(np.float32))
    )
    reference_space_id = torch.from_numpy(atom_component[atom])
    # Boltz-1 applies a single rigid transform to the uncentered reference coordinates.
    random_device = reference_positions.device if generator is None else generator.device
    transform = torch.randn(7, device=random_device, dtype=pos_dtype, generator=generator).to(
        reference_positions.device
    )
    reference_positions = rotate_vectors(reference_positions, quaternion_to_rotation(transform[:4])) + transform[4:]
    reference_positions = reference_positions.to(dtype=dtype)
    names = _atom_names(system, atom)
    characters = torch.tensor(
        [[ord(c) - 32 if c != " " else 0 for c in name.ljust(4)] for name in names], dtype=torch.long
    ).reshape(num_atoms, 4)
    _, norm_numbers = normalized_atom_identities(system, atom, mse_to_met=True)
    atomic_number = torch.from_numpy(norm_numbers)
    atom_mask = torch.ones(num_atoms, dtype=torch.bool)
    atom_features = torch.cat(
        (
            reference_positions,
            torch.from_numpy(charges).to(dtype=dtype).unsqueeze(-1),
            atom_mask.unsqueeze(-1).to(dtype=dtype),
            torch.nn.functional.one_hot(atomic_number, atom_features_config.element_vocab_size).to(dtype=dtype),
            torch.nn.functional.one_hot(characters, atom_features_config.atom_name_vocab_size)
            .flatten(-2)
            .to(dtype=dtype),
        ),
        dim=-1,
    )
    token_bonds = _token_bonds(system, layout, dtype=dtype)
    np_period_dtype = np.float64 if dtype == torch.float64 else np.float32
    tensors: dict[str, Tensor] = {
        "token_mask": torch.ones(num_tokens, dtype=torch.bool),
        "residue_index": torch.from_numpy(residue_index.astype(np.int64)),
        "chain_index": torch.from_numpy(token_instance),
        "entity_index": torch.from_numpy(entity[token_instance].astype(np.int64)),
        "symmetry_index": torch.from_numpy(copy[token_instance]),
        "token_index": torch.arange(num_tokens),
        "atom_features": atom_features,
        "atom_to_token": torch.from_numpy(slots.token),
        "atom_mask": atom_mask,
        "reference_positions": reference_positions,
        "reference_space_id": reference_space_id,
        "atom_token_index": torch.from_numpy(np.arange(num_atoms) - layout.token_atom_ptr[slots.token]),
        "token_center_atom_index": torch.from_numpy(slot_of[layout.token_centre_atom]),
        "token_representative_atom_index": torch.from_numpy(
            slot_of[token_representatives(system, layout, BOLTZ1_LAYOUT)]
        ),
        "residue_type_features": torch.nn.functional.one_hot(torch.from_numpy(tokens), len(TOKENS)).to(dtype=dtype),
        "token_bonds": token_bonds,
        "molecule_type": torch.from_numpy(molecule_type),
        "frame_atom_index": torch.from_numpy(slot_of[token_frames(system, layout, BOLTZ1_LAYOUT)]),
        "cyclic_period": torch.from_numpy(system.instance_cyclic_period[token_instance].astype(np_period_dtype)),
        "pocket_feature": _pocket_feature(system, layout, pocket, dtype=dtype),
        **_steering(system, slots, constraints, dtype),
        **_msa_features(rows, tokens, dtype=dtype),
    }
    placed = {
        name: (
            project_model_features(
                value, torch.ones_like(value, dtype=torch.bool), dtype=dtype, feature=f"Boltz1 prepared {name}"
            ).to(device=device)
            if value.is_floating_point()
            else value.to(device=device)
        )
        for name, value in tensors.items()
    }
    return Boltz1Input(  # type: ignore[call-arg]
        **{name: value.unsqueeze(0) for name, value in placed.items()},
        atom_index=torch.from_numpy(atom.copy()).to(device).unsqueeze(0),
        batch_size=[],
    )
