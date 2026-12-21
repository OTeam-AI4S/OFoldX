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

r"""Input preparation for BioEmu2."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Self, cast

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from torch import Tensor

from ...chemistry.definitions import ComponentLibrary
from ...data.molecular import (
    ELEMENTS,
    AtomSite,
    BondKind,
    BondOrigin,
    ComponentRef,
    EntityType,
    MolecularSystem,
    MonomerType,
    ReferenceSource,
)
from ...data.structure import Structure
from ...data.tokenization import CLASS_MONOMER, TOKENS, TokenLayout, token_classes
from ...data.validation import pointer_to_index
from ...errors import RequestRef, fail
from ...msa import MSA, MsaCollection, msa_rows, pair_msas
from ...msa.alignment import instance_monomer
from ...provenance import Records, known
from ..base import Model, Processor
from ..layout import (
    UPSTREAM_STANDARD_WITH_MSE,
    LayoutTable,
    model_tokens,
    nonstandard_unknown_tokens,
    normalized_atom_identities,
    slot_map,
    token_layout,
)
from ..preparation import (
    ConformerSource,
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
    reference_definitions,
)
from ..targets import SymmetryPolicy, TruthState, prepare_target
from .config import BIOEMU2_METHOD_TYPES, BioEmu2ProcessorConfig
from .model import BioEmu2Input, BioEmu2Model, BioEmu2StructureTarget

_PROTEIN, _RNA, _DNA = MonomerType.PROTEIN, MonomerType.RNA, MonomerType.DNA

#: Canonical layout matching BioEmu2's heavy-atom, terminal-capping-free model features.
BIOEMU2_LAYOUT = LayoutTable(
    family="bioemu2",
    monomer_types={_PROTEIN: 0, _DNA: 1, _RNA: 2},
    residue_slots=None,
    monomer_slots=None,
    hydrogens="exclude",
    per_atom_components="nonstandard",
    exclude_designated_leaving=True,
    centre_atom={_PROTEIN: "CA", _RNA: "C1'", _DNA: "C1'"},
    frame_atoms={},
    representative={},
    representative_default={},
    exclude_water=True,
    standard_components=UPSTREAM_STANDARD_WITH_MSE,
)

BIOEMU2_GATING = GatingPolicy(
    required_states=frozenset({"atomic_number"}),
    allow_unknown_element=True,
    allow_unresolved_protonation=True,
    allow_unresolved_attachments=True,
)
BIOEMU2_SYMMETRY = SymmetryPolicy(components="ligands", resonance=True, pin_unobserved=True)

_MODE_TO_METHOD = {"equilibrium": "md", "structure": "non-md"}
_CONTACT_CLASSES = {
    "UNSPECIFIED": 0,
    "UNSELECTED": 1,
    "POCKET>BINDER": 2,
    "BINDER>POCKET": 3,
    "CONTACT": 4,
}


class BioEmu2Processor(Processor):
    r"""
    Prepare biomolecular systems for BioEmu2 structure prediction and ensemble sampling.

    Args:
        config: Input-processing configuration. Defaults to a new ``config_class`` instance.
        device: Device of the prepared tensors. ``None`` selects CPU.
        dtype: Floating-point dtype of the prepared tensors. ``None`` selects ``torch.float32``.

    Notes:
        Supports protein, RNA, DNA, ligand, and branched components through OFoldX's
        canonical systems. Standard polymer residues are residue tokens centred on CA or
        C1'; non-standard polymer components and non-polymer components are one token per
        heavy atom. Every token, one-hot, MSA profile, and MSA class axis uses the 72
        canonical classes of ``ofoldx.data.tokenization.TOKENS``. MSA feature
        preparation follows OFoldX's canonical alignment conventions: query-only features
        are emitted when no MSA is supplied, and supplied pools/plans are paired with
        ``pair_msas`` and spread with ``msa_rows``.
    """

    config_class = BioEmu2ProcessorConfig
    config: BioEmu2ProcessorConfig

    def __init__(
        self,
        config: BioEmu2ProcessorConfig | None = None,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        self.config = self.config_class() if config is None else config
        super().__init__(device=device, dtype=dtype)

    @classmethod
    def from_model(
        cls,
        model: BioEmu2Model,
        *,
        config: BioEmu2ProcessorConfig | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> Self:
        r"""
        Construct a processor whose tensor layout matches ``model``.

        Args:
            model: Model whose configuration determines the atom window and pocket layout.
            config: Optional input-processing configuration.
            device: Device of the prepared tensors. ``None`` selects CPU.
            dtype: Floating-point dtype of the prepared tensors. ``None`` selects ``torch.float32``.

        Returns:
            A processor validated against ``model``.
        """
        if config is None:
            config = cls.config_class(
                num_query_atoms=model.config.num_query_atoms,
                num_pocket_classes=model.config.num_pocket_classes,
            )
        processor = cls(config, device=device, dtype=dtype)
        processor.validate_model_input_layout(model)
        return processor

    def validate_model_input_layout(self, model: Model) -> None:
        r"""Require the processor and model to agree on the atom window and pocket layout."""
        config = cast(BioEmu2Model, model).config
        if self.config.num_query_atoms != config.num_query_atoms:
            fail(
                "value_invalid",
                RequestRef("num_query_atoms", str(self.config.num_query_atoms)),
                model=config.num_query_atoms,
            )
        if self.config.num_pocket_classes != config.num_pocket_classes:
            fail(
                "value_invalid",
                RequestRef("num_pocket_classes", str(self.config.num_pocket_classes)),
                model=config.num_pocket_classes,
            )

    def prepare_input(
        self,
        structure: Structure,
        *,
        msa: Mapping[str, MSA] | MsaCollection | None = None,
        contacts: Sequence[BioEmu2Contact] = (),
        mode: str | None = None,
        method: str | int | None = None,
        system_id: str | None = None,
        library: ComponentLibrary | None = None,
    ) -> PreparedInput[BioEmu2Input]:
        r"""
        Prepare canonical model features from one structure.

        Args:
            structure: Molecular structure to prepare.
            msa: Optional MSA pools by instance or an exact alignment plan. Only protein
                instances participate in mapping pools; non-protein tokens read canonical
                gap classes below the query row.
            contacts: Pairwise contact conditions between residues or atom tokens.
            mode: Sampling mode used for method conditioning when ``method`` is omitted:
                ``"equilibrium"`` (upstream ``md``) or ``"structure"`` (upstream ``non-md``).
                ``None`` uses ``config.mode``.
            method: Optional experimental-method or sampling-mode name, or its integer id,
                overriding ``mode`` for the method-conditioning feature.
            system_id: Optional identifier retained with the prepared features.
            library: Component definitions for centering free polymer residues.

        Returns:
            Prepared model features and their correspondence to the input structure.

        Raises:
            InvalidRequestError: ``model_capacity`` when the structure has no model tokens
                or atoms, or a malformed feature request.
        """
        resolved_mode = self.config.mode if mode is None else str(mode).lower()
        method_id = _method_id(method, resolved_mode)
        system = structure.system
        layout = token_layout(system, BIOEMU2_LAYOUT)
        if len(layout.token_component) == 0:
            fail("model_capacity", RequestRef("structure", "no model tokens"))
        slots = slot_map(system, layout, BIOEMU2_LAYOUT)
        accepted = gate(structure, slots, BIOEMU2_GATING)
        references, charges, sources, reference_records = reference_conformer_features(
            structure,
            slots,
            embed=missing_reference(system),
            seed=self.config.seed,
        )
        references = _center_reference_coordinates(structure, slots, references, sources, library=library)
        tokens, losses = model_tokens(system, layout)
        tokens = nonstandard_unknown_tokens(system, layout, tokens, BIOEMU2_LAYOUT)
        msa_features = _msa_features(
            msa,
            system,
            layout,
            tokens,
            max_depth=self.config.max_msa_depth,
        )
        contact_conditioning, contact_threshold = _contact_features(
            system,
            layout,
            contacts,
            dtype=self.dtype,
        )
        token_bonds = _token_bonds(system, layout, dtype=self.dtype)
        features = _features(
            system,
            slots,
            layout,
            tokens,
            references,
            charges,
            sources,
            token_bonds,
            msa_features,
            contact_conditioning,
            contact_threshold,
            method_id=method_id,
            num_pocket_classes=self.config.num_pocket_classes,
            num_query_atoms=self.config.num_query_atoms,
            device=self.device,
            dtype=self.dtype,
        )
        if system_id is not None:
            features.system_id = system_id
        conformers = np.zeros(len(system.component_symbol), dtype=np.uint8)
        bound = slots.atom >= 0
        s = system.arrays()
        conformers[pointer_to_index(s["component_atom_ptr"])[slots.atom[bound]]] = sources[bound]
        records = Records.concat(
            (
                component_records("encoding_loss", losses.component),
                accepted,
                reference_records,
            )
        )
        context = PreparationContext(
            structure,
            slots,
            RegenerationScope.all(system),
            PreparationRecord(records, conformers),
            spec=self.preparation_spec,
        )
        return PreparedInput(features, context)

    def prepare_target(
        self,
        target: Structure,
        *,
        prepared: PreparedInput[BioEmu2Input],
    ) -> BioEmu2StructureTarget:
        r"""
        Align coordinate truth, nucleotide flags, and covalent bonds to a prepared BioEmu2 input.

        Args:
            target: Ground-truth structure in angstroms.
            prepared: Input features and correspondence returned by ``prepare_input``.

        Returns:
            Aligned [`BioEmu2StructureTarget`][] on the window-padded model atom axis.
        """
        self._validate_prepared(prepared)
        truth = prepare_target(prepared, target, symmetry=BIOEMU2_SYMMETRY)
        system = prepared.context.structure.system
        slots = prepared.context.slots
        slot_atoms = slots.atom
        num_atoms = len(slot_atoms)
        window = int(self.config.num_query_atoms)
        padded_atoms = ((num_atoms + window - 1) // window) * window

        observed_sys = truth.truth == int(TruthState.OBSERVED)
        coords = np.zeros((padded_atoms, 3), dtype=np.float64)
        coord_mask = np.zeros(padded_atoms, dtype=bool)
        bound = slot_atoms >= 0
        bound_idx = np.flatnonzero(bound)
        sys_idx = slot_atoms[bound_idx]
        obs = observed_sys[sys_idx] & np.isfinite(truth.coordinates[sys_idx]).all(axis=-1)
        coords[bound_idx[obs]] = truth.coordinates[sys_idx[obs]]
        coord_mask[bound_idx[obs]] = True

        s = system.arrays()
        atom_component = pointer_to_index(s["component_atom_ptr"])
        comp_monomer = CLASS_MONOMER[token_classes(system).token]
        is_nuc_atom = np.zeros(padded_atoms, dtype=bool)
        is_nuc_atom[bound_idx] = np.isin(comp_monomer[atom_component[sys_idx]], (int(_DNA), int(_RNA)))

        slot_of_atom = np.full(len(s["atom_symbol"]), -1, dtype=np.int64)
        slot_of_atom[slot_atoms[bound_idx]] = bound_idx
        edges = s["edge_index"]
        if edges.shape[1] > 0:
            left = slot_of_atom[edges[0].astype(np.int64)]
            right = slot_of_atom[edges[1].astype(np.int64)]
            keep = (
                known(s["bond_kind_state"])
                & (s["bond_kind"] == int(BondKind.COVALENT))
                & (left >= 0)
                & (right >= 0)
                & coord_mask[np.maximum(left, 0)]
                & coord_mask[np.maximum(right, 0)]
            )
            bond_pairs = np.stack((left[keep], right[keep]), axis=-1).astype(np.int64)
            bond_valid = np.ones(len(bond_pairs), dtype=bool)
        else:
            bond_pairs = np.zeros((0, 2), dtype=np.int64)
            bond_valid = np.zeros((0,), dtype=bool)

        return BioEmu2StructureTarget(  # type: ignore[call-arg]
            coordinates=torch.from_numpy(coords).to(device=self.device, dtype=self.dtype).unsqueeze(0),
            coordinate_mask=torch.from_numpy(coord_mask).to(device=self.device, dtype=torch.bool).unsqueeze(0),
            atom_is_nucleotide=torch.from_numpy(is_nuc_atom).to(device=self.device, dtype=torch.bool).unsqueeze(0),
            bond_atom_index=torch.from_numpy(bond_pairs).to(device=self.device, dtype=torch.long).unsqueeze(0),
            bond_mask=torch.from_numpy(bond_valid).to(device=self.device, dtype=torch.bool).unsqueeze(0),
            batch_size=[],
        )

    @property
    def seed(self) -> int:
        r"""Seed used to embed missing reference conformers."""
        return self.config.seed

    @seed.setter
    def seed(self, seed: int) -> None:
        self.config.seed = seed


@dataclass(frozen=True)
class BioEmu2Contact:
    r"""
    Contact conditioning between two token-level endpoints.

    Polymer residue endpoints are named by [`ComponentRef`][ofoldx.data.molecular.ComponentRef];
    individual atom tokens are named by [`AtomSite`][ofoldx.data.molecular.AtomSite].

    Attributes:
        endpoint_a: First residue or atom endpoint.
        endpoint_b: Second residue or atom endpoint.
        max_distance: Contact threshold in angstroms, in the trained range ``[4, 20]``.
    """

    endpoint_a: ComponentRef | AtomSite
    endpoint_b: ComponentRef | AtomSite
    max_distance: float = 6.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.max_distance) or not 4.0 <= self.max_distance <= 20.0:
            fail(
                "value_invalid",
                RequestRef("max_distance", str(self.max_distance)),
                bounds=(4.0, 20.0),
            )


def _prepare_msa(
    msa: Mapping[str, MSA] | MsaCollection | None,
    system: MolecularSystem,
    layout: TokenLayout,
    tokens: NDArray[np.int64],
    *,
    max_depth: int,
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.bool_]]:
    r"""Resolve canonical MSA rows, deletion counts, and paired flags on the token axis."""
    num_tokens = len(tokens)
    if msa is None:
        rows = tokens[None].astype(np.int64)
        deletions = np.zeros((1, num_tokens), dtype=np.int64)
        paired = np.ones((1, num_tokens), dtype=bool)
        return rows, deletions, paired
    if isinstance(msa, MsaCollection):
        depth = int(msa.row_pairing.shape[0])
        if depth > max_depth:
            fail("model_capacity", RequestRef("msa", str(depth)), limit=max_depth)
        spread = msa_rows(msa, system, layout)
        return (
            spread.token.astype(np.int64),
            spread.deletions.astype(np.int64),
            spread.paired.astype(bool),
        )
    s = system.arrays()
    pointer = s["instance_component_ptr"]
    token_instance = pointer_to_index(pointer)[layout.token_component]
    counts = np.bincount(token_instance, minlength=len(pointer) - 1)
    monomer = instance_monomer(system)
    protein = (monomer == int(_PROTEIN)) & (counts > 0)
    names = [str(name) for name in system.symbols()["instance"]]
    protein_names = [names[index] for index in np.flatnonzero(protein).tolist()]
    if set(msa) != set(protein_names):
        fail(
            "value_invalid",
            RequestRef("msa", str(sorted(msa))),
            expected=tuple(sorted(protein_names)),
        )
    plan = pair_msas({name: msa[name] for name in protein_names}, system, layout, max_rows=max_depth)
    if plan is None:
        rows = tokens[None].astype(np.int64)
        deletions = np.zeros((1, num_tokens), dtype=np.int64)
        paired = np.ones((1, num_tokens), dtype=bool)
        return rows, deletions, paired
    spread = msa_rows(plan, system, layout)
    return (
        spread.token.astype(np.int64),
        spread.deletions.astype(np.int64),
        spread.paired.astype(bool),
    )


def _msa_features(
    msa: Mapping[str, MSA] | MsaCollection | None,
    system: MolecularSystem,
    layout: TokenLayout,
    tokens: NDArray[np.int64],
    *,
    max_depth: int,
) -> dict[str, NDArray[Any]]:
    r"""Build canonical MSA token, profile, deletion, and pairing features."""
    rows, deletions, paired = _prepare_msa(msa, system, layout, tokens, max_depth=max_depth)
    num_rows, num_tokens = rows.shape
    vocabulary = len(TOKENS)
    profile = np.zeros((num_tokens, vocabulary), dtype=np.float64)
    token_indices = np.arange(num_tokens)
    for row in rows:
        np.add.at(profile, (token_indices, row), 1.0)
    profile /= max(num_rows, 1)
    deletion_values = (math.pi / 2.0) * np.arctan(deletions.astype(np.float64) / 3.0)
    has_deletion = deletions > 0
    deletion_mean = deletion_values.mean(axis=0)
    return {
        "msa_tokens": rows,
        "msa_mask": np.ones((num_rows, num_tokens), dtype=bool),
        "has_deletion": has_deletion,
        "deletion_value": deletion_values,
        "msa_paired": paired,
        "msa_profile": profile,
        "deletion_mean": deletion_mean,
    }


def _contact_features(
    system: MolecularSystem,
    layout: TokenLayout,
    contacts: Sequence[BioEmu2Contact],
    *,
    dtype: torch.dtype,
) -> tuple[Tensor, Tensor]:
    r"""Resolve contacts to token-pair class one-hot features and thresholds."""
    num_tokens = len(layout.token_component)
    if not contacts:
        classes = np.full((num_tokens, num_tokens), _CONTACT_CLASSES["UNSPECIFIED"], dtype=np.int64)
        threshold = np.zeros((num_tokens, num_tokens), dtype=np.float64)
    else:
        classes = np.full((num_tokens, num_tokens), _CONTACT_CLASSES["UNSELECTED"], dtype=np.int64)
        threshold = np.zeros((num_tokens, num_tokens), dtype=np.float64)
        for contact in contacts:
            first = _endpoint_token(system, layout, contact.endpoint_a)
            second = _endpoint_token(system, layout, contact.endpoint_b)
            value = _CONTACT_CLASSES["CONTACT"]
            classes[first, second] = classes[second, first] = value
            threshold[first, second] = threshold[second, first] = contact.max_distance
    one_hot = F.one_hot(torch.from_numpy(classes), num_classes=len(_CONTACT_CLASSES))
    return one_hot.to(dtype=dtype), torch.from_numpy(threshold).to(dtype=dtype)


def _endpoint_token(
    system: MolecularSystem,
    layout: TokenLayout,
    endpoint: ComponentRef | AtomSite,
) -> int:
    r"""Resolve a residue or atom contact endpoint to its model token index."""
    if isinstance(endpoint, AtomSite):
        atom = int(system.atom_index([endpoint])[0])
        if atom < 0:
            fail("request_invalid_positions", RequestRef("contacts", str(endpoint)))
        token = int(layout.atom_token[atom])
        if token < 0:
            fail("request_invalid_positions", RequestRef("contacts", str(endpoint)))
        if layout.token_is_residue[token] and int(layout.token_centre_atom[token]) != atom:
            fail("request_invalid_positions", RequestRef("contacts", str(endpoint)))
        return token
    component = int(system.component_index([endpoint])[0])
    if component < 0:
        fail("request_invalid_positions", RequestRef("contacts", str(endpoint)))
    members = np.flatnonzero(layout.token_component == component)
    residue_tokens = members[layout.token_is_residue[members]]
    if len(residue_tokens) == 1:
        return int(residue_tokens[0])
    if len(residue_tokens) > 1:
        fail("request_invalid_positions", RequestRef("contacts", str(endpoint)))
    names = system.reference_atom_names()
    anchors = [
        int(token) for token in members.tolist() if str(names[int(layout.token_centre_atom[token])]) in ("CA", "C1'")
    ]
    if len(anchors) == 1:
        return anchors[0]
    fail("request_invalid_positions", RequestRef("contacts", str(endpoint)))


def _token_bonds(system: MolecularSystem, layout: TokenLayout, *, dtype: torch.dtype) -> Tensor:
    r"""
    Build token-level covalent bond adjacency matching BioEmu2's released feature construction.

    Standard polymer residue tokens carry no template bonds; per-atom components keep their
    reference bonds, and declared extra covalent bonds are included between their tokens.
    """
    s = system.arrays()
    num_tokens = len(layout.token_component)
    bonds = torch.zeros((num_tokens, num_tokens), dtype=dtype)
    if s["edge_index"].shape[1] == 0:
        return bonds.unsqueeze(-1)
    first = s["edge_index"][0].astype(np.int64)
    second = s["edge_index"][1].astype(np.int64)
    origin = s["bond_origin"]
    atom_component = pointer_to_index(s["component_atom_ptr"])
    residue_component = np.zeros(len(s["component_symbol"]), dtype=bool)
    residue_component[layout.token_component[layout.token_is_residue]] = True
    reference_in_residue = (origin == int(BondOrigin.REFERENCE)) & (
        residue_component[atom_component[first]] | residue_component[atom_component[second]]
    )
    keep = (
        known(s["bond_kind_state"])
        & (s["bond_kind"] == int(BondKind.COVALENT))
        & (origin != int(BondOrigin.JUNCTION))
        & (origin != int(BondOrigin.CAP))
        & ~reference_in_residue
    )
    token_a = layout.atom_token[first]
    token_b = layout.atom_token[second]
    keep &= (token_a >= 0) & (token_b >= 0)
    if bool(keep.any()):
        selected_a = torch.from_numpy(token_a[keep].astype(np.int64))
        selected_b = torch.from_numpy(token_b[keep].astype(np.int64))
        bonds[selected_a, selected_b] = 1.0
    bonds = torch.clamp(bonds + bonds.transpose(0, 1), max=1.0)
    return bonds.unsqueeze(-1)


def _center_reference_coordinates(
    structure: Structure,
    slots: SlotMap,
    references: NDArray[np.float64],
    sources: NDArray[np.uint8],
    *,
    library: ComponentLibrary | None,
) -> NDArray[np.float64]:
    r"""
    Center reference coordinates per referenced component as BioEmu2's CCD templates do.

    The upstream templates center all heavy atoms of a component, including terminal atoms
    (OXT/OP3) that are later removed from model slots. Embedded RDKit conformers for
    components without a reference conformer keep their embedding frame.
    """
    system = structure.system
    s = system.arrays()
    atom_component = pointer_to_index(s["component_atom_ptr"])
    slot_component = atom_component[slots.atom]
    full_coords, full_source = system.reference_coordinates()
    heavy = s["atomic_number"] != 1
    usable = np.isin(full_source, (int(ReferenceSource.IDEAL), int(ReferenceSource.MODEL)))
    definitions = reference_definitions(system, library)
    entities = system.instance_entity[pointer_to_index(system.instance_component_ptr)]
    centered = references.copy()
    for component in np.unique(slot_component).tolist():
        rows = np.flatnonzero(slot_component == component)
        if len(rows) == 0 or not np.all(sources[rows] == int(ConformerSource.REFERENCE)):
            continue
        heavy_atoms = np.flatnonzero((atom_component == component) & heavy)
        if len(heavy_atoms) and bool(usable[heavy_atoms].all()):
            points = full_coords[heavy_atoms]
            if system.entity_type[entities[component]] == EntityType.POLYMER:
                # Linking can remove OXT or OP3 before the processor sees the polymer.
                definition = definitions.get(int(system.component_definition_digest[component]))
                if definition is not None:
                    points = definition.reference[definition.element != 1]
            centered[rows] -= points.mean(axis=0, dtype=np.float64)
    return centered


def _atom_name_codes(system: MolecularSystem, atoms: NDArray[np.int64]) -> NDArray[np.int64]:
    r"""Encode reference atom names as four offset-ASCII characters."""
    if isinstance(system, MolecularSystem):
        norm_names, norm_numbers = normalized_atom_identities(system, atoms, mse_to_met=True)
        names = norm_names.tolist()
        numbers = norm_numbers.tolist()
    else:
        names = system.reference_atom_names()[atoms].tolist()
        numbers = system.atomic_number[atoms].tolist()
    components = pointer_to_index(system.component_atom_ptr)[atoms].tolist()
    counts: dict[tuple[int, str], int] = {}
    rows: list[list[int]] = []
    for name, component, number in zip(names, components, numbers, strict=True):
        text = str(name)
        if len(text) > 4 or any(not 32 <= ord(character) < 96 for character in text):
            element = ELEMENTS[int(number)].upper() if int(number) < len(ELEMENTS) else "X"
            key = (int(component), element)
            counts[key] = counts.get(key, 0) + 1
            text = f"{element}{counts[key]}"[:4]
        rows.append([ord(character) - 32 for character in text] + [0] * (4 - len(text)))
    return np.asarray(rows, dtype=np.int64).reshape(len(atoms), 4)


def _method_id(method: str | int | None, mode: str) -> int:
    r"""Resolve the method-conditioning id from an explicit method or sampling mode."""
    if method is None:
        key = _MODE_TO_METHOD.get(mode)
        if key is None:
            fail(
                "value_invalid",
                RequestRef("mode", str(mode)),
                invariant="known_sampling_mode",
            )
        return BIOEMU2_METHOD_TYPES[key]
    if isinstance(method, int) and not isinstance(method, bool):
        valid = set(BIOEMU2_METHOD_TYPES.values())
        if method not in valid:
            fail("value_invalid", RequestRef("method", str(method)))
        return method
    if isinstance(method, str):
        key = method.lower()
        key = _MODE_TO_METHOD.get(key, key)
        if key not in BIOEMU2_METHOD_TYPES:
            fail("value_invalid", RequestRef("method", method))
        return BIOEMU2_METHOD_TYPES[key]
    fail("value_invalid", RequestRef("method", str(method)))


def _features(
    system: MolecularSystem,
    slots: SlotMap,
    layout: TokenLayout,
    tokens: NDArray[np.int64],
    references: NDArray[np.float64],
    charges: NDArray[np.int8],
    sources: NDArray[np.uint8],
    token_bonds: Tensor,
    msa_features: dict[str, NDArray[Any]],
    contact_conditioning: Tensor,
    contact_threshold: Tensor,
    *,
    method_id: int,
    num_pocket_classes: int,
    num_query_atoms: int,
    device: torch.device,
    dtype: torch.dtype,
) -> BioEmu2Input:
    r"""Assemble canonical batched feature tensors for one prepared structure."""
    s = system.arrays()
    atom_component = pointer_to_index(s["component_atom_ptr"])
    pointer = s["instance_component_ptr"]
    token_instance = pointer_to_index(pointer)[layout.token_component]
    entity = s["instance_entity"]
    symmetry = system.instance_entity_ordinal
    num_tokens = len(layout.token_component)
    slot_atoms = slots.atom
    num_atoms = len(slot_atoms)
    if num_atoms == 0:
        fail("model_capacity", RequestRef("structure", "no model atoms"))
    window = int(num_query_atoms)
    padded_atoms = ((num_atoms + window - 1) // window) * window
    atom_pad_mask = np.zeros(padded_atoms, dtype=bool)
    atom_pad_mask[:num_atoms] = True
    atom_mask = atom_pad_mask.copy()

    slot_of_atom = np.full(len(s["atom_symbol"]), -1, dtype=np.int64)
    slot_of_atom[slot_atoms] = np.arange(num_atoms, dtype=np.int64)
    centre_slots = slot_of_atom[layout.token_centre_atom]
    if bool((centre_slots < 0).any()):
        fail("model_capacity", RequestRef("token_center_atom_index", "unbound"))
    reference_positions = np.zeros((padded_atoms, 3), dtype=np.float64)
    reference_positions[:num_atoms] = references
    reference_charges = np.zeros(padded_atoms, dtype=np.float64)
    reference_charges[:num_atoms] = charges.astype(np.float64)
    _, norm_numbers = normalized_atom_identities(system, slot_atoms, mse_to_met=True)
    atomic_number = np.zeros(padded_atoms, dtype=np.int64)
    atomic_number[:num_atoms] = norm_numbers
    maximum_element = int(atomic_number.max(initial=0))
    if maximum_element >= 128:
        fail("model_capacity", RequestRef("atomic_number", str(maximum_element)), maximum=127)
    name_chars = np.zeros((padded_atoms, 4), dtype=np.int64)
    name_chars[:num_atoms] = _atom_name_codes(system, slot_atoms)
    reference_space_id = np.full(padded_atoms, -1, dtype=np.int64)
    reference_space_id[:num_atoms] = atom_component[slot_atoms].astype(np.int64)
    atom_to_token = np.full(padded_atoms, -1, dtype=np.int64)
    atom_to_token[:num_atoms] = layout.atom_token[slot_atoms].astype(np.int64)

    def floating(array: NDArray[Any]) -> Tensor:
        value = np.asarray(array, dtype=np.float64)
        return torch.from_numpy(value).to(device=device, dtype=dtype).unsqueeze(0)

    def discrete(array: NDArray[Any]) -> Tensor:
        tensor = torch.from_numpy(np.asarray(array))
        return tensor.to(device=device).unsqueeze(0)

    residue_features = F.one_hot(torch.from_numpy(tokens), num_classes=len(TOKENS)).to(dtype=dtype)
    residue_features = residue_features.to(device=device).unsqueeze(0)
    msa_tokens = discrete(msa_features["msa_tokens"])
    msa_mask = discrete(msa_features["msa_mask"])
    has_deletion = discrete(msa_features["has_deletion"])
    deletion_value = floating(msa_features["deletion_value"])
    msa_paired = discrete(msa_features["msa_paired"])
    msa_profile = floating(msa_features["msa_profile"])
    deletion_mean = floating(msa_features["deletion_mean"])
    method_feature = torch.full(
        (1, num_tokens),
        method_id,
        dtype=torch.long,
        device=device,
    )
    pocket_feature = torch.zeros((1, num_tokens), device=device).long()
    return BioEmu2Input(
        token_class=discrete(tokens),
        residue_type_features=residue_features,
        token_mask=discrete(np.ones(num_tokens, dtype=bool)),
        atom_to_token=discrete(atom_to_token),
        atom_mask=discrete(atom_mask),
        atom_pad_mask=discrete(atom_pad_mask),
        reference_positions=floating(reference_positions),
        reference_charges=floating(reference_charges),
        atomic_number=discrete(atomic_number),
        atom_name_chars=discrete(name_chars),
        reference_space_id=discrete(reference_space_id),
        token_center_atom_index=discrete(centre_slots),
        residue_index=discrete(layout.token_component.astype(np.int64)),
        chain_index=discrete(token_instance.astype(np.int64)),
        entity_index=discrete(entity[token_instance].astype(np.int64)),
        symmetry_index=discrete(symmetry[token_instance].astype(np.int64)),
        token_bonds=token_bonds.to(device=device, dtype=dtype).unsqueeze(0),
        msa_tokens=msa_tokens,
        msa_mask=msa_mask,
        has_deletion=has_deletion,
        deletion_value=deletion_value,
        msa_paired=msa_paired,
        msa_profile=msa_profile,
        deletion_mean=deletion_mean,
        contact_conditioning=contact_conditioning.to(device=device, dtype=dtype).unsqueeze(0),
        contact_threshold=contact_threshold.to(device=device, dtype=dtype).unsqueeze(0),
        method_feature=method_feature,
        pocket_feature=pocket_feature,
        system_id="",
    )
