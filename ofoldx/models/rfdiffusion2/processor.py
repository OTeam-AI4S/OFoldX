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

r"""Input preparation for RFdiffusion2."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import permutations
from os import PathLike
from typing import Any, Self, cast

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from torch import Tensor

from ...chemistry.construction import PolymerSequence
from ...chemistry.definitions import ComponentLibrary
from ...chemistry.payload import ChemistryProfile
from ...chemistry.profile import (
    canonical_chemistry_rows,
    element_chemistry_row_start,
    element_class_count,
    get_chem_data,
)
from ...chemistry.topology import atom_frames, bond_distances, bond_graph, standardize_dihedral_retain_first
from ...data.molecular import BondKind, MonomerType
from ...data.structure import Structure
from ...data.tokenization import TOKENS
from ...data.validation import pointer_to_index
from ...errors import RequestRef, fail
from ...pipelines.input import resolve_polymer_input
from ...provenance import Records, known
from ..base import Model, Processor
from ..layout import LayoutTable, model_tokens, slot_map, token_layout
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
from ..processing import project_model_coordinates
from ..targets import SymmetryPolicy, TruthState, prepare_target
from .config import RfDiffusion2ProcessorConfig
from .model import RfDiffusion2Input, RfDiffusion2Model, RfDiffusion2StructureTarget

_CHEMISTRY = get_chem_data(ChemistryProfile.ALL_ATOM_CIF_TRP)


def _residue_components() -> dict[str, int]:
    r"""Return canonical residue component names mapped to shared all-atom chemistry rows."""
    mask_row = int(_CHEMISTRY.aa2num["MAS"])
    components: dict[str, int] = {}
    for row, name in enumerate(_CHEMISTRY.num2aa):
        if row > _CHEMISTRY.NNAPROTAAS or row == mask_row:
            continue
        label = str(name).strip()
        if label in {"RA", "RC", "RG", "RU"}:
            label = label[1:]
        elif label == "RX":
            label = "N"
        components[label] = row
    for alias, target in (("DU", "DT"), ("ADE", "A"), ("CYT", "C"), ("GUA", "G"), ("URA", "U")):
        if target in components:
            components[alias] = components[target]
    # Inosine shares the canonical purine (guanosine) slot naming.
    for alias, target in (("I", "G"), ("DI", "DG")):
        if target in components:
            components[alias] = components[target]
    return components


def _residue_slot_table() -> dict[str, tuple[str | None, ...]]:
    r"""Build per-component atom slot names from the authoritative residue chemistry table."""
    chemistry = _CHEMISTRY
    table: dict[str, tuple[str | None, ...]] = {}
    for component, index in _residue_components().items():
        table[component] = tuple(None if atom is None else str(atom).strip() for atom in chemistry.aa2long[index])
    return table


def _element_chemistry_row(atomic_number: int, chemistry: Any) -> int:
    r"""Return the shared all-atom chemistry row for one atomic number."""
    symbol = str(chemistry.atomnum2atomtype.get(atomic_number, "ATM"))
    return int(chemistry.aa2num.get(symbol, chemistry.aa2num["ATM"]))


#: Per-component atom slot names used by the RFdiffusion2 layout.
RFDIFFUSION2_RESIDUE_SLOTS = _residue_slot_table()
RFDIFFUSION2_LAYOUT = LayoutTable(
    family="rfdiffusion2",
    monomer_types={
        MonomerType.PROTEIN: 0,
        MonomerType.RNA: 1,
        MonomerType.DNA: 2,
    },
    residue_slots=RFDIFFUSION2_RESIDUE_SLOTS,
    monomer_slots={
        MonomerType.PROTEIN: RFDIFFUSION2_RESIDUE_SLOTS["UNK"],
        MonomerType.RNA: RFDIFFUSION2_RESIDUE_SLOTS["N"],
        MonomerType.DNA: RFDIFFUSION2_RESIDUE_SLOTS["DX"],
        MonomerType(0): None,  # type: ignore
    },
    hydrogens="exclude",
    per_atom_components="nonstandard",
    exclude_designated_leaving=False,
    centre_atom={MonomerType.PROTEIN: "CA", MonomerType.RNA: "C4'", MonomerType.DNA: "C4'"},
    frame_atoms={
        MonomerType.PROTEIN: ("N", "CA", "C"),
        MonomerType.RNA: ("C1'", "C3'", "C4'"),
        MonomerType.DNA: ("C1'", "C3'", "C4'"),
    },
    representative={},
    representative_default={},
    exclude_water=True,
)

RFDIFFUSION2_GATING = GatingPolicy(
    refuse_undetermined_in_slots=False,
    refuse_unknown_kind_in_slots=False,
    refuse_incomplete_topology_in_slots=False,
    refuse_valence_excess=False,
)


def _dense_slots(system: Any, layout: Any) -> SlotMap:
    r"""Expand the layout's addressed atoms to the fixed 36-slot per-token tensor axes."""
    base = slot_map(system, layout, RFDIFFUSION2_LAYOUT)
    length = len(layout.token_component)
    atom = np.full(length * _CHEMISTRY.NTOTAL, -1, dtype=np.int64)
    token = np.repeat(np.arange(length, dtype=np.int64), _CHEMISTRY.NTOTAL)
    cursor = 0
    for token_index in range(length):
        if bool(layout.token_is_residue[token_index]):
            count = _CHEMISTRY.NTOTAL
            offset = 0
        else:
            count = int(layout.token_atom_ptr[token_index + 1] - layout.token_atom_ptr[token_index])
            offset = 1
        if count + offset > _CHEMISTRY.NTOTAL:
            fail(
                "model_capacity",
                RequestRef("slots", f"token {token_index} has {count} atoms"),
                limit=_CHEMISTRY.NTOTAL - offset,
            )
        start = token_index * _CHEMISTRY.NTOTAL
        atom[start + offset : start + offset + count] = base.atom[cursor : cursor + count]
        cursor += count
    if cursor != len(base.atom):
        fail("value_invalid", RequestRef("slots", f"{cursor} addressed atoms"), expected=len(base.atom))
    return SlotMap(atom=atom, token=token, layout=layout, unaddressed=base.unaddressed)


class RfDiffusion2Processor(Processor):
    r"""
    Prepare one target structure or ligand complex for RFdiffusion2.

    Args:
        config: Input-processing configuration. Defaults to a new
            [`RfDiffusion2ProcessorConfig`][ofoldx.models.rfdiffusion2.RfDiffusion2ProcessorConfig].
        device: Device of newly created tensors. ``None`` selects CPU.
        dtype: Floating-point dtype of newly created tensors. ``None`` selects ``torch.float32``.

    Notes:
        Standard protein, RNA, and DNA residues use the shared layout's 36 atom slots. Nonstandard
        and non-polymer components are tokenized per heavy atom with the atom in slot one.
    """

    config_class = RfDiffusion2ProcessorConfig
    config: RfDiffusion2ProcessorConfig

    def __init__(
        self,
        config: RfDiffusion2ProcessorConfig | None = None,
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
        config.validate()
        self.config = config
        super().__init__(device=device, dtype=dtype)

    @classmethod
    def from_model(
        cls,
        model: Model,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> Self:
        r"""
        Construct a processor whose feature schema matches ``model``.

        Args:
            model: RFdiffusion2 model to match.
            device: Device of prepared tensors. ``None`` selects CPU.
            dtype: Floating-point dtype of prepared tensors. ``None`` selects ``torch.float32``.

        Returns:
            A processor validated against the model.
        """
        if not isinstance(model, RfDiffusion2Model):
            fail("value_invalid", RequestRef("model", type(model).__name__))
        defaults = cls.config_class()
        config = cls.config_class(
            seed=defaults.seed,
            preprocess=model.config.preprocess.copy(),
            timestep=defaults.timestep,
        )
        processor = cls(config, device=device, dtype=dtype)
        processor.validate_model_input_layout(model)
        return processor

    def validate_model_input_layout(self, model: Model) -> None:
        r"""
        Require ``model`` and this processor to agree on the input feature schema.

        Raises:
            InvalidRequestError: ``value_invalid`` when the model is not RFdiffusion2 or its
                preprocessing schema differs from the processor configuration.
        """
        if not isinstance(model, RfDiffusion2Model):
            fail("value_invalid", RequestRef("model", type(model).__name__))
        expected = model.config.preprocess
        actual = self.config.preprocess

        def snapshot(value: Any) -> Any:
            if isinstance(value, dict):
                return {key: snapshot(item) for key, item in value.items()}
            if hasattr(value, "items"):
                return {key: snapshot(item) for key, item in value.items()}
            return value

        expected_values = snapshot(expected)
        actual_values = snapshot(actual)
        for name in sorted(set(expected_values) | set(actual_values)):
            if actual_values.get(name) != expected_values.get(name):
                fail(
                    "value_invalid",
                    RequestRef(name, str(actual_values.get(name))),
                    model=expected_values.get(name),
                )

    def prepare_input(
        self,
        structure: Structure | PolymerSequence | Sequence[PolymerSequence] | str | PathLike[str] | None = None,
        *,
        motif_mask: Tensor | NDArray[np.bool_] | Sequence[bool] | None = None,
        inpaint_sequence: Tensor | NDArray[np.bool_] | Sequence[int] | None = None,
        inpaint_structure: Tensor | NDArray[np.bool_] | Sequence[int] | None = None,
        timestep: float | None = None,
        library: ComponentLibrary | None = None,
    ) -> PreparedInput[RfDiffusion2Input]:
        r"""
        Prepare model features and slot correspondences from one molecular target.

        Args:
            structure: Target structure, polymer sequence(s), inline sequence, or path.
            motif_mask: Per-token fixed-motif mask, boolean vector, or sequence of indices.
            inpaint_sequence: Positions whose sequence identity is hidden from the model.
            inpaint_structure: Positions whose coordinates are regenerated rather than fixed.
            timestep: Initial normalized flow time in ``[0, 1]``; ``None`` uses the processor default.
            library: Component definitions used when building structures from sequences.

        Returns:
            Prepared single-item input with a leading batch axis ``B=1`` and target correspondence
            for one candidate. Use ``ofoldx.models.training.collate`` to build a batch.
        """
        return self.realize(
            structure,
            motif_mask=motif_mask,
            inpaint_sequence=inpaint_sequence,
            inpaint_structure=inpaint_structure,
            timestep=timestep,
            library=library,
        )[0]

    def realize(
        self,
        structure: Structure | PolymerSequence | Sequence[PolymerSequence] | str | PathLike[str] | None = None,
        *,
        motif_mask: Tensor | NDArray[np.bool_] | Sequence[bool] | None = None,
        inpaint_sequence: Tensor | NDArray[np.bool_] | Sequence[int] | None = None,
        inpaint_structure: Tensor | NDArray[np.bool_] | Sequence[int] | None = None,
        timestep: float | None = None,
        library: ComponentLibrary | None = None,
    ) -> tuple[PreparedInput[RfDiffusion2Input], dict[str, dict[str, tuple[object, ...]]]]:
        r"""
        Realize one candidate target into numeric RFdiffusion2 input features.

        Args:
            structure: Target structure, polymer sequence(s), inline sequence, or path.
            motif_mask: Per-token fixed-motif mask, boolean vector, or sequence of indices.
            inpaint_sequence: Positions whose sequence identity is hidden from the model.
            inpaint_structure: Positions whose coordinates are regenerated rather than fixed.
            timestep: Initial normalized flow time in ``[0, 1]``; ``None`` uses the processor default.
            library: Component definitions used when building structures from sequences.

        Returns:
            Prepared single-item input with leading batch axis one, target correspondence for one
            candidate, and the per-instance placement map.
        """
        if isinstance(structure, (PolymerSequence, Sequence, str, PathLike)) or structure is None:
            if structure is None:
                fail("value_invalid", RequestRef("structure", "None"))
            structure = resolve_polymer_input(structure, library=library)
        if not isinstance(structure, Structure):
            fail("value_invalid", RequestRef("structure", type(structure).__name__))
        flow_time = self.config.timestep if timestep is None else float(timestep)
        if not 0.0 <= flow_time <= 1.0:
            fail("value_invalid", RequestRef("timestep", str(flow_time)), minimum=0.0, maximum=1.0)

        system = structure.system
        layout = token_layout(system, RFDIFFUSION2_LAYOUT)
        length = len(layout.token_component)
        if length == 0:
            fail("model_capacity", RequestRef("structure", "no tokens"))

        token_ids, losses = model_tokens(system, layout)
        slots = _dense_slots(system, layout)
        accepted = gate(structure, slots, RFDIFFUSION2_GATING)

        atom_coordinates = np.asarray(structure.coordinates, dtype=np.float64)
        atom_observed = np.asarray(structure.coordinate_mask, dtype=bool)
        bound = slots.atom >= 0
        safe_atom = np.maximum(slots.atom, 0)
        reference_coordinates, _reference_charges, sources, reference_records = reference_conformer_features(
            structure,
            slots,
            embed=missing_reference(system),
            seed=self.config.seed,
        )
        slot_observed = np.zeros(len(slots.atom), dtype=bool)
        slot_observed[bound] = atom_observed[safe_atom[bound]] & np.isfinite(atom_coordinates[safe_atom[bound]]).all(
            axis=-1
        )
        slot_coordinates = np.asarray(reference_coordinates, dtype=np.float64).copy()
        slot_coordinates[slot_observed] = atom_coordinates[safe_atom[slot_observed]]
        slot_valid = bound & np.isfinite(slot_coordinates).all(axis=-1)

        token_slot_mask = slot_observed.reshape(length, _CHEMISTRY.NTOTAL)
        backbone_slots = len(RFDIFFUSION2_LAYOUT.frame_atoms[MonomerType.PROTEIN])
        backbone_present = token_slot_mask[:, :backbone_slots].all(axis=1)
        atom_token = ~np.asarray(layout.token_is_residue, dtype=bool)
        token_present = backbone_present.copy()
        if atom_token.any():
            token_present[atom_token] = np.all(token_slot_mask[atom_token, :backbone_slots], axis=1) | (
                token_slot_mask[atom_token, 1]
            )

        hidden_structure = _selection_mask(inpaint_structure, length, "inpaint_structure")
        hidden_sequence = _selection_mask(inpaint_sequence, length, "inpaint_sequence")
        if motif_mask is None:
            motif = token_present.copy()
        else:
            motif = _selection_mask(motif_mask, length, "motif_mask")
        motif &= ~hidden_structure

        component_instance = pointer_to_index(system.instance_component_ptr)
        token_instance = component_instance[layout.token_component]
        _unique_chains, chain_index = np.unique(token_instance, return_inverse=True)
        chain_index = chain_index.astype(np.int64)
        residue_index = _token_indices(chain_index)

        token_bond_types = _bond_features(system, slots, layout, atom_token, token_instance)
        token_chemistry_rows = _atom_token_chemistry_rows(system, slots, token_ids, atom_token)
        element_ids = np.full(length, element_class_count(), dtype=np.int64)
        atom_rows = np.asarray(token_chemistry_rows, dtype=np.int64)
        element_mask = atom_token | (atom_rows >= element_chemistry_row_start())
        element_ids[element_mask] = np.clip(
            atom_rows[element_mask] - element_chemistry_row_start(), 0, element_class_count() - 1
        )
        frame_atom_index = _ligand_atom_frames(token_chemistry_rows, atom_token, token_bond_types)
        chiral_atom_index = _ligand_chirals(
            system,
            slots,
            token_chemistry_rows,
            atom_token,
            slot_coordinates,
            token_instance,
            dtype=self.dtype,
        )
        terminus_types = np.zeros(length, dtype=np.int64)
        for instance in np.unique(token_instance).tolist():
            rows = np.flatnonzero((token_instance == instance) & ~atom_token)
            if len(rows):
                terminus_types[rows[0]] = 1
                terminus_types[rows[-1]] = 2
        topological_bond_distances = bond_distances(torch.from_numpy(token_bond_types))
        coordinates = project_model_coordinates(
            torch.from_numpy(slot_coordinates).to(device=self.device, dtype=self.dtype),
            torch.from_numpy(slot_valid).to(device=self.device),
            dtype=self.dtype,
            feature="RFdiffusion2 input coordinates",
        ).reshape(1, length, _CHEMISTRY.NTOTAL, 3)
        coordinate_mask = torch.from_numpy(slot_valid).to(device=self.device).reshape(1, length, _CHEMISTRY.NTOTAL)
        residue_type_features = F.one_hot(
            torch.from_numpy(token_ids.astype(np.int64)),
            num_classes=len(TOKENS),
        ).to(
            device=self.device, dtype=self.dtype
        )[None]
        generated = ~motif
        sequence_masked = generated | hidden_sequence
        sequence_visible_mask = torch.from_numpy((~sequence_masked).astype(bool)).to(device=self.device)[None]

        features = RfDiffusion2Input(  # type: ignore
            coordinates=coordinates,
            coordinate_mask=coordinate_mask,
            residue_type_features=residue_type_features,
            sequence_visible_mask=sequence_visible_mask,
            residue_index=torch.from_numpy(residue_index).to(device=self.device, dtype=torch.long)[None],
            chain_index=torch.from_numpy(chain_index).to(device=self.device, dtype=torch.long)[None],
            token_bond_types=torch.from_numpy(token_bond_types.astype(np.int64)).to(device=self.device)[None],
            topological_bond_distances=topological_bond_distances.to(device=self.device, dtype=self.dtype)[None],
            motif_mask=torch.from_numpy(motif.astype(bool)).to(device=self.device)[None],
            frame_atom_index=frame_atom_index.to(device=self.device)[None],
            chiral_atom_index=chiral_atom_index.to(device=self.device, dtype=self.dtype)[None],
            chemistry_rows=torch.from_numpy(token_chemistry_rows.astype(np.int64)).to(device=self.device)[None],
            element_ids=torch.from_numpy(element_ids.astype(np.int64)).to(device=self.device)[None],
            small_molecule_mask=torch.from_numpy(element_mask.astype(bool)).to(device=self.device)[None],
            terminus_types=torch.from_numpy(terminus_types.astype(np.int64)).to(device=self.device)[None],
            timestep=torch.tensor([flow_time], dtype=self.dtype, device=self.device),
            extra_token_features=None,
            self_condition=None,
            batch_size=[],
        )

        moving_tokens = np.flatnonzero(~motif)
        moving_components = np.unique(layout.token_component[moving_tokens])
        scope = (
            RegenerationScope.components(system, moving_components)
            if len(moving_components)
            else RegenerationScope.none(system)
        )
        conformers = np.zeros(len(system.component_symbol), dtype=np.uint8)
        conformers[pointer_to_index(system.component_atom_ptr)[slots.atom[bound]]] = sources[bound]
        records = Records.concat(
            (
                component_records("encoding_loss", losses.component),
                accepted,
                reference_records,
            )
        )
        record = PreparationRecord(records, conformers)
        prepared = PreparedInput(
            features,
            PreparationContext(structure, slots, scope, record, spec=self.preparation_spec),
        )
        instance_names = [str(name) for name in system.text("instance", system.instance_symbol).tolist()]
        placement_map: dict[str, dict[str, tuple[object, ...]]] = {}
        for instance in np.unique(token_instance).tolist():
            rows = np.flatnonzero(token_instance == instance)
            name = instance_names[int(instance)] if 0 <= int(instance) < len(instance_names) else f"instance_{instance}"
            if name in placement_map:
                name = f"{name}:{instance}"
            placement_map[name] = {
                "tokens": tuple(int(row) for row in rows.tolist()),
                "motif": tuple(int(row) for row in rows[motif[rows]].tolist()),
                "generated": tuple(int(row) for row in rows[generated[rows]].tolist()),
                "small_molecule": tuple(int(row) for row in rows[element_mask[rows]].tolist()),
            }
        return prepared, placement_map

    def prepare_target(
        self,
        target: Structure,
        *,
        prepared: PreparedInput[RfDiffusion2Input],
    ) -> RfDiffusion2StructureTarget:
        r"""
        Align clean all-atom coordinate and token truth to a prepared RFdiffusion2 input.

        Args:
            target: Independent ground-truth structure in the task's coordinate frame.
            prepared: Prepared input returned by :meth:`prepare_input`.

        Returns:
            Slot-layout target coordinates and masks with shape ``(1, L, 36)``.
        """
        system = prepared.context.structure.system
        slots = prepared.context.slots
        layout = slots.layout
        length = len(layout.token_component)
        truth = prepare_target(
            prepared,
            target,
            symmetry=SymmetryPolicy(components="ligands", resonance=False, pin_unobserved=True),
        )
        num_slots = int(_CHEMISTRY.NTOTAL)
        coordinates = np.zeros((length, num_slots, 3), dtype=np.float32)
        coordinate_mask = np.zeros((length, num_slots), dtype=bool)
        first_slot = np.searchsorted(slots.token, np.arange(length), side="left")
        for slot_index, atom in enumerate(slots.atom.tolist()):
            if atom < 0 or atom >= len(system.atom_symbol):
                continue
            token = int(slots.token[slot_index])
            if token < 0 or token >= length:
                continue
            local_atom = slot_index - int(first_slot[token])
            if local_atom < 0 or local_atom >= num_slots:
                continue
            if int(truth.truth[atom]) != int(TruthState.OBSERVED):
                continue
            coordinates[token, local_atom] = truth.coordinates[atom].astype(np.float32)
            coordinate_mask[token, local_atom] = True
        token_mask = np.ones(length, dtype=bool)
        token_ids = np.asarray(layout.token_class, dtype=np.int64)
        return RfDiffusion2StructureTarget(
            coordinates=torch.from_numpy(coordinates).to(device=self.device, dtype=self.dtype).unsqueeze(0),
            coordinate_mask=torch.from_numpy(coordinate_mask).to(device=self.device).unsqueeze(0),
            token_mask=torch.from_numpy(token_mask).to(device=self.device).unsqueeze(0),
            token_ids=torch.from_numpy(token_ids).to(device=self.device, dtype=torch.long).unsqueeze(0),
            batch_size=[1],
        )  # type: ignore[call-arg]

    @property
    def seed(self) -> int:
        r"""Seed used to embed missing reference conformers."""
        return self.config.seed

    @seed.setter
    def seed(self, seed: int) -> None:
        self.config.seed = seed


def decode_sequence_indices(sequence_indices: Tensor | NDArray[np.int64]) -> str:
    r"""Decode canonical token indices into a one-letter sequence string."""
    array = (
        sequence_indices.detach().cpu().numpy()
        if isinstance(sequence_indices, Tensor)
        else np.asarray(sequence_indices)
    )
    letters: list[str] = []
    for value in array.reshape(-1).astype(np.int64).tolist():
        token = TOKENS[value] if 0 <= value < len(TOKENS) else "OTHER"
        if token.startswith(("RNA_", "DNA_")):
            token = token[4:]
        letters.append(token if len(token) == 1 and token.isalpha() else "X")
    return "".join(letters)


def _token_indices(token_instance: NDArray[np.int64]) -> NDArray[np.int64]:
    r"""Return chain residue indices with a cumulative gap after every token instance."""
    if not len(token_instance):
        return np.zeros(0, dtype=np.int64)
    unique, inverse = np.unique(token_instance, return_inverse=True)
    counts = np.bincount(inverse, minlength=len(unique))
    indices = np.zeros(len(token_instance), dtype=np.int64)
    offset = 0
    for chain, count in enumerate(counts.tolist()):
        rows = np.flatnonzero(inverse == chain)
        indices[rows] = np.arange(len(rows), dtype=np.int64) + offset
        offset += int(count) + int(_CHEMISTRY.CHAIN_GAP)
    return indices


def _selection_mask(selection: Any, length: int, name: str) -> NDArray[np.bool_]:
    r"""Resolve a boolean mask or index sequence to a length-``length`` boolean vector."""
    if selection is None:
        return np.zeros(length, dtype=bool)
    array = selection.detach().cpu().numpy() if isinstance(selection, Tensor) else np.asarray(selection)
    if array.ndim == 0:
        if array.dtype == bool:
            return np.full(length, bool(array), dtype=bool)
        fail("value_invalid", RequestRef(name, str(tuple(array.shape))))
    flat = array.reshape(-1)
    if flat.dtype == bool and flat.size == length:
        return flat.astype(bool).copy()
    if flat.size and np.issubdtype(flat.dtype, np.integer):
        indices = flat.astype(np.int64)
        if np.any((indices < 0) | (indices >= length)):
            fail("value_invalid", RequestRef(name, str(tuple(array.shape))))
        mask = np.zeros(length, dtype=bool)
        mask[indices] = True
        return mask
    fail("value_invalid", RequestRef(name, str(tuple(array.shape))))


def _atom_token_chemistry_rows(
    system: Any,
    slots: SlotMap,
    token_ids: NDArray[np.int64],
    atom_token: NDArray[np.bool_],
) -> NDArray[np.int64]:
    r"""Return chemistry rows for atom tokens, using their element-specific table rows."""
    chemistry = get_chem_data(ChemistryProfile.ALL_ATOM_CIF_TRP)
    rows = np.asarray(canonical_chemistry_rows(ChemistryProfile.ALL_ATOM_CIF_TRP), dtype=np.int64)[
        token_ids.astype(np.int64)
    ].copy()
    arrays = system.arrays()
    atomic_numbers = np.asarray(arrays["atomic_number"], dtype=np.int64).reshape(-1)
    for token in np.flatnonzero(atom_token).tolist():
        start = token * _CHEMISTRY.NTOTAL + 1
        atom = int(slots.atom[start])
        if atom >= 0 and atom < len(atomic_numbers):
            rows[token] = _element_chemistry_row(int(atomic_numbers[atom]), chemistry)
        else:
            rows[token] = int(chemistry.aa2num["ATM"])
    return rows


def _ligand_atom_frames(
    token_chemistry_rows: NDArray[np.int64],
    atom_token: NDArray[np.bool_],
    token_bond_types: NDArray[np.int64],
) -> Tensor:
    r"""Choose a local three-atom frame for each ligand atom token from its molecular graph."""
    atom_tokens = np.flatnonzero(atom_token)
    if not len(atom_tokens):
        return torch.zeros((0, 3, 2), dtype=torch.long)
    ligand_bonds = token_bond_types[np.ix_(atom_tokens, atom_tokens)]
    graph = bond_graph(torch.from_numpy(ligand_bonds.astype(np.int64)))
    msa = torch.from_numpy(token_chemistry_rows[atom_tokens].astype(np.int64))
    return atom_frames(msa, graph, profile=ChemistryProfile.ALL_ATOM_CIF_TRP).to(dtype=torch.long)


def _ligand_chirals(
    system: Any,
    slots: SlotMap,
    token_chemistry_rows: NDArray[np.int64],
    atom_token: NDArray[np.bool_],
    slot_coordinates: NDArray[np.float64],
    token_instance: NDArray[np.int64],
    *,
    dtype: torch.dtype,
) -> Tensor:
    r"""Build upstream-style ligand tetrahedral chiral pseudo-dihedral constraints over token rows."""
    del token_chemistry_rows
    arrays = system.arrays()
    centres = np.asarray(arrays["stereocentre_atom"], dtype=np.int64).reshape(-1)
    if not len(centres):
        return torch.zeros((0, 5), dtype=dtype)
    neighbours = np.asarray(arrays["stereocentre_neighbors"], dtype=np.int64).reshape(len(centres), -1)
    centre_state = arrays["stereocentre_state"]
    bound = slots.atom >= 0
    atom_to_token = np.full(len(system.atom_symbol), -1, dtype=np.int64)
    atom_to_token[slots.atom[bound]] = slots.token[bound]

    def token_coordinate(token: int) -> np.ndarray | None:
        if token < 0 or token >= len(atom_token) or not atom_token[token]:
            return None
        value = slot_coordinates[token * _CHEMISTRY.NTOTAL + 1]
        if not np.isfinite(value).all():
            return None
        return np.asarray(value, dtype=np.float64)

    angle = float(np.arcsin(1.0 / np.sqrt(3.0)))
    records: set[tuple[int, int, int, int]] = set()
    for row in range(len(centres)):
        if not bool(known(centre_state)[row]):
            continue
        centre_atom = int(centres[row])
        if centre_atom < 0 or centre_atom >= len(atom_to_token):
            continue
        centre_token = int(atom_to_token[centre_atom])
        if token_coordinate(centre_token) is None:
            continue
        neighbours_tokens: list[int] = []
        for atom in neighbours[row].tolist():
            atom = int(atom)
            if atom < 0 or atom >= len(atom_to_token):
                continue
            token = int(atom_to_token[atom])
            if (
                token < 0
                or token == centre_token
                or token in neighbours_tokens
                or token_instance[token] != token_instance[centre_token]
            ):
                continue
            if token_coordinate(token) is None:
                continue
            neighbours_tokens.append(token)
        if len(neighbours_tokens) < 3:
            continue
        neighbours_tokens = neighbours_tokens[:4]
        for triple in permutations(neighbours_tokens, 3):
            records.add(
                cast(
                    tuple[int, int, int, int],
                    tuple(int(v) for v in standardize_dihedral_retain_first(centre_token, *triple)),
                )
            )
    if not records:
        return torch.zeros((0, 5), dtype=dtype)
    rows: list[list[float]] = []
    for record in sorted(records):
        centre_token, a, b, c = record
        coordinates = torch.tensor(
            np.stack(
                (
                    cast(np.ndarray, token_coordinate(centre_token)),
                    cast(np.ndarray, token_coordinate(a)),
                    cast(np.ndarray, token_coordinate(b)),
                    cast(np.ndarray, token_coordinate(c)),
                ),
                axis=0,
            ),
            dtype=torch.float64,
        )
        dihedral_angles = float(_torsion_angle(coordinates[0], coordinates[1], coordinates[2], coordinates[3]).item())
        if not np.isfinite(dihedral_angles):
            continue
        sign = angle if dihedral_angles >= 0.0 else -angle
        rows.append([float(centre_token), float(a), float(b), float(c), sign])
    if not rows:
        return torch.zeros((0, 5), dtype=dtype)
    return torch.tensor(rows, dtype=dtype)


def _torsion_angle(a: Tensor, b: Tensor, c: Tensor, d: Tensor, eps: float = 1e-4) -> Tensor:
    b0 = a - b
    b1 = c - b
    b2 = d - c
    b1n = b1 / (torch.norm(b1, dim=-1, keepdim=True) + eps)
    v = b0 - torch.sum(b0 * b1n, dim=-1, keepdim=True) * b1n
    w = b2 - torch.sum(b2 * b1n, dim=-1, keepdim=True) * b1n
    x = torch.sum(v * w, dim=-1)
    y = torch.sum(torch.cross(b1n, v, dim=-1) * w, dim=-1)
    return torch.atan2(y + eps, x + eps)


def _bond_features(
    system: Any,
    slots: SlotMap,
    layout: Any,
    atom_token: NDArray[np.bool_],
    token_instance: NDArray[np.int64],
) -> NDArray[np.int64]:
    r"""Build discrete token-pair bond classes for polymers, ligands, and covalent links."""
    length = len(layout.token_component)
    bond = np.zeros((length, length), dtype=np.int64)
    residue_token = layout.token_is_residue.astype(bool, copy=True)
    for token in range(length - 1):
        if token_instance[token] != token_instance[token + 1]:
            continue
        if residue_token[token] and residue_token[token + 1]:
            bond[token, token + 1] = 5
            bond[token + 1, token] = 5

    bound = slots.atom >= 0
    atom_to_token = np.full(len(system.atom_symbol), -1, dtype=np.int64)
    atom_to_token[slots.atom[bound]] = slots.token[bound]
    arrays = system.arrays()
    edges = np.asarray(arrays["edge_index"], dtype=np.int64)
    if edges.ndim == 2 and edges.shape[0] == 2 and edges.shape[1] != 2:
        edges = edges.T
    bond_kind = np.asarray(arrays["bond_kind"])
    bond_kind_state = arrays["bond_kind_state"]
    bond_order = np.asarray(arrays["bond_order"])
    bond_order_state = arrays["bond_order_state"]
    bond_aromatic = np.asarray(arrays["bond_aromatic"])
    bond_aromatic_state = arrays["bond_aromatic_state"]
    covalent = known(bond_kind_state) & (bond_kind == BondKind.COVALENT)
    for index in range(edges.shape[0]):
        if not bool(covalent[index]):
            continue
        left = int(edges[index, 0])
        right = int(edges[index, 1])
        if left < 0 or right < 0 or left >= len(atom_to_token) or right >= len(atom_to_token):
            continue
        left_token = int(atom_to_token[left])
        right_token = int(atom_to_token[right])
        if left_token < 0 or right_token < 0 or left_token == right_token or bond[left_token, right_token] != 0:
            continue
        if (
            atom_token[left_token]
            and atom_token[right_token]
            and token_instance[left_token] == token_instance[right_token]
        ):
            if bool(known(bond_aromatic_state)[index]) and bool(bond_aromatic[index]):
                order = 4
            elif bool(known(bond_order_state)[index]):
                order = int(bond_order[index])
                if order < 1 or order > 4:
                    order = 1
            else:
                order = 1
            bond[left_token, right_token] = order
            bond[right_token, left_token] = order
        else:
            bond[left_token, right_token] = 6
            bond[right_token, left_token] = 6
    return bond
