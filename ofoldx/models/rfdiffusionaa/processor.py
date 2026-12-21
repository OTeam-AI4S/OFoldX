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

r"""Input preparation for RFdiffusion All-Atom."""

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
    NTOTAL,
    NTOTALDOFS,
    canonical_chemistry_rows,
    element_chemistry_row_start,
    element_class_count,
    get_chem_data,
)
from ...chemistry.topology import atom_frames, bond_distances, bond_graph, standardize_dihedral_retain_first
from ...data.molecular import BondKind, MonomerType
from ...data.structure import Structure
from ...data.tokenization import TOKEN_INDEX, TOKENS, token_classes
from ...data.validation import pointer_to_index
from ...errors import RequestRef, fail
from ...functions.geometry import dihedral_angle
from ...pipelines.input import resolve_polymer_input
from ...provenance import Records, known
from ..base import Model, Processor
from ..layout import LayoutTable, model_tokens, token_layout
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
from .config import RfDiffusionAAProcessorConfig
from .model import (
    RfDiffusionAACoordinateConverter,
    RfDiffusionAAInput,
    RfDiffusionAAModel,
    RfDiffusionAAStructureTarget,
    _get_torsions_tokens,
)

_CHEMISTRY = get_chem_data(ChemistryProfile.ALL_ATOM_CIF_TRP)

_CANONICAL_ROWS = canonical_chemistry_rows(ChemistryProfile.ALL_ATOM_CIF_TRP)

_UNKNOWN_ROW = int(_CHEMISTRY.aa2num["UNK"])

_ATOM_ROW = int(_CHEMISTRY.aa2num["ATM"])

_ELEMENT_ROWS = {
    str(name).strip(): index - element_chemistry_row_start()
    for index, name in enumerate(_CHEMISTRY.num2aa)
    if index >= element_chemistry_row_start()
}

_TORSION_CONVERTER = RfDiffusionAACoordinateConverter()

_MASK_TOKEN = TOKEN_INDEX["<mask>"]

_UNKNOWN_TOKEN = TOKEN_INDEX["X"]

_CHAIN_GAP = int(_CHEMISTRY.CHAIN_GAP)

RFDIFFUSIONAA_GATING = GatingPolicy(
    refuse_undetermined_in_slots=False,
    refuse_unknown_kind_in_slots=False,
    refuse_incomplete_topology_in_slots=False,
    refuse_valence_excess=False,
)


class RfDiffusionAAProcessor(Processor):
    r"""
    Prepare one all-atom biomolecular target for RFdiffusion All-Atom.

    Args:
        config: Input-processing configuration. Defaults to a new instance of ``config_class``.
        device: Device of the prepared tensors. ``None`` selects CPU.
        dtype: Floating-point dtype of the prepared tensors. ``None`` selects ``torch.float32``.
        seed: Optional override for the reference-conformer seed.

    Notes:
        Prepared features are dense batch-one tensors with a leading batch axis. Dense batches stack
        equal-shaped tensors along that axis; variable-length batches are built with
        :func:`ofoldx.models.training.collate`, which wraps variable-length fields in batch-first
        ``NestedTensor`` objects for batched model execution.
    """

    config_class = RfDiffusionAAProcessorConfig
    config: RfDiffusionAAProcessorConfig

    def __init__(
        self,
        config: RfDiffusionAAProcessorConfig | None = None,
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
        r"""Construct a processor whose feature schema matches ``model``."""
        if not isinstance(model, RfDiffusionAAModel):
            fail("value_invalid", RequestRef("model", type(model).__name__))
        model_config = model.config
        config = cls.config_class(
            preprocess=model_config.preprocess.copy(),
            num_timesteps=model_config.diffuser.num_timesteps,
        )
        processor = cls(config, device=device, dtype=dtype)
        processor.validate_model_input_layout(model)
        return processor

    def validate_model_input_layout(self, model: Model) -> None:
        r"""Require processor features and timestep normalization to match the model configuration."""
        if not isinstance(model, RfDiffusionAAModel):
            fail("value_invalid", RequestRef("model", type(model).__name__))
        expected = model.config.preprocess
        actual = self.config.preprocess
        for name in (
            "motif_sidechain_input",
            "template_single_channels",
            "template_pair_channels",
            "additional_template_single_channels",
        ):
            if getattr(actual, name) != getattr(expected, name):
                fail("value_invalid", RequestRef(f"preprocess.{name}", str(getattr(actual, name))))
        if self.config.num_timesteps != model.config.diffuser.num_timesteps:
            fail(
                "value_invalid",
                RequestRef("num_timesteps", str(self.config.num_timesteps)),
                model=model.config.diffuser.num_timesteps,
            )

    def prepare_input(
        self,
        structure: Structure | PolymerSequence | Sequence[PolymerSequence] | str | PathLike[str] | None = None,
        *,
        motif_mask: Tensor | NDArray[np.bool_] | Sequence[bool] | None = None,
        inpaint_sequence: Tensor | NDArray[np.bool_] | Sequence[int] | None = None,
        inpaint_structure: Tensor | NDArray[np.bool_] | Sequence[int] | None = None,
        timestep: float = 0.0,
        library: ComponentLibrary | None = None,
    ) -> PreparedInput[RfDiffusionAAInput]:
        r"""Prepare model features and slot correspondences from one molecular target."""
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
        timestep: float = 0.0,
        library: ComponentLibrary | None = None,
    ) -> tuple[PreparedInput[RfDiffusionAAInput], dict[str, dict[str, tuple[object, ...]]]]:
        r"""Realise one candidate target and return its prepared input and placement map."""
        if isinstance(structure, (PolymerSequence, Sequence, str, PathLike)) or structure is None:
            if structure is None:
                fail("value_invalid", RequestRef("structure", "None"))
            structure = resolve_polymer_input(structure, library=library)
        if not isinstance(structure, Structure):
            fail("value_invalid", RequestRef("structure", type(structure).__name__))

        system = structure.system
        layout = token_layout(system, RFDIFFUSIONAA_LAYOUT)
        L = len(layout.token_component)
        if L == 0:
            fail("model_capacity", RequestRef("structure", "no tokens"))

        chemistry = _CHEMISTRY
        classes = token_classes(system)
        token_ids = np.asarray(layout.token_class, dtype=np.int64).copy()
        component_names = [str(name) for name in system.text("component", system.component_symbol).tolist()]
        atom_names = system.reference_atom_names().astype(str).tolist()
        atomic_numbers = np.asarray(system.arrays()["atomic_number"], dtype=np.int64).reshape(-1)
        element_symbols = [
            str(chemistry.atomnum2atomtype.get(int(number), "ATM")) for number in atomic_numbers.tolist()
        ]

        token_chemistry = np.full(L, _UNKNOWN_ROW, dtype=np.int64)
        element_ids = np.full(L, element_class_count(), dtype=np.int64)
        slots_atom = np.full(L * NTOTAL, -1, dtype=np.int64)
        slots_token = np.repeat(np.arange(L, dtype=np.int64), NTOTAL)
        small_molecule = np.zeros(L, dtype=bool)

        for token in range(L):
            component = int(layout.token_component[token])
            component_name = component_names[component]
            residue_flag = bool(layout.token_is_residue[token])
            if residue_flag:
                chemistry_index = _RESIDUE_COMPONENT_ROWS.get(component_name)
                if chemistry_index is None:
                    chemistry_index = int(_CANONICAL_ROWS[int(classes.token[component])])
            else:
                chemistry_index = -1

            token_atoms = layout.token_atoms[layout.token_atom_ptr[token] : layout.token_atom_ptr[token + 1]]
            if residue_flag and chemistry_index >= 0 and chemistry_index < len(chemistry.aa2long):
                by_name = {atom_names[int(atom)]: int(atom) for atom in token_atoms}
                slot_names = chemistry.aa2long[chemistry_index]
                placed = False
                for slot, name in enumerate(slot_names):
                    if name is None:
                        continue
                    atom = by_name.get(str(name).strip())
                    if atom is not None:
                        slots_atom[token * NTOTAL + slot] = atom
                        placed = True
                if not placed and len(token_atoms):
                    # Keep a residue token addressable when its naming is non-canonical.
                    slots_atom[token * NTOTAL + 1] = int(token_atoms[0])
                token_chemistry[token] = chemistry_index
            else:
                if len(token_atoms):
                    atom = int(token_atoms[0])
                    symbol = element_symbols[atom] if atom < len(element_symbols) else ""
                    compact_element = _ELEMENT_ROWS.get(symbol.strip(), _ELEMENT_ROWS["ATM"])
                    element_ids[token] = compact_element
                    token_chemistry[token] = element_chemistry_row_start() + compact_element
                    slots_atom[token * NTOTAL + 1] = atom
                    small_molecule[token] = True
                else:
                    element_ids[token] = _ELEMENT_ROWS["ATM"]
                    token_chemistry[token] = _ATOM_ROW
                    small_molecule[token] = True

        slots = SlotMap(
            atom=slots_atom,
            token=slots_token,
            layout=layout,
            unaddressed=np.flatnonzero(
                ~np.isin(np.arange(len(system.atom_symbol)), slots_atom[slots_atom >= 0])
            ).astype(np.int64),
        )
        accepted = gate(structure, slots, RFDIFFUSIONAA_GATING)

        # Reference coordinates cover every bound slot; observed target coordinates take precedence.
        reference_coordinates, _reference_charges, sources, reference_records = reference_conformer_features(
            structure,
            slots,
            embed=missing_reference(system),
            seed=self.config.seed,
        )
        atom_coordinates = np.asarray(structure.coordinates, dtype=np.float64)
        atom_observed = np.asarray(structure.coordinate_mask, dtype=bool)
        bound = slots.atom >= 0
        safe_atom = np.maximum(slots.atom, 0)
        slot_observed = np.zeros(len(slots.atom), dtype=bool)
        slot_observed[bound] = atom_observed[safe_atom[bound]] & np.isfinite(atom_coordinates[safe_atom[bound]]).all(
            axis=-1
        )
        slot_coordinates = np.asarray(reference_coordinates, dtype=np.float64).copy()
        slot_coordinates[slot_observed] = atom_coordinates[safe_atom[slot_observed]]
        slot_valid = bound & np.isfinite(slot_coordinates).all(axis=-1)

        observed_2d = slot_observed.reshape(L, NTOTAL)
        token_present = np.zeros(L, dtype=bool)
        for token in range(L):
            if small_molecule[token]:
                token_present[token] = bool(observed_2d[token, 1])
                continue
            chemistry_index = int(token_chemistry[token])
            if 0 <= chemistry_index < len(chemistry.frame_indices):
                frame = torch.as_tensor(chemistry.frame_indices[chemistry_index]).reshape(-1)
                frame_slots = [int(value) for value in frame[frame >= 0].tolist()]
            else:
                frame_slots = []
            if len(frame_slots) < 3:
                frame_slots = [0, 1, 2]
            token_present[token] = bool(all(observed_2d[token, slot] for slot in frame_slots[:3]))

        hidden_structure = _selection_mask(inpaint_structure, L, "inpaint_structure")
        hidden_sequence = _selection_mask(inpaint_sequence, L, "inpaint_sequence")
        if motif_mask is None:
            motif = token_present.copy()
        else:
            motif = _selection_mask(motif_mask, L, "motif_mask")
        motif &= ~hidden_structure
        if motif.any():
            motif &= token_present
        generated = ~motif

        masked_token_ids = token_ids.copy()
        is_sequence_masked = generated | hidden_sequence
        masked_token_ids[is_sequence_masked] = _MASK_TOKEN
        token_chemistry[is_sequence_masked & ~small_molecule] = _CANONICAL_ROWS[_MASK_TOKEN]
        unmasked_token_ids = masked_token_ids.copy()

        component_instance = (
            np.searchsorted(
                system.instance_component_ptr,
                np.arange(len(system.component_symbol)),
                side="right",
            )
            - 1
        )
        token_instance = component_instance[layout.token_component]

        terminus_types = np.zeros(L, dtype=np.int64)
        for instance in np.unique(token_instance).tolist():
            rows = np.flatnonzero((token_instance == instance) & ~small_molecule)
            if len(rows):
                terminus_types[rows[0]] = 1
                if len(rows) > 1:
                    terminus_types[rows[-1]] = 2

        residue_indices = _token_indices(token_instance)
        bond_features = _bond_features(system, slots, layout, small_molecule, token_instance)
        bond_distance_values = bond_distances(torch.from_numpy(bond_features))
        same_chain_matrix = (token_instance[:, None] == token_instance[None, :]).astype(np.int64)
        atom_frames = _atom_frames(token_chemistry, small_molecule, bond_features)
        chiral_constraints = _chiral_features(
            system,
            slots,
            small_molecule,
            slot_coordinates,
            dtype=self.dtype,
        )

        device = self.device
        dtype = self.dtype
        preprocess = self.config.preprocess

        masked_token_tensor = torch.from_numpy(masked_token_ids.astype(np.int64)).to(device)
        unmasked_token_tensor = torch.from_numpy(unmasked_token_ids.astype(np.int64)).to(device)
        element_tensor = torch.from_numpy(element_ids.astype(np.int64)).to(device)
        chemistry_tensor = torch.from_numpy(token_chemistry.astype(np.int64)).to(device)
        term_tensor = torch.from_numpy(terminus_types).to(device)[None]
        size = len(TOKENS)
        sequence_one_hot = F.one_hot(masked_token_tensor, num_classes=size).to(dtype=dtype)
        sequence_one_hot[element_tensor != element_class_count()] = 0

        clustered_msa = torch.zeros((1, 1, L, preprocess.clustered_msa_channels), dtype=dtype, device=device)
        clustered_msa[0, 0, :, :size] = sequence_one_hot
        clustered_msa[0, 0, :, size : 2 * size] = sequence_one_hot
        clustered_msa[0, 0, :, 2 * size + 2] = (term_tensor[0] == 1).to(dtype=dtype)
        clustered_msa[0, 0, :, 2 * size + 3] = (term_tensor[0] == 2).to(dtype=dtype)

        extra_msa = torch.zeros((1, 1, L, preprocess.extra_msa_channels), dtype=dtype, device=device)
        extra_msa[0, 0, :, :size] = sequence_one_hot
        extra_msa[0, 0, :, size + 1] = (term_tensor[0] == 1).to(dtype=dtype)
        extra_msa[0, 0, :, size + 2] = (term_tensor[0] == 2).to(dtype=dtype)

        template_tokens = np.where(masked_token_ids == _MASK_TOKEN, _UNKNOWN_TOKEN, masked_token_ids)
        template_token_tensor = torch.from_numpy(template_tokens.astype(np.int64)).to(device)
        template_single_features = F.one_hot(template_token_tensor, num_classes=size).to(dtype=dtype)
        template_single_features[element_tensor != element_class_count()] = 0
        structure_confidence = torch.ones((L,), dtype=dtype, device=device)
        generated_tensor = torch.from_numpy(generated).to(device)
        structure_confidence[generated_tensor] = max(0.0, 1.0 - float(timestep) / float(self.config.num_timesteps))
        template_single_features = torch.cat((template_single_features, structure_confidence[:, None]), dim=-1)
        if preprocess.total_template_single_channels > template_single_features.shape[-1]:
            padding = template_single_features.new_zeros(
                (L, preprocess.total_template_single_channels - template_single_features.shape[-1])
            )
            template_single_features = torch.cat((template_single_features, padding), dim=-1)
        template_single_features = template_single_features[None, None]

        coordinates = (
            project_model_coordinates(
                torch.from_numpy(slot_coordinates),
                torch.from_numpy(slot_valid),
                dtype=dtype,
                feature="RFdiffusion All-Atom input coordinates",
            )
            .to(device=device)
            .reshape(1, L, NTOTAL, 3)
        )

        # Template torsions are computed from template coordinates before the static template
        # coordinate field is zeroed for the network input (upstream prepro semantics).
        converter = _TORSION_CONVERTER.to(device=device, dtype=dtype)
        template_coordinate_pair = torch.full((L, NTOTAL, 3), float("nan"), dtype=dtype, device=device)
        template_coordinate_pair[:, :14, :] = coordinates[0, :, :14, :]
        template_coordinate_pair[generated_tensor, 3:, :] = float("nan")
        torsions_local, torsion_mask = _get_torsions_tokens(
            converter,
            template_coordinate_pair,
            template_token_tensor,
            template_token_tensor,
        )
        torsion_mask = torch.logical_and(torsion_mask, ~torch.isnan(torsions_local[..., 0]))
        torsions_local = torch.where(torch.isnan(torsions_local), torch.zeros_like(torsions_local), torsions_local)
        template_torsions = torch.cat((torsions_local, torsion_mask[..., None]), dim=-1).reshape(
            1, 1, L, preprocess.template_torsion_channels
        )

        generated_mask = generated_tensor[None]
        small_molecule_mask = torch.from_numpy(small_molecule).to(device=device)[None]
        motif_mask_tensor = torch.from_numpy(motif).to(device=device)[None]

        features = RfDiffusionAAInput(  # type: ignore
            clustered_msa=clustered_msa,
            extra_msa=extra_msa,
            token_ids=masked_token_tensor[None],
            unmasked_token_ids=unmasked_token_tensor[None],
            element_ids=element_tensor[None],
            chemistry_rows=chemistry_tensor[None],
            coordinates=coordinates,
            torsions=torch.zeros((1, L, NTOTALDOFS, 2), dtype=dtype, device=device),
            residue_indices=torch.from_numpy(residue_indices).to(device=device)[None],
            bond_features=torch.from_numpy(bond_features).to(device=device)[None],
            bond_distances=bond_distance_values.to(device=device, dtype=dtype)[None],
            chiral_constraints=chiral_constraints.to(device=device)[None],
            atom_frames=atom_frames.to(device=device)[None],
            template_single_features=template_single_features,
            template_pair_features=torch.zeros(
                (1, 1, L, L, preprocess.template_pair_channels), dtype=dtype, device=device
            ),
            template_coordinates=torch.zeros((1, 1, L, 3), dtype=dtype, device=device),
            template_torsions=template_torsions,
            template_mask=torch.ones((1, 1, L, L), dtype=torch.bool, device=device),
            same_chain_matrix=torch.from_numpy(same_chain_matrix).to(device=device)[None],
            generated_mask=generated_mask,
            small_molecule_mask=small_molecule_mask,
            terminus_types=term_tensor,
            motif_mask=motif_mask_tensor,
            batch_size=[],
        )

        _, losses = model_tokens(system, layout)
        moving_tokens = np.flatnonzero(generated)
        moving_components = np.unique(layout.token_component[moving_tokens])
        scope = (
            RegenerationScope.components(system, moving_components)
            if len(moving_components)
            else RegenerationScope.none(system)
        )
        conformers = np.zeros(len(system.component_symbol), dtype=np.uint8)
        conformers[pointer_to_index(system.component_atom_ptr)[slots.atom[bound]]] = sources[bound]
        record = PreparationRecord(
            Records.concat(
                (
                    component_records("encoding_loss", losses.component),
                    accepted,
                    reference_records,
                )
            ),
            conformers,
        )
        context = PreparationContext(
            structure,
            slots,
            scope,
            record,
            spec=self.preparation_spec,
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
                "small_molecule": tuple(int(row) for row in rows[small_molecule[rows]].tolist()),
            }
        return PreparedInput(features, context), placement_map

    def prepare_target(
        self,
        target: Structure,
        *,
        prepared: PreparedInput[RfDiffusionAAInput],
    ) -> RfDiffusionAAStructureTarget:
        r"""
        Align clean all-atom coordinate and token truth to a prepared RFdiffusionAA input.

        Upstream ``RosettaCommons/RFdiffusion`` did not release training scripts for
        RFdiffusionAA; this method prepares targets for the paper-based training objective
        from Krishna et al. (2024).

        Args:
            target: Independent ground-truth structure in the task's coordinate frame.
            prepared: Prepared input returned by :meth:`prepare_input`.

        Returns:
            Slot-layout target coordinates and masks with shape ``(1, L, 36)`` and token truth ``(1, L)``.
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
        return RfDiffusionAAStructureTarget(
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
    r"""
    Decode canonical token indices into a one-letter sequence string.

    The sampler replaces the ``<pad>``, ``X``, ``<unk>`` and ``<mask>`` fallback token classes with
    alanine when producing final protein sequence indices; this decoder applies the same ``A``
    fallback so decoded strings match sampled design indices. Non-letter nucleotide tokens use their
    base letter, while other and out-of-range canonical classes decode as ``X``.
    """
    array = (
        sequence_indices.detach().cpu().numpy()
        if isinstance(sequence_indices, Tensor)
        else np.asarray(sequence_indices)
    )
    fallback = {TOKEN_INDEX[token] for token in ("<pad>", "<unk>", "<mask>", "X")}
    letters = []
    for value in array.reshape(-1).astype(np.int64).tolist():
        if value in fallback:
            letters.append("A")
            continue
        token = TOKENS[value] if 0 <= value < len(TOKENS) else "OTHER"
        if token.startswith(("RNA_", "DNA_")):
            token = token[4:]
        letters.append(token if len(token) == 1 and token.isalpha() else "X")
    return "".join(letters)


def _residue_components() -> dict[str, int]:
    r"""Return canonical residue component names mapped to shared chemistry rows."""
    mask_row = int(_CHEMISTRY.aa2num["MAS"])
    rows: dict[str, int] = {}
    for row, name in enumerate(_CHEMISTRY.num2aa):
        if row > _CHEMISTRY.NNAPROTAAS or row == mask_row:
            continue
        label = str(name).strip()
        if label in {"RA", "RC", "RG", "RU"}:
            label = label[1:]
        elif label == "RX":
            label = "N"
        rows[label] = row
    for alias, target in (("DU", "DT"), ("ADE", "A"), ("CYT", "C"), ("GUA", "G"), ("URA", "U")):
        if target in rows:
            rows[alias] = rows[target]
    # Inosine shares the canonical purine (guanosine) slot naming.
    for alias, target in (("I", "G"), ("DI", "DG")):
        if target in rows:
            rows[alias] = rows[target]
    return rows


def _residue_slot_table() -> dict[str, tuple[str | None, ...]]:
    r"""Build per-component atom slot names from the shared all-atom chemistry table."""
    table: dict[str, tuple[str | None, ...]] = {}
    for component, chemistry_index in _RESIDUE_COMPONENT_ROWS.items():
        if chemistry_index >= len(_CHEMISTRY.aa2long):
            continue
        entries = tuple(None if atom is None else str(atom).strip() for atom in _CHEMISTRY.aa2long[chemistry_index])
        table[component] = entries
    return table


def _selection_mask(selection: Any, length: int, name: str = "selection") -> NDArray[np.bool_]:
    r"""Resolve a boolean mask or integer index sequence to a length-``length`` mask."""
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


def _token_indices(token_instance: NDArray[np.int64]) -> NDArray[np.int64]:
    indices = np.zeros(len(token_instance), dtype=np.int64)
    offset = 0
    for instance in np.unique(token_instance).tolist():
        rows = np.flatnonzero(token_instance == instance)
        indices[rows] = np.arange(len(rows), dtype=np.int64) + offset
        offset += len(rows) + _CHAIN_GAP
    return indices


def _bond_features(
    system: Any,
    slots: SlotMap,
    layout: Any,
    small_molecule: NDArray[np.bool_],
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
            small_molecule[left_token]
            and small_molecule[right_token]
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


def _atom_frames(
    token_chemistry: NDArray[np.int64],
    small_molecule: NDArray[np.bool_],
    bond_features: NDArray[np.int64],
) -> Tensor:
    atom_tokens = np.flatnonzero(small_molecule)
    if not len(atom_tokens):
        return torch.zeros((0, 3, 2), dtype=torch.long)
    ligand_bonds = bond_features[np.ix_(atom_tokens, atom_tokens)]
    graph = bond_graph(torch.from_numpy(ligand_bonds.astype(np.int64)))
    msa = torch.from_numpy(token_chemistry[atom_tokens].astype(np.int64))
    return atom_frames(msa, graph).to(dtype=torch.long)


def _chiral_features(
    system: Any,
    slots: SlotMap,
    small_molecule: NDArray[np.bool_],
    slot_coordinates: NDArray[np.float64],
    *,
    dtype: torch.dtype,
) -> Tensor:
    r"""Build ligand tetrahedral chiral pseudo-dihedral constraints over per-atom token rows."""
    arrays = system.arrays()
    centres = np.asarray(arrays["stereocentre_atom"], dtype=np.int64).reshape(-1)
    if not len(centres):
        return torch.zeros((0, 5), dtype=dtype)
    centre_state = arrays["stereocentre_state"]
    neighbours = np.asarray(arrays["stereocentre_neighbors"], dtype=np.int64).reshape(len(centres), -1)
    bound = slots.atom >= 0
    atom_to_token = np.full(len(system.atom_symbol), -1, dtype=np.int64)
    atom_to_token[slots.atom[bound]] = slots.token[bound]

    def token_coordinate(token: int) -> np.ndarray | None:
        if token < 0 or token >= len(small_molecule) or not bool(small_molecule[token]):
            return None
        position = slot_coordinates[token * NTOTAL + 1]
        if not np.isfinite(position).all():
            return None
        return np.asarray(position, dtype=np.float64)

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
            if token < 0 or token == centre_token or token in neighbours_tokens:
                continue
            if token_coordinate(token) is None:
                continue
            neighbours_tokens.append(token)
        if len(neighbours_tokens) < 3:
            continue
        for triple in permutations(neighbours_tokens[:4], 3):
            records.add(
                cast(
                    tuple[int, int, int, int],
                    tuple(standardize_dihedral_retain_first(centre_token, *triple)),
                )
            )
    if not records:
        return torch.zeros((0, 5), dtype=dtype)
    rows: list[list[float]] = []
    angle = float(np.arcsin(1.0 / np.sqrt(3.0)))
    for record in sorted(records):
        points = [token_coordinate(token) for token in record]
        if any(point is None for point in points):
            continue
        coordinates = torch.tensor(np.stack([cast(np.ndarray, point) for point in points], axis=0), dtype=torch.float64)
        dihedral_angles = float(dihedral_angle(coordinates[0], coordinates[1], coordinates[2], coordinates[3]).item())
        if not np.isfinite(dihedral_angles):
            continue
        sign = angle if dihedral_angles >= 0.0 else -angle
        rows.append([*[float(token) for token in record], sign])
    if not rows:
        return torch.zeros((0, 5), dtype=dtype)
    return torch.tensor(rows, dtype=dtype)


_RESIDUE_COMPONENT_ROWS = _residue_components()

RFDIFFUSIONAA_RESIDUE_SLOTS = _residue_slot_table()

RFDIFFUSIONAA_LAYOUT = LayoutTable(
    family="rfdiffusionaa",
    monomer_types={
        MonomerType.PROTEIN: 0,
        MonomerType.RNA: 1,
        MonomerType.DNA: 2,
    },
    residue_slots=RFDIFFUSIONAA_RESIDUE_SLOTS,
    monomer_slots={
        MonomerType.PROTEIN: RFDIFFUSIONAA_RESIDUE_SLOTS["UNK"],
        MonomerType.RNA: RFDIFFUSIONAA_RESIDUE_SLOTS["N"],
        MonomerType.DNA: RFDIFFUSIONAA_RESIDUE_SLOTS["DX"],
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
