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

r"""Input preparation for ESMFold v1."""

from __future__ import annotations

from typing import Self

import numpy as np
import torch
from numpy.typing import NDArray

from ...data import residue_constants
from ...data.molecular import EntityType, MolecularSystem, MonomerType
from ...data.structure import Structure
from ...data.tokenization import TOKEN_INDEX, TokenLayout, select_tokens
from ...data.validation import pointer_to_index
from ...errors import RequestRef, StructureRef, fail
from ...msa.alignment import instance_monomer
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
)
from .config import EsmFoldProcessorConfig
from .model import EsmFoldInput, EsmFoldModel, EsmFoldStructureTarget

#: ESMFold heavy-atom slot names from the shared canonical atom37 table.
ESMFOLD_ATOM_NAMES: tuple[str, ...] = tuple(residue_constants.atom_types)

ESMFOLD_LAYOUT = LayoutTable(
    family="esmfold",
    monomer_types={MonomerType.PROTEIN: 0},
    residue_slots=None,
    monomer_slots=None,
    hydrogens="exclude",
    per_atom_components="none",
    exclude_designated_leaving=False,
    centre_atom={MonomerType.PROTEIN: "CA"},
    frame_atoms={MonomerType.PROTEIN: ("N", "CA", "C")},
    representative={},
    representative_default={MonomerType.PROTEIN: "CA"},
    exclude_water=True,
)
ESMFOLD_GATING = GatingPolicy(
    required_states=frozenset({"atomic_number"}),
    allow_unresolved_protonation=True,
    allow_unresolved_attachments=True,
)


class EsmFoldProcessor(Processor):
    r"""
    Prepare one protein target for ESMFold v1.

    Args:
        config: Input-processing configuration. Defaults to a new instance of ``config_class``.
        device: Device of the prepared tensors. ``None`` selects CPU.
        dtype: Floating-point dtype of the prepared tensors. ``None`` selects ``torch.float32``.
        seed: Optional override stored in the processor configuration; ESMFold v1 consumes no
            reference conformers, so preparation does not embed missing references.

    Notes:
        Only protein polymer chains are prepared. Non-protein polymer instances are refused; water
        is excluded by the layout and other non-polymer components are excluded from the residue
        token axis. Tokens use the canonical 72-class token axis of ``TOKENS``. Multiple protein chains
        are separated by the configured chain linker with residue-index offsets between chains,
        matching ESMFold's multi-chain encoding.
    """

    config_class = EsmFoldProcessorConfig
    config: EsmFoldProcessorConfig

    def __init__(
        self,
        config: EsmFoldProcessorConfig | None = None,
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
        Construct a processor with input features matching the model.

        Args:
            model: Model whose configuration determines the input layout.
            device: Device of the prepared tensors. ``None`` selects CPU.
            dtype: Floating-point dtype of the prepared tensors. ``None`` selects ``torch.float32``.

        Returns:
            A processor with the matching input feature layout.
        """
        if not isinstance(model, EsmFoldModel):
            fail("value_invalid", RequestRef("model", type(model).__name__))
        return cls(cls.config_class(), device=device, dtype=dtype)

    def validate_model_input_layout(self, model: Model) -> None:
        r"""Require the processor and model to agree on the input layout family."""
        if not isinstance(model, EsmFoldModel):
            fail("value_invalid", RequestRef("model", type(model).__name__))

    def prepare_input(
        self,
        structure: Structure,
        *,
        masking_pattern: torch.Tensor | NDArray[np.integer] | NDArray[np.bool_] | None = None,
        generator: torch.Generator | None = None,
    ) -> PreparedInput[EsmFoldInput]:
        r"""
        Prepare model features for one protein structure.

        Args:
            structure: The target; non-protein polymers are refused and non-polymer components
                other than water are excluded from the residue token axis.
            masking_pattern: Optional binary mask over the original target tokens or over the
                expanded linker-inclusive token axis; positions equal to one mask the
                language-model input token.
            generator: Retained for the shared processor interface. ESMFold v1 consumes no
                reference conformers, so preparation does not draw random numbers.

        Returns:
            The prepared input and its target correspondence.

        Raises:
            UnsupportedError: ``model_capacity`` for a structure without protein chains or for a
                non-protein polymer instance.
        """
        system = structure.system
        protein_instances = _protein_instances(system)
        full = token_layout(system, ESMFOLD_LAYOUT)
        component_instance = pointer_to_index(system.instance_component_ptr)
        token_instance = component_instance[full.token_component]
        mask = np.isin(token_instance, protein_instances)
        layout = select_tokens(full, mask)
        if not len(layout.token_component):
            fail("model_capacity", StructureRef(), item="no protein residues")
        del generator
        slots = slot_map(system, layout, ESMFOLD_LAYOUT)
        accepted = gate(structure, slots, ESMFOLD_GATING)
        _, losses = model_tokens(system, layout)

        token_instance = component_instance[layout.token_component]
        expanded, new_of_old, expanded_instance = _expand_linker(
            layout,
            token_instance,
            self.config.chain_linker,
        )
        token_index = expanded.token_class.astype(np.int64)
        residue_index = _residue_indices(expanded_instance, int(self.config.residue_index_offset))
        linker_mask = (expanded.token_component >= 0).astype(np.int64)

        if not np.array_equal(new_of_old, np.arange(len(new_of_old))):
            remapped_slots = SlotMap(
                atom=slots.atom,
                token=np.append(new_of_old, -1)[slots.token],
                layout=expanded,
                unaddressed=slots.unaddressed,
            )
        else:
            remapped_slots = slots

        pattern = _masking_pattern(masking_pattern, new_of_old, len(token_index), self.device)
        features = EsmFoldInput(  # type: ignore[call-arg]
            token_index=torch.from_numpy(token_index).to(device=self.device).unsqueeze(0),
            token_mask=torch.from_numpy(np.ones(len(token_index), dtype=np.int64)).to(device=self.device).unsqueeze(0),
            residue_index=torch.from_numpy(residue_index).to(device=self.device).unsqueeze(0),
            masking_pattern=None if pattern is None else pattern.unsqueeze(0),
            linker_mask=torch.from_numpy(linker_mask).to(device=self.device).unsqueeze(0),
            batch_size=[],
        )
        conformers = np.zeros(len(system.component_symbol), dtype=np.uint8)
        context = PreparationContext(
            structure,
            remapped_slots,
            RegenerationScope.all(system),
            PreparationRecord(
                Records.concat(
                    (
                        component_records("encoding_loss", losses.component),
                        accepted,
                    )
                ),
                conformers,
            ),
            spec=self.preparation_spec,
        )
        return PreparedInput(features, context)

    def prepare_target(
        self,
        target: Structure,
        *,
        prepared: PreparedInput[EsmFoldInput],
    ) -> EsmFoldStructureTarget:
        r"""
        Align atom14/atom37 structure supervision to a prepared ESMFold v1 input.

        Inserted chain-linker tokens receive ``False`` residue and atom masks.

        Args:
            target: Ground-truth protein structure aligned by canonical atom identity.
            prepared: Prepared input returned by [`prepare_input`][].

        Returns:
            An [`EsmFoldStructureTarget`][] aligned to ``prepared``.
        """
        from ..targets import match_atoms

        self._validate_prepared(prepared)
        system = prepared.context.structure.system
        slots = prepared.context.slots
        layout = slots.layout
        num_tokens = len(layout.token_component)
        num_atom37 = residue_constants.NUM_ATOM_TYPES

        atom37_positions = np.zeros((num_tokens, num_atom37, 3), dtype=np.float64)
        atom37_mask = np.zeros((num_tokens, num_atom37), dtype=bool)
        if len(slots.atom):
            matched = match_atoms(system, slots.atom, target)
            ref_names = system.reference_atom_names()[slots.atom]
            for s_idx, t_idx in enumerate(matched.tolist()):
                if t_idx < 0 or not bool(target.coordinate_mask[t_idx]):
                    continue
                tok = int(slots.token[s_idx])
                if tok < 0 or tok >= num_tokens:
                    continue
                a37 = residue_constants.atom_order.get(str(ref_names[s_idx]))
                if a37 is not None:
                    atom37_positions[tok, a37] = target.coordinates[t_idx]
                    atom37_mask[tok, a37] = True

        token_classes = layout.token_class.astype(np.int64)
        residue_type_ids = residue_constants.AMINO_ACID_TYPE_BY_TOKEN[token_classes].astype(np.int64)
        residue_mask = layout.token_component >= 0

        atom14_positions = np.zeros((num_tokens, 14, 3), dtype=np.float64)
        atom14_mask = np.zeros((num_tokens, 14), dtype=bool)
        for tok in range(num_tokens):
            if not bool(residue_mask[tok]):
                continue
            aa_idx = int(residue_type_ids[tok])
            if aa_idx >= residue_constants.NUM_AMINO_ACID_TYPES:
                continue
            three = residue_constants.AMINO_ACID_ONE_TO_THREE[residue_constants.AMINO_ACID_ONE_LETTER_CODES[aa_idx]]
            for slot, name in enumerate(residue_constants.AMINO_ACID_ATOM14_NAMES[three]):
                if not name:
                    continue
                a37 = residue_constants.atom_order[name]
                if atom37_mask[tok, a37]:
                    atom14_positions[tok, slot] = atom37_positions[tok, a37]
                    atom14_mask[tok, slot] = True

        component_instance = pointer_to_index(system.instance_component_ptr)
        chain_index = np.zeros(num_tokens, dtype=np.int64)
        chain_map: dict[int, int] = {}
        for tok, comp in enumerate(layout.token_component.tolist()):
            if comp < 0:
                chain_index[tok] = -1
                continue
            inst = int(component_instance[comp])
            if inst not in chain_map:
                chain_map[inst] = len(chain_map)
            chain_index[tok] = chain_map[inst]

        return EsmFoldStructureTarget(  # type: ignore[call-arg]
            atom14_positions=torch.from_numpy(atom14_positions).to(device=self.device, dtype=self.dtype).unsqueeze(0),
            atom14_mask=torch.from_numpy(atom14_mask).to(device=self.device).unsqueeze(0),
            atom37_positions=torch.from_numpy(atom37_positions).to(device=self.device, dtype=self.dtype).unsqueeze(0),
            atom37_mask=torch.from_numpy(atom37_mask).to(device=self.device).unsqueeze(0),
            residue_type_ids=torch.from_numpy(residue_type_ids).to(device=self.device).unsqueeze(0),
            residue_mask=torch.from_numpy(residue_mask).to(device=self.device).unsqueeze(0),
            chain_index=torch.from_numpy(chain_index).to(device=self.device).unsqueeze(0),
            batch_size=[],
        )

    @property
    def seed(self) -> int:
        r"""Seed retained in the processor configuration; ESMFold consumes no reference conformers."""
        return self.config.seed

    @seed.setter
    def seed(self, seed: int) -> None:
        self.config.seed = seed


def _protein_instances(system: MolecularSystem) -> np.ndarray:
    r"""Return polymer instance indices that are proteins."""
    arrays = system.arrays()
    entity = arrays["instance_entity"]
    polymer = known(arrays["entity_type_state"][entity]) & (arrays["entity_type"][entity] == EntityType.POLYMER)
    instances = np.flatnonzero(polymer)
    if not len(instances):
        fail("model_capacity", StructureRef(), item="no protein polymer")
    monomer = instance_monomer(system)
    protein = instances[monomer[instances] == int(MonomerType.PROTEIN)]
    if len(protein) != len(instances):
        non_protein = instances[monomer[instances] != int(MonomerType.PROTEIN)]
        fail(
            "model_capacity",
            *(StructureRef(instance=int(index)) for index in non_protein),
            item="non-protein polymer",
        )
    return protein


def _expand_linker(
    layout: TokenLayout,
    token_instance: NDArray[np.int64],
    chain_linker: str,
) -> tuple[TokenLayout, NDArray[np.int64], NDArray[np.int64]]:
    r"""Insert chain-linker tokens between protein chain tokens."""
    count = len(layout.token_component)
    chain_ids = np.empty(count, dtype=np.int64)
    chain_map: dict[int, int] = {}
    for token, instance in enumerate(token_instance.tolist()):
        if instance not in chain_map:
            chain_map[instance] = len(chain_map)
        chain_ids[token] = chain_map[instance]
    linker = list(chain_linker)
    if len(chain_map) <= 1 or not linker:
        return layout, np.arange(count, dtype=np.int64), chain_ids

    new_components: list[int] = []
    new_centres: list[int] = []
    new_classes: list[int] = []
    new_residue: list[bool] = []
    new_instances: list[int] = []
    new_of_old = np.empty(count, dtype=np.int64)
    counts: list[int] = []
    pointer_diff = np.diff(layout.token_atom_ptr)
    previous_chain: int | None = None
    for old_token in range(count):
        chain = int(chain_ids[old_token])
        if previous_chain is not None and chain != previous_chain:
            for character in linker:
                token_id = TOKEN_INDEX.get(character, TOKEN_INDEX["X"])
                new_components.append(-1)
                new_centres.append(-1)
                new_classes.append(token_id)
                new_residue.append(False)
                new_instances.append(previous_chain)
                counts.append(0)
        new_of_old[old_token] = len(new_classes)
        new_components.append(int(layout.token_component[old_token]))
        new_centres.append(int(layout.token_centre_atom[old_token]))
        new_classes.append(int(layout.token_class[old_token]))
        new_residue.append(bool(layout.token_is_residue[old_token]))
        new_instances.append(chain)
        counts.append(int(pointer_diff[old_token]))
        previous_chain = chain

    expanded = TokenLayout(
        token_component=np.asarray(new_components, dtype=np.int64),
        token_centre_atom=np.asarray(new_centres, dtype=np.int64),
        token_class=np.asarray(new_classes, dtype=np.uint8),
        token_is_residue=np.asarray(new_residue, dtype=bool),
        atom_token=np.append(new_of_old, -1)[layout.atom_token].astype(np.int64),
        token_atom_ptr=np.concatenate(([0], np.cumsum(counts))).astype(np.int64),
        token_atoms=layout.token_atoms.copy(),
    )
    return (
        expanded,
        new_of_old,
        np.asarray(new_instances, dtype=np.int64),
    )


def _residue_indices(chain_ids: NDArray[np.int64], offset: int) -> NDArray[np.int64]:
    r"""Assign ESMFold residue indices with chain offsets."""
    indices = np.arange(len(chain_ids), dtype=np.int64)
    if offset > 0:
        for chain in np.unique(chain_ids).tolist():
            indices[chain_ids == chain] += int(chain) * offset
    return indices


def _masking_pattern(
    masking_pattern: torch.Tensor | NDArray[np.integer] | NDArray[np.bool_] | None,
    new_of_old: NDArray[np.int64],
    length: int,
    device: torch.device,
) -> torch.Tensor | None:
    r"""Validate and align an optional token masking pattern to the expanded token axis."""
    if masking_pattern is None:
        return None
    if isinstance(masking_pattern, torch.Tensor):
        pattern = masking_pattern.detach().to(device="cpu")
        if pattern.ndim == 2 and pattern.shape[0] == 1:
            pattern = pattern[0]
        if pattern.ndim != 1:
            fail(
                "value_invalid",
                RequestRef("masking_pattern", str(tuple(masking_pattern.shape))),
                expected=1,
            )
        values = pattern
    else:
        array = np.asarray(masking_pattern)
        if array.ndim == 2 and array.shape[0] == 1:
            array = array[0]
        if array.ndim != 1:
            fail(
                "value_invalid",
                RequestRef("masking_pattern", str(tuple(array.shape))),
                expected=1,
            )
        values = torch.from_numpy(np.array(array))
    if values.dtype == torch.bool:
        pattern = values.to(torch.int64)
    elif values.is_floating_point():
        if not torch.isfinite(values).all() or not ((values == 0) | (values == 1)).all():
            fail("value_invalid", RequestRef("masking_pattern", str(values.dtype)))
        pattern = values.to(torch.int64)
    else:
        if not ((values == 0) | (values == 1)).all():
            fail("value_invalid", RequestRef("masking_pattern", str(values.dtype)))
        pattern = values.to(torch.int64)
    if pattern.numel() == length:
        return pattern.to(device=device)
    if pattern.numel() == len(new_of_old):
        expanded = torch.zeros(length, dtype=torch.int64)
        old = torch.from_numpy(new_of_old)
        expanded.index_copy_(0, old, pattern)
        return expanded.to(device=device)
    fail(
        "value_invalid",
        RequestRef("masking_pattern", str(pattern.numel())),
        expected=length,
    )
    raise AssertionError("unreachable")
