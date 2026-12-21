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

r"""Input preparation for ImmuneBuilder."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Self, cast

import numpy as np
import torch
from torch import Tensor

from ...data import residue_constants
from ...data.molecular import EntityType, MolecularSystem, MonomerType
from ...data.structure import Structure
from ...data.tokenization import (
    STANDARD_AMINO_ACID_TOKENS,
    TOKEN_INDEX,
    TOKENS,
    Encoding,
    TokenLayout,
    select_tokens,
    token_classes,
)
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
    component_records,
    gate,
)
from .config import (
    IMMUNEBUILDER_INPUT_SIZE,
    ImmuneBuilderProcessorConfig,
)
from .model import ImmuneBuilderInput, ImmuneBuilderModel, ImmuneBuilderStructureTarget

_PROTEIN = MonomerType.PROTEIN
_STANDARD_PROTEIN_IDS = frozenset(TOKEN_INDEX[letter] for letter in STANDARD_AMINO_ACID_TOKENS)
_STANDARD_PROTEIN_CLASSES = np.array(sorted(_STANDARD_PROTEIN_IDS), dtype=np.int64)


IMMUNEBUILDER_LAYOUT = LayoutTable(
    family="immunebuilder",
    monomer_types={_PROTEIN: 0},
    residue_slots={
        three: tuple(name if name else None for name in residue_constants.AMINO_ACID_ATOM14_NAMES[three])
        for three in residue_constants.AMINO_ACID_ONE_TO_THREE.values()
    },
    monomer_slots=None,
    hydrogens="exclude",
    per_atom_components="none",
    exclude_designated_leaving=False,
    centre_atom={_PROTEIN: "CA"},
    frame_atoms={_PROTEIN: ("N", "CA", "C")},
    representative={},
    representative_default={_PROTEIN: "CA"},
    exclude_water=True,
)
IMMUNEBUILDER_GATING = GatingPolicy(
    required_states=frozenset({"atomic_number"}),
    allow_unresolved_protonation=True,
    allow_unresolved_attachments=True,
)


class ImmuneBuilderProcessor(Processor):
    r"""
    Prepare one protein complex for ImmuneBuilder structure prediction.

    Args:
        config: Input-processing configuration. Defaults to a new ``ImmuneBuilderProcessorConfig`` matching the
            concrete processor variant.
        device: Device of prepared tensors. ``None`` selects CPU.
        dtype: Floating-point dtype of prepared tensors. ``None`` selects ``torch.float32``.

    Notes:
        Antibody structures provide two protein chains (H then L), nanobody structures one chain (H), and TCR
        structures two chains (B then A, encoded as H then L). Features, layout slots, and token axes use this
        canonical chain order regardless of system instance order. Non-protein polymer instances and non-standard
        protein residues are refused; other non-polymer components such as water, ions, and ligands are excluded
        from the token axis and lose their coordinates on decode.
    """

    config_class = ImmuneBuilderProcessorConfig
    config: ImmuneBuilderProcessorConfig
    _variant: str | None = None

    def __init__(
        self,
        config: ImmuneBuilderProcessorConfig | None = None,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        variant_name = self._variant
        if config is None:
            values: dict[str, Any] = {}
            if variant_name is not None:
                values["variant"] = variant_name
            config = self.config_class(**values)
        elif variant_name is not None and config.variant != variant_name:
            fail(
                "value_invalid",
                RequestRef("variant", str(config.variant)),
                processor_variant=variant_name,
            )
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
        r"""Match the model's variant and use its parameter dtype unless explicitly overridden."""
        model_config = cast(ImmuneBuilderModel, model).config
        variant = model_config.variant
        if cls._variant is not None and cls._variant != variant:
            fail("value_invalid", RequestRef("variant", variant), processor_variant=cls._variant)
        if dtype is None:
            dtype = next(model.parameters()).dtype
        return cls(cls.config_class(variant=variant), device=device, dtype=dtype)

    def validate_model_input_layout(self, model: Model) -> None:
        r"""Require the processor and model to agree on the variant and canonical input encoding."""
        model_config = cast(ImmuneBuilderModel, model).config
        model_variant = model_config.variant
        processor_variant = self.config.variant
        if processor_variant != model_variant:
            fail(
                "value_invalid",
                RequestRef("variant", processor_variant),
                model_variant=model_variant,
            )
        input_size = model_config.structure_module.input_size
        if input_size != IMMUNEBUILDER_INPUT_SIZE:
            fail("value_invalid", RequestRef("input_size", str(input_size)), expected=IMMUNEBUILDER_INPUT_SIZE)

    def model_config_defaults(self) -> dict[str, object]:
        r"""Default model variant implied by this processor configuration."""
        return {"variant": self.config.variant}

    def prepare_input(
        self,
        structure: Structure,
        *,
        generator: torch.Generator | None = None,
    ) -> PreparedInput[ImmuneBuilderInput]:
        r"""
        Encode one protein structure into ImmuneBuilder input tensors.

        Args:
            structure: Structure whose protein instances provide the model chains. Non-polymer components other
                than water are excluded from the token axis.
            generator: Retained for the shared processor interface; ImmuneBuilder consumes no reference conformers.

        Returns:
            Prepared single-item features and the canonical source correspondence.

        Raises:
            UnsupportedError: ``model_capacity`` for a structure without protein chains, a non-protein polymer
                instance, or a non-standard protein residue.
        """
        del generator
        if not isinstance(structure, Structure):
            fail("value_invalid", RequestRef("structure", type(structure).__name__))
        variant = self.config.variant
        system = structure.system
        protein_instances = _protein_instances(system)
        chains = _canonical_chains(system, protein_instances, variant)
        full = token_layout(system, IMMUNEBUILDER_LAYOUT)
        component_instance = pointer_to_index(system.instance_component_ptr)
        full_instance = component_instance[full.token_component]
        layout = select_tokens(full, np.isin(full_instance, protein_instances))
        if not len(layout.token_component):
            fail("model_capacity", StructureRef(), item="no protein residues")
        _validate_protein_layout(system, layout, protein_instances)
        layout = _order_layout_by_chains(system, layout, chains)
        slots = slot_map(system, layout, IMMUNEBUILDER_LAYOUT)
        accepted = gate(structure, slots, IMMUNEBUILDER_GATING)
        token_instance = component_instance[layout.token_component]
        tokens, losses = model_tokens(system, layout)
        node_features, residue_types = _encoding_from_tokens(
            tokens,
            token_instance,
            chains,
            device=self.device,
            dtype=self.dtype,
        )
        conformers = np.zeros(len(system.component_symbol), dtype=np.uint8)
        return PreparedInput(
            ImmuneBuilderInput(  # type: ignore[call-arg]
                node_features=node_features,
                residue_types=residue_types,
                batch_size=[],
            ),
            PreparationContext(
                structure,
                slots,
                RegenerationScope.all(system),
                PreparationRecord(
                    Records.concat((component_records("encoding_loss", losses.component), accepted)),
                    conformers,
                ),
                spec=self.preparation_spec,
            ),
        )

    def prepare_target(
        self,
        target: Structure,
        *,
        prepared: PreparedInput[ImmuneBuilderInput],
    ) -> ImmuneBuilderStructureTarget:
        r"""
        Align atom14 structure supervision to a prepared ImmuneBuilder input.

        Args:
            target: Ground-truth structure aligned by canonical atom identity.
            prepared: Prepared input returned by [`prepare_input`][].

        Returns:
            An [`ImmuneBuilderStructureTarget`][] aligned to ``prepared``.
        """
        from ..targets import match_atoms

        self._validate_prepared(prepared)
        system = prepared.context.structure.system
        slots = prepared.context.slots
        layout = slots.layout
        num_residues = len(layout.token_component)
        atom_grid = slots.atom.reshape(num_residues, 14)
        valid_slot = atom_grid >= 0
        matched = np.full(atom_grid.shape, -1, dtype=np.int64)
        if valid_slot.any():
            matched[valid_slot] = match_atoms(system, atom_grid[valid_slot], target)
        has_match = matched >= 0
        safe_idx = np.maximum(matched, 0)
        atom14_mask = has_match & target.coordinate_mask[safe_idx]
        atom14_positions = np.zeros((num_residues, 14, 3), dtype=np.float64)
        atom14_positions[atom14_mask] = target.coordinates[safe_idx[atom14_mask]]

        tokens, _ = model_tokens(system, layout)
        residue_type_ids = residue_constants.AMINO_ACID_TYPE_BY_TOKEN[tokens].astype(np.int64)
        component_instance = pointer_to_index(system.instance_component_ptr)
        token_instance = component_instance[layout.token_component]
        unique_chains = {int(c): idx for idx, c in enumerate(dict.fromkeys(token_instance.tolist()))}
        chain_index = np.array([unique_chains[int(c)] for c in token_instance.tolist()], dtype=np.int64)
        residue_mask = np.ones(num_residues, dtype=bool)
        return ImmuneBuilderStructureTarget(  # type: ignore[call-arg]
            atom14_positions=torch.from_numpy(atom14_positions).to(device=self.device, dtype=self.dtype).unsqueeze(0),
            atom14_mask=torch.from_numpy(atom14_mask).to(device=self.device).unsqueeze(0),
            residue_type_ids=torch.from_numpy(residue_type_ids).to(device=self.device).unsqueeze(0),
            residue_mask=torch.from_numpy(residue_mask).to(device=self.device).unsqueeze(0),
            chain_index=torch.from_numpy(chain_index).to(device=self.device).unsqueeze(0),
            batch_size=[],
        )


class ABodyBuilder2Processor(ImmuneBuilderProcessor):
    r"""Input processor for ABodyBuilder2 antibody prediction."""

    _variant = "antibody"


class NanoBodyBuilder2Processor(ImmuneBuilderProcessor):
    r"""Input processor for NanoBodyBuilder2 nanobody prediction."""

    _variant = "nanobody"


class TCRBuilder2Processor(ImmuneBuilderProcessor):
    r"""Input processor for TCRBuilder2 prediction."""

    _variant = "tcr"


class TCRBuilder2PlusProcessor(ImmuneBuilderProcessor):
    r"""Input processor for TCRBuilder2+ prediction."""

    _variant = "tcr_plus"


def _protein_instances(system: MolecularSystem) -> np.ndarray:
    r"""Return polymer instance indices that are proteins."""
    arrays = system.arrays()
    entity = arrays["instance_entity"]
    polymer = known(arrays["entity_type_state"][entity]) & (arrays["entity_type"][entity] == EntityType.POLYMER)
    instances = np.flatnonzero(polymer)
    if not len(instances):
        fail("model_capacity", StructureRef(), item="no protein polymer")
    monomer = instance_monomer(system)
    protein = instances[monomer[instances] == int(_PROTEIN)]
    if len(protein) != len(instances):
        non_protein = instances[monomer[instances] != int(_PROTEIN)]
        fail(
            "model_capacity",
            *(StructureRef(instance=int(index)) for index in non_protein),
            item="non-protein polymer",
        )
    return instances


def _canonical_chains(
    system: MolecularSystem,
    protein_instances: np.ndarray,
    variant: str,
) -> list[tuple[str, int]]:
    r"""Assign canonical output-chain labels and system instance indices for ``variant``."""
    instance_names = system.text("instance", system.instance_symbol).tolist()
    if variant == "nanobody":
        if len(protein_instances) != 1:
            fail(
                "value_invalid",
                RequestRef("structure", f"{len(protein_instances)} protein chains"),
                expected=1,
                variant=variant,
            )
        return [("H", int(protein_instances[0]))]
    if variant not in ("antibody", "tcr", "tcr_plus"):
        fail("value_invalid", RequestRef("variant", variant))
    if len(protein_instances) != 2:
        fail(
            "value_invalid",
            RequestRef("structure", f"{len(protein_instances)} protein chains"),
            expected=2,
            variant=variant,
        )
    first_label, second_label = ("H", "L") if variant == "antibody" else ("B", "A")
    by_name = {instance_names[int(instance)]: int(instance) for instance in protein_instances.tolist()}
    light_key = second_label if second_label in by_name else ("K" if variant == "antibody" and "K" in by_name else None)
    if first_label in by_name and light_key is not None:
        first, second = by_name[first_label], by_name[light_key]
    else:
        first, second = int(protein_instances[0]), int(protein_instances[1])
    return [(first_label, first), (second_label, second)]


def _validate_protein_layout(
    system: MolecularSystem,
    layout: TokenLayout,
    protein_instances: np.ndarray,
) -> None:
    r"""Refuse non-standard protein residues and malformed selected residue tokens."""
    component_instance = pointer_to_index(system.instance_component_ptr)
    classes = token_classes(system)
    selected_components = np.flatnonzero(np.isin(component_instance, protein_instances))
    nonstandard = selected_components[
        (classes.encoding[selected_components] != Encoding.EXACT)
        | ~np.isin(classes.token[selected_components], _STANDARD_PROTEIN_CLASSES)
    ]
    if len(nonstandard):
        component = int(nonstandard[0])
        fail(
            "model_capacity",
            StructureRef(instance=int(component_instance[component]), component=component),
            item="non-standard protein residue",
        )
    token_instance = component_instance[layout.token_component]
    if (~layout.token_is_residue).any():
        token = int(np.flatnonzero(~layout.token_is_residue)[0])
        component = int(layout.token_component[token])
        fail(
            "model_capacity",
            StructureRef(instance=int(token_instance[token]), component=component),
            item="non-standard protein residue",
        )
    if not np.isin(layout.token_class, _STANDARD_PROTEIN_CLASSES).all():
        token = int(np.flatnonzero(~np.isin(layout.token_class, _STANDARD_PROTEIN_CLASSES))[0])
        component = int(layout.token_component[token])
        fail(
            "model_capacity",
            StructureRef(instance=int(token_instance[token]), component=component),
            item="non-standard protein residue",
        )
    for instance in protein_instances.tolist():
        if int(np.count_nonzero(token_instance == instance)) != int(np.count_nonzero(component_instance == instance)):
            fail(
                "model_capacity",
                StructureRef(instance=int(instance)),
                item="non-standard protein residue",
            )


def _order_layout_by_chains(
    system: MolecularSystem,
    layout: TokenLayout,
    chains: Sequence[tuple[str, int]],
) -> TokenLayout:
    r"""Order layout tokens by canonical output-chain order while preserving instance component order."""
    component_instance = pointer_to_index(system.instance_component_ptr)
    rank = np.zeros(len(system.instance_component_ptr) - 1, dtype=np.int64)
    for position, (_label, instance) in enumerate(chains):
        rank[instance] = position
    token_instance = component_instance[layout.token_component]
    order = np.argsort(rank[token_instance], kind="stable").astype(np.int64)
    if np.array_equal(order, np.arange(len(order))):
        return layout
    return _reorder_layout(layout, order)


def _reorder_layout(layout: TokenLayout, order: np.ndarray) -> TokenLayout:
    r"""Reorder token layout rows while keeping atom-to-token bindings aligned."""
    counts = np.diff(layout.token_atom_ptr)[order]
    pointer = np.concatenate(([0], np.cumsum(counts))).astype(np.int64)
    atoms = np.concatenate(
        [layout.token_atoms[layout.token_atom_ptr[t] : layout.token_atom_ptr[t + 1]] for t in order.tolist()]
        or [np.zeros(0, dtype=np.int64)]
    )
    new = np.empty(len(order), dtype=np.int64)
    new[order] = np.arange(len(order))
    atom_token = np.append(new, -1)[layout.atom_token]
    return TokenLayout(
        token_component=layout.token_component[order],
        token_centre_atom=layout.token_centre_atom[order],
        token_class=layout.token_class[order],
        token_is_residue=layout.token_is_residue[order],
        atom_token=atom_token.astype(np.int64),
        token_atom_ptr=pointer,
        token_atoms=atoms.astype(np.int64),
    )


def _encoding_from_tokens(
    tokens: np.ndarray,
    token_instance: np.ndarray,
    chains: Sequence[tuple[str, int]],
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[Tensor, Tensor]:
    r"""Build the canonical 74-channel encoding from layout token classes and chain membership."""
    token_ids = np.asarray(tokens, dtype=np.int64)
    chain_rank = {instance: position for position, (_label, instance) in enumerate(chains)}
    regions = np.array([min(chain_rank[int(instance)], 1) for instance in token_instance.tolist()], dtype=np.int64)
    token_one_hot = np.eye(len(TOKENS), dtype=np.float32)[token_ids]
    region_one_hot = np.eye(2, dtype=np.float32)[regions]
    encoding = np.concatenate((token_one_hot, region_one_hot), axis=-1)
    node_features = torch.as_tensor(encoding[None, :, :], dtype=dtype, device=device)
    residue_types = torch.as_tensor(token_ids[None, :], dtype=torch.long, device=device)
    return node_features, residue_types
