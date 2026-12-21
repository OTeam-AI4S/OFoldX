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

r"""Input preparation for RhoFold+."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Self, cast

import numpy as np
import torch
from torch import Tensor

from ...data.molecular import EntityType, MolecularSystem, MonomerType
from ...data.structure import Structure
from ...data.tokenization import (
    STANDARD_RNA_TOKEN_IDS,
    TOKEN_INDEX,
    Encoding,
    TokenLayout,
    select_tokens,
    token_classes,
)
from ...data.validation import pointer_to_index
from ...errors import RequestRef, StructureRef, fail
from ...msa import MSA, MsaCollection, msa_rows, pair_msas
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
from ..processing import project_model_features
from .config import RhoFoldProcessorConfig
from .model import RhoFoldInput, RhoFoldModel, RhoFoldStructureTarget

_RNA = MonomerType.RNA
_RHO_RNA_FRAME = ("C1'", "C3'", "C4'")

RHO_FOLD_LAYOUT = LayoutTable(
    family="rhofold",
    monomer_types={_RNA: 0},
    residue_slots=None,
    monomer_slots=None,
    hydrogens="exclude",
    per_atom_components="nonstandard",
    exclude_designated_leaving=False,
    centre_atom={_RNA: "C1'"},
    frame_atoms={_RNA: _RHO_RNA_FRAME},
    representative={TOKEN_INDEX["RNA_A"]: "C4", TOKEN_INDEX["RNA_G"]: "C4"},
    representative_default={_RNA: "C2"},
    exclude_water=True,
)
RHO_FOLD_GATING = GatingPolicy(
    required_states=frozenset({"atomic_number"}),
    allow_unresolved_protonation=True,
    allow_unresolved_attachments=True,
)

_STANDARD_RNA_CLASSES = np.array(STANDARD_RNA_TOKEN_IDS, dtype=np.int64)


class RhoFoldProcessor(Processor):
    r"""
    Prepare one RNA chain for RhoFold+.

    Args:
        config: Input-processing configuration. Defaults to a new instance of ``config_class``.
        device: Device of the prepared tensors. ``None`` selects CPU.
        dtype: Floating-point dtype of the prepared tensors. ``None`` selects ``torch.float32``.
        seed: Optional override for the reference-conformer seed.

    Notes:
        Retains the supplied configuration instance when ``seed`` is ``None``.
        Copies a supplied configuration before applying an explicit seed.

        Only one RNA polymer chain of standard A, C, G, and U residues is prepared. Non-RNA polymer
        instances and multiple RNA chains are refused; non-polymer components other than water are
        excluded from the RNA token axis. Modified or otherwise non-standard RNA residues are refused
        rather than tokenized per atom. Both the MSA ``msa_tokens`` and the RNA-FM ``rna_fm_tokens``
        features carry canonical class IDs from ``ofoldx.data.tokenization.TOKENS``.
    """

    config_class = RhoFoldProcessorConfig
    config: RhoFoldProcessorConfig

    def __init__(
        self,
        config: RhoFoldProcessorConfig | None = None,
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
            model: Model whose configuration determines the MSA depth.
            device: Device of the prepared tensors. ``None`` selects CPU.
            dtype: Floating-point dtype of the prepared tensors. ``None`` selects ``torch.float32``.

        Returns:
            A processor with the matching input feature layout.
        """
        model_config = cast(RhoFoldModel, model).config
        config = cls.config_class(max_msa_depth=model_config.msa_depth)
        return cls(config, device=device, dtype=dtype)

    def validate_model_input_layout(self, model: Model) -> None:
        r"""Require the processor and model to agree on the MSA depth."""
        model_depth = cast(RhoFoldModel, model).config.msa_depth
        if self.config.max_msa_depth != model_depth:
            fail(
                "value_invalid",
                RequestRef("max_msa_depth", str(self.config.max_msa_depth)),
                model=model_depth,
            )

    def prepare_input(
        self,
        structure: Structure,
        *,
        msa: Mapping[str, MSA] | MsaCollection | None = None,
        generator: np.random.Generator | None = None,
    ) -> PreparedInput[RhoFoldInput]:
        r"""
        Prepare model features for one RNA structure.

        Args:
            structure: The target; components without an RNA residue token (ligands, water, caps)
                are not inputs and lose their coordinates on decode.
            msa: Optional RNA MSA pools by instance (paired with ``pair_msas``), an exact row plan,
                or ``None``. Ignored when ``config.single_sequence`` is true.
            generator: Optional NumPy generator used to draw the seed for embedding missing
                reference conformers. The generator advances once only when the target has missing
                reference conformers to embed. ``None`` uses the configured ``seed``; seeds are
                bounded to ``2**31 - 1`` for RDKit.

        Returns:
            The prepared single-item input and its target correspondence. Batch several
            preparations with :func:`ofoldx.models.training.collate`, which uses the declared
            ragged axes of [`RhoFoldInput`][ofoldx.models.rhofold.RhoFoldInput] to build dense or
            batch-first ``NestedTensor`` fields.

        Raises:
            UnsupportedError: ``model_capacity`` for a structure without exactly one RNA polymer
                chain, for a non-RNA polymer instance, or for a non-standard RNA residue.
            InvalidRequestError: ``msa_plan_too_deep`` for an exact plan deeper than
                ``config.max_msa_depth``, or ``request_invalid_generator`` for a non-NumPy
                generator.
        """
        if generator is not None and not isinstance(generator, np.random.Generator):
            fail(
                "request_invalid_generator",
                RequestRef("generator", type(generator).__name__),
                expected="NumPy generator",
            )
        system = structure.system
        instance = _single_rna_instance(system)
        full = token_layout(system, RHO_FOLD_LAYOUT)
        token_instance = pointer_to_index(system.instance_component_ptr)[full.token_component]
        layout = select_tokens(full, token_instance == instance)
        if not len(layout.token_component):
            fail("model_capacity", StructureRef(instance=instance), item="no RNA residues")
        _require_standard_rna(system, layout, instance)
        slots = slot_map(system, layout, RHO_FOLD_LAYOUT)
        accepted = gate(structure, slots, RHO_FOLD_GATING)
        canonical, losses = model_tokens(system, layout)
        plan = _msa_plan(
            msa,
            system,
            layout,
            max_msa_depth=self.config.max_msa_depth,
            single_sequence=self.config.single_sequence,
        )
        canonical_tokens = canonical[None, :] if plan is None else msa_rows(plan, system, layout).token
        if canonical_tokens.shape[0] > self.config.max_msa_depth:
            fail(
                "msa_plan_too_deep",
                RequestRef("msa", str(canonical_tokens.shape[0])),
                limit=self.config.max_msa_depth,
            )
        msa_tokens = canonical_tokens.astype(np.int64)
        rna_fm_tokens = canonical.astype(np.int64)
        msa_tensor = torch.from_numpy(msa_tokens)
        rna_fm_tensor = torch.from_numpy(rna_fm_tokens)
        values = {
            "msa_tokens": msa_tensor,
            "rna_fm_tokens": rna_fm_tensor,
            "msa_mask": torch.ones_like(msa_tensor, dtype=torch.bool),
            "token_mask": torch.ones_like(rna_fm_tensor, dtype=torch.bool),
        }
        placed = _placed(values, device=self.device, dtype=self.dtype)
        features = RhoFoldInput(**placed, batch_size=[])  # type: ignore[call-arg]
        conformers = np.zeros(len(system.component_symbol), dtype=np.uint8)
        context = PreparationContext(
            structure,
            slots,
            RegenerationScope.all(system),
            PreparationRecord(
                Records.concat((component_records("encoding_loss", losses.component), accepted)),
                conformers,
            ),
            spec=self.preparation_spec,
        )
        return PreparedInput(features, context)

    def prepare_target(
        self,
        target: Structure,
        *,
        prepared: PreparedInput[RhoFoldInput],
    ) -> RhoFoldStructureTarget:
        r"""
        Align RNA all-atom, backbone-frame, and distogram supervision to a prepared input.

        Args:
            target: Ground-truth RNA structure aligned by canonical atom identity.
            prepared: Prepared input returned by [`prepare_input`][].

        Returns:
            A [`RhoFoldStructureTarget`][] aligned to ``prepared``.
        """
        from ...chemistry.profile import get_rna_reference_chemistry
        from ..targets import match_atoms

        self._validate_prepared(prepared)
        system = prepared.context.structure.system
        slots = prepared.context.slots
        layout = slots.layout
        num_residues = len(layout.token_component)
        reference = get_rna_reference_chemistry()
        num_atom_slots = max(23, max(len(reference.residue(r).atom_names) for r in reference.residue_names))

        ref_names = system.reference_atom_names()
        matched = np.full(len(slots.atom), -1, dtype=np.int64)
        if len(slots.atom):
            matched = match_atoms(system, slots.atom, target)
        token_of_slot = slots.token
        slot_atom_names = ref_names[slots.atom]
        token_classes_arr = layout.token_class.astype(np.int64)

        atom_positions = np.zeros((num_residues, num_atom_slots, 3), dtype=np.float64)
        atom_mask = np.zeros((num_residues, num_atom_slots), dtype=bool)
        p_positions = np.zeros((num_residues, 3), dtype=np.float64)
        p_mask = np.zeros(num_residues, dtype=bool)
        c4_positions = np.zeros((num_residues, 3), dtype=np.float64)
        c4_mask = np.zeros(num_residues, dtype=bool)
        n_positions = np.zeros((num_residues, 3), dtype=np.float64)
        n_mask = np.zeros(num_residues, dtype=bool)

        base_by_token = {TOKEN_INDEX[f"RNA_{r}"]: r for r in reference.residue_names}
        name_to_slot = {
            r: {name: idx for idx, name in enumerate(reference.residue(r).atom_names)} for r in reference.residue_names
        }
        for s_idx, t_idx in enumerate(matched.tolist()):
            if t_idx < 0 or not bool(target.coordinate_mask[t_idx]):
                continue
            r_idx = int(token_of_slot[s_idx])
            if r_idx < 0 or r_idx >= num_residues:
                continue
            base = base_by_token.get(int(token_classes_arr[r_idx]))
            if base is None:
                continue
            name = str(slot_atom_names[s_idx])
            coord = target.coordinates[t_idx]
            slot_pos = name_to_slot[base].get(name)
            if slot_pos is not None:
                atom_positions[r_idx, slot_pos] = coord
                atom_mask[r_idx, slot_pos] = True
            if name == "P":
                p_positions[r_idx] = coord
                p_mask[r_idx] = True
            if name == "C4":
                c4_positions[r_idx] = coord
                c4_mask[r_idx] = True
            if (base in ("A", "G") and name == "N9") or (base in ("C", "U") and name == "N1"):
                n_positions[r_idx] = coord
                n_mask[r_idx] = True

        residue_mask = np.ones(num_residues, dtype=bool)
        return RhoFoldStructureTarget(  # type: ignore[call-arg]
            atom_positions=torch.from_numpy(atom_positions).to(device=self.device, dtype=self.dtype).unsqueeze(0),
            atom_mask=torch.from_numpy(atom_mask).to(device=self.device).unsqueeze(0),
            residue_type_ids=torch.from_numpy(token_classes_arr).to(device=self.device).unsqueeze(0),
            residue_mask=torch.from_numpy(residue_mask).to(device=self.device).unsqueeze(0),
            p_positions=torch.from_numpy(p_positions).to(device=self.device, dtype=self.dtype).unsqueeze(0),
            p_mask=torch.from_numpy(p_mask).to(device=self.device).unsqueeze(0),
            c4_positions=torch.from_numpy(c4_positions).to(device=self.device, dtype=self.dtype).unsqueeze(0),
            c4_mask=torch.from_numpy(c4_mask).to(device=self.device).unsqueeze(0),
            n_positions=torch.from_numpy(n_positions).to(device=self.device, dtype=self.dtype).unsqueeze(0),
            n_mask=torch.from_numpy(n_mask).to(device=self.device).unsqueeze(0),
            batch_size=[],
        )

    @property
    def seed(self) -> int:
        r"""Seed used to embed missing reference conformers."""
        return self.config.seed

    @seed.setter
    def seed(self, seed: int) -> None:
        self.config.seed = seed
        self.config.validate()


def _single_rna_instance(system: MolecularSystem) -> int:
    r"""Require exactly one RNA polymer instance and no other polymer instance."""
    s = system.arrays()
    entity = s["instance_entity"]
    polymer = known(s["entity_type_state"][entity]) & (s["entity_type"][entity] == EntityType.POLYMER)
    instances = np.flatnonzero(polymer)
    if not len(instances):
        fail("model_capacity", StructureRef(), item="no RNA polymer")
    monomer = instance_monomer(system)
    non_rna = instances[monomer[instances] != int(_RNA)]
    if len(non_rna):
        fail(
            "model_capacity",
            *(StructureRef(instance=int(i)) for i in non_rna),
            item="non-RNA polymer",
        )
    if len(instances) != 1:
        fail(
            "model_capacity",
            *(StructureRef(instance=int(i)) for i in instances),
            instances=len(instances),
        )
    return int(instances[0])


def _require_standard_rna(system: MolecularSystem, layout: TokenLayout, instance: int) -> None:
    r"""Refuse components RhoFold+ cannot represent as standard A/C/G/U residue tokens."""
    classes = token_classes(system)
    components = np.unique(layout.token_component)
    nonstandard = components[
        (classes.encoding[components] != Encoding.EXACT) | ~np.isin(classes.token[components], _STANDARD_RNA_CLASSES)
    ]
    if len(nonstandard):
        fail(
            "model_capacity",
            StructureRef(instance=instance, component=int(nonstandard[0])),
            item="non-standard RNA residue",
        )
    if (~layout.token_is_residue).any():
        token = int(np.flatnonzero(~layout.token_is_residue)[0])
        fail(
            "model_capacity",
            StructureRef(instance=instance, component=int(layout.token_component[token])),
            item="non-standard RNA residue",
        )
    if not np.isin(layout.token_class, _STANDARD_RNA_CLASSES).all():
        token = int(np.flatnonzero(~np.isin(layout.token_class, _STANDARD_RNA_CLASSES))[0])
        fail(
            "model_capacity",
            StructureRef(instance=instance, component=int(layout.token_component[token])),
            item="non-standard RNA residue",
        )


def _msa_plan(
    msa: Mapping[str, MSA] | MsaCollection | None,
    system: MolecularSystem,
    layout: TokenLayout,
    *,
    max_msa_depth: int,
    single_sequence: bool,
) -> MsaCollection | None:
    r"""Pair supplied pools or validate an exact plan; query-only mode ignores supplied evidence."""
    if single_sequence or msa is None:
        return None
    if isinstance(msa, MsaCollection):
        depth = msa.row_pairing.shape[0]
        if depth > max_msa_depth:
            fail("msa_plan_too_deep", RequestRef("msa", str(depth)), limit=max_msa_depth)
        return msa
    plan = pair_msas(msa, system, layout, max_rows=max_msa_depth)
    if plan is not None and plan.row_pairing.shape[0] > max_msa_depth:
        fail(
            "msa_plan_too_deep",
            RequestRef("msa", str(plan.row_pairing.shape[0])),
            limit=max_msa_depth,
        )
    return plan


def _placed(
    values: Mapping[str, Tensor],
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, Tensor]:
    r"""Place prepared tensors on ``device`` with a leading batch axis, projecting floating features."""
    placed: dict[str, Tensor] = {}
    for name, value in values.items():
        if value.is_floating_point():
            value = project_model_features(
                value,
                torch.ones_like(value, dtype=torch.bool),
                dtype=dtype,
                feature=f"RhoFold prepared {name}",
            )
        placed[name] = value.to(device=device).unsqueeze(0)
    return placed
