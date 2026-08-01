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

r"""Input preparation for AlphaFold 2."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import fields
from typing import Any, Self, cast

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from torch import Tensor

from ...data import residue_constants
from ...data.crop import Cropper
from ...data.molecular import BondKind, EntityType, MolecularSystem, MonomerType
from ...data.structure import Structure
from ...data.tokenization import TOKEN_INDEX, TOKENS, TokenLayout, select_tokens
from ...data.validation import pointer_to_index
from ...errors import RequestRef, StructureRef, fail
from ...functions.geometry import atom37_to_torsion_angles, smoothed_vector_norm
from ...msa import MSA, MsaCollection, msa_rows, pair_msas
from ...provenance import Records, known
from ...templates import Template, resolve_template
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
from .config import AlphaFold2MultimerProcessorConfig, AlphaFold2ProcessorConfig
from .model import (
    AlphaFold2InitialGuessInput,
    AlphaFold2InitialGuessModel,
    AlphaFold2Input,
    AlphaFold2Model,
    AlphaFold2MultimerInput,
    AlphaFold2MultimerModel,
    AlphaFold2StructureTarget,
)

_PROTEIN = MonomerType.PROTEIN
_ATOMS = residue_constants.NUM_ATOM_TYPES
_GAP = TOKEN_INDEX["-"]
_SD = residue_constants.atom_order["SD"]
# HHblits reads B as D, Z as E, U as C, and J or O as X.
_HHBLITS_CLASSES = np.arange(len(TOKENS), dtype=np.int64)
_HHBLITS_CLASSES[[TOKEN_INDEX[letter] for letter in "BZUJO"]] = [TOKEN_INDEX[letter] for letter in "DECXX"]

ALPHAFOLD2_LAYOUT = LayoutTable(
    family="alphafold2",
    monomer_types={_PROTEIN: 0},
    residue_slots=None,
    monomer_slots={_PROTEIN: tuple(residue_constants.atom_types)},
    hydrogens="exclude",
    per_atom_components="none",
    exclude_designated_leaving=False,
    centre_atom={_PROTEIN: "CA"},
    frame_atoms={},
    representative={},
    representative_default={},
)
#: Incomplete topology still permits residue and coordinate features. Missing peptide links
#: invalidate the corresponding initial-guess backbone torsions.
ALPHAFOLD2_GATING = GatingPolicy(
    refuse_undetermined_in_slots=False,
    refuse_unknown_kind_in_slots=False,
    refuse_incomplete_topology_in_slots=False,
    refuse_valence_excess=False,
)


class AlphaFold2Processor(Processor):
    r"""
    Prepare one protein chain for AlphaFold 2.

    Args:
        config: Input-processing configuration. Defaults to a new configuration of ``config_class``.
        device: Device of the prepared tensors.
        dtype: Floating-point dtype of the prepared tensors.
    """

    config_class = AlphaFold2ProcessorConfig
    config: AlphaFold2ProcessorConfig

    def __init__(
        self,
        config: AlphaFold2ProcessorConfig | None = None,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        self.config = self.config_class() if config is None else config
        super().__init__(device=device, dtype=dtype)

    @classmethod
    def from_model(
        cls,
        model: AlphaFold2Model,
        *,
        config: AlphaFold2ProcessorConfig | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> Self:
        r"""
        Construct a processor with input features matching the model.

        Args:
            model: Model whose configuration determines the input feature layout.
            config: Optional input-processing configuration.
            device: Device of the prepared tensors. ``None`` selects CPU.
            dtype: Floating-point dtype of the prepared tensors. ``None`` selects ``torch.float32``.

        Returns:
            A processor validated against ``model``.
        """
        processor = cls(config, device=device, dtype=dtype)
        processor.validate_model_input_layout(model)
        return processor

    def validate_model_input_layout(self, model: Model) -> None:
        r"""Require the processor and model to agree on the input feature layout."""
        actual = cast(AlphaFold2Model, model).config.input_embeddings.token_feature_size
        expected = len(TOKENS) + 1
        if actual != expected:
            fail("value_invalid", RequestRef("input_embeddings.token_feature_size", str(actual)), processor=expected)

    def prepare_input(
        self,
        structure: Structure,
        *,
        msa: Mapping[str, MSA] | MsaCollection | None = None,
        templates: Sequence[Template] = (),
        cropper: Cropper | None = None,
        generator: np.random.Generator | None = None,
    ) -> PreparedInput[AlphaFold2Input]:
        r"""
        Prepare one structure whose residues form one protein chain: layout, optional training crop, slots (the atom37
        names of each residue), gating, the MSA pool and the template features. The scope is every atom in a new frame.

        Args:
            structure: The target; components without a protein residue token (ligands, water, caps) are not inputs
                and lose their coordinates on decode.
            msa: Optional MSA pools by instance or an exact plan. Pools are paired after any cropping.
                An exact plan requires ``cropper=None``.
            templates: Templates with explicit target alignments.
            cropper: Optional training crop over the residue tokens; needs ``generator``.
            generator: The numpy generator of the crop.

        Returns:
            The prepared monomer input and its target correspondence.
        """
        _too_many_templates(templates, self.config.max_templates)
        system = structure.system
        full = _residue_layout(system)
        instances = np.unique(_token_instance(system, full))
        if len(instances) != 1:
            fail("model_capacity", *(StructureRef(instance=int(i)) for i in instances), instances=len(instances))
        keep = _crop(structure, full, cropper, generator=generator)
        layout = select_tokens(full, keep)
        slots = slot_map(system, layout, ALPHAFOLD2_LAYOUT)
        accepted = gate(structure, slots, ALPHAFOLD2_GATING)
        msa_tokens, deletions = _msa_tokens(msa, system, layout, cropped=cropper is not None, max_msa_depth=None)
        templated = _monomer_templates(templates, system, full, keep, dtype=self.dtype)
        features = _monomer_input(layout, _residue_index(system, layout), msa_tokens, deletions, templated, self)
        return PreparedInput(
            features,
            PreparationContext(
                structure,
                slots,
                RegenerationScope.all(system),
                _record(system, layout, accepted),
                spec=self.preparation_spec,
            ),
        )

    def prepare_target(
        self,
        target: Structure,
        *,
        prepared: PreparedInput[AlphaFold2Input],
    ) -> AlphaFold2StructureTarget:
        r"""
        Align atom14/atom37 structure supervision to a prepared monomer input.

        Args:
            target: Ground-truth structure aligned by canonical atom identity.
            prepared: Prepared input returned by [`prepare_input`][].

        Returns:
            An [`AlphaFold2StructureTarget`][] aligned to ``prepared``.
        """
        self._validate_prepared(prepared)
        return _prepare_alphafold2_target(target, prepared=prepared, device=self.device, dtype=self.dtype)


class AlphaFold2InitialGuessProcessor(Processor):
    r"""
    Prepare an in-memory target--binder structure for AF2 initial-guess evaluation.

    The released path uses the pTM monomer graph over every protein chain, query-only MSA features, the input atom37
    coordinates as the first recycled ``prev_pos`` state, and one all-GAP backbone/CB template whose target--binder
    pair features are masked by the Model. Residue indices keep every chain break (target chains in system order,
    then the binder, 50 apart), while the asymmetric-unit index groups all target chains apart from the binder.
    Pre-omega and phi require a retained, peptide-linked predecessor. The initial guess does not initialise
    Structure Module frames.

    Args:
        device: Device for produced tensors.
        dtype: Floating-point dtype for produced tensors.
    """

    def __init__(
        self,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__(device=device, dtype=dtype)

    @classmethod
    def from_model(
        cls,
        model: AlphaFold2InitialGuessModel,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> Self:
        r"""
        Construct an initial-guess processor matching the model.

        Args:
            model: Initial-guess model whose configuration determines the input feature layout.
            device: Device of the prepared tensors. ``None`` selects CPU.
            dtype: Floating-point dtype of the prepared tensors. ``None`` selects ``torch.float32``.

        Returns:
            A processor validated against ``model``.
        """
        processor = cls(device=device, dtype=dtype)
        processor.validate_model_input_layout(model)
        return processor

    def validate_model_input_layout(self, model: Model) -> None:
        r"""Require the processor and model to agree on the input feature layout."""
        actual = cast(AlphaFold2InitialGuessModel, model).config.input_embeddings.token_feature_size
        expected = len(TOKENS) + 1
        if actual != expected:
            fail("value_invalid", RequestRef("input_embeddings.token_feature_size", str(actual)), processor=expected)

    def prepare_input(
        self,
        structure: Structure,
        *,
        binder_instance_id: str,
        cropper: Cropper | None = None,
        generator: np.random.Generator | None = None,
    ) -> PreparedInput[AlphaFold2InitialGuessInput]:
        r"""
        Prepare the released target--binder pTM evaluation input.

        Args:
            structure: In-memory structure holding the target chains and the designed binder.
            binder_instance_id: The protein instance treated as the binder.
            cropper: Optional training crop; one target and one binder residue, drawn from ``generator``, are kept.
            generator: The numpy generator of the crop and its role anchors.

        Returns:
            The prepared initial-guess input and its target correspondence.
        """
        system = structure.system
        full = _residue_layout(system)
        instance = _token_instance(system, full)
        binder = int(system.instance_index([binder_instance_id])[0])
        role = instance == binder
        if not role.any() or role.all():  # a binder residue and a target residue are needed
            fail("request_invalid_positions", RequestRef("binder_instance_id", binder_instance_id))
        required = None
        if cropper is not None and generator is not None:
            required = np.zeros(len(role), dtype=bool)
            for candidates in (np.flatnonzero(~role), np.flatnonzero(role)):
                required[generator.choice(candidates)] = True
        keep = _crop(structure, full, cropper, required=required, generator=generator)
        layout = select_tokens(full, keep)
        slots = slot_map(system, layout, ALPHAFOLD2_LAYOUT)
        accepted = gate(structure, slots, ALPHAFOLD2_GATING)
        msa_tokens, deletions = _msa_tokens(None, system, layout, cropped=False, max_msa_depth=None)
        templated = _monomer_templates((), system, full, keep, dtype=self.dtype)
        residue_index = _chain_break_index(system, full, role)[keep]
        base = _monomer_input(layout, residue_index, msa_tokens, deletions, templated, self)
        positions, present = _initial_positions(structure, slots)
        template_present = present.clone()
        template_present[:, 5:] = False  # the backbone and CB template (N, CA, C, CB, O)
        template_positions = (positions * template_present[..., None]).unsqueeze(0)
        count = len(layout.token_component)
        template_residue_type_ids = torch.full((1, count), _GAP, dtype=torch.long)
        torsion, alternative, torsion_mask = _template_torsions(
            template_residue_type_ids,
            template_positions,
            template_present.unsqueeze(0),
            _peptide_links(system, slots, residue_index),
        )
        values = {field.name: getattr(base, field.name) for field in fields(base)}  # type: ignore[arg-type]
        values.update(
            template_mask=torch.ones(1, 1, dtype=self.dtype, device=self.device),
            template_residue_type_ids=template_residue_type_ids.to(self.device)[None],
            template_all_atom_positions=template_positions.to(self.device, self.dtype)[None],
            template_all_atom_mask=template_present.to(self.device, self.dtype)[None, None],
            template_torsion_angles_sin_cos=torsion.to(self.device, self.dtype)[None],
            template_alternative_torsion_angles_sin_cos=alternative.to(self.device, self.dtype)[None],
            template_torsion_angles_mask=torsion_mask.to(self.device, self.dtype)[None],
            initial_recycling_positions=positions.to(self.device, self.dtype)[None],
            chain_index=torch.from_numpy(role[keep].astype(np.int64)).to(self.device)[None],
            binder_mask=torch.from_numpy(role[keep]).to(self.device)[None],
        )
        features = AlphaFold2InitialGuessInput(**values, batch_size=[])  # type: ignore[call-arg]
        return PreparedInput(
            features,
            PreparationContext(
                structure,
                slots,
                RegenerationScope.all(system),
                _record(system, layout, accepted),
                spec=self.preparation_spec,
            ),
        )

    def prepare_target(
        self,
        target: Structure,
        *,
        prepared: PreparedInput[AlphaFold2InitialGuessInput],
    ) -> AlphaFold2StructureTarget:
        r"""
        Align atom14/atom37 structure supervision to a prepared initial-guess input.

        Args:
            target: Ground-truth structure aligned by canonical atom identity.
            prepared: Prepared input returned by [`prepare_input`][].

        Returns:
            An [`AlphaFold2StructureTarget`][] aligned to ``prepared``.
        """
        self._validate_prepared(prepared)
        return _prepare_alphafold2_target(target, prepared=prepared, device=self.device, dtype=self.dtype)


class AlphaFold2MultimerProcessor(Processor):
    r"""
    Prepare a protein assembly for AlphaFold-Multimer.

    Args:
        config: Input-processing configuration. Defaults to a new configuration of ``config_class``.
        device: Device of the prepared tensors.
        dtype: Floating-point dtype of the prepared tensors.
    """

    config_class = AlphaFold2MultimerProcessorConfig
    config: AlphaFold2MultimerProcessorConfig

    def __init__(
        self,
        config: AlphaFold2MultimerProcessorConfig | None = None,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        self.config = self.config_class() if config is None else config
        super().__init__(device=device, dtype=dtype)

    @classmethod
    def from_model(
        cls,
        model: AlphaFold2MultimerModel,
        *,
        config: AlphaFold2MultimerProcessorConfig | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> Self:
        r"""
        Construct a multimer processor matching the model.

        Args:
            model: Multimer model whose configuration determines the input feature layout.
            config: Optional input-processing configuration.
            device: Device of the prepared tensors. ``None`` selects CPU.
            dtype: Floating-point dtype of the prepared tensors. ``None`` selects ``torch.float32``.

        Returns:
            A processor validated against ``model``.
        """
        processor = cls(config, device=device, dtype=dtype)
        processor.validate_model_input_layout(model)
        return processor

    def validate_model_input_layout(self, model: Model) -> None:
        r"""Require the processor and model to agree on the input feature layout."""
        actual = cast(AlphaFold2MultimerModel, model).config.input_embeddings.token_feature_size
        expected = len(TOKENS)
        if actual != expected:
            fail("value_invalid", RequestRef("input_embeddings.token_feature_size", str(actual)), processor=expected)

    def prepare_input(
        self,
        structure: Structure,
        *,
        msa: Mapping[str, MSA] | MsaCollection | None = None,
        templates: Sequence[Template] = (),
        cropper: Cropper | None = None,
        generator: np.random.Generator | None = None,
    ) -> PreparedInput[AlphaFold2MultimerInput]:
        r"""
        Prepare one structure: every protein chain's residues on one axis, optional training crop, slots, gating, the
        paired MSA pool and the template features. The scope is every atom in a new frame.

        Args:
            structure: The target; components without a protein residue token are not inputs.
            msa: Optional MSA pools by instance or an exact plan. Pools are paired after any cropping.
                An exact plan requires ``cropper=None``.
            templates: Templates with explicit target alignments.
            cropper: Optional training crop over the residue tokens; needs ``generator``.
            generator: The numpy generator of the crop.

        Returns:
            The prepared multimer input and its target correspondence.
        """
        _too_many_templates(templates, self.config.max_templates)
        system = structure.system
        full = _residue_layout(system)
        layout = select_tokens(full, _crop(structure, full, cropper, generator=generator))
        slots = slot_map(system, layout, ALPHAFOLD2_LAYOUT)
        accepted = gate(structure, slots, ALPHAFOLD2_GATING)
        msa_tokens, deletions = _msa_tokens(
            msa, system, layout, cropped=cropper is not None, max_msa_depth=self.config.max_msa_depth
        )
        types, positions, present, _ = _template_atoms(templates, system, layout)
        if not len(templates):
            count = len(layout.token_component)
            types = np.full((1, count), _GAP, dtype=np.int64)
            positions, present = np.zeros((1, count, _ATOMS, 3)), np.zeros((1, count, _ATOMS), dtype=bool)
        instance = _token_instance(system, layout)
        chains = list(dict.fromkeys(instance.tolist()))
        entity = system.instance_entity.astype(np.int64)
        entities = list(dict.fromkeys(entity[chains].tolist()))
        copy = {chain: int((entity[chains[: k + 1]] == entity[chain]).sum()) for k, chain in enumerate(chains)}
        classes = torch.from_numpy(_target_classes(layout.token_class))
        tokens = torch.from_numpy(msa_tokens)
        profile_dtype = self.dtype
        floating = {
            "token_features": F.one_hot(classes, len(TOKENS)).to(dtype=self.dtype),
            "residue_mask": torch.ones(len(classes), dtype=self.dtype),
            "msa_deletion_counts": torch.from_numpy(deletions),
            "msa_profile": F.one_hot(tokens, len(TOKENS)).mean(dim=0, dtype=profile_dtype),
            "template_mask": torch.full((len(types),), float(len(templates) > 0), dtype=self.dtype),
            "template_all_atom_positions": torch.from_numpy(positions),
            "template_all_atom_mask": torch.from_numpy(present).to(dtype=self.dtype),
        }
        integral = {
            "residue_type_ids": torch.from_numpy(residue_constants.AMINO_ACID_TYPE_BY_TOKEN[classes.numpy()]),
            "residue_index": torch.from_numpy(_residue_index(system, layout)),
            "chain_index": torch.tensor([chains.index(i) + 1 for i in instance.tolist()], dtype=torch.long),
            "entity_index": torch.tensor([entities.index(entity[i]) + 1 for i in instance.tolist()], dtype=torch.long),
            "symmetry_index": torch.tensor([copy[i] for i in instance.tolist()], dtype=torch.long),
            "msa_tokens": tokens,
            "template_residue_type_ids": torch.from_numpy(types),
        }
        features = AlphaFold2MultimerInput(  # type: ignore[call-arg]
            **{name: value.to(device=self.device, dtype=self.dtype).unsqueeze(0) for name, value in floating.items()},
            **{name: value.to(device=self.device).unsqueeze(0) for name, value in integral.items()},
            batch_size=[],
        )
        return PreparedInput(
            features,
            PreparationContext(
                structure,
                slots,
                RegenerationScope.all(system),
                _record(system, layout, accepted),
                spec=self.preparation_spec,
            ),
        )

    def prepare_target(
        self,
        target: Structure,
        *,
        prepared: PreparedInput[AlphaFold2MultimerInput],
    ) -> AlphaFold2StructureTarget:
        r"""
        Align atom14/atom37 structure supervision to a prepared multimer input.

        Args:
            target: Ground-truth structure aligned by canonical atom identity.
            prepared: Prepared input returned by [`prepare_input`][].

        Returns:
            An [`AlphaFold2StructureTarget`][] aligned to ``prepared``.
        """
        self._validate_prepared(prepared)
        return _prepare_alphafold2_target(target, prepared=prepared, device=self.device, dtype=self.dtype)


def _target_classes(token_classes: NDArray[np.uint8]) -> NDArray[np.int64]:
    r"""Map target residue classes to standard amino acids or canonical ``X``."""
    standard = np.isin(token_classes, residue_constants.AMINO_ACID_TOKEN_IDS)
    return np.where(standard, token_classes.astype(np.int64), TOKEN_INDEX["X"])


def _residue_layout(system: MolecularSystem) -> TokenLayout:
    r"""Build one token per polymer protein component holding a CA atom with atom37 slots."""
    s = system.arrays()
    component = pointer_to_index(s["component_atom_ptr"])
    holds = np.zeros(len(s["component_symbol"]), dtype=bool)
    holds[component[system.reference_atom_names() == "CA"]] = True
    entity = s["instance_entity"][pointer_to_index(s["instance_component_ptr"])]
    nonpolymer = known(s["entity_type_state"][entity]) & (s["entity_type"][entity] != EntityType.POLYMER)
    holds &= ~nonpolymer
    return token_layout(system, ALPHAFOLD2_LAYOUT, atom_mask=holds[component])


def _crop(
    structure: Structure,
    layout: TokenLayout,
    cropper: Cropper | None,
    required: NDArray[np.bool_] | None = None,
    *,
    generator: np.random.Generator | None,
) -> NDArray[np.bool_]:
    r"""Select tokens retained by an optional training cropper."""
    if cropper is None:
        return np.ones(len(layout.token_component), dtype=bool)
    if generator is None:
        fail("request_invalid_generator", RequestRef("generator", "None"))
    return cropper(structure, layout, required=required, generator=generator)


def _token_instance(system: MolecularSystem, layout: TokenLayout) -> NDArray[np.int64]:
    r"""Return the instance index of each token in the layout."""
    return pointer_to_index(system.instance_component_ptr)[layout.token_component]


def _residue_index(system: MolecularSystem, layout: TokenLayout) -> NDArray[np.int64]:
    r"""Compute each token's component offset within its molecular instance."""
    return layout.token_component - system.instance_component_ptr[_token_instance(system, layout)]


def _msa_tokens(
    msa: Mapping[str, MSA] | MsaCollection | None,
    system: MolecularSystem,
    layout: TokenLayout,
    *,
    cropped: bool,
    max_msa_depth: int | None,
) -> tuple[NDArray[np.int64], NDArray[np.uint32]]:
    r"""Resolve HHblits-mapped MSA token IDs and deletion counts on the token axis."""
    rows = None
    if isinstance(msa, MsaCollection):
        if cropped:
            fail("msa_plan_with_crop", RequestRef("msa", "MsaCollection"))
        if max_msa_depth is not None and msa.row_pairing.shape[0] > max_msa_depth:
            fail("msa_plan_too_deep", RequestRef("msa", str(msa.row_pairing.shape[0])), limit=max_msa_depth)
        rows = msa_rows(msa, system, layout)
    elif msa is not None:
        plan = pair_msas(msa, system, layout, max_rows=max_msa_depth)
        rows = None if plan is None else msa_rows(plan, system, layout)
    if rows is None:
        return _HHBLITS_CLASSES[layout.token_class[None].astype(np.int64)], np.zeros(
            (1, len(layout.token_class)), dtype=np.uint32
        )
    return _HHBLITS_CLASSES[rows.token.astype(np.int64)], np.asarray(rows.deletions, dtype=np.uint32)


def _template_atoms(
    templates: Sequence[Template], system: MolecularSystem, layout: TokenLayout
) -> tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.bool_], NDArray[np.bool_]]:
    r"""Gather aligned atom37 data and retain adjacency on the source template chain."""
    count = len(layout.token_component)
    token_of = np.full(len(system.component_symbol), -1, dtype=np.int64)
    token_of[layout.token_component] = np.arange(count)
    pointer = system.instance_component_ptr
    types = np.full((len(templates), count), _GAP, dtype=np.int64)
    positions = np.zeros((len(templates), count, _ATOMS, 3))
    present = np.zeros((len(templates), count, _ATOMS), dtype=bool)
    chains = np.full_like(types, -1)
    indices = np.full_like(types, -1)
    for t, template in enumerate(templates):
        chain_index = {key: i for i, key in enumerate(template.coordinates.chains)}
        for alignment in resolve_template(template, system, monomer_types=(_PROTEIN,)):
            chain = template.coordinates.chains[alignment.template_instance_id]
            pairs = np.array(alignment.residue_pairs, dtype=np.int64)
            tokens = token_of[pointer[alignment.target_instance_index] + pairs[:, 0]]
            source, tokens = pairs[tokens >= 0, 1], tokens[tokens >= 0]
            chains[t, tokens] = chain_index[alignment.template_instance_id]
            indices[t, tokens] = source
            types[t, tokens] = _HHBLITS_CLASSES[chain.token_class[source].astype(np.int64)]
            positions[t, tokens], present[t, tokens] = chain.gather(source, residue_constants.atom_types)
            selenium = np.array([chain.component_ids[p] == "MSE" for p in source.tolist()], dtype=bool)
            if selenium.any():  # upstream puts an MSE's SE in the SD column
                se, seen = chain.gather(source[selenium], ("SE",))
                positions[t, tokens[selenium], _SD], present[t, tokens[selenium], _SD] = se[:, 0], seen[:, 0]
    links = (chains[:, 1:] == chains[:, :-1]) & (np.diff(indices, axis=1) == 1)
    return types, positions, present, links


def _template_torsions(
    types: Tensor, positions: Tensor, present: Tensor, links: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    r"""Compute atom37 torsions, requiring a source predecessor for pre-omega and phi."""
    table = torch.as_tensor(residue_constants.AMINO_ACID_TYPE_BY_TOKEN)[types]
    unknown = ((0.0, 0.0, 0.0, 0.0),)
    torsion, alternative, mask = atom37_to_torsion_angles(
        positions,
        present,
        chi_atom_indices=torch.as_tensor(residue_constants.AMINO_ACID_CHI_ATOM_INDICES)[table],
        chi_angles_mask=torch.tensor((*residue_constants.chi_angles_mask, *unknown), dtype=torch.bool)[table],
        chi_pi_periodic=torch.tensor((*residue_constants.chi_pi_periodic, *unknown), dtype=torch.bool)[table],
    )
    mask[..., 1:, :2] &= links[..., None]
    return torsion, alternative, mask


def _record(system: MolecularSystem, layout: TokenLayout, accepted: Records) -> PreparationRecord:
    r"""Assemble provenance records for encoding losses and accepted gating checks."""
    _, losses = model_tokens(system, layout)
    read_as_x = layout.token_component[_target_classes(layout.token_class) != layout.token_class]  # e.g. U, O
    lossy = np.union1d(losses.component, read_as_x)
    records = Records.concat((component_records("encoding_loss", lossy), accepted))
    return PreparationRecord(records, np.zeros(len(system.component_symbol), dtype=np.uint8))


def _too_many_templates(templates: Sequence[Template], limit: int) -> None:
    r"""Fail when the provided template count exceeds the configured limit."""
    if len(templates) > limit:
        fail("model_capacity", RequestRef("templates", str(len(templates))), limit=limit)


def _monomer_templates(
    templates: Sequence[Template],
    system: MolecularSystem,
    layout: TokenLayout,
    keep: NDArray[np.bool_],
    *,
    dtype: torch.dtype | None = None,
) -> dict[str, Tensor]:
    r"""Build monomer template tensors for the retained tokens after uncropped torsion calculation."""
    if dtype is None:
        dtype = torch.get_default_dtype()
    if not templates:
        count = int(keep.sum())
        return {
            "template_mask": torch.zeros(1, dtype=dtype),
            "template_residue_type_ids": torch.full((1, count), _GAP, dtype=torch.long),
            "template_all_atom_positions": torch.zeros(1, count, _ATOMS, 3, dtype=dtype),
            "template_all_atom_mask": torch.zeros(1, count, _ATOMS, dtype=dtype),
            "template_torsion_angles_sin_cos": torch.zeros(1, count, 7, 2, dtype=dtype),
            "template_alternative_torsion_angles_sin_cos": torch.zeros(1, count, 7, 2, dtype=dtype),
            "template_torsion_angles_mask": torch.zeros(1, count, 7, dtype=dtype),
        }
    types, positions, present, links = _template_atoms(templates, system, layout)
    types_ = torch.from_numpy(types)
    positions_ = torch.from_numpy(positions)
    present_ = torch.from_numpy(present)
    torsion, alternative, torsion_mask = _template_torsions(types_, positions_, present_, torch.from_numpy(links))
    kept = torch.from_numpy(keep)
    return {
        "template_mask": torch.ones(len(types), dtype=dtype),
        "template_residue_type_ids": types_[:, kept],
        "template_all_atom_positions": positions_[:, kept].to(dtype=dtype),
        "template_all_atom_mask": present_[:, kept].to(dtype=dtype),
        "template_torsion_angles_sin_cos": torsion[:, kept].to(dtype=dtype),
        "template_alternative_torsion_angles_sin_cos": alternative[:, kept].to(dtype=dtype),
        "template_torsion_angles_mask": torsion_mask[:, kept].to(dtype=dtype),
    }


def _monomer_input(
    layout: TokenLayout,
    residue_index: NDArray[np.int64],
    msa_tokens: NDArray[np.int64],
    deletions: NDArray[np.uint32],
    templated: Mapping[str, Tensor],
    processor: Processor,
) -> AlphaFold2Input:
    r"""Assemble monomer target, MSA, and template tensors on the processor device and dtype."""
    device, dtype = processor.device, processor.dtype
    profile_dtype = dtype
    classes = torch.from_numpy(_target_classes(layout.token_class))
    tokens = torch.from_numpy(msa_tokens)
    count = len(classes)
    floating = {
        "token_features": torch.cat(
            (torch.zeros(count, 1, dtype=dtype), F.one_hot(classes, len(TOKENS)).to(dtype=dtype)), dim=-1
        ),
        "residue_mask": torch.ones(count, dtype=dtype),
        "msa_deletion_counts": torch.from_numpy(deletions),
        "msa_profile": F.one_hot(tokens, len(TOKENS)).mean(dim=0, dtype=profile_dtype),
        **{name: value for name, value in templated.items() if value.is_floating_point()},
    }
    integral = {
        "residue_type_ids": torch.from_numpy(residue_constants.AMINO_ACID_TYPE_BY_TOKEN[classes.numpy()]),
        "residue_index": torch.from_numpy(residue_index),
        "msa_tokens": tokens,
        "template_residue_type_ids": templated["template_residue_type_ids"],
    }
    return AlphaFold2Input(  # type: ignore[call-arg]
        **{name: value.to(device=device, dtype=dtype).unsqueeze(0) for name, value in floating.items()},
        **{name: value.to(device=device).unsqueeze(0) for name, value in integral.items()},
        batch_size=[],
    )


def _chain_break_index(system: MolecularSystem, layout: TokenLayout, binder: NDArray[np.bool_]) -> NDArray[np.int64]:
    r"""Compute residue indices with 50-residue chain breaks across target chains followed by the binder."""
    instance = _token_instance(system, layout)
    position = _residue_index(system, layout)
    chains = list(dict.fromkeys(instance[~binder].tolist())) + list(dict.fromkeys(instance[binder].tolist()))
    start, offset = {}, 0
    for chain in chains:
        start[chain] = offset
        offset += int(position[instance == chain].max()) + 50
    return np.array([start[i] for i in instance.tolist()], dtype=np.int64) + position


def _peptide_links(system: MolecularSystem, slots: SlotMap, residue_index: NDArray[np.int64]) -> Tensor:
    r"""Identify adjacent retained residues joined by a known covalent C–N bond."""
    atom = slots.atom.reshape(-1, _ATOMS)
    carbon = atom[:-1, residue_constants.atom_order["C"]]
    nitrogen = atom[1:, residue_constants.atom_order["N"]]
    adjacent = (np.diff(residue_index) == 1) & (carbon >= 0) & (nitrogen >= 0)
    covalent = known(system.bond_kind_state) & (system.bond_kind == BondKind.COVALENT)
    first, second = system.edge_index[:, covalent].astype(np.int64)
    # MolecularSystem orders edges by atom index, and retained residues follow component order.
    size = len(system.atom_symbol)
    return torch.from_numpy(adjacent & np.isin(carbon * size + nitrogen, first * size + second))


def _initial_positions(structure: Structure, slots: SlotMap) -> tuple[Tensor, Tensor]:
    r"""Gather placed atom37 coordinates and masks, reconstructing missing virtual CB positions."""
    atom = slots.atom.reshape(-1, _ATOMS)
    present = torch.from_numpy((atom >= 0) & structure.coordinate_mask[np.maximum(atom, 0)])
    positions = torch.from_numpy(structure.coordinates[np.maximum(atom, 0)]) * present[..., None]
    n, ca, c, cb = (residue_constants.atom_order[name] for name in ("N", "CA", "C", "CB"))
    rebuild = present[:, n] & present[:, ca] & present[:, c] & ~present[:, cb]
    positions[rebuild, cb] = _initial_beta_carbon(positions[rebuild, n], positions[rebuild, ca], positions[rebuild, c])
    present[rebuild, cb] = True
    return positions, present


def _initial_beta_carbon(nitrogen: Tensor, alpha_carbon: Tensor, carbon: Tensor) -> Tensor:
    r"""Place missing Cβ sites using the initial-guess C–N–Cα–Cβ internal coordinates."""
    bond_length, bond_angle, dihedral = 1.522, 1.927, -2.143  # angstroms and radians
    axis = nitrogen - alpha_carbon
    axis = axis / smoothed_vector_norm(axis, keepdim=True)
    normal = torch.linalg.cross(nitrogen - carbon, axis)
    normal = normal / smoothed_vector_norm(normal, keepdim=True)
    radial = math.cos(dihedral) * torch.linalg.cross(normal, axis) - math.sin(dihedral) * normal
    return alpha_carbon + bond_length * (math.cos(bond_angle) * axis + math.sin(bond_angle) * radial)


_ATOM14_TO_ATOM37_TABLE = np.zeros((residue_constants.NUM_AMINO_ACID_TYPES + 1, 14), dtype=np.int64)
_ATOM14_EXISTS_TABLE = np.zeros((residue_constants.NUM_AMINO_ACID_TYPES + 1, 14), dtype=bool)
for _aa_idx, _letter in enumerate(residue_constants.AMINO_ACID_ONE_LETTER_CODES):
    _three = residue_constants.AMINO_ACID_ONE_TO_THREE[_letter]
    for _slot, _name in enumerate(residue_constants.AMINO_ACID_ATOM14_NAMES[_three]):
        if _name:
            _ATOM14_TO_ATOM37_TABLE[_aa_idx, _slot] = residue_constants.atom_order[_name]
            _ATOM14_EXISTS_TABLE[_aa_idx, _slot] = True


def _prepare_alphafold2_target(
    target: Structure,
    *,
    prepared: PreparedInput[Any],
    device: torch.device,
    dtype: torch.dtype,
) -> AlphaFold2StructureTarget:
    r"""Gather atom37/atom14 truth coordinates, masks, and chain IDs on the prepared residue axis."""
    from ..targets import match_atoms

    system = prepared.context.structure.system
    slots = prepared.context.slots
    layout = slots.layout
    num_residues = len(layout.token_component)
    atom_grid = slots.atom.reshape(num_residues, _ATOMS)
    valid_slot = atom_grid >= 0
    matched = np.full(atom_grid.shape, -1, dtype=np.int64)
    if valid_slot.any():
        matched[valid_slot] = match_atoms(system, atom_grid[valid_slot], target)
    has_match = matched >= 0
    safe_idx = np.maximum(matched, 0)
    atom37_mask = has_match & target.coordinate_mask[safe_idx]
    atom37_positions = np.zeros((num_residues, _ATOMS, 3), dtype=np.float64)
    atom37_positions[atom37_mask] = target.coordinates[safe_idx[atom37_mask]]

    classes = _target_classes(layout.token_class)
    residue_type_ids = residue_constants.AMINO_ACID_TYPE_BY_TOKEN[classes].astype(np.int64)
    map_idx = _ATOM14_TO_ATOM37_TABLE[residue_type_ids]
    exists14 = _ATOM14_EXISTS_TABLE[residue_type_ids]
    row_idx = np.arange(num_residues)[:, None]
    atom14_mask = exists14 & atom37_mask[row_idx, map_idx]
    atom14_positions = np.where(atom14_mask[..., None], atom37_positions[row_idx, map_idx], 0.0)

    instance = _token_instance(system, layout)
    unique_chains = {int(c): idx for idx, c in enumerate(dict.fromkeys(instance.tolist()))}
    chain_index = np.array([unique_chains[int(c)] for c in instance.tolist()], dtype=np.int64)
    residue_mask = np.ones(num_residues, dtype=bool)
    res_known = known(target.resolution_state)
    resolution_val = float(target.resolution[res_known][0]) if res_known.any() else None
    resolution_tensor = None if resolution_val is None else torch.tensor([resolution_val], device=device, dtype=dtype)
    return AlphaFold2StructureTarget(  # type: ignore[call-arg]
        atom14_positions=torch.from_numpy(atom14_positions).to(device=device, dtype=dtype).unsqueeze(0),
        atom14_mask=torch.from_numpy(atom14_mask).to(device=device).unsqueeze(0),
        atom37_positions=torch.from_numpy(atom37_positions).to(device=device, dtype=dtype).unsqueeze(0),
        atom37_mask=torch.from_numpy(atom37_mask).to(device=device).unsqueeze(0),
        residue_type_ids=torch.from_numpy(residue_type_ids).to(device=device).unsqueeze(0),
        residue_mask=torch.from_numpy(residue_mask).to(device=device).unsqueeze(0),
        chain_index=torch.from_numpy(chain_index).to(device=device).unsqueeze(0),
        resolution=resolution_tensor,
        batch_size=[],
    )
