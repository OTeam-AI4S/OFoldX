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

r"""Input preparation for OpenDDE v2."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Real
from typing import TYPE_CHECKING, Self, TypeAlias, cast

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from torch import Tensor

from ...data.crop import Cropper, crop_token_layout
from ...data.molecular import AtomSite, BondKind, ComponentRef, EntityType, MolecularSystem, MonomerType
from ...data.structure import Structure
from ...data.tokenization import (
    AMINO_ACID_ONE_TO_THREE,
    STANDARD_AMINO_ACID_TOKENS,
    STANDARD_DNA_TOKENS,
    STANDARD_RNA_TOKENS,
    TOKEN_INDEX,
    TOKENS,
    Encoding,
    TokenLayout,
    encode_sequence,
    token_classes,
)
from ...data.validation import pointer_to_index
from ...errors import RequestRef, StructureRef, fail
from ...functions import coordinate_distogram
from ...functions.geometry import uniform_random_rotation
from ...msa import MSA, MsaCollection, msa_rows, pair_msas, unique_rows
from ...msa.alignment import instance_monomer
from ...provenance import Records, known
from ...templates import Template, resolve_template, template_alignment_frames, template_atoms
from ..base import Model, Processor
from ..layout import (
    UPSTREAM_STANDARD_PROTENIX,
    LayoutTable,
    atom_token_index,
    model_tokens,
    normalized_atom_identities,
    remap_asx_glx_tokens,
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
from .config import (
    OpenDDE2AtomFeaturesConfig,
    OpenDDE2ProcessorConfig,
    OpenDDE2TemplateConfig,
    OpenDDE2TemplateDistogramConfig,
)
from .model import (
    OpenDDE2Input,
    OpenDDE2ResidueInput,
    OpenDDE2StructuralRole,
    OpenDDE2StructuralTokenInput,
    OpenDDE2StructureTarget,
    OpenDDE2TemplateFeatures,
)

if TYPE_CHECKING:
    from .model import OpenDDE2Model

_PROTEIN, _RNA, _DNA = MonomerType.PROTEIN, MonomerType.RNA, MonomerType.DNA
_MIN_EVIDENCE_CHAIN_LENGTH = 5
_NUCLEIC_FRAME = ("C1'", "C3'", "C4'")
OPENDDE2_LAYOUT = LayoutTable(
    family="opendde2",
    monomer_types={_PROTEIN: 0, _RNA: 1, _DNA: 2},
    residue_slots=None,
    monomer_slots=None,
    hydrogens="exclude",
    per_atom_components="nonstandard",
    exclude_designated_leaving=False,
    centre_atom={_PROTEIN: "CA", _DNA: "C1'", _RNA: "C1'"},
    frame_atoms={_PROTEIN: ("N", "CA", "C"), _DNA: _NUCLEIC_FRAME, _RNA: _NUCLEIC_FRAME},
    representative={
        TOKEN_INDEX[token]: name
        for token, name in (
            ("G", "CA"),
            *((f"{kind}_{base}", "C4") for kind in ("RNA", "DNA") for base in "AG"),
            *((f"RNA_{base}", "C2") for base in "CU"),
            *((f"DNA_{base}", "C2") for base in "CT"),
        )
    },
    representative_default={_PROTEIN: "CB", _DNA: "C1'", _RNA: "C1'"},
    exclude_water=True,
    exclude_unknown_ligands=True,
    standard_components=UPSTREAM_STANDARD_PROTENIX,
)
OPENDDE2_GATING = GatingPolicy(
    required_states=frozenset({"atomic_number"}),
    allow_ambiguous_asx_glx=True,
    allow_unresolved_protonation=True,
    allow_unresolved_attachments=True,
)
OPENDDE2_SYMMETRY = SymmetryPolicy(components="ligands", resonance=False, pin_unobserved=True)
_GAP = TOKEN_INDEX["-"]
_MSA_TOKEN_ALIASES = np.arange(len(TOKENS), dtype=np.uint8)
_MSA_TOKEN_ALIASES[[TOKEN_INDEX[letter] for letter in "BZUJO"]] = [TOKEN_INDEX[letter] for letter in "DECXX"]
_MSA_LETTER_CLASSES = {
    monomer: _MSA_TOKEN_ALIASES[encode_sequence("".join(map(chr, range(128))), monomer)].copy()
    for monomer in (_PROTEIN, _RNA)
}
_MSA_LETTER_CLASSES[_RNA][[ord("T"), ord("t")]] = TOKEN_INDEX["RNA_N"]
_DistanceEndpoint: TypeAlias = str | ComponentRef | AtomSite


class OpenDDE2Processor(Processor):
    r"""
    Prepare structures for OpenDDE v2.

    Args:
        config: Input-processing configuration. Defaults to a new instance of ``config_class``.
        device: Device of the prepared tensors. ``None`` selects CPU.
        dtype: Floating-point dtype of the prepared tensors. ``None`` selects ``torch.float32``.
        seed: Optional override for the reference-conformer seed.

    Notes:
        Retains the supplied configuration instance when ``seed`` is ``None``.
        Copies a supplied configuration before applying an explicit seed.
    """

    config_class = OpenDDE2ProcessorConfig
    config: OpenDDE2ProcessorConfig

    def __init__(
        self,
        config: OpenDDE2ProcessorConfig | None = None,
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
        model: OpenDDE2Model,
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
        config = cls.config_class(
            atom_features=model.config.atom_features.dict(),
            template_distogram=OpenDDE2TemplateDistogramConfig(
                num_distogram_bins=model.config.template.num_distogram_bins
            ),
            constraint_feature_size=model.config.constraint_feature_size,
            max_constraint_distance=model.config.max_constraint_distance,
        )
        return cls(config, device=device, dtype=dtype)

    def validate_model_input_layout(self, model: Model) -> None:
        r"""Require the processor and model to agree on the input feature layout."""
        config = cast("OpenDDE2Model", model).config
        if self.config.atom_features != config.atom_features:
            fail("value_invalid", RequestRef("atom_features", str(self.config.atom_features.dict())))
        if self.config.template_distogram.num_distogram_bins != config.template.num_distogram_bins:
            fail(
                "value_invalid",
                RequestRef(
                    "template_distogram.num_distogram_bins",
                    str(self.config.template_distogram.num_distogram_bins),
                ),
            )
        if self.config.max_constraint_distance != config.max_constraint_distance:
            fail("value_invalid", RequestRef("max_constraint_distance", str(self.config.max_constraint_distance)))
        if self.config.constraint_feature_size != config.constraint_feature_size:
            fail("value_invalid", RequestRef("constraint_feature_size", str(self.config.constraint_feature_size)))

    def prepare_input(
        self,
        structure: Structure,
        *,
        msa: Mapping[str, MSA] | MsaCollection | None = None,
        templates: Sequence[Template] = (),
        pair_constraints: Sequence[OpenDDE2PairDistanceConstraint] = (),
        site_constraints: Sequence[OpenDDE2SiteDistanceConstraint] = (),
        cropper: Cropper | None = None,
        generator: np.random.Generator | None = None,
    ) -> PreparedInput[OpenDDE2Input]:
        r"""
        Prepare model features from one structure.

        Args:
            structure: Structure to fold.
            msa: Optional MSA pools by instance or an exact plan. When cropping with MSA evidence, supply pools.
            templates: Template evidence aligned to the target's protein chains.
            pair_constraints: Distance intervals between every token pair in each pair of selections.
            site_constraints: Upper bounds from each site token to its nearest source token.
            cropper: Optional training crop. Requires ``generator``.
            generator: Random generator for cropping and reference-position augmentation.

        Returns:
            Model features and their correspondence to the input structure.
        """
        if cropper is not None and generator is None:
            fail("request_invalid_generator", RequestRef("generator", "None"))
        system = structure.system
        layout = token_layout(system, OPENDDE2_LAYOUT)
        if cropper is not None:
            layout = crop_token_layout(structure, layout, cropper, generator=cast(np.random.Generator, generator))
        slots = slot_map(system, layout, OPENDDE2_LAYOUT)
        distance_constraint = _distance_constraint_features(
            system,
            layout,
            pair_constraints,
            site_constraints,
            feature_size=self.config.constraint_feature_size,
            max_distance=self.config.max_constraint_distance,
            dtype=self.dtype,
        )
        accepted = gate(structure, slots, OPENDDE2_GATING)
        references, charges, sources, reference_records = reference_conformer_features(
            structure, slots, embed=missing_reference(system), seed=self.seed
        )
        tokens, losses = model_tokens(system, layout)
        tokens = remap_asx_glx_tokens(system, layout, tokens)
        plan = _msa_plan(
            msa,
            system,
            layout,
            cropped=cropper is not None,
            max_msa_depth=self.config.max_msa_depth,
        )
        torch_generator = preparation_generator(generator) if self.config.augment_reference_positions else None
        template_features = _template_features(
            templates,
            system,
            layout,
            self.device,
            self.dtype,
            max_templates=self.config.max_templates,
            distogram_config=self.config.template_distogram,
        )
        residue = _features(
            system,
            slots,
            tokens,
            references,
            charges,
            plan,
            template_features,
            augment=self.config.augment_reference_positions,
            generator=torch_generator,
            device=self.device,
            dtype=self.dtype,
            atom_features_config=self.config.atom_features,
        )
        if distance_constraint is not None:
            residue.distance_constraint = distance_constraint.to(device=self.device, dtype=self.dtype)
        conformers = np.zeros(len(system.component_symbol), dtype=np.uint8)
        conformers[pointer_to_index(system.component_atom_ptr)[slots.atom]] = sources
        context = PreparationContext(
            structure,
            slots,
            RegenerationScope.all(system),
            PreparationRecord(
                Records.concat((component_records("encoding_loss", losses.component), accepted, reference_records)),
                conformers,
            ),
            spec=self.preparation_spec,
        )
        return PreparedInput(_structural_input(residue, context), context)

    def prepare_target(
        self,
        target: Structure,
        *,
        prepared: PreparedInput[OpenDDE2Input],
    ) -> OpenDDE2StructureTarget:
        r"""
        Align coordinate truth to an existing prepared input.

        Args:
            target: Independent truth in the task's Cartesian frame.
            prepared: Input features and correspondence returned by ``prepare_input``.

        Returns:
            The coordinate target with measured coordinates in ``float64`` precision.
                This step uses the existing input correspondence.
        """
        self._validate_prepared(prepared)
        truth = prepare_target(prepared, target, symmetry=OPENDDE2_SYMMETRY)
        return self._target_tensors(prepared, truth)

    @property
    def seed(self) -> int:
        r"""Seed used to embed missing reference conformers."""
        return self.config.seed

    @seed.setter
    def seed(self, seed: int) -> None:
        self.config.seed = seed

    def _target_tensors(
        self, prepared: PreparedInput[OpenDDE2Input], target: StructureTarget
    ) -> OpenDDE2StructureTarget:
        r"""Return the canonical coordinate target."""
        observed = torch.from_numpy(target.truth == TruthState.OBSERVED)
        stated = target.resolution is not None
        return OpenDDE2StructureTarget(  # type: ignore[call-arg]
            coordinates=project_model_coordinates(
                torch.from_numpy(target.coordinates.copy()), observed, feature="OpenDDE2 targets"
            )
            .to(self.device)
            .unsqueeze(0),
            coordinate_mask=observed.to(self.device).unsqueeze(0),
            resolution=torch.tensor([target.resolution if stated else -1.0], dtype=self.dtype, device=self.device),
            resolution_mask=torch.tensor([stated], device=self.device),
            batch_size=[1],
        )


def _msa_chains(system: MolecularSystem) -> NDArray[np.bool_]:
    r"""Per instance, whether its MSA is read: protein and RNA chains of more than four residues (upstream)."""
    return np.isin(instance_monomer(system), (_PROTEIN, _RNA)) & (
        np.diff(system.instance_component_ptr) >= _MIN_EVIDENCE_CHAIN_LENGTH
    )


def _msa_plan(
    msa: Mapping[str, MSA] | MsaCollection | None,
    system: MolecularSystem,
    layout: TokenLayout,
    *,
    cropped: bool = False,
    max_msa_depth: int,
) -> MsaCollection | None:
    r"""Pair eligible pools or use an explicit plan unchanged."""
    if msa is None:
        return None
    if not isinstance(msa, MsaCollection):
        names = system.symbols()["instance"]
        instances = np.unique(pointer_to_index(system.instance_component_ptr)[layout.token_component])
        read = {names[int(system.instance_symbol[i])] for i in instances[_msa_chains(system)[instances]]}
        pools = {name: msa[name] for name in msa if name in read}
        return pair_msas(pools, system, layout, max_rows=max_msa_depth)
    if cropped:
        fail("msa_plan_with_crop", RequestRef("msa", "MsaCollection"))
    if msa.row_pairing.shape[0] > max_msa_depth:
        fail("msa_plan_too_deep", RequestRef("msa", str(msa.row_pairing.shape[0])), limit=max_msa_depth)
    return msa


def _msa_features(
    plan: MsaCollection | None, system: MolecularSystem, layout: TokenLayout
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float64], NDArray[np.float64]]:
    r"""
    Build MSA tokens, deletion counts, profiles, and deletion means on the token axis.

    Profiles and deletion means use unique unpaired rows, including the query. Protein-letter aliases are applied
    after identifying unique rows.
    """
    pointer = system.instance_component_ptr
    token_instance = pointer_to_index(pointer)[layout.token_component]
    position = layout.token_component - pointer[token_instance]
    monomer = instance_monomer(system)
    used = _msa_chains(system)
    num_tokens = len(token_instance)
    if plan is None:
        raw_token, deletions = layout.token_class[None], np.zeros((1, num_tokens), dtype=np.int64)
    else:
        rows = msa_rows(plan, system, layout, rna_t_as_unknown=True)
        raw_token, deletions = rows.token, np.minimum(rows.deletions, 127).astype(np.int64)
    token = _MSA_TOKEN_ALIASES[raw_token].astype(np.int64)
    token[1:, ~used[token_instance]] = _GAP
    deletions[:, ~used[token_instance]] = 0
    profile = np.eye(len(TOKENS))[_MSA_TOKEN_ALIASES[layout.token_class]]
    deletion_mean = np.zeros(num_tokens)
    entity = system.text("entity", system.entity_symbol)[system.instance_entity]
    target_instance_ids = None if plan is None else plan.target_instance_ids
    for column, pool in enumerate(() if plan is None else plan.msas):
        if target_instance_ids is None:
            instances = np.flatnonzero(entity == pool.entity_id)
        else:
            instances = system.instance_index([target_instance_ids[column]])
        unique = unique_rows(np.array(pool.unpaired_sequences, dtype="S"))
        sequence = "".join(pool.unpaired_sequences[r] for r in unique).encode()
        letters = np.frombuffer(sequence, dtype=np.uint8).reshape(len(unique), -1)
        for instance in instances[used[instances]].tolist():
            classes = _MSA_LETTER_CLASSES[MonomerType(int(monomer[instance]))][letters]
            width = classes.shape[1]
            counts = np.bincount((np.arange(width) * len(TOKENS) + classes).ravel(), minlength=width * len(TOKENS))
            covered = np.flatnonzero(token_instance == instance)
            profile[covered] = (counts.reshape(width, len(TOKENS)) / len(unique))[position[covered]]
            deletion_mean[covered] = pool.unpaired_deletion_counts[unique].mean(axis=0)[position[covered]]
    for instance in np.unique(token_instance[monomer[token_instance] != _PROTEIN]).tolist():
        columns = np.flatnonzero(token_instance == instance)
        gapped = (token[:, columns] == _GAP).all(axis=1)
        token[np.ix_(gapped, columns)] = token[0, columns]
    return token, deletions, profile, deletion_mean


def _token_bonds(system: MolecularSystem, layout: TokenLayout, *, dtype: torch.dtype = torch.float32) -> Tensor:
    r"""
    ``[N, N]``: 1 between two tokens a KNOWN covalent edge joins, except an edge between two polymer components that
    are neighbours in one chain or inside one standard polymer residue (upstream inference keeps every other
    polymer–polymer bond, e.g. a disulfide, with polymer–ligand, ligand–ligand and the internal bonds of a non-standard
    residue tokenized per atom).
    """
    s = system.arrays()
    first, second = s["edge_index"].astype(np.int64)
    component = pointer_to_index(s["component_atom_ptr"])
    instance = pointer_to_index(s["instance_component_ptr"])
    entity = s["instance_entity"][instance][component]
    polymer = known(s["entity_type_state"][entity]) & (s["entity_type"][entity] == EntityType.POLYMER)
    a_component, b_component = component[first], component[second]
    adjacent = (instance[a_component] == instance[b_component]) & (np.abs(a_component - b_component) == 1)
    standard = token_classes(system).encoding[a_component] == Encoding.EXACT
    internal = (a_component == b_component) & standard
    junction = polymer[first] & polymer[second] & (adjacent | internal)
    covalent = known(s["bond_kind_state"]) & (s["bond_kind"] == BondKind.COVALENT)
    a, b = layout.atom_token[first], layout.atom_token[second]
    linked = covalent & ~junction & (a >= 0) & (b >= 0) & (a != b)
    bonds = torch.zeros(len(layout.token_component), len(layout.token_component), dtype=dtype)
    bonds[torch.from_numpy(a[linked]), torch.from_numpy(b[linked])] = 1
    bonds[torch.from_numpy(b[linked]), torch.from_numpy(a[linked])] = 1
    return bonds


def _reference_positions(
    references: NDArray[np.float64], space: NDArray[np.int64], *, augment: bool, generator: torch.Generator | None
) -> Tensor:
    r"""Centre each reference space and optionally apply a rotation followed by a translation."""
    spaces, group = np.unique(space, return_inverse=True)
    centres = np.zeros((len(spaces), 3))
    np.add.at(centres, group, references)
    positions = torch.from_numpy(references - (centres / np.bincount(group)[:, None])[group])
    if augment and len(spaces):
        translation = torch.empty(len(spaces), 3, dtype=positions.dtype).uniform_(-1.0, 1.0, generator=generator)
        rotation = uniform_random_rotation(len(spaces), dtype=positions.dtype, generator=generator)
        index = torch.from_numpy(group)
        positions = torch.einsum("aj,akj->ak", positions, rotation[index]) + translation[index]
    return positions


def _frames(
    system: MolecularSystem, slots: SlotMap, positions: Tensor, space: NDArray[np.int64]
) -> tuple[Tensor, Tensor]:
    r"""
    Per token, its three frame slots and whether the frame is usable. A residue token uses its named frame atoms
    (all present, sine ≥ 1e-8); an atom token its two nearest atoms of the same reference space around itself, as
    upstream (sine of the angle at least that of a 25° deviation).
    """
    layout = slots.layout
    slot_of = np.full(len(system.atom_symbol), -1, dtype=np.int64)
    slot_of[slots.atom] = np.arange(len(slots.atom))
    frames = slot_of[token_frames(system, layout, OPENDDE2_LAYOUT)]
    named = (frames[:, 0] != frames[:, 1]) & (frames[:, 1] != frames[:, 2]) & (frames[:, 0] != frames[:, 2])
    frames[layout.token_is_residue & ~named] = -1
    coordinates = positions.numpy()
    for token in np.flatnonzero(~layout.token_is_residue).tolist():
        centre = slot_of[layout.token_centre_atom[token]]
        neighbours = np.flatnonzero(space == space[centre])
        neighbours = neighbours[neighbours != centre]
        if len(neighbours) < 2:
            frames[token] = -1
            continue
        distance = ((coordinates[neighbours] - coordinates[centre]) ** 2).sum(axis=-1)
        nearest = neighbours[np.argsort(distance, kind="stable")[:2]]
        frames[token] = (nearest[0], centre, nearest[1])
    selected = torch.from_numpy(np.maximum(frames, 0))
    first = positions[selected[:, 0]] - positions[selected[:, 1]]
    second = positions[selected[:, 2]] - positions[selected[:, 1]]
    length = torch.linalg.vector_norm(first, dim=-1) * torch.linalg.vector_norm(second, dim=-1)
    sine = torch.from_numpy(np.where(layout.token_is_residue, 1e-8, (1 - (1 - 0.0937) ** 2) ** 0.5))
    usable = (length > 1e-16) & (torch.linalg.vector_norm(torch.linalg.cross(first, second), dim=-1) >= sine * length)
    return torch.from_numpy(frames), usable & torch.from_numpy((frames >= 0).all(axis=1))


def _features(
    system: MolecularSystem,
    slots: SlotMap,
    tokens: NDArray[np.int64],
    references: NDArray[np.float64],
    charges: NDArray[np.int8],
    plan: MsaCollection | None,
    template_features: OpenDDE2TemplateFeatures,
    *,
    augment: bool,
    device: torch.device,
    dtype: torch.dtype,
    atom_features_config: OpenDDE2AtomFeaturesConfig,
    generator: torch.Generator | None,
) -> OpenDDE2ResidueInput:
    r"""Build the model tensors for one prepared structure."""
    s = system.arrays()
    layout = slots.layout
    atom = slots.atom
    num_atoms, num_tokens = len(atom), len(layout.token_component)
    atom_component = pointer_to_index(s["component_atom_ptr"])
    component_instance = pointer_to_index(s["instance_component_ptr"])
    token_instance = component_instance[layout.token_component]
    entity = s["instance_entity"]
    copy = system.instance_entity_ordinal
    polymer = known(s["entity_type_state"][entity]) & (s["entity_type"][entity] == EntityType.POLYMER)
    slot_of = np.full(len(s["atom_symbol"]), -1, dtype=np.int64)
    slot_of[atom] = np.arange(num_atoms)

    space = atom_component[atom]
    positions = _reference_positions(references, space, augment=augment, generator=generator)
    frame_atom_index, frame_mask = _frames(system, slots, positions, space)
    norm_names, norm_numbers = normalized_atom_identities(system, atom, mse_to_met=True, asx_glx=True)
    names = norm_names.tolist()
    characters = torch.tensor(
        [[min(63, max(0, ord(c) - 32)) for c in name.ljust(4)[:4]] for name in names], dtype=torch.long
    ).reshape(num_atoms, 4)
    atomic_number = torch.from_numpy(norm_numbers)
    reference_mask = torch.ones(num_atoms, dtype=torch.bool)
    element_vocab_size = atom_features_config.element_vocab_size
    atom_name_vocab_size = atom_features_config.atom_name_vocab_size
    name_features = F.one_hot(characters, atom_name_vocab_size)
    atom_features = torch.cat(
        (
            reference_mask[:, None].to(dtype=dtype),
            F.one_hot(atomic_number - 1, element_vocab_size).to(dtype=dtype),
            name_features.reshape(num_atoms, 4 * atom_name_vocab_size).to(dtype=dtype),
        ),
        dim=-1,
    )
    msa_tokens, deletions, profile, deletion_mean = _msa_features(plan, system, layout)
    token_features = torch.cat(
        (
            F.one_hot(torch.from_numpy(tokens), len(TOKENS)).to(dtype=dtype),
            torch.from_numpy(profile).to(dtype=dtype),
            torch.from_numpy(deletion_mean)[:, None].to(dtype=dtype),
        ),
        dim=-1,
    )

    def floating(name: str, value: Tensor) -> Tensor:
        value = project_model_features(
            value, torch.ones_like(value, dtype=torch.bool), dtype=dtype, feature=f"OpenDDE v2 prepared {name}"
        )
        return value.to(device=device).unsqueeze(0)

    def discrete(value: Tensor | NDArray) -> Tensor:
        value = torch.from_numpy(value) if isinstance(value, np.ndarray) else value
        return value.to(device=device).unsqueeze(0)

    reference_positions = project_model_coordinates(
        positions, reference_mask, dtype=dtype, feature="OpenDDE v2 prepared references"
    )
    return OpenDDE2ResidueInput(  # type: ignore[call-arg]
        token_mask=discrete(torch.ones(num_tokens, dtype=torch.bool)),
        residue_index=discrete(layout.token_component - s["instance_component_ptr"][token_instance]),
        chain_index=discrete(token_instance),
        entity_index=discrete(entity[token_instance].astype(np.int64)),
        symmetry_index=discrete(copy[token_instance]),
        token_index=discrete(torch.arange(num_tokens)),
        atom_features=floating("atom_features", atom_features),
        atom_to_token=discrete(slots.token),
        atom_mask=discrete(torch.ones(num_atoms, dtype=torch.bool)),
        reference_positions=reference_positions.to(device=device).unsqueeze(0),
        reference_space_id=discrete(space),
        atom_token_index=discrete(atom_token_index(system, slots, OPENDDE2_LAYOUT)),
        token_representative_atom_index=discrete(slot_of[token_representatives(system, layout, OPENDDE2_LAYOUT)]),
        frame_atom_index=discrete(frame_atom_index),
        frame_mask=discrete(frame_mask),
        token_features=floating("token_features", token_features),
        reference_mask=discrete(reference_mask),
        reference_charges=floating("reference_charges", torch.from_numpy(charges).to(dtype=dtype)[:, None]),
        token_bonds=floating("token_bonds", _token_bonds(system, layout, dtype=dtype)),
        msa_tokens=discrete(msa_tokens),
        msa_deletion_counts=discrete(deletions),
        template_features=template_features,
        atom_is_polymer=discrete(polymer[component_instance[space]]),
        atom_index=discrete(atom.copy()),
        batch_size=[],
    )


def _template_features(
    templates: Sequence[Template],
    system: MolecularSystem,
    layout: TokenLayout,
    device: torch.device,
    dtype: torch.dtype,
    *,
    max_templates: int,
    distogram_config: OpenDDE2TemplateDistogramConfig,
) -> OpenDDE2TemplateFeatures:
    r"""
    Per protein chain of more than four residues, fill up to ``max_templates`` of the four template slots. Unaligned
    tokens in a filled slot read gap. With no templates all slots read gap. Otherwise each chain retains at least
    one slot and pads the remaining slots with ``A``. Pair masks keep token pairs placed in one frame of one template.
    """
    num_template_slots = OpenDDE2TemplateConfig.num_template_slots
    if not 0 <= max_templates <= num_template_slots:
        fail("value_invalid", RequestRef("max_templates", str(max_templates)), bounds=(0, num_template_slots))
    pointer = system.instance_component_ptr
    token_instance = pointer_to_index(pointer)[layout.token_component]
    position = layout.token_component - pointer[token_instance]
    chosen: dict[int, list] = {}
    for index, template in enumerate(templates):
        resolved = resolve_template(template, system, monomer_types=(_PROTEIN,))
        placed: dict[int, list] = {}
        for alignment, frame in zip(resolved, template_alignment_frames(resolved)):
            chain = template.coordinates.chains[alignment.template_instance_id]
            placed.setdefault(alignment.target_instance_index, []).append((chain, alignment.residue_pairs, frame))
        for instance, alignments in placed.items():
            slots = chosen.setdefault(instance, [])
            if pointer[instance + 1] - pointer[instance] >= _MIN_EVIDENCE_CHAIN_LENGTH and len(slots) < max_templates:
                slots.append((index, alignments))
    num_tokens = len(token_instance)
    positions = np.zeros((num_template_slots, num_tokens, 4, 3))
    present = np.zeros((num_template_slots, num_tokens, 4), dtype=bool)
    residue = np.full((num_template_slots, num_tokens), _GAP, dtype=np.int64)
    if any(chosen.values()):
        residue[1:] = TOKEN_INDEX["A"]
    frame_of = np.full((num_template_slots, num_tokens), -1, dtype=np.int64)
    packed: dict[tuple[int, int], int] = {}
    for instance, slots in chosen.items():
        tokens = np.flatnonzero(token_instance == instance)
        for slot, (index, alignments) in enumerate(slots):
            residue[slot, tokens] = _GAP
            for chain, pairs, frame in alignments:
                packed_frame = packed.setdefault((index, frame), len(packed))
                for target, source in pairs:
                    hit = tokens[position[tokens] == target]
                    positions[slot, hit], present[slot, hit] = template_atoms(chain, source, ("N", "CA", "C", "CB"))
                    residue[slot, hit] = chain.token_class[source]
                    frame_of[slot, hit] = packed_frame
    work_dtype = torch.promote_types(dtype, torch.float32)
    pseudo_beta, pseudo_beta_mask, unit_vector, backbone_mask = _template_geometry(
        torch.from_numpy(positions).to(dtype=work_dtype),
        torch.from_numpy(present).to(dtype=work_dtype),
        torch.from_numpy(residue),
    )
    frames = torch.from_numpy(frame_of)
    same = ((frames[:, :, None] == frames[:, None, :]) & (frames[:, :, None] >= 0)).to(dtype=work_dtype)
    pseudo_beta_2d = pseudo_beta_mask[:, :, None] * pseudo_beta_mask[:, None, :] * same
    backbone_2d = backbone_mask[:, :, None] * backbone_mask[:, None, :] * same
    distogram = coordinate_distogram(
        pseudo_beta,
        min_distance=distogram_config.min_distance,
        max_distance=distogram_config.max_distance,
        num_bins=distogram_config.num_distogram_bins,
    )
    return OpenDDE2TemplateFeatures(  # type: ignore[call-arg]
        distogram=(distogram * pseudo_beta_2d[..., None]).to(device=device, dtype=dtype).unsqueeze(0),
        pseudo_beta_mask=pseudo_beta_2d.to(device=device, dtype=dtype).unsqueeze(0),
        residue_type_ids=torch.from_numpy(residue).to(device).unsqueeze(0),
        unit_vector=(unit_vector * backbone_2d[..., None]).to(device=device, dtype=dtype).unsqueeze(0),
        backbone_frame_mask=backbone_2d.to(device=device, dtype=dtype).unsqueeze(0),
        batch_size=[1],
    )


def _template_geometry(positions: Tensor, mask: Tensor, residue: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    r"""
    Upstream's template geometry from N, CA, C, CB: the pseudo-β (CA for glycine) with its mask, the unit vector of
    every CA in each residue's backbone frame (``e1 = (C − CA)/(|C − CA| + ε)``, ``e2`` the normalised N − CA
    component orthogonal to it, ``ε = 1e-6`` also in the vector norm) and the frame mask by atom presence.
    """
    nitrogen, alpha, carbon, beta = positions.unbind(dim=-2)
    nitrogen_mask, alpha_mask, carbon_mask, beta_mask = mask.unbind(dim=-1)
    glycine = residue == TOKEN_INDEX["G"]
    pseudo_beta = torch.where(glycine[..., None], alpha, beta)
    pseudo_beta_mask = torch.where(glycine, alpha_mask, beta_mask)
    first, second = carbon - alpha, nitrogen - alpha
    e1 = first / (torch.linalg.vector_norm(first, dim=-1, keepdim=True) + 1e-6)
    e2 = second - (second * e1).sum(dim=-1, keepdim=True) * e1
    e2 = e2 / (torch.linalg.vector_norm(e2, dim=-1, keepdim=True) + 1e-6)
    rotation = torch.stack((e1, e2, torch.linalg.cross(e1, e2)), dim=-1)
    local = torch.einsum("...ilk,...ijl->...ijk", rotation, alpha[..., None, :, :] - alpha[..., :, None, :])
    unit_vector = local / (torch.linalg.vector_norm(local, dim=-1, keepdim=True) + 1e-6)
    return pseudo_beta, pseudo_beta_mask, unit_vector, nitrogen_mask * alpha_mask * carbon_mask


def _polymer_kinds(context: PreparationContext) -> NDArray[np.uint8]:
    r"""Identify residue tokens which support structural-token splitting."""
    system = context.structure.system
    component = context.slots.layout.token_component
    instance = pointer_to_index(system.instance_component_ptr)[component]
    entity = system.instance_entity[instance]
    polymer = known(system.entity_type_state[entity]) & (system.entity_type[entity] == EntityType.POLYMER)
    kind = system.component_monomer_type[component]
    component_names = system.text("component", system.component_symbol[component])
    admitted = {
        MonomerType.PROTEIN: (*[AMINO_ACID_ONE_TO_THREE[token] for token in STANDARD_AMINO_ACID_TOKENS], "UNK"),
        MonomerType.RNA: (*[token.removeprefix("RNA_") for token in STANDARD_RNA_TOKENS], "N"),
        MonomerType.DNA: (*["D" + token.removeprefix("DNA_") for token in STANDARD_DNA_TOKENS], "DN"),
    }
    standard = np.zeros(len(component), dtype=bool)
    for monomer, names in admitted.items():
        standard |= (kind == monomer) & np.isin(component_names, names)
    return np.where(polymer & standard, kind, MonomerType.NONE).astype(np.uint8)


def _structural_groups(
    slots: NDArray[np.int64], names: NDArray[np.str_], monomer: int, component: str
) -> tuple[tuple[OpenDDE2StructuralRole, NDArray[np.int64]], ...]:
    r"""Group atom slots into the structural roles applicable to one token."""
    role = OpenDDE2StructuralRole
    if len(slots) == 1 or monomer == MonomerType.NONE:
        return ((role.ATOM, slots),)
    if monomer == MonomerType.PROTEIN:
        backbone = np.isin(names[slots], ("N", "CA", "C", "O", "OXT"))
        first, second = role.PROTEIN_BACKBONE, role.PROTEIN_SIDECHAIN
        if component == "GLY":
            return ((first, slots),)
    else:
        backbone = np.isin(
            names[slots],
            ("P", "OP1", "OP2", "OP3", "O1P", "O2P", "O3P", "O5T", "O3T")
            + tuple(
                f"{atom}{suffix}"
                for suffix in ("'", "*")
                for atom in ("O5", "C5", "C4", "O4", "C3", "O3", "C2", "O2", "C1")
            ),
        )
        first, second = (
            (role.DNA_BACKBONE, role.DNA_BASE) if monomer == MonomerType.DNA else (role.RNA_BACKBONE, role.RNA_BASE)
        )
    if not backbone.any() or backbone.all():
        return ((first, slots),)
    return (first, slots[backbone]), (second, slots[~backbone])


def _polymer_neighbours(
    context: PreparationContext, kinds: NDArray[np.uint8], chain: NDArray[np.int64]
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    r"""Find connected previous and following parent tokens within each polymer chain."""
    system = context.structure.system
    component = context.slots.layout.token_component
    names = system.reference_atom_names()
    atom_parent = np.full(len(names), -1, dtype=np.int64)
    present = context.slots.atom >= 0
    atom_parent[context.slots.atom[present]] = context.slots.token[present]
    previous = np.full(len(component), -1, dtype=np.int64)
    following = previous.copy()
    covalent = known(system.bond_kind_state) & (system.bond_kind == BondKind.COVALENT)
    for left, right in system.edge_index[:, covalent].T.tolist():
        a, b = sorted((atom_parent[left], atom_parent[right]))
        if a < 0 or a == b or kinds[a] == MonomerType.NONE or kinds[a] != kinds[b] or chain[a] != chain[b]:
            continue
        ends = {names[left], names[right]}
        linked = (
            ends == {"C", "N"}
            if kinds[a] == MonomerType.PROTEIN
            else "P" in ends and bool(ends & {"O3'", "O3*", "O3T"})
        )
        if linked:
            following[a], previous[b] = b, a
    adjacent = (
        (kinds[:-1] != MonomerType.NONE)
        & (kinds[:-1] == kinds[1:])
        & (chain[:-1] == chain[1:])
        & (np.diff(component) == 1)
        & (following[:-1] < 0)
        & (previous[1:] < 0)
    )
    leading = np.flatnonzero(adjacent)
    following[leading], previous[leading + 1] = leading + 1, leading
    return previous, following


def _structural_input(residue: OpenDDE2ResidueInput, context: PreparationContext) -> OpenDDE2Input:
    r"""Build the structural-token axis and map each atom to its structural token."""
    system = context.structure.system
    slots = context.slots
    component = slots.layout.token_component
    chain = pointer_to_index(system.instance_component_ptr)[component]
    kinds = _polymer_kinds(context)
    previous, following = _polymer_neighbours(context, kinds, chain)
    material = system.text("component", system.component_symbol)
    atom_names = system.reference_atom_names()[slots.atom]
    boundaries = np.searchsorted(slots.token, np.arange(len(component) + 1))
    atom_token = np.empty(len(slots.atom), dtype=np.int64)
    roles: list[int] = []
    parent_indices: list[int] = []
    for parent, (start, end) in enumerate(zip(boundaries[:-1], boundaries[1:])):
        entries = np.arange(start, end, dtype=np.int64)
        for role, group in _structural_groups(entries, atom_names, kinds[parent], material[component[parent]]):
            index = len(parent_indices)
            atom_token[group] = index
            roles.append(int(role))
            parent_indices.append(parent)
    parents = np.asarray(parent_indices, dtype=np.int64)

    device = residue.atom_mask.device

    def indices(value: NDArray[np.int64] | list[int]) -> Tensor:
        return torch.as_tensor(value, device=device, dtype=torch.long)

    structural = OpenDDE2StructuralTokenInput(  # type: ignore[call-arg]
        parent_index=indices(parents),
        role_index=indices(roles),
        chain_index=indices(chain[parents]),
        previous_parent_index=indices(previous[parents]),
        next_parent_index=indices(following[parents]),
        batch_size=[],
    )
    return OpenDDE2Input(  # type: ignore[call-arg]
        residue=residue,
        structural=structural,
        structural_atom_to_token=indices(atom_token).unsqueeze(0),
        structural_token_index=torch.arange(len(parents), device=device).unsqueeze(0),
        batch_size=[],
    )


def _validate_distance_bound(value: float, name: str, *, allow_zero: bool) -> None:
    r"""Require a finite distance bound within the allowed range."""
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(value)
        or value < 0
        or (value == 0 and not allow_zero)
    ):
        fail("value_invalid", RequestRef(name, str(value)))


def _distance_constraint_features(
    system: MolecularSystem,
    layout: TokenLayout,
    pair_constraints: Sequence[OpenDDE2PairDistanceConstraint],
    site_constraints: Sequence[OpenDDE2SiteDistanceConstraint],
    *,
    feature_size: int,
    max_distance: float,
    dtype: torch.dtype = torch.float32,
) -> Tensor | None:
    r"""Encode symmetric pair intervals and directed site limits on the residue token axis."""
    if not pair_constraints and not site_constraints:
        return None

    num_tokens = len(layout.token_component)
    feature = torch.zeros(1, num_tokens, num_tokens, feature_size, dtype=dtype)
    pair_bounds: dict[tuple[int, int], tuple[float, float]] = {}
    for index, constraint in enumerate(pair_constraints):
        left = _constraint_tokens(system, layout, constraint.left, f"pair_constraints[{index}].left")
        right = _constraint_tokens(system, layout, constraint.right, f"pair_constraints[{index}].right")
        if constraint.max_distance > max_distance:
            fail("value_invalid", RequestRef(f"pair_constraints[{index}].max_distance", str(constraint.max_distance)))
        ref = RequestRef("pair_constraints", str(index))
        if not left.isdisjoint(right):
            fail("value_invalid", ref, invariant="disjoint_pair_selections")
        for first in left:
            for second in right:
                key = (min(first, second), max(first, second))
                lower, upper = pair_bounds.get(key, (0.0, max_distance))
                lower = max(lower, constraint.min_distance)
                upper = min(upper, constraint.max_distance)
                if lower > upper:
                    fail("value_invalid", ref, invariant="nonempty_distance_intersection")
                pair_bounds[key] = (lower, upper)
    if pair_bounds:
        rows, columns = torch.tensor(tuple(pair_bounds), dtype=torch.long).unbind(dim=-1)
        bounds = feature.new_tensor(tuple(pair_bounds.values())) / max_distance
        pair = torch.cat((torch.ones_like(bounds[:, :1]), bounds), dim=-1)
        feature[0, rows, columns, :3] = pair
        feature[0, columns, rows, :3] = pair

    claimed: set[int] = set()
    for index, site_constraint in enumerate(site_constraints):
        source = _constraint_tokens(system, layout, site_constraint.source, f"site_constraints[{index}].source")
        site = _constraint_tokens(system, layout, site_constraint.site, f"site_constraints[{index}].site")
        if site_constraint.max_distance > max_distance:
            ref = RequestRef(f"site_constraints[{index}].max_distance", str(site_constraint.max_distance))
            fail("value_invalid", ref)
        ref = RequestRef("site_constraints", str(index))
        if not source.isdisjoint(site):
            fail("value_invalid", ref, invariant="disjoint_site_selections")
        if not site.isdisjoint(claimed):
            fail("value_invalid", ref, invariant="one_constraint_per_site_token")
        claimed.update(site)
        rows = torch.tensor(sorted(source), dtype=torch.long).unsqueeze(1)
        columns = torch.tensor(sorted(site), dtype=torch.long)
        feature[0, rows, columns, 3] = 1.0
        feature[0, rows, columns, 4] = site_constraint.max_distance / max_distance
    return feature


def _constraint_tokens(
    system: MolecularSystem,
    layout: TokenLayout,
    endpoints: Sequence[_DistanceEndpoint],
    argument: str,
) -> set[int]:
    r"""Resolve one selection to the residue tokens that represent its structure references."""
    tokens: set[int] = set()
    for endpoint in endpoints:
        if isinstance(endpoint, AtomSite):
            atom = int(system.atom_index([endpoint])[0])
            if atom < 0:
                fail("request_invalid_positions", RequestRef(argument, str(endpoint)))
            token = int(layout.atom_token[atom])
            if token < 0 or layout.token_centre_atom[token] != atom:
                fail("request_invalid_positions", StructureRef(atom=atom), argument=argument, reason="not_token_centre")
            tokens.add(token)
            continue

        if isinstance(endpoint, ComponentRef):
            component = int(system.component_index([endpoint])[0])
            selected = np.flatnonzero(layout.token_component == component)
        else:
            instance = int(system.instance_index([endpoint])[0])
            token_instance = pointer_to_index(system.instance_component_ptr)[layout.token_component]
            selected = np.flatnonzero(token_instance == instance)
        if not selected.size:
            fail("request_invalid_positions", RequestRef(argument, str(endpoint)))
        tokens.update(selected.tolist())
    if not tokens:
        fail("value_invalid", RequestRef(argument, "empty"), invariant="nonempty_token_selection")
    return tokens


@dataclass(frozen=True)
class OpenDDE2PairDistanceConstraint:
    r"""
    Set a distance interval for every pair of tokens across two selections.

    A chain ID selects the entire instance. A component selects all of its tokens.
    An atom endpoint selects the token centred on that atom.

    Attributes:
        left: First token selection.
        right: Second token selection.
        max_distance: Upper distance bound in angstroms, within the model's configured limit.
        min_distance: Lower distance bound in angstroms, defaulting to zero.
    """

    left: tuple[_DistanceEndpoint, ...]
    right: tuple[_DistanceEndpoint, ...]
    max_distance: float
    min_distance: float = 0.0

    def __post_init__(self) -> None:
        _validate_distance_bound(self.max_distance, "max_distance", allow_zero=False)
        _validate_distance_bound(self.min_distance, "min_distance", allow_zero=True)
        if self.min_distance > self.max_distance:
            fail("value_invalid", RequestRef("min_distance", str(self.min_distance)), max_distance=self.max_distance)


@dataclass(frozen=True)
class OpenDDE2SiteDistanceConstraint:
    r"""
    Set an upper distance bound from each site token to its nearest source token.

    A chain ID selects the entire instance. A component selects all of its tokens.
    An atom endpoint selects the token centred on that atom.

    Attributes:
        source: Candidate source tokens.
        site: Site tokens that each receive the upper bound.
        max_distance: Upper distance bound in angstroms, within the model's configured limit.
    """

    source: tuple[_DistanceEndpoint, ...]
    site: tuple[_DistanceEndpoint, ...]
    max_distance: float

    def __post_init__(self) -> None:
        _validate_distance_bound(self.max_distance, "max_distance", allow_zero=False)
