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

r"""Input preparation for OFAntibody."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Self, cast

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from ...chemistry.definitions import ComponentLibrary, get_component
from ...data.molecular import (
    AtomSite,
    BondKind,
    ComponentRef,
    EntityType,
    MolecularSystem,
    MonomerType,
    ReferenceSource,
)
from ...data.structure import Structure
from ...data.tokenization import CLASS_MONOMER, TOKEN_INDEX, TOKENS, TokenLayout, token_classes
from ...data.validation import pointer_to_index
from ...errors import RequestRef, StructureRef, fail
from ...functions.geometry import uniform_random_rotation
from ...msa import MSA, MsaCollection, msa_rows, pair_msas
from ...provenance import Records, known
from ..base import Processor
from ..conditions import Hotspot
from ..design import PositionSelection, resolve_positions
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
)
from ..processing import preparation_generator, project_model_coordinates, project_model_features
from ..targets import StructureTarget, SymmetryPolicy, TruthState, prepare_target
from .config import OFAntibodyAtomFeaturesConfig, OFAntibodyProcessorConfig, OFAntibodyTemplateMode
from .model import OFAntibodyInput, OFAntibodyModel, OFAntibodyStructureTarget

if TYPE_CHECKING:
    from ..base import Model

_PROTEIN, _RNA, _DNA, _NONE = MonomerType.PROTEIN, MonomerType.RNA, MonomerType.DNA, MonomerType.NONE
_NUCLEIC_CENTRE = "C1'"
_GAP = TOKEN_INDEX["-"]
GENERATED_ATOMS = ("N", "CA", "C", "O")
GENERATED_TEMPLATE = "GLY"

OFANTIBODY_LAYOUT = LayoutTable(
    family="ofantibody",
    monomer_types={_PROTEIN: 0, _RNA: 1, _DNA: 2},
    residue_slots=None,
    monomer_slots=None,
    hydrogens="exclude",
    per_atom_components="nonstandard",
    exclude_designated_leaving=False,
    centre_atom={_PROTEIN: "CA", _RNA: _NUCLEIC_CENTRE, _DNA: _NUCLEIC_CENTRE},
    frame_atoms={
        _PROTEIN: ("N", "CA", "C"),
        _RNA: ("C1'", "C3'", "C4'"),
        _DNA: ("C1'", "C3'", "C4'"),
    },
    representative={
        TOKEN_INDEX[token]: name
        for token, name in (
            ("G", "CA"),
            *((f"{kind}_{base}", "C4") for kind in ("RNA", "DNA") for base in "AG"),
            *((f"RNA_{base}", "C2") for base in "CU"),
            *((f"DNA_{base}", "C2") for base in "CT"),
        )
    },
    representative_default={_PROTEIN: "CB", _RNA: "C1'", _DNA: "C1'"},
    exclude_water=True,
    exclude_unknown_ligands=True,
    standard_components=UPSTREAM_STANDARD_PROTENIX,
)
OFANTIBODY_GATING = GatingPolicy(
    required_states=frozenset({"atomic_number"}),
    allow_ambiguous_asx_glx=True,
    allow_unresolved_protonation=True,
    allow_unresolved_attachments=True,
)
OFANTIBODY_SYMMETRY = SymmetryPolicy(components="ligands", resonance=False, pin_unobserved=True)


class OFAntibodyProcessor(Processor):
    r"""
    Prepare structures for OFAntibody.

    Args:
        config: Input-processing configuration. Defaults to a new instance of ``config_class``.
        device: Device of the prepared tensors. ``None`` selects CPU.
        dtype: Floating-point dtype of the prepared tensors. ``None`` selects ``torch.float32``.
        seed: Optional override for the reference-conformer seed.

    Notes:
        Retains the supplied configuration instance when ``seed`` is ``None``.
        Copies a supplied configuration before applying an explicit seed.
    """

    config_class = OFAntibodyProcessorConfig
    config: OFAntibodyProcessorConfig

    def __init__(
        self,
        config: OFAntibodyProcessorConfig | None = None,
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
        model: OFAntibodyModel,
        *,
        template: OFAntibodyTemplateMode = OFAntibodyProcessorConfig.template,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> Self:
        r"""
        Construct a processor with input features matching the model.

        Args:
            model: Model whose configuration determines the input feature layout.
            template: Intra-group framework distogram mode.
            device: Device of the prepared tensors. ``None`` selects CPU.
            dtype: Floating-point dtype of the prepared tensors. ``None`` selects ``torch.float32``.

        Returns:
            A processor with the matching input feature layout.
        """
        config = cls.config_class(
            template=template,
            multiclass=model.config.multiclass,
            atom_features=model.config.atom_features.dict(),
        )
        return cls(config, device=device, dtype=dtype)

    def validate_model_input_layout(self, model: Model) -> None:
        r"""Require the processor and model to agree on the input feature layout."""
        config = cast(OFAntibodyModel, model).config
        if self.config.multiclass != config.multiclass:
            fail(
                "value_invalid",
                RequestRef("multiclass", str(self.config.multiclass)),
                model_multiclass=config.multiclass,
            )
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
        design: PositionSelection = PositionSelection(),
        msa: Mapping[str, MSA] | MsaCollection | None = None,
        hotspots: Sequence[Hotspot] = (),
        structure_groups: Mapping[str, int] | None = None,
        arm_routes: Mapping[str, int] | None = None,
        template: OFAntibodyTemplateMode | None = None,
        filter_by_occupancy: bool = True,
        library: ComponentLibrary | None = None,
        generator: np.random.Generator | None = None,
    ) -> PreparedInput[OFAntibodyInput]:
        r"""
        Prepare model features from one structure.

        Conditioned atoms use reference charges. Generated CDR backbone slots encode zero charge.

        Args:
            structure: Complex containing conditioned antigen/framework residues and CDR placeholders.
            design: CDR protein positions to generate.
            msa: MSA pools by instance, an exact plan, or ``None``. ``None`` uses
                the upstream single-row dummy MSA with designed positions masked to gap.
            hotspots: Antigen epitope residue/atom hotspot annotations.
            structure_groups: Optional mapping from instance ID to positive integer structure group.
                When ``None``, instances without designed positions default to group ``1`` (antigen)
                and instances with designed positions default to group ``2`` (antibody), masking all
                cross-group antigen--antibody pair distograms while retaining intra-group distograms.
            arm_routes: Optional mapping from instance ID to integer route ID. Requires ``multiclass=True``.
            template: Optional per-call override of ``"rigid"`` or ``"flex"`` framework distogram mode.
            filter_by_occupancy: Whether atoms with a known occupancy at or below zero are treated as unobserved.
            library: Optional CCD library override for ``GLY`` backbone reference coordinates.
            generator: Optional NumPy generator used for reference-conformer rigid augmentation.

        Returns:
            The prepared input for generating coordinates in a new SE(3) frame. The
                regeneration scope covers the entire docked complex.

        Raises:
            InvalidRequestError: Nonempty ``arm_routes`` are supplied when ``multiclass=False``.
        """
        active_template: OFAntibodyTemplateMode = self.config.template if template is None else template
        if active_template not in ("rigid", "flex"):
            fail("value_invalid", RequestRef("template", str(active_template)))
        if arm_routes and not self.config.multiclass:
            fail("value_invalid", RequestRef("arm_routes", "requires multiclass=True"))

        system = structure.system
        designed = np.zeros(len(system.component_symbol), dtype=bool)
        selected_positions = resolve_positions(structure, design, allowed=designable_components(system))
        designed[selected_positions] = True

        hotspot_levels = _hotspot_component_levels(structure, hotspots, multiclass=self.config.multiclass)
        layout = token_layout(
            system,
            OFANTIBODY_LAYOUT,
            atom_mask=_addressed_atoms(system, designed),
        )
        slots = slot_map(system, layout, OFANTIBODY_LAYOUT)
        accepted = gate(structure, slots, OFANTIBODY_GATING)

        atom_component = pointer_to_index(system.component_atom_ptr)
        template_rows = (slots.atom >= 0) & designed[atom_component[np.maximum(slots.atom, 0)]]
        reference_slots = SlotMap(np.where(template_rows, -1, slots.atom), slots.token, slots.layout, slots.unaddressed)
        references, charges, sources, reference_records = reference_conformer_features(
            structure,
            reference_slots,
            embed=missing_reference(system) & ~designed,
            seed=self.seed,
        )
        if np.any(template_rows):
            references = _substitute_gly_backbone(system, slots, template_rows, references, library=library)
            sources = sources.copy()
            sources[template_rows] = ConformerSource.REFERENCE

        tokens, losses = model_tokens(system, layout)
        tokens = remap_asx_glx_tokens(system, layout, tokens)
        generated = designed[layout.token_component]
        available = _available(structure, filter_by_occupancy)

        plan = _msa_plan(msa, system, layout)
        # OFAntibody uses a wider seed range for its seeded preparation sequence.
        torch_gen = (
            preparation_generator(generator, seed_limit=2**63 - 1) if self.config.augment_reference_positions else None
        )
        features = _features(
            structure,
            slots,
            tokens,
            generated,
            references,
            charges,
            sources,
            plan,
            atom_features_config=self.config.atom_features,
            hotspot_levels=hotspot_levels[layout.token_component],
            structure_groups=structure_groups,
            arm_routes=arm_routes,
            template=active_template,
            multiclass=self.config.multiclass,
            augment=self.config.augment_reference_positions,
            available=available,
            generator=torch_gen,
            device=self.device,
            dtype=self.dtype,
        )
        substituted = component_records("design_reference_substituted", np.flatnonzero(designed))
        conformer_state = _conformer_sources(system, slots, sources)
        return PreparedInput(
            OFAntibodyInput(**features, batch_size=[1]),  # type: ignore[call-arg]
            PreparationContext(
                structure,
                slots,
                RegenerationScope.all(system),
                PreparationRecord(
                    Records.concat(
                        (component_records("encoding_loss", losses.component), accepted, reference_records, substituted)
                    ),
                    conformer_state,
                ),
                spec=self.preparation_spec,
            ),
        )

    def prepare_target(
        self,
        target: Structure,
        *,
        prepared: PreparedInput[OFAntibodyInput],
    ) -> OFAntibodyStructureTarget:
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
        truth = prepare_target(
            prepared,
            target,
            symmetry=OFANTIBODY_SYMMETRY,
        )
        return self._target_tensors(prepared, truth)

    def _target_tensors(
        self, prepared: PreparedInput[OFAntibodyInput], target: StructureTarget
    ) -> OFAntibodyStructureTarget:
        r"""The model's tensor target: canonical truth and its observed mask on the full atom axis."""
        del prepared
        observed = torch.from_numpy(target.truth == TruthState.OBSERVED)
        return OFAntibodyStructureTarget(  # type: ignore[call-arg]
            coordinates=project_model_coordinates(
                torch.from_numpy(target.coordinates.copy()), observed, feature="OFAntibody truth"
            )
            .to(self.device)
            .unsqueeze(0),
            coordinate_mask=observed.to(self.device).unsqueeze(0),
            batch_size=[1],
        )

    @property
    def seed(self) -> int:
        r"""Seed used to embed missing reference conformers."""
        return self.config.seed

    @seed.setter
    def seed(self, seed: int) -> None:
        self.config.seed = seed


def designable_components(system: MolecularSystem) -> NDArray[np.bool_]:
    r"""Per component, whether OFAntibody can generate its backbone (protein monomers only)."""
    return CLASS_MONOMER[token_classes(system).token] == _PROTEIN


def _addressed_atoms(system: MolecularSystem, designed: NDArray[np.bool_]) -> NDArray[np.bool_]:
    r"""Keep all heavy atoms on conditioned components and only N/CA/C/O on generated protein positions."""
    atom_component = pointer_to_index(system.component_atom_ptr)
    names = system.reference_atom_names()
    mask = np.ones(len(names), dtype=bool)
    designed_atoms = designed[atom_component]
    if np.any(designed_atoms):
        mask[designed_atoms] = np.isin(names[designed_atoms], GENERATED_ATOMS)
        for comp in np.flatnonzero(designed).tolist():
            comp_atoms = np.flatnonzero((atom_component == comp) & mask)
            if len(comp_atoms) != len(GENERATED_ATOMS):
                fail("model_capacity", StructureRef(component=comp), reason="missing_backbone_atoms")
    return mask


def _substitute_gly_backbone(
    system: MolecularSystem,
    slots: SlotMap,
    template_rows: NDArray[np.bool_],
    references: NDArray[np.float64],
    *,
    library: ComponentLibrary | None,
) -> NDArray[np.float64]:
    definition = get_component(GENERATED_TEMPLATE, library=library)
    if definition.reference_source not in (ReferenceSource.IDEAL, ReferenceSource.MODEL):
        fail("prepare_reference_missing", RequestRef("component_id", GENERATED_TEMPLATE))
    rows = [definition.atom_names.index(name) for name in GENERATED_ATOMS]
    gly_coordinates = dict(zip(GENERATED_ATOMS, definition.reference[rows].astype(np.float64), strict=True))
    atom = np.maximum(slots.atom, 0)
    names = system.reference_atom_names()[atom]
    updated = references.copy()
    for row in np.flatnonzero(template_rows).tolist():
        updated[row] = gly_coordinates[str(names[row])]
    return updated


def _conformer_sources(system: MolecularSystem, slots: SlotMap, sources: NDArray[np.uint8]) -> NDArray[np.uint8]:
    conformers = np.zeros(len(system.component_symbol), dtype=np.uint8)
    bound = slots.atom >= 0
    conformers[pointer_to_index(system.component_atom_ptr)[slots.atom[bound]]] = sources[bound]
    return conformers


def _available(structure: Structure, filter_by_occupancy: bool) -> NDArray[np.bool_]:
    available = structure.coordinate_mask.copy()
    if filter_by_occupancy:
        unoccupied = known(structure.occupancy_state) & (structure.occupancy <= 0)
        available &= ~unoccupied
    return available


def _hotspot_component_levels(
    structure: Structure,
    hotspots: Sequence[Hotspot],
    *,
    multiclass: bool,
) -> NDArray[np.float64]:
    system = structure.system
    atom_component = pointer_to_index(system.component_atom_ptr)
    levels = np.zeros(len(system.component_symbol), dtype=np.float64)
    for route_idx, hotspot in enumerate(hotspots, start=1):
        value = float(route_idx if multiclass else 1)
        for endpoint in hotspot.residues:
            if isinstance(endpoint, ComponentRef):
                comp = int(system.component_index([endpoint])[0])
                if comp < 0:
                    fail("request_invalid_positions", RequestRef("hotspots", str(endpoint)))
                levels[comp] = value
            elif isinstance(endpoint, AtomSite):
                atom = int(system.atom_index([endpoint])[0])
                if atom < 0:
                    fail("request_invalid_positions", RequestRef("hotspots", str(endpoint)))
                levels[int(atom_component[atom])] = value
            else:
                fail("request_invalid_positions", RequestRef("hotspots", str(endpoint)))
    return levels


def _reference_positions(
    references: NDArray[np.float64],
    space: NDArray[np.int64],
    *,
    augment: bool,
    dtype: torch.dtype,
    generator: torch.Generator | None,
) -> Tensor:
    spaces, group = np.unique(space, return_inverse=True)
    sums = np.zeros((len(spaces), 3), dtype=np.float64)
    np.add.at(sums, group, references)
    counts = np.bincount(group, minlength=len(spaces)).clip(min=1)
    centred = references - (sums / counts[:, None])[group]
    positions = torch.from_numpy(centred).to(torch.promote_types(dtype, torch.float32))
    if augment and len(spaces):
        translation = torch.empty(len(spaces), 3, dtype=positions.dtype).uniform_(-1.0, 1.0, generator=generator)
        rotation = uniform_random_rotation(len(spaces), dtype=positions.dtype, generator=generator)
        index = torch.from_numpy(group)
        positions = torch.einsum("aj,akj->ak", positions + translation[index], rotation[index])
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
    frames = slot_of[token_frames(system, layout, OFANTIBODY_LAYOUT)]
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


def _msa_plan(
    msa: Mapping[str, MSA] | MsaCollection | None,
    system: MolecularSystem,
    layout: TokenLayout,
) -> MsaCollection | None:
    if msa is None:
        return None
    return msa if isinstance(msa, MsaCollection) else pair_msas(msa, system, layout)


def _unpaired_plan(plan: MsaCollection) -> MsaCollection:
    r"""
    The same pools with one row per unpaired row of each pool: the rows OFAntibody's profile is taken over.

    The plan is as deep as the deepest pool, so a shallower pool's columns are gaps below its own rows; the statistic
    reads each column over that pool's own depth.
    """
    depth = max(len(pool.unpaired_sequences) for pool in plan.msas)
    pairing = np.full((depth, len(plan.msas)), -1, dtype=np.int64)
    for column, pool in enumerate(plan.msas):
        pairing[: len(pool.unpaired_sequences), column] = np.arange(len(pool.unpaired_sequences))
    paired = np.zeros(pairing.shape, dtype=bool)
    pairing[0] = 0
    paired[0] = True
    return MsaCollection(plan.msas, pairing, paired, plan.target_instance_ids)


def _msa_features(
    plan: MsaCollection | None,
    system: MolecularSystem,
    layout: TokenLayout,
    tokens: NDArray[np.int64],
    generated: NDArray[np.bool_],
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float64], NDArray[np.float64]]:
    count = len(tokens)
    identity = np.where(generated, _GAP, tokens)
    if plan is None:
        return (
            identity[None].astype(np.int64),
            np.zeros((1, count), dtype=np.int64),
            np.eye(len(TOKENS))[identity],
            np.zeros(count, dtype=np.float64),
        )
    spread = msa_rows(plan, system, layout, rna_t_as_unknown=True)
    rows = spread.token.astype(np.int64).copy()
    deletions = spread.deletions.astype(np.int64).copy()
    unpaired = msa_rows(_unpaired_plan(plan), system, layout, rna_t_as_unknown=True)
    pool_depth = np.array([len(pool.unpaired_sequences) for pool in plan.msas])
    depth = np.where(unpaired.column < 0, 1, pool_depth[unpaired.column])
    read = np.arange(len(unpaired.token))[:, None] < depth[None, :]
    profile = (np.eye(len(TOKENS))[unpaired.token] * read[..., None]).sum(axis=0) / depth[:, None]
    unovered = unpaired.column < 0
    if np.any(unovered):
        profile[unovered] = np.eye(len(TOKENS))[identity[unovered]]
    mean = np.where(read, unpaired.deletions, 0).sum(axis=0) / depth
    mean[unovered] = 0.0
    profile[generated] = np.eye(len(TOKENS))[_GAP]
    return (
        np.where(generated, _GAP, rows),
        np.where(generated, 0, deletions),
        profile,
        np.where(generated, 0.0, mean),
    )


def _token_bonds(system: MolecularSystem, layout: TokenLayout, generated: NDArray[np.bool_]) -> NDArray[np.float64]:
    r"""Covalent inter-token edges excluding inter-component polymer-polymer bonds and generated CDR tokens."""
    s = system.arrays()
    count = len(layout.token_component)
    first, second = s["edge_index"].astype(np.int64)
    component = pointer_to_index(s["component_atom_ptr"])
    left, right = component[first], component[second]
    instance = pointer_to_index(s["instance_component_ptr"])
    entity = s["instance_entity"][instance]
    polymer = known(s["entity_type_state"][entity]) & (s["entity_type"][entity] == EntityType.POLYMER)
    polymer_inter = (left != right) & polymer[left] & polymer[right]
    covalent = known(s["bond_kind_state"]) & (s["bond_kind"] == BondKind.COVALENT)
    a, b = layout.atom_token[first], layout.atom_token[second]
    valid = (a >= 0) & (b >= 0) & (a != b)
    unmasked = np.zeros_like(valid)
    unmasked[valid] = ~(generated[a[valid]] | generated[b[valid]])
    linked = covalent & ~polymer_inter & valid & unmasked
    bonds = np.zeros((count, count), dtype=np.float64)
    bonds[a[linked], b[linked]] = 1.0
    bonds[b[linked], a[linked]] = 1.0
    return bonds


def _resolve_token_groups(
    system: MolecularSystem,
    token_instance: NDArray[np.int64],
    generated: NDArray[np.bool_],
    structure_groups: Mapping[str, int] | None,
) -> NDArray[np.int64]:
    instance_names = [str(x) for x in system.text("instance", system.instance_symbol).tolist()]
    num_instances = len(instance_names)
    instance_has_design = np.zeros(num_instances, dtype=bool)
    if len(generated):
        instance_has_design[np.unique(token_instance[generated])] = True
    if structure_groups is None:
        instance_group = np.where(instance_has_design, 2, 1).astype(np.int64)
        return instance_group[token_instance]
    unknown = sorted(set(structure_groups) - set(instance_names))
    if unknown:
        fail("request_invalid_positions", RequestRef("structure_groups", unknown[0]))
    instance_group = np.zeros(num_instances, dtype=np.int64)
    for idx, name in enumerate(instance_names):
        group_val = structure_groups.get(name, 2 if instance_has_design[idx] else 1)
        if group_val < 1:
            fail("value_invalid", RequestRef("structure_groups", str(group_val)))
        instance_group[idx] = int(group_val)
    return instance_group[token_instance]


def _resolve_arm_mask(
    system: MolecularSystem,
    token_instance: NDArray[np.int64],
    generated: NDArray[np.bool_],
    arm_routes: Mapping[str, int] | None,
) -> NDArray[np.float64]:
    arm = np.zeros(len(generated), dtype=np.float64)
    if not arm_routes:
        arm[generated] = 1.0
        return arm
    instance_names = [str(x) for x in system.text("instance", system.instance_symbol).tolist()]
    unknown = sorted(set(arm_routes) - set(instance_names))
    if unknown:
        fail("request_invalid_positions", RequestRef("arm_routes", unknown[0]))
    for idx, name in enumerate(instance_names):
        if name in arm_routes:
            route_id = int(arm_routes[name])
            mask = (token_instance == idx) & generated
            arm[mask] = float(route_id)
    return arm


def _constraint_pair_tensors(
    structure: Structure,
    layout: TokenLayout,
    token_instance: NDArray[np.int64],
    generated: NDArray[np.bool_],
    available: NDArray[np.bool_],
    *,
    structure_groups: Mapping[str, int] | None,
    template: OFAntibodyTemplateMode,
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    count = len(layout.token_component)
    group_id = _resolve_token_groups(structure.system, token_instance, generated, structure_groups)
    centre_atoms = layout.token_centre_atom
    condition_mask = (~generated) & available[centre_atoms]

    if template == "flex":
        designed_instances = np.unique(token_instance[generated]) if np.any(generated) else np.zeros(0, dtype=np.int64)
        nontemplate = ~np.isin(token_instance, designed_instances)
    else:
        nontemplate = np.ones(count, dtype=bool)

    active_1d = condition_mask & nontemplate
    pair_mask = (group_id[:, None] == group_id[None, :]) & active_1d[:, None] & active_1d[None, :]
    distances = np.zeros((count, count), dtype=np.float64)
    if np.any(active_1d):
        coordinates = np.where(available[centre_atoms, None], structure.coordinates[centre_atoms], 0.0)
        raw = np.linalg.norm(coordinates[:, None, :] - coordinates[None, :, :], axis=-1)
        distances = np.where(pair_mask, raw, 0.0)
    return distances, pair_mask


def _representative_slots(
    system: MolecularSystem,
    layout: TokenLayout,
    slot_of: NDArray[np.int64],
    generated: NDArray[np.bool_],
) -> NDArray[np.int64]:
    r"""Conditioned tokens use standard Protenix representatives (CB/CA); generated 4-atom CDRs use CA."""
    rep_atoms = token_representatives(system, layout, OFANTIBODY_LAYOUT)
    rep_atoms[generated] = layout.token_centre_atom[generated]
    slots = slot_of[rep_atoms]
    if np.any(slots < 0):
        bad_token = int(np.flatnonzero(slots < 0)[0])
        bad_comp = int(layout.token_component[bad_token])
        fail("model_capacity", StructureRef(component=bad_comp), reason="rep_atom_missing")
    return slots


def _features(
    structure: Structure,
    slots: SlotMap,
    tokens: NDArray[np.int64],
    generated: NDArray[np.bool_],
    references: NDArray[np.float64],
    charges: NDArray[np.int8],
    sources: NDArray[np.uint8],
    plan: MsaCollection | None,
    *,
    atom_features_config: OFAntibodyAtomFeaturesConfig,
    hotspot_levels: NDArray[np.float64],
    structure_groups: Mapping[str, int] | None,
    arm_routes: Mapping[str, int] | None,
    template: OFAntibodyTemplateMode,
    multiclass: bool,
    augment: bool,
    available: NDArray[np.bool_],
    device: torch.device,
    dtype: torch.dtype,
    generator: torch.Generator | None,
) -> dict[str, Tensor]:
    system = structure.system
    s = system.arrays()
    layout = slots.layout
    atom = slots.atom
    num_atoms, num_tokens = len(atom), len(layout.token_component)
    atom_component = pointer_to_index(s["component_atom_ptr"])
    component_instance = pointer_to_index(s["instance_component_ptr"])
    token_instance = component_instance[layout.token_component]
    entity = s["instance_entity"].astype(np.int64)
    copy = system.instance_entity_ordinal
    polymer = known(s["entity_type_state"][entity]) & (s["entity_type"][entity] == EntityType.POLYMER)
    periods = system.instance_cyclic_period

    slot_of = np.full(len(s["atom_symbol"]), -1, dtype=np.int64)
    slot_of[atom] = np.arange(num_atoms)
    space = atom_component[atom]
    positions = _reference_positions(references, space, augment=augment, dtype=dtype, generator=generator)
    frame_atom_index, frame_mask = _frames(system, slots, positions, space)

    norm_names, norm_numbers = normalized_atom_identities(system, atom, mse_to_met=True, asx_glx=True)
    names = norm_names.tolist()
    unencodable = [name for name in names if len(name) > 4 or any(not 32 <= ord(character) < 96 for character in name)]
    if unencodable:
        fail("value_invalid", RequestRef("atom_name", unencodable[0]))
    characters = torch.tensor(
        [[ord(c) - 32 for c in name.ljust(4)] for name in names],
        dtype=torch.long,
    ).reshape(num_atoms, 4)
    atomic_number = torch.from_numpy(norm_numbers)
    reference_mask = torch.from_numpy(sources != ConformerSource.NONE)
    element_vocab_size = atom_features_config.element_vocab_size
    atom_name_vocab_size = atom_features_config.atom_name_vocab_size
    name_features = torch.nn.functional.one_hot(characters, atom_name_vocab_size)
    atom_features = torch.cat(
        (
            reference_mask[:, None].to(dtype=dtype),
            torch.nn.functional.one_hot(atomic_number - 1, element_vocab_size).to(dtype=dtype),
            name_features.reshape(num_atoms, 4 * atom_name_vocab_size).to(dtype=dtype),
        ),
        dim=-1,
    )

    identity = np.where(generated, TOKEN_INDEX["X"], tokens)
    design_features = generated[:, None].astype(np.float64)
    msa_rows_arr, deletions, profile, deletion_mean = _msa_features(plan, system, layout, tokens, generated)

    scalars = [deletion_mean[:, None], hotspot_levels[:, None]]
    if multiclass:
        scalars.append(_resolve_arm_mask(system, token_instance, generated, arm_routes)[:, None])
    token_features = np.concatenate(
        (np.eye(len(TOKENS))[identity], profile, *scalars),
        axis=1,
    )

    constraint_distances, constraint_pair_mask = _constraint_pair_tensors(
        structure,
        layout,
        token_instance,
        generated,
        available,
        structure_groups=structure_groups,
        template=template,
    )
    representative = _representative_slots(system, layout, slot_of, generated)
    residue_index = np.where(
        polymer[token_instance],
        layout.token_component - s["instance_component_ptr"][token_instance],
        0,
    )

    raw_tensors: dict[str, Tensor] = {
        "token_mask": torch.ones(num_tokens, dtype=torch.bool),
        "residue_index": torch.from_numpy(residue_index.astype(np.int64)),
        "chain_index": torch.from_numpy(token_instance.astype(np.int64)),
        "entity_index": torch.from_numpy(entity[token_instance]),
        "symmetry_index": torch.from_numpy(copy[token_instance]),
        "token_index": torch.arange(num_tokens, dtype=torch.long),
        "cyclic_period": torch.from_numpy(periods[token_instance]),
        "token_features": torch.from_numpy(token_features),
        "design_features": torch.from_numpy(design_features),
        "token_bonds": torch.from_numpy(_token_bonds(system, layout, generated)),
        "atom_features": atom_features,
        "atom_to_token": torch.from_numpy(slots.token.copy()),
        "atom_token_index": torch.from_numpy(atom_token_index(system, slots, OFANTIBODY_LAYOUT)),
        "atom_mask": torch.ones(num_atoms, dtype=torch.bool),
        "atom_is_polymer": torch.from_numpy(polymer[component_instance[space]]),
        "reference_positions": project_model_coordinates(
            positions, reference_mask, dtype=dtype, feature="OFAntibody prepared reference positions"
        ),
        "reference_space_id": torch.from_numpy(space.astype(np.int64)),
        "reference_mask": reference_mask,
        "reference_charges": torch.from_numpy(charges).to(dtype=dtype)[:, None],
        "constraint_distances": torch.from_numpy(constraint_distances),
        "constraint_pair_mask": torch.from_numpy(constraint_pair_mask),
        "msa_tokens": torch.from_numpy(msa_rows_arr),
        "msa_deletion_counts": torch.from_numpy(deletions),
        "msa_mask": torch.ones(msa_rows_arr.shape, dtype=torch.bool),
        "token_representative_atom_index": torch.from_numpy(representative),
        "frame_atom_index": frame_atom_index,
        "frame_mask": frame_mask,
        "atom_index": torch.from_numpy(slots.atom.copy()),
    }

    placed: dict[str, Tensor] = {}
    for name, value in raw_tensors.items():
        if value.is_floating_point() and name != "reference_positions":
            value = project_model_features(
                value, torch.ones_like(value, dtype=torch.bool), dtype=dtype, feature=f"OFAntibody prepared {name}"
            )
        placed[name] = value.to(device=device).unsqueeze(0)
    return placed
