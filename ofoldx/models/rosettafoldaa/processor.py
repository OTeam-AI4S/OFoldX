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

r"""Input preparation for RoseTTAFold All-Atom."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import permutations
from typing import Any, Self, cast

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from torch import Tensor

from ...chemistry.payload import ChemistryProfile
from ...chemistry.profile import (
    NTOTAL,
    NTOTALDOFS,
    canonical_chemistry_rows,
    element_chemistry_row_start,
    element_class_count,
    get_chem_data,
)
from ...chemistry.topology import (
    atom_frames,
    bond_distances,
    bond_graph,
    same_chain_from_bonds,
    standardize_dihedral_retain_first,
)
from ...data.molecular import BondKind, MonomerType
from ...data.structure import Structure
from ...data.tokenization import (
    CLASS_MONOMER,
    STANDARD_AMINO_ACID_TOKENS,
    TOKEN_INDEX,
    TOKENS,
    TokenLayout,
)
from ...data.validation import pointer_to_index
from ...errors import RequestRef, StructureRef, fail
from ...functions.atom.coordinates import template_frame_coordinates
from ...functions.chemistry import is_nucleic_token
from ...functions.geometry import dihedral_angle, uniform_random_rotation
from ...functions.kinematics.allatom import template_pair_features
from ...msa import MSA, MsaCollection, msa_rows, pair_msas
from ...provenance import Records, known
from ...templates import Template, resolve_template, template_alignment_frames
from ...templates.coordinates import center_template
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
from ..processing import preparation_generator, project_model_features
from ..targets import SymmetryPolicy, TruthState, prepare_target
from .config import RosettaFoldAAProcessorConfig
from .model import (
    RosettaFoldAACoordinateConverter,
    RosettaFoldAAInput,
    RosettaFoldAAModel,
    RosettaFoldAAStructureTarget,
)

#: Maximum topological bond distance used when clipping missing connectivity.
_MAX_BOND_DISTANCE = 8.0
_UNKNOWN_TOKEN = TOKEN_INDEX["X"]
_GAP_TOKEN = TOKEN_INDEX["-"]
_ATOM_SLOT = 1


class RosettaFoldAAProcessor(Processor):
    r"""
    Prepare protein, nucleic-acid, and small-molecule complexes for RoseTTAFold All-Atom.

    Args:
        config: Input-processing configuration. Defaults to a new instance of ``config_class``.
        device: Device of the prepared tensors. ``None`` selects CPU.
        dtype: Floating-point dtype of the prepared tensors. ``None`` selects ``torch.float32``.
        seed: Optional override for the reference-conformer embedding seed.

    Notes:
        Retains the supplied configuration instance when ``seed`` is ``None``.
        Copies a supplied configuration before applying an explicit seed.

        Standard protein, RNA, and DNA residues are prepared as residue tokens with the
        shared 36-atom chemical slot table. Non-standard and non-polymer components are
        prepared as one token per heavy atom, with the atom coordinate occupying slot 1 and
        its element identity carried separately in ``element_index``. Supplied MSAs
        are paired with ``pair_msas`` and capped at the configured depth; with no MSA the
        query sequence is used as the single latent and extra row. Supplied aligned
        ``Template`` evidence is realigned per chain; omitted templates use upstream blank
        template slots with noise and torsions.

        ``prepare_input`` returns one single-item dense batch. Batch prepared inputs
        with :func:`ofoldx.models.training.collate`; the shared collator uses the
        declared :class:`RosettaFoldAAInput` field metadata.
    """

    config_class = RosettaFoldAAProcessorConfig
    config: RosettaFoldAAProcessorConfig

    def __init__(
        self,
        config: RosettaFoldAAProcessorConfig | None = None,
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
        Construct a processor validated against a RoseTTAFold All-Atom model.

        Args:
            model: Model whose architecture the processor must match.
            device: Device of the prepared tensors. ``None`` selects CPU.
            dtype: Floating-point dtype of the prepared tensors. ``None`` selects ``torch.float32``.

        Returns:
            A processor with the matching loader configuration.
        """
        if not isinstance(model, RosettaFoldAAModel):
            fail("value_invalid", RequestRef("model", type(model).__name__))
        model_config = cast(RosettaFoldAAModel, model).config
        defaults = cls.config_class()
        config = cls.config_class(
            loader=model_config.loader.copy(),
            template_1d_channels=model_config.template_1d_channels,
            template_2d_channels=model_config.template_2d_channels,
            template_torsion_channels=model_config.template_torsion_channels,
            max_templates=min(defaults.max_templates, model_config.loader.num_templates),
        )
        processor = cls(config, device=device, dtype=dtype)
        processor.validate_model_input_layout(model)
        return processor

    def validate_model_input_layout(self, model: Model) -> None:
        r"""Require the model architecture and loader limits to match the prepared features."""
        if not isinstance(model, RosettaFoldAAModel):
            fail("value_invalid", RequestRef("model", type(model).__name__))
        model_config = cast(RosettaFoldAAModel, model).config
        model_loader = model_config.loader
        for name in ("num_templates", "max_latent_msa_rows", "max_extra_msa_rows"):
            expected = getattr(model_loader, name)
            actual = getattr(self.config.loader, name)
            if actual != expected:
                fail("value_invalid", RequestRef(name, str(actual)), model=expected)
        for name in ("template_1d_channels", "template_2d_channels", "template_torsion_channels"):
            expected = getattr(model_config, name)
            actual = getattr(self.config, name)
            if actual != expected:
                fail("value_invalid", RequestRef(name, str(actual)), model=expected)

    def prepare_input(
        self,
        structure: Structure,
        *,
        msa: Mapping[str, MSA] | MsaCollection | None = None,
        templates: Sequence[Template] = (),
        generator: np.random.Generator | torch.Generator | None = None,
    ) -> PreparedInput[RosettaFoldAAInput]:
        r"""
        Prepare model features for a protein, nucleic-acid, and small-molecule complex.

        Args:
            structure: The target; water is excluded by the layout and other
                unaddressed atoms lose their coordinates on decode.
            msa: Optional MSA pools by instance (paired with ``pair_msas``), an exact
                row plan, or ``None`` for query-only input.
            templates: Optional aligned polymer template evidence.
            generator: Optional NumPy or PyTorch generator controlling template noise,
                template augmentation, torsion extraction stream, and MSA row resampling.
                ``None`` uses a local generator seeded by ``config.seed``.

        Returns:
            The prepared input and its target correspondence.

        Raises:
            UnsupportedError: ``model_capacity`` for a structure without an addressed
                residue or heavy-atom token.
            InvalidRequestError: ``msa_plan_too_deep`` for an exact plan deeper than
                ``config.max_msa_depth``, or ``request_invalid_generator`` when
                ``generator`` is not a NumPy or PyTorch generator.
        """
        if generator is not None and not isinstance(generator, (np.random.Generator, torch.Generator)):
            fail(
                "request_invalid_generator",
                RequestRef("generator", str(generator)),
                expected="NumPy or PyTorch generator",
            )
        torch_generator = preparation_generator(generator)
        if torch_generator is None:
            torch_generator = torch.Generator(device="cpu").manual_seed(self.seed)
        system = structure.system
        layout = token_layout(system, ROSETTAFOLD_AA_LAYOUT)
        length = len(layout.token_component)
        if length == 0:
            fail(
                "model_capacity",
                StructureRef(),
                item="no protein, RNA, DNA, or small-molecule tokens",
            )

        chemistry = _CHEMISTRY
        component_names = [str(name) for name in system.text("component", system.component_symbol).tolist()]
        arrays = system.arrays()
        atomic_numbers = np.asarray(arrays["atomic_number"], dtype=np.int64).reshape(-1)
        token_ids = np.asarray(layout.token_class, dtype=np.int64).copy()
        token_chemistry_rows = np.empty(length, dtype=np.int64)
        element_index = np.full(length, element_class_count() - 1, dtype=np.int64)
        residue_token = layout.token_is_residue.astype(bool, copy=True)
        small_molecule_mask = ~residue_token
        atom_token = small_molecule_mask.copy()

        for token in range(length):
            class_index = int(token_ids[token])
            if residue_token[token]:
                chemistry_index = int(_CANONICAL_CHEMISTRY_ROWS[class_index])
                component_name = component_names[int(layout.token_component[token])]
                mapped = _COMPONENT_TO_CHEMISTRY.get(component_name)
                if mapped is not None:
                    chemistry_index = int(mapped)
                token_chemistry_rows[token] = chemistry_index
            else:
                token_atoms = layout.token_atoms[layout.token_atom_ptr[token] : layout.token_atom_ptr[token + 1]]
                if len(token_atoms):
                    atom = int(token_atoms[0])
                    row = _element_chemistry_row(int(atomic_numbers[atom]), chemistry)
                else:
                    row = int(chemistry.aa2num["ATM"])
                token_chemistry_rows[token] = row
                element_index[token] = int(np.clip(row - element_chemistry_row_start(), 0, element_class_count() - 1))
        token_ids[atom_token] = TOKEN_INDEX["OTHER"]

        slots = _padded_slot_map(system, layout)
        accepted = gate(structure, slots, ROSETTAFOLD_AA_GATING)

        embed = missing_reference(system)
        embedding_seed = self.seed
        if generator is not None and np.any(embed):
            embedding_seed = int(
                torch.randint(
                    2**31 - 1,
                    (),
                    generator=torch_generator,
                    device=torch_generator.device,
                ).item()
            )
        reference_coordinates, _reference_charges, sources, reference_records = reference_conformer_features(
            structure,
            slots,
            embed=embed,
            seed=embedding_seed,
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

        token_instance = pointer_to_index(system.instance_component_ptr)[layout.token_component]
        residue_index_array = _chain_residue_indices(token_instance)
        term_info = _terminal_features(token_instance, layout, residue_token, length)
        bond_type_features, same_chain_array = _bond_type_matrix(system, slots, layout, atom_token, token_instance)
        bond_tensor = torch.from_numpy(bond_type_features)
        bond_distance_matrix = torch.nan_to_num(
            bond_distances(bond_tensor),
            posinf=float(_MAX_BOND_DISTANCE),
        )
        same_chain_indicator = torch.from_numpy(same_chain_array.astype(np.int64))

        atom_frame_indices = _ligand_atom_frames(token_chemistry_rows, atom_token, bond_type_features)
        token_coordinates = torch.from_numpy(
            slot_coordinates.reshape(length, NTOTAL, 3)[:, _ATOM_SLOT, :].astype(np.float32)
        ).to(dtype=self.dtype)
        chiral_constraints = _ligand_chiral_constraints(
            system,
            slots,
            atom_token,
            token_coordinates,
            length,
        )

        plan = _resolve_msa_plan(
            msa,
            system,
            layout,
            max_msa_depth=self.config.max_msa_depth,
        )
        masked_token_index, latent_msa_features, extra_msa_features = _prepare_msa_features(
            token_ids,
            plan,
            system,
            layout,
            term_info,
            max_latent_rows=self.config.loader.max_latent_msa_rows,
            max_extra_rows=self.config.loader.max_extra_msa_rows,
            num_msa_cycles=self.config.loader.num_msa_resampling_cycles,
            max_msa_depth=self.config.max_msa_depth,
            p_mask=self.config.loader.msa_mask,
            generator=torch_generator,
            small_molecule_mask=small_molecule_mask,
            dtype=self.dtype,
        )

        num_templates = max(1, min(max(self.config.max_templates, 1), self.config.loader.num_templates))
        (
            template_1d_features,
            template_2d_features,
            template_coordinates,
            template_torsion_features,
            template_pair_mask,
        ) = _prepare_template_features(
            templates,
            token_ids,
            same_chain_indicator,
            atom_frame_indices,
            system=system,
            layout=layout,
            token_instance=token_instance,
            length=length,
            num_templates=num_templates,
            max_templates=self.config.max_templates,
            template_1d_channels=self.config.template_1d_channels,
            template_2d_channels=self.config.template_2d_channels,
            template_torsion_channels=self.config.template_torsion_channels,
            noise=self.config.random_noise,
            augment_reference_positions=self.config.augment_reference_positions,
            torch_generator=torch_generator,
            small_molecule_mask=small_molecule_mask,
            dtype=self.dtype,
        )
        initial_coordinates = torch.nan_to_num(
            chemistry.INIT_CRDS.reshape(1, NTOTAL, 3).repeat(length, 1, 1).to(dtype=self.dtype),
            nan=0.0,
        )
        torsion_features = torch.zeros((length, NTOTALDOFS, 2), dtype=self.dtype)

        values: dict[str, Tensor] = {
            "clustered_msa_features": latent_msa_features,
            "extra_msa_features": extra_msa_features,
            "token_index": masked_token_index,
            "unmasked_token_index": torch.from_numpy(token_ids),
            "element_index": torch.from_numpy(element_index),
            "small_molecule_mask": torch.from_numpy(small_molecule_mask),
            "initial_coordinates": initial_coordinates,
            "initial_torsions": torsion_features,
            "residue_index": torch.from_numpy(residue_index_array),
            "bond_type_features": bond_tensor,
            "bond_distance_matrix": bond_distance_matrix,
            "chiral_constraints": chiral_constraints,
            "atom_frame_indices": atom_frame_indices,
            "template_1d_features": template_1d_features,
            "template_2d_features": template_2d_features,
            "template_coordinates": template_coordinates,
            "template_torsion_features": template_torsion_features,
            "template_pair_mask": template_pair_mask,
            "same_chain_indicator": same_chain_indicator,
        }
        placed = _batch_features(values, device=self.device, dtype=self.dtype)
        features = RosettaFoldAAInput(**placed, batch_size=[])  # type: ignore[call-arg]

        conformers = np.zeros(len(system.component_symbol), dtype=np.uint8)
        conformers[pointer_to_index(system.component_atom_ptr)[slots.atom[bound]]] = sources[bound]
        records = Records.concat(
            (
                component_records("encoding_loss", model_tokens(system, layout)[1].component),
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
        prepared: PreparedInput[RosettaFoldAAInput],
    ) -> RosettaFoldAAStructureTarget:
        r"""
        Align independent all-atom coordinate truth to a prepared batch-of-one input.

        Args:
            target: Independent truth structure in the task's coordinate frame.
            prepared: Input features and correspondence returned by :meth:`prepare_input`.

        Returns:
            Slot-layout target coordinates and masks on shape ``(1, L, 36)``.
        """
        self._validate_prepared(prepared)
        system = prepared.context.structure.system
        slots = prepared.context.slots
        layout = slots.layout
        length = len(layout.token_component)
        truth = prepare_target(
            prepared,
            target,
            symmetry=SymmetryPolicy(components="ligands", resonance=False, pin_unobserved=True),
        )
        coordinates = np.zeros((length, NTOTAL, 3), dtype=np.float32)
        coordinate_mask = np.zeros((length, NTOTAL), dtype=bool)
        first_slot = np.searchsorted(slots.token, np.arange(length), side="left")
        for slot_index, atom in enumerate(slots.atom.tolist()):
            if atom < 0 or atom >= len(system.atom_symbol):
                continue
            token = int(slots.token[slot_index])
            if token < 0 or token >= length:
                continue
            local_atom = slot_index - int(first_slot[token])
            if local_atom < 0 or local_atom >= NTOTAL:
                continue
            if int(truth.truth[atom]) != int(TruthState.OBSERVED):
                continue
            coordinates[token, local_atom] = truth.coordinates[atom].astype(np.float32)
            coordinate_mask[token, local_atom] = True
        token_mask = np.ones(length, dtype=bool)
        stated = truth.resolution is not None
        return RosettaFoldAAStructureTarget(  # type: ignore[call-arg]
            coordinates=torch.from_numpy(coordinates).to(self.device).unsqueeze(0),
            coordinate_mask=torch.from_numpy(coordinate_mask).to(self.device).unsqueeze(0),
            token_mask=torch.from_numpy(token_mask).to(self.device).unsqueeze(0),
            resolution=torch.tensor([truth.resolution if stated else -1.0], dtype=self.dtype, device=self.device),
            resolution_mask=torch.tensor([stated], device=self.device),
            batch_size=[1],
        )

    @property
    def seed(self) -> int:
        r"""Seed used to embed missing reference conformers and initialize the default preparation stream."""
        return self.config.seed

    @seed.setter
    def seed(self, seed: int) -> None:
        self.config.seed = seed


def _element_chemistry_row(atomic_number: int, chemistry: Any) -> int:
    r"""Return the shared all-atom chemistry row for one atomic number."""
    symbol = str(chemistry.atomnum2atomtype.get(atomic_number, "ATM"))
    return int(chemistry.aa2num.get(symbol, chemistry.aa2num["ATM"]))


def _residue_components(chemistry: Any) -> dict[str, int]:
    r"""Return supported residue component names mapped to shared chemistry rows."""
    mask_row = int(chemistry.aa2num["MAS"])
    components: dict[str, int] = {}
    for row, name in enumerate(chemistry.num2aa):
        if row > chemistry.NNAPROTAAS or row == mask_row:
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
    r"""Return the 36-slot atom-name table for every supported protein and nucleic-acid residue."""
    chemistry = get_chem_data(ChemistryProfile.ALL_ATOM_CIF_TRP)
    table: dict[str, tuple[str | None, ...]] = {}
    for component, chemistry_index in _residue_components(chemistry).items():
        entries = tuple(None if atom is None else str(atom).strip() for atom in chemistry.aa2long[chemistry_index])
        table[component] = entries
    return table


#: Canonical atom slots for each supported residue component.
ROSETTAFOLD_AA_RESIDUE_SLOTS = _residue_slot_table()
_COMPONENT_TO_CHEMISTRY = dict(_residue_components(get_chem_data(ChemistryProfile.ALL_ATOM_CIF_TRP)).items())
_CHEMISTRY = get_chem_data(ChemistryProfile.ALL_ATOM_CIF_TRP)
_CANONICAL_CHEMISTRY_ROWS = canonical_chemistry_rows(ChemistryProfile.ALL_ATOM_CIF_TRP)

#: Layout declaring how OFoldX structures map onto RoseTTAFold All-Atom's token and slot axes.
ROSETTAFOLD_AA_LAYOUT = LayoutTable(
    family="rosettafoldaa",
    monomer_types={
        MonomerType.PROTEIN: 0,
        MonomerType.RNA: 1,
        MonomerType.DNA: 2,
    },
    residue_slots=ROSETTAFOLD_AA_RESIDUE_SLOTS,
    monomer_slots={
        MonomerType.PROTEIN: ROSETTAFOLD_AA_RESIDUE_SLOTS["UNK"],
        MonomerType.RNA: ROSETTAFOLD_AA_RESIDUE_SLOTS["N"],
        MonomerType.DNA: ROSETTAFOLD_AA_RESIDUE_SLOTS["DX"],
        MonomerType(0): None,  # type: ignore[dict-item]
    },
    hydrogens="exclude",
    per_atom_components="nonstandard",
    exclude_designated_leaving=False,
    centre_atom={
        MonomerType.PROTEIN: "CA",
        MonomerType.RNA: "C4'",
        MonomerType.DNA: "C4'",
    },
    frame_atoms={
        MonomerType.PROTEIN: ("N", "CA", "C"),
        MonomerType.RNA: ("C1'", "C3'", "C4'"),
        MonomerType.DNA: ("C1'", "C3'", "C4'"),
    },
    representative={},
    representative_default={
        MonomerType.PROTEIN: "CA",
        MonomerType.RNA: "C4'",
        MonomerType.DNA: "C4'",
    },
    exclude_water=True,
)
ROSETTAFOLD_AA_GATING = GatingPolicy(
    required_states=frozenset({"atomic_number"}),
    allow_unresolved_protonation=True,
)


def _padded_slot_map(system: Any, layout: TokenLayout) -> SlotMap:
    r"""Pad the canonical layout slot map with the model's fixed 36-slot token blocks."""
    canonical = slot_map(system, layout, ROSETTAFOLD_AA_LAYOUT)
    length = len(layout.token_component)
    counts = np.bincount(canonical.token, minlength=length) if len(canonical.token) else np.zeros(length, np.int64)
    starts = np.concatenate(([0], np.cumsum(counts)))
    atom = np.full(length * NTOTAL, -1, dtype=np.int64)
    token = np.repeat(np.arange(length, dtype=np.int64), NTOTAL)
    for index in range(length):
        source = canonical.atom[starts[index] : starts[index + 1]]
        if layout.token_is_residue[index]:
            width = min(len(source), NTOTAL)
            atom[index * NTOTAL : index * NTOTAL + width] = source[:width]
            if not (atom[index * NTOTAL : (index + 1) * NTOTAL] >= 0).any():
                held = layout.token_atoms[layout.token_atom_ptr[index] : layout.token_atom_ptr[index + 1]]
                if len(held):
                    atom[index * NTOTAL + _ATOM_SLOT] = int(held[0])
        else:
            held = source[source >= 0]
            if len(held):
                atom[index * NTOTAL + _ATOM_SLOT] = int(held[0])
    return SlotMap(atom=atom, token=token, layout=layout, unaddressed=canonical.unaddressed)


def _random_rotation_and_translation(
    coordinate_values: Tensor,
    random_noise: float,
    *,
    torch_generator: torch.Generator,
) -> Tensor:
    r"""Apply a random rotation and positive translation to template coordinates."""
    count = coordinate_values.shape[0]
    rotation = uniform_random_rotation(
        count,
        device=torch_generator.device,
        dtype=coordinate_values.dtype,
        generator=torch_generator,
    ).to(device=coordinate_values.device)
    translation = (
        torch.rand(
            count,
            1,
            1,
            3,
            device=torch_generator.device,
            dtype=coordinate_values.dtype,
            generator=torch_generator,
        ).to(device=coordinate_values.device)
        * random_noise
    )
    return torch.einsum("nij,nlaj->nlai", rotation, coordinate_values) + translation


def _chain_residue_indices(token_instance: NDArray[np.int64]) -> NDArray[np.int64]:
    r"""Return residue indices with a chain gap for every token instance."""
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


def _terminal_features(
    token_instance: NDArray[np.int64],
    layout: TokenLayout,
    residue_token: NDArray[np.bool_],
    length: int,
) -> NDArray[np.float32]:
    r"""Flag the first and last protein residue token of every protein chain."""
    features = np.zeros((length, 2), dtype=np.float32)
    monomer = CLASS_MONOMER[layout.token_class]
    protein = residue_token & (monomer == int(MonomerType.PROTEIN))
    for instance in np.unique(token_instance[protein]).tolist():
        rows = np.flatnonzero(protein & (token_instance == instance))
        if len(rows):
            features[int(rows[0]), 0] = 1.0
            features[int(rows[-1]), 1] = 1.0
    return features


def _bond_type_matrix(
    system: Any,
    slots: SlotMap,
    layout: TokenLayout,
    atom_token: NDArray[np.bool_],
    token_instance: NDArray[np.int64],
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    r"""Build the token bond matrix and upstream same-chain indicator before covalent crosslinks."""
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
    crosslinks: list[tuple[int, int]] = []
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
        elif not (residue_token[left_token] and residue_token[right_token]):
            crosslinks.append((left_token, right_token))

    same_chain = same_chain_from_bonds(torch.from_numpy(bond)).numpy().astype(np.int64, copy=False)
    for left_token, right_token in crosslinks:
        bond[left_token, right_token] = 6
        bond[right_token, left_token] = 6
    return bond, same_chain


def _ligand_atom_frames(
    chemistry_rows: NDArray[np.int64],
    atom_token: NDArray[np.bool_],
    bond_type_features: NDArray[np.int64],
) -> Tensor:
    r"""Choose a local three-atom frame for every per-atom token from its ligand graph."""
    atom_tokens = np.flatnonzero(atom_token)
    if not len(atom_tokens):
        return torch.zeros((0, 3, 2), dtype=torch.long)
    ligand_bonds = bond_type_features[np.ix_(atom_tokens, atom_tokens)]
    graph = bond_graph(torch.from_numpy(ligand_bonds.astype(np.int64)))
    token_tensor = torch.from_numpy(chemistry_rows[atom_tokens].astype(np.int64))
    return atom_frames(token_tensor, graph).to(dtype=torch.long)


def _ligand_chiral_constraints(
    system: Any,
    slots: SlotMap,
    atom_token: NDArray[np.bool_],
    token_coordinates: Tensor,
    length: int,
) -> Tensor:
    r"""Build ligand chiral pseudo-dihedral constraints over global token indices."""
    arrays = system.arrays()
    centres = np.asarray(arrays["stereocentre_atom"], dtype=np.int64).reshape(-1)
    if not len(centres):
        return torch.zeros((0, 5), dtype=token_coordinates.dtype)
    known_centres = known(arrays["stereocentre_state"])
    neighbours_array = np.asarray(arrays["stereocentre_neighbors"], dtype=np.int64)
    bound = slots.atom >= 0
    atom_to_token = np.full(len(system.atom_symbol), -1, dtype=np.int64)
    atom_to_token[slots.atom[bound]] = slots.token[bound]
    chiral_set: set[tuple[int, ...]] = set()
    for row in range(len(centres)):
        if not bool(known_centres[row]):
            continue
        centre_atom = int(centres[row])
        if centre_atom < 0 or centre_atom >= len(atom_to_token):
            continue
        centre_token = int(atom_to_token[centre_atom])
        if centre_token < 0 or centre_token >= length or not atom_token[centre_token]:
            continue
        if neighbours_array.ndim == 1:
            neighbour_values = neighbours_array if row == 0 else np.zeros(0, dtype=np.int64)
        else:
            neighbour_values = neighbours_array[row]
        neighbour_tokens: list[int] = []
        for atom in np.asarray(neighbour_values).reshape(-1).tolist():
            atom = int(atom)
            if atom < 0 or atom >= len(atom_to_token):
                continue
            token = int(atom_to_token[atom])
            if token < 0 or token >= length or token == centre_token or token in neighbour_tokens:
                continue
            if not atom_token[token]:
                continue
            neighbour_tokens.append(token)
        if len(neighbour_tokens) < 3:
            continue
        for triple in permutations(neighbour_tokens[:4], 3):
            chiral_set.add(tuple(standardize_dihedral_retain_first(centre_token, *triple)))
    if not chiral_set:
        return torch.zeros((0, 5), dtype=token_coordinates.dtype)
    chiral_indices = torch.tensor(sorted(chiral_set), dtype=torch.long, device=token_coordinates.device)
    coordinates = token_coordinates[chiral_indices]
    finite = torch.isfinite(coordinates).all(dim=(1, 2))
    chiral_indices = chiral_indices[finite]
    coordinates = coordinates[finite]
    if not len(chiral_indices):
        return torch.zeros((0, 5), dtype=token_coordinates.dtype)
    dihedral = dihedral_angle(*coordinates.split(split_size=1, dim=1))[:, 0]
    valid = torch.isfinite(dihedral)
    chiral_indices = chiral_indices[valid]
    dihedral = dihedral[valid]
    if not len(chiral_indices):
        return torch.zeros((0, 5), dtype=token_coordinates.dtype)
    angle = float(np.arcsin(1.0 / np.sqrt(3.0)))
    signs = torch.where(dihedral < 0.0, -angle, angle).to(dtype=token_coordinates.dtype)
    return torch.cat((chiral_indices.to(dtype=token_coordinates.dtype), signs[:, None]), dim=-1)


def _resolve_msa_plan(
    msa: Mapping[str, MSA] | MsaCollection | None,
    system: Any,
    layout: TokenLayout,
    *,
    max_msa_depth: int,
) -> MsaCollection | None:
    r"""Pair supplied pools or validate an exact plan; ``None`` selects query-only input."""
    if msa is None:
        return None
    if isinstance(msa, MsaCollection):
        depth = msa.row_pairing.shape[0]
        if depth > max_msa_depth:
            fail("msa_plan_too_deep", RequestRef("msa", str(depth)), limit=max_msa_depth)
        return msa
    pointer = system.instance_component_ptr
    participating = np.unique(pointer_to_index(pointer)[layout.token_component])
    names = system.symbols()["instance"]
    eligible = {str(names[int(system.instance_symbol[instance])]) for instance in participating.tolist()}
    pools = {name: pool for name, pool in msa.items() if name in eligible}
    plan = pair_msas(pools, system, layout, max_rows=max_msa_depth)
    if plan is not None and plan.row_pairing.shape[0] > max_msa_depth:
        fail(
            "msa_plan_too_deep",
            RequestRef("msa", str(plan.row_pairing.shape[0])),
            limit=max_msa_depth,
        )
    return plan


def _cluster_feature_sums(
    data: Tensor, assignment: Tensor, num_clusters: int, num_residues: int, *, dtype: torch.dtype
) -> Tensor:
    r"""Sum sequence feature vectors into their assigned clusters."""
    return torch.zeros(num_clusters, num_residues, data.shape[-1], device=data.device, dtype=dtype).scatter_add(
        0,
        assignment.view(-1, 1, 1).expand(-1, num_residues, data.shape[-1]),
        data.to(dtype=dtype),
    )


def _featurize_msa(
    msa: Tensor,
    deletions: Tensor,
    *,
    max_latent_rows: int,
    max_extra_rows: int,
    num_msa_cycles: int,
    p_mask: float = 0.15,
    eps: float = 1e-6,
    nmer: int = 1,
    term_info: Tensor | None = None,
    generator: torch.Generator | None = None,
    dtype: torch.dtype,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    r"""Build canonical 72-class seed and extra MSA features matching upstream MSAFeaturize."""
    if generator is None:
        generator = torch.Generator(device=msa.device).manual_seed(0)
    num_sequences, length = msa.shape
    if term_info is None:
        term_info = torch.zeros((length, 2), dtype=dtype, device=msa.device)
    term_info = term_info.to(device=msa.device, dtype=dtype)
    vocabulary_size = len(TOKENS)
    unknown = TOKEN_INDEX["X"]
    gap = _GAP_TOKEN
    raw_profile = F.one_hot(msa.long(), num_classes=vocabulary_size).to(dtype=dtype).mean(dim=0)
    num_clusters = (min(num_sequences, max_latent_rows) - 1) // nmer * nmer + 1
    num_extra = num_sequences - num_clusters if num_sequences > num_clusters * 2 else num_sequences
    num_extra = min(num_extra, max_extra_rows) // nmer
    num_extra = max(1, num_extra * nmer)
    random_amino_acids = torch.zeros(vocabulary_size, dtype=dtype, device=msa.device)
    random_amino_acids[[TOKEN_INDEX[token] for token in STANDARD_AMINO_ACID_TOKENS]] = 0.05
    mask_index = TOKEN_INDEX["<mask>"]
    masked_token_sequences: list[Tensor] = []
    seed_msa_features: list[Tensor] = []
    extra_msa_features: list[Tensor] = []
    position_masks: list[Tensor] = []
    for _cycle in range(num_msa_cycles):
        if (num_sequences - 1) // nmer > 0:
            sample_mono = torch.randperm((num_sequences - 1) // nmer, device=msa.device, generator=generator)
            sample = torch.stack(
                [sample_mono + index * ((num_sequences - 1) // nmer) for index in range(nmer)], dim=-1
            ).reshape(-1)
        else:
            sample = torch.empty(0, dtype=torch.long, device=msa.device)
        clustered_msa = torch.cat((msa[:1], msa[1:][sample[: max(num_clusters - 1, 0)]]), dim=0)
        clustered_deletions = torch.cat((deletions[:1], deletions[1:][sample[: max(num_clusters - 1, 0)]]), dim=0)
        same_amino_acid = F.one_hot(clustered_msa, num_classes=vocabulary_size).to(dtype=dtype)
        probabilities = 0.1 * random_amino_acids[None, None, :] + 0.1 * raw_profile[None, :, :] + 0.1 * same_amino_acid
        probabilities[..., mask_index] = 0.7
        mask_samples = torch.multinomial(
            probabilities.clamp_min(eps).reshape(-1, vocabulary_size),
            1,
            generator=generator,
        ).reshape(probabilities.shape[:2])
        masked_positions = torch.rand(clustered_msa.shape, device=clustered_msa.device, generator=generator) < p_mask
        maskable = ~(is_nucleic_token(clustered_msa.long()) | (clustered_msa == TOKEN_INDEX["OTHER"]))
        masked_positions = masked_positions & maskable
        masked_msa = torch.where(masked_positions, mask_samples, clustered_msa)
        masked_token_sequences.append(masked_msa[0].clone())
        if num_sequences > num_clusters * 2:
            extra_msa = msa[1:][sample[num_clusters - 1 :]]
            extra_deletions = deletions[1:][sample[num_clusters - 1 :]]
            extra_mask = torch.full(extra_msa.shape, False, device=extra_msa.device)
        elif num_sequences - num_clusters < 1:
            extra_msa = masked_msa.clone()
            extra_deletions = clustered_deletions.clone()
            extra_mask = masked_positions.clone()
        else:
            added_msa = msa[1:][sample[num_clusters - 1 :]]
            added_deletions = deletions[1:][sample[num_clusters - 1 :]]
            added_mask = torch.full(added_msa.shape, False, device=added_msa.device)
            extra_msa = torch.cat((masked_msa, added_msa), dim=0)
            extra_deletions = torch.cat((clustered_deletions, added_deletions), dim=0)
            extra_mask = torch.cat((masked_positions, added_mask), dim=0)
        extra_count = extra_msa.shape[0]
        clustered_onehot = F.one_hot(masked_msa, num_classes=vocabulary_size).to(dtype=dtype)
        extra_onehot = F.one_hot(extra_msa, num_classes=vocabulary_size).to(dtype=dtype)
        clustered_counts = torch.logical_and(~masked_positions, (clustered_msa != unknown) & (clustered_msa != gap)).to(
            dtype=dtype
        )
        extra_counts = torch.logical_and(~extra_mask, (extra_msa != unknown) & (extra_msa != gap)).to(dtype=dtype)
        agreement = torch.matmul(
            (extra_counts[:, :, None] * extra_onehot).view(extra_count, -1),
            (clustered_counts[:, :, None] * clustered_onehot).view(num_clusters, -1).T,
        )
        assignment = torch.argmax(agreement, dim=-1)
        extra_valid = ~extra_mask
        clustered_valid = ~masked_positions
        clustered_profile = _cluster_feature_sums(
            extra_valid[:, :, None] * extra_onehot,
            assignment,
            num_clusters,
            length,
            dtype=dtype,
        )
        clustered_profile += clustered_valid[:, :, None] * clustered_profile
        profile_counts = _cluster_feature_sums(
            extra_valid[:, :, None],
            assignment,
            num_clusters,
            length,
            dtype=dtype,
        ).view(num_clusters, length)
        profile_counts += clustered_valid
        profile_counts += eps
        clustered_profile /= profile_counts[:, :, None]
        clustered_mean_deletions = _cluster_feature_sums(
            (extra_valid * extra_deletions)[:, :, None],
            assignment,
            num_clusters,
            length,
            dtype=dtype,
        ).view(num_clusters, length)
        clustered_mean_deletions += clustered_valid * clustered_deletions
        clustered_mean_deletions /= profile_counts
        scaled_clustered_deletions = (2.0 / np.pi) * torch.arctan(clustered_deletions / 3.0)
        scaled_clustered_mean_deletions = (2.0 / np.pi) * torch.arctan(clustered_mean_deletions / 3.0)
        deletion_features = torch.stack(
            (scaled_clustered_deletions, scaled_clustered_mean_deletions),
            dim=-1,
        )
        seed_msa = torch.cat(
            (
                clustered_onehot,
                clustered_profile,
                deletion_features,
                term_info[None].expand(num_clusters, -1, -1),
            ),
            dim=-1,
        )
        scaled_extra_deletions = (2.0 / np.pi) * torch.arctan(extra_deletions[:num_extra] / 3.0)
        extra_features = torch.cat(
            (
                extra_onehot[:num_extra],
                scaled_extra_deletions[:, :, None],
                term_info[None].expand(num_extra, -1, -1),
            ),
            dim=-1,
        )
        seed_msa_features.append(seed_msa)
        extra_msa_features.append(extra_features)
        position_masks.append(masked_positions)
    return (
        torch.stack(masked_token_sequences),
        torch.stack(seed_msa_features),
        torch.stack(extra_msa_features),
        torch.stack(position_masks),
    )


def _prepare_msa_features(
    token_ids: NDArray[np.int64],
    plan: MsaCollection | None,
    system: Any,
    layout: TokenLayout,
    term_info: NDArray[np.float32],
    *,
    max_latent_rows: int,
    max_extra_rows: int,
    num_msa_cycles: int,
    max_msa_depth: int,
    p_mask: float = 0.0,
    generator: torch.Generator | None = None,
    small_molecule_mask: NDArray[np.bool_] | None = None,
    dtype: torch.dtype,
) -> tuple[Tensor, Tensor, Tensor]:
    r"""Build cycle-stacked canonical query, latent MSA, and extra MSA features."""
    length = len(token_ids)
    if plan is None:
        msa_tokens = token_ids[None, :].astype(np.int64)
        deletions = np.zeros((1, length), dtype=np.int64)
    else:
        rows = msa_rows(plan, system, layout)
        if rows.token.shape[0] > max_msa_depth:
            fail(
                "msa_plan_too_deep",
                RequestRef("msa", str(rows.token.shape[0])),
                limit=max_msa_depth,
            )
        msa_tokens = rows.token.astype(np.int64)
        msa_tokens[0] = token_ids
        deletions = rows.deletions.astype(np.int64)
    if small_molecule_mask is not None:
        atom_columns = np.asarray(small_molecule_mask, dtype=bool)
        msa_tokens[:, atom_columns] = TOKEN_INDEX["OTHER"]
    masked_token_index, latent_msa_features, extra_msa_features, _mask_positions = _featurize_msa(
        torch.from_numpy(msa_tokens),
        torch.from_numpy(deletions),
        max_latent_rows=max_latent_rows,
        max_extra_rows=max_extra_rows,
        num_msa_cycles=num_msa_cycles,
        p_mask=p_mask,
        term_info=torch.from_numpy(term_info),
        generator=generator,
        dtype=dtype,
    )
    return masked_token_index, latent_msa_features, extra_msa_features


def _require_last_dimension(value: Tensor, width: int, *, feature: str) -> Tensor:
    r"""Require the final feature axis to match the configured architecture width."""
    current = value.shape[-1]
    if current != width:
        fail("value_invalid", RequestRef(feature, str(current)), expected=width)
    return value


def _template_pair_features(coordinates: Tensor, pair_mask: Tensor) -> Tensor:
    r"""Run shared template pair featurization, promoting only low-precision distance kernels."""
    dtype = coordinates.dtype
    if dtype in (torch.float16, torch.bfloat16):
        promoted = torch.promote_types(dtype, torch.float32)
        result = template_pair_features(coordinates.to(dtype=promoted), pair_mask.to(dtype=promoted))[0]
        return result.to(dtype=dtype)
    return template_pair_features(coordinates, pair_mask)[0]


def _prepare_template_features(
    templates: Sequence[Template],
    token_ids: NDArray[np.int64],
    same_chain_indicator: Tensor,
    atom_frame_indices: Tensor,
    *,
    system: Any,
    layout: TokenLayout,
    token_instance: NDArray[np.int64],
    length: int,
    num_templates: int,
    max_templates: int,
    template_1d_channels: int,
    template_2d_channels: int,
    template_torsion_channels: int,
    noise: float,
    augment_reference_positions: bool,
    torch_generator: torch.Generator,
    small_molecule_mask: NDArray[np.bool_] | None = None,
    dtype: torch.dtype,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    r"""Build template descriptors from canonical evidence or upstream blank template slots."""
    if isinstance(templates, (str, bytes)) or not isinstance(templates, Sequence):
        fail("value_invalid", RequestRef("templates", type(templates).__name__), expected="Sequence[Template]")
    template_list = tuple(templates)
    for template in template_list:
        if not isinstance(template, Template):
            fail("value_invalid", RequestRef("templates", type(template).__name__), expected="Template")

    slot_limit = max(1, min(num_templates, max_templates if max_templates > 0 else 1))
    chemistry = _CHEMISTRY
    pointer = system.instance_component_ptr
    position = layout.token_component - pointer[token_instance]
    chosen: dict[int, list[tuple[int, Template, tuple[tuple[Any, int], ...]]]] = {}
    if template_list and max_templates > 0:
        for template_index, template in enumerate(template_list):
            resolved = resolve_template(
                template,
                system,
                monomer_types=(MonomerType.PROTEIN, MonomerType.RNA, MonomerType.DNA),
            )
            frames = template_alignment_frames(resolved) if resolved else ()
            placed: dict[int, list[tuple[Any, int]]] = {}
            for alignment, frame in zip(resolved, frames, strict=True):
                placed.setdefault(alignment.target_instance_index, []).append((alignment, int(frame)))
            for instance, template_alignments in placed.items():
                slots = chosen.setdefault(instance, [])
                if len(slots) < slot_limit:
                    slots.append((template_index, template, tuple(template_alignments)))

    # Upstream diagonally tiles per-chain template lists: every chain's first template
    # shares slot zero, while additional templates occupy sequential global slots and
    # a template shared across chains keeps one consistent slot.
    template_slots: dict[int, int] = {}
    next_extra_slot = 1
    slot_assignments: dict[int, list[tuple[int, int, Template, tuple[tuple[Any, int], ...]]]] = {}
    for instance in sorted(chosen):
        allocations: list[tuple[int, int, Template, tuple[tuple[Any, int], ...]]] = []
        for rank, (template_index, template, slot_alignments) in enumerate(chosen[instance]):
            if template_index in template_slots:
                slot = template_slots[template_index]
            elif rank == 0:
                slot = 0
                template_slots[template_index] = slot
            else:
                if next_extra_slot >= slot_limit:
                    continue
                slot = next_extra_slot
                next_extra_slot += 1
                template_slots[template_index] = slot
            allocations.append((slot, template_index, template, slot_alignments))
        slot_assignments[instance] = allocations

    init = chemistry.INIT_CRDS.reshape(1, 1, NTOTAL, 3).repeat(slot_limit, length, 1, 1).to(dtype=dtype)
    if noise > 0.0:
        shifts = (
            torch.rand(
                slot_limit,
                length,
                1,
                3,
                device=torch_generator.device,
                dtype=dtype,
                generator=torch_generator,
            )
            - 0.5
        ) * noise
        init = init + shifts.to(device=init.device)
    coordinates = init.clone()
    atom_mask = torch.zeros((slot_limit, length, NTOTAL), dtype=torch.bool)
    template_1d = torch.zeros((slot_limit, length, template_1d_channels), dtype=dtype)
    template_1d[..., _UNKNOWN_TOKEN] = 1.0
    frame_of = torch.full((slot_limit, length), -1, dtype=torch.long)
    frame_ids: dict[tuple[int, int], int] = {}

    for instance, allocations in slot_assignments.items():
        tokens_np = np.flatnonzero(token_instance == instance)
        if not len(tokens_np):
            continue
        token_positions = position[tokens_np]
        for slot, template_index, template, slot_alignments in allocations:
            if slot >= slot_limit:
                continue
            chain_coordinates = coordinates[slot, tokens_np].clone()
            chain_mask = atom_mask[slot, tokens_np].clone()
            for alignment, frame in slot_alignments:
                chain = template.coordinates.chains[alignment.template_instance_id]
                frame_key = (template_index, frame)
                frame_id = frame_ids.setdefault(frame_key, len(frame_ids))
                for target_position, source_position in alignment.residue_pairs:
                    hits = np.flatnonzero(token_positions == target_position)
                    if not len(hits):
                        continue
                    local = int(hits[0])
                    token_global = int(tokens_np[local])
                    template_class = int(chain.token_class[source_position])
                    chemistry_row = int(_CANONICAL_CHEMISTRY_ROWS[template_class])
                    atom_names = tuple(
                        None if atom is None else str(atom).strip() for atom in chemistry.aa2long[chemistry_row]
                    )
                    atom_coordinates, atom_present = chain.gather((source_position,), atom_names)
                    chain_coordinates[local] = torch.from_numpy(atom_coordinates[0]).to(dtype=dtype)
                    chain_mask[local] = torch.from_numpy(atom_present[0])
                    template_1d[slot, token_global].zero_()
                    template_1d[slot, token_global, template_class] = 1.0
                    template_1d[slot, token_global, -1] = 1.0 if bool(atom_present[0].any()) else 0.0
                    frame_of[slot, token_global] = frame_id
            coordinates[slot, tokens_np] = chain_coordinates
            atom_mask[slot, tokens_np] = chain_mask

    # Upstream rotates/translates the first template before centering raw coordinates.
    if augment_reference_positions and augment_reference_positions is not None:
        coordinates[0:1] = _random_rotation_and_translation(
            coordinates[0:1],
            20.0,
            torch_generator=torch_generator,
        )

    same_chain_cpu = same_chain_indicator.detach().cpu()
    if small_molecule_mask is None:
        atom_tokens = np.asarray(token_ids, dtype=np.int64) == TOKEN_INDEX["OTHER"]
    else:
        atom_tokens = np.asarray(small_molecule_mask, dtype=bool)
    atom_tokens_tensor = torch.from_numpy(atom_tokens).to(device=coordinates.device)
    centered = torch.stack(
        [
            center_template(
                coordinates[index],
                atom_mask[index],
                atom_tokens=atom_tokens_tensor,
                same_chain=same_chain_cpu,
            )
            for index in range(slot_limit)
        ]
    )
    centered = torch.nan_to_num(centered)

    if small_molecule_mask is None:
        small_molecule_tensor = torch.from_numpy(token_ids == TOKEN_INDEX["OTHER"])
    else:
        small_molecule_tensor = torch.from_numpy(np.asarray(small_molecule_mask, dtype=bool))
    has_backbone = atom_mask[..., :3].all(dim=-1)
    token_mask = torch.where(small_molecule_tensor[None], atom_mask[..., _ATOM_SLOT], has_backbone)
    same_chain = same_chain_cpu.bool()
    same_frame = (frame_of[:, :, None] == frame_of[:, None, :]) & (frame_of[:, :, None] >= 0)
    pair_mask = token_mask[:, :, None] & token_mask[:, None, :] & same_chain[None] & same_frame
    frame_coordinates = template_frame_coordinates(
        centered[None],
        small_molecule_tensor,
        atom_frame_indices,
    )
    template_2d = _template_pair_features(frame_coordinates, pair_mask[None])
    template_2d = _require_last_dimension(
        template_2d,
        template_2d_channels,
        feature="template_2d_features",
    )

    converter = RosettaFoldAACoordinateConverter().to(dtype=dtype)
    coordinates_full = centered.detach().to(device="cpu", dtype=dtype)
    template_sequence = template_1d[..., :-1].argmax(dim=-1).to(dtype=torch.long)
    torsions, _alternative, torsion_mask, _planar = converter.get_torsions(
        coordinates_full,
        template_sequence,
        mask_in=atom_mask,
    )
    torsion_mask = torsion_mask & ~torch.isnan(torsions[..., 0])
    torsions = torch.nan_to_num(torsions, nan=0.0)
    template_torsion = torch.cat((torsions, torsion_mask.to(dtype=torsions.dtype)[..., None]), dim=-1).reshape(
        slot_limit,
        length,
        3 * NTOTALDOFS,
    )
    template_torsion = _require_last_dimension(
        template_torsion,
        template_torsion_channels,
        feature="template_torsion_features",
    )
    return (
        template_1d,
        template_2d,
        centered[..., _ATOM_SLOT, :].clone(),
        template_torsion.detach().cpu(),
        pair_mask.to(dtype=dtype),
    )


def _batch_features(
    values: Mapping[str, Tensor],
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, Tensor]:
    r"""Place prepared tensors on ``device`` with a leading batch axis and project finite features."""
    placed: dict[str, Tensor] = {}
    for name, value in values.items():
        if value.is_floating_point():
            value = project_model_features(
                value,
                torch.ones_like(value, dtype=torch.bool),
                dtype=dtype,
                feature=f"RoseTTAFold All-Atom prepared {name}",
            )
        placed[name] = value.to(device=device).unsqueeze(0)
    return placed
