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

r"""Input preparation for ESMFold2."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import TYPE_CHECKING, Self, cast

import numpy as np
import torch
from abnumber import Chain, ChainParseError
from numpy.typing import NDArray
from torch import Tensor

from ...data.molecular import ELEMENTS, BondKind, EntityType, MolecularSystem, MonomerType
from ...data.structure import Structure
from ...data.tokenization import (
    CLASS_MONOMER,
    STANDARD_AMINO_ACID_TOKENS,
    STANDARD_DNA_TOKENS,
    STANDARD_RNA_TOKENS,
    TOKEN_INDEX,
    TokenLayout,
    token_classes,
)
from ...data.validation import pointer_to_index
from ...errors import RequestRef, fail
from ...msa import MSA, MsaCollection, MsaRows, msa_rows, pair_msas
from ...provenance import Records, known
from ..base import Processor
from ..layout import (
    UPSTREAM_STANDARD_WITH_MSE,
    LayoutTable,
    model_tokens,
    normalized_atom_identities,
    slot_map,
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
from ..processing import project_model_features
from .config import EsmFold2ExperimentalProcessorConfig, EsmFold2ProcessorConfig
from .model import EsmFold2Input, EsmFold2StructureTarget

if TYPE_CHECKING:
    from ..base import Model
    from .model import EsmFold2ExperimentalModel, EsmFold2Model

_PROTEIN, _RNA, _DNA = MonomerType.PROTEIN, MonomerType.RNA, MonomerType.DNA

ESMFOLD2_LAYOUT = LayoutTable(
    family="esmfold2",
    monomer_types={_PROTEIN: 0, _DNA: 1, _RNA: 2},
    residue_slots=None,
    monomer_slots=None,
    hydrogens="exclude",
    per_atom_components="nonstandard",
    exclude_designated_leaving=True,
    centre_atom={_PROTEIN: "CA", _DNA: "C1'", _RNA: "C1'"},
    frame_atoms={},
    representative={
        **{TOKEN_INDEX[token]: "C4" for token in ("RNA_A", "RNA_G", "DNA_A", "DNA_G")},
        **{TOKEN_INDEX[token]: "C1'" for token in ("RNA_N", "DNA_N")},
    },
    representative_default={_PROTEIN: "CB", _DNA: "C2", _RNA: "C2"},
    exclude_water=True,
    standard_components=UPSTREAM_STANDARD_WITH_MSE,
)
ESMFOLD2_GATING = GatingPolicy(
    required_states=frozenset({"atomic_number"}),
    allow_unknown_element=True,
    allow_unresolved_protonation=True,
    allow_unresolved_attachments=True,
)
_NONPOLYMER = 3
_STANDARD_RESIDUES = tuple(
    TOKEN_INDEX[name]
    for name in (*STANDARD_AMINO_ACID_TOKENS, *STANDARD_RNA_TOKENS, *STANDARD_DNA_TOKENS, "X", "RNA_N", "DNA_N")
)
_POSITIVE_ATOMS = (("K", "NZ"), ("R", "NH2"), ("H", "ND1"))

# Binder-design prompts use amino-acid letters for fixed positions and ``#`` for
# mutable positions. Antibody CDRs use Chothia numbering.
_MUTABLE_TOKEN = "#"
_ANTIBODY_CDR_SCHEME = "chothia"


class EsmFold2Processor(Processor):
    r"""
    Prepare one structure for ESMFold2.

    Args:
        config: Input-processing configuration. Defaults to a new instance of ``config_class``.
        device: Device of the prepared tensors. ``None`` selects CPU.
        dtype: Floating-point dtype of the prepared tensors. ``None`` selects ``torch.float32``.
        seed: Optional override for the reference-conformer seed.

    Notes:
        Retains the supplied configuration instance when ``seed`` is ``None``.
        Copies a supplied configuration before applying an explicit seed.
    """

    config_class = EsmFold2ProcessorConfig
    config: EsmFold2ProcessorConfig

    def __init__(
        self,
        config: EsmFold2ProcessorConfig | None = None,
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
            model: Model whose configuration determines the input feature layout.
            device: Device of the prepared tensors. ``None`` selects CPU.
            dtype: Floating-point dtype of the prepared tensors. ``None`` selects ``torch.float32``.

        Returns:
            A processor with the matching input feature layout.
        """
        model_config = cast("EsmFold2Model", model).config
        config = cls.config_class(msa_conditioning=model_config.msa_encoder.enabled)
        return cls(config, device=device, dtype=dtype)

    def validate_model_input_layout(self, model: Model) -> None:
        r"""Require the processor and model to agree on the input feature layout."""
        config = cast("EsmFold2Model", model).config
        if self.config.msa_conditioning != config.msa_encoder.enabled:
            fail("value_invalid", RequestRef("processor.msa_conditioning", str(self.config.msa_conditioning)))

    def prepare_input(
        self, structure: Structure, *, msa: Mapping[str, MSA] | MsaCollection | None = None
    ) -> PreparedInput[EsmFold2Input]:
        r"""
        Prepare model features from one structure.

        Standard residues use ESMFold2's fixed charges. Modified residues and ligands take charges
        from the reference molecule. The regeneration scope covers every atom in a new frame.

        Args:
            structure: The target structure.
            msa: Protein MSA pools by instance (paired by ``pair_msas``), an exact plan, or ``None``. A checkpoint
                without MSA conditioning refuses it (``model_capacity``).

        Returns:
            A [`PreparedInput`][] containing [`EsmFold2Input`][] features and
                their preparation context.
        """
        if msa is not None and not self.config.msa_conditioning:
            fail("model_capacity", RequestRef("msa", "a single-sequence checkpoint"))
        system = structure.system
        layout = token_layout(system, ESMFOLD2_LAYOUT)
        slots = slot_map(system, layout, ESMFOLD2_LAYOUT)
        accepted = gate(structure, slots, ESMFOLD2_GATING)
        tokens, losses = model_tokens(system, layout)
        standard = _standard_slots(system, slots, losses.component)
        references, charges, sources, reference_records = reference_conformer_features(
            structure, slots, embed=missing_reference(system), charge_mask=~standard, seed=self.seed
        )
        residue = tokens[slots.token]
        names = system.reference_atom_names()[slots.atom]
        for token, name in _POSITIVE_ATOMS:
            charges[standard & (residue == TOKEN_INDEX[token]) & (names == name)] = 1
        features = _features(
            system,
            slots,
            tokens,
            references,
            charges,
            _msa_rows(msa, system, layout),
            msa_conditioning=self.config.msa_conditioning,
            device=self.device,
            dtype=self.dtype,
        )
        conformers = np.zeros(len(system.component_symbol), dtype=np.uint8)
        conformers[pointer_to_index(system.component_atom_ptr)[slots.atom]] = sources
        return PreparedInput(
            features,
            PreparationContext(
                structure,
                slots,
                RegenerationScope.all(system),
                PreparationRecord(
                    Records.concat((component_records("encoding_loss", losses.component), accepted, reference_records)),
                    conformers,
                ),
                spec=self.preparation_spec,
            ),
        )

    def prepare_target(
        self,
        target: Structure,
        *,
        prepared: PreparedInput[EsmFold2Input],
    ) -> EsmFold2StructureTarget:
        r"""
        Align all-atom coordinates, resolved masks, bonds, and confidence frames to a prepared input.

        Args:
            target: Ground-truth structure aligned by canonical atom identity.
            prepared: Prepared input returned by [`prepare_input`][].

        Returns:
            An [`EsmFold2StructureTarget`][] aligned to ``prepared``.
        """
        from ..targets import match_atoms

        self._validate_prepared(prepared)
        system = prepared.context.structure.system
        slots = prepared.context.slots
        layout = slots.layout
        atoms = slots.atom
        num_atoms = len(atoms)
        num_tokens = len(layout.token_component)

        matched = np.full(num_atoms, -1, dtype=np.int64)
        if num_atoms:
            matched = match_atoms(system, atoms, target)
        has_match = matched >= 0
        safe_idx = np.maximum(matched, 0)
        coord_mask = has_match & target.coordinate_mask[safe_idx]
        coords = np.zeros((num_atoms, 3), dtype=np.float64)
        coords[coord_mask] = target.coordinates[safe_idx[coord_mask]]

        tokens, _ = model_tokens(system, layout)
        monomer = CLASS_MONOMER[tokens]
        polymer_token = np.isin(monomer, (int(_PROTEIN), int(_RNA), int(_DNA)))
        nucleotide_token = np.isin(monomer, (int(_RNA), int(_DNA)))
        atom_is_nucleotide = nucleotide_token[slots.token] if num_atoms else np.zeros(0, dtype=bool)

        slot_of = np.full(len(system.atom_symbol), -1, dtype=np.int64)
        if num_atoms:
            slot_of[atoms] = np.arange(num_atoms, dtype=np.int64)
        rep_atoms = token_representatives(system, layout, ESMFOLD2_LAYOUT)
        rep_idx = slot_of[rep_atoms]

        # Build backbone frames (N, CA, C) for proteins and (C3', C1', C4') for nucleic acids.
        ref_names = system.reference_atom_names()
        frame_idx = np.full((num_tokens, 3), -1, dtype=np.int64)
        frame_mask = np.zeros(num_tokens, dtype=bool)
        tok_atom_map: dict[int, dict[str, int]] = {}
        for slot_i in range(num_atoms):
            t_i = int(slots.token[slot_i])
            if 0 <= t_i < num_tokens:
                tok_atom_map.setdefault(t_i, {})[str(ref_names[atoms[slot_i]])] = slot_i
        for t_i in range(num_tokens):
            amap = tok_atom_map.get(t_i, {})
            if monomer[t_i] == int(_PROTEIN):
                triplet = ("N", "CA", "C")
            elif monomer[t_i] in (int(_RNA), int(_DNA)):
                triplet = ("C3'", "C1'", "C4'")
            else:
                continue
            if all(name in amap for name in triplet):
                frame_idx[t_i] = [amap[triplet[0]], amap[triplet[1]], amap[triplet[2]]]
                frame_mask[t_i] = True

        # Gather covalent bonds whose endpoints are both in the model slot axis.
        s = system.arrays()
        covalent = known(s["bond_kind_state"]) & (s["bond_kind"] == BondKind.COVALENT)
        edge_a = slot_of[s["edge_index"][0, covalent].astype(np.int64)]
        edge_b = slot_of[s["edge_index"][1, covalent].astype(np.int64)]
        keep_edge = (edge_a >= 0) & (edge_b >= 0)
        if keep_edge.any():
            bond_idx = np.stack((edge_a[keep_edge], edge_b[keep_edge]), axis=-1)
            bond_mask = coord_mask[bond_idx[:, 0]] & coord_mask[bond_idx[:, 1]]
        else:
            bond_idx = np.zeros((0, 2), dtype=np.int64)
            bond_mask = np.zeros(0, dtype=bool)

        return EsmFold2StructureTarget(  # type: ignore[call-arg]
            coordinates=torch.from_numpy(coords).to(device=self.device, dtype=self.dtype).unsqueeze(0),
            coordinate_mask=torch.from_numpy(coord_mask).to(device=self.device).unsqueeze(0),
            atom_mask=torch.ones((1, num_atoms), dtype=torch.bool, device=self.device),
            token_mask=torch.ones((1, num_tokens), dtype=torch.bool, device=self.device),
            representative_atom_index=torch.from_numpy(rep_idx).to(device=self.device).unsqueeze(0),
            frame_atom_index=torch.from_numpy(frame_idx).to(device=self.device).unsqueeze(0),
            frame_mask=torch.from_numpy(frame_mask).to(device=self.device).unsqueeze(0),
            atom_is_nucleotide=torch.from_numpy(atom_is_nucleotide).to(device=self.device).unsqueeze(0),
            bond_atom_index=torch.from_numpy(bond_idx).to(device=self.device).unsqueeze(0),
            bond_mask=torch.from_numpy(bond_mask).to(device=self.device).unsqueeze(0),
            polymer_token_mask=torch.from_numpy(polymer_token).to(device=self.device).unsqueeze(0),
            nucleotide_token_mask=torch.from_numpy(nucleotide_token).to(device=self.device).unsqueeze(0),
            batch_size=[],
        )

    @property
    def seed(self) -> int:
        r"""Seed used to embed missing reference conformers."""
        return self.config.seed

    @seed.setter
    def seed(self, seed: int) -> None:
        self.config.seed = seed


class EsmFold2ExperimentalProcessor(EsmFold2Processor):
    r"""
    Prepare one structure for experimental ESMFold2.

    Args:
        config: Input-processing configuration. Defaults to a new instance of ``config_class``.
        device: Device of the prepared tensors. ``None`` selects CPU.
        dtype: Floating-point dtype of the prepared tensors. ``None`` selects ``torch.float32``.
        seed: Optional override for the reference-conformer seed.

    Notes:
        Retains the supplied configuration instance when ``seed`` is ``None``.
        Copies a supplied configuration before applying an explicit seed.
    """

    config_class = EsmFold2ExperimentalProcessorConfig
    config: EsmFold2ExperimentalProcessorConfig

    def __init__(
        self,
        config: EsmFold2ExperimentalProcessorConfig | None = None,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        seed: int | None = None,
    ) -> None:
        super().__init__(config, device=device, dtype=dtype, seed=seed)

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
            model: Model whose configuration determines the input feature layout.
            device: Device of the prepared tensors. ``None`` selects CPU.
            dtype: Floating-point dtype of the prepared tensors. ``None`` selects ``torch.float32``.

        Returns:
            A processor with the matching input feature layout.
        """
        model_config = cast("EsmFold2ExperimentalModel", model).config
        config = cls.config_class(msa_conditioning=model_config.use_msa_features)
        return cls(config, device=device, dtype=dtype)

    def validate_model_input_layout(self, model: Model) -> None:
        r"""Require the processor and model to agree on the input feature layout."""
        config = cast("EsmFold2ExperimentalModel", model).config
        if self.config.msa_conditioning != config.use_msa_features:
            fail("value_invalid", RequestRef("processor.msa_conditioning", str(self.config.msa_conditioning)))

    def prepare_input(
        self, structure: Structure, *, msa: Mapping[str, MSA] | MsaCollection | None = None
    ) -> PreparedInput[EsmFold2Input]:
        r"""
        Prepare model features from one structure.

        Args:
            structure: The target structure.
            msa: Protein MSA pools by instance (paired by ``pair_msas``), an exact plan, or ``None``. A checkpoint
                without MSA conditioning refuses it (``model_capacity``).

        Returns:
            A [`PreparedInput`][] containing [`EsmFold2Input`][] features and
                their preparation context.
        """
        return super().prepare_input(structure, msa=msa)

    @property
    def seed(self) -> int:
        r"""Seed used to embed missing reference conformers."""
        return self.config.seed

    @seed.setter
    def seed(self, seed: int) -> None:
        self.config.seed = seed


def is_antibody_sequence(sequence: str) -> bool:
    r"""
    Check whether a sequence contains only antibody variable domains.

    Args:
        sequence: Amino-acid sequence. Mutable ``#`` positions are treated as alanine
            during numbering.

    Returns:
        ``True`` when numbering succeeds and every detected domain is a heavy or light
            antibody variable domain; otherwise ``False``.
    """
    resolved = sequence.replace(_MUTABLE_TOKEN, "A")
    try:
        chains = _antibody_domains(resolved)
    except ChainParseError:
        return False
    valid_chain_types = {"H", "K", "L"}
    return all(chain.chain_type in valid_chain_types for chain in chains)


def antibody_cdr_indices(sequence: str) -> list[int]:
    r"""
    Return the Chothia CDR positions in an antibody Fv sequence.

    Args:
        sequence: Antibody Fv amino-acid sequence.

    Returns:
        Zero-based sequence indices for CDR1, CDR2, and CDR3 of each variable domain,
            with the heavy domain listed before the light domain when both are present.
    """
    chains = _antibody_domains(sequence)
    if len(chains) == 2 and not chains[0].is_heavy_chain():
        chains.reverse()
    indices: list[int] = []
    for chain in chains:
        for cdr in (chain.cdr1_seq, chain.cdr2_seq, chain.cdr3_seq):
            start = sequence.find(cdr)
            if start < 0:
                fail("value_invalid", RequestRef("sequence", sequence), cdr=cdr)
            indices.extend(range(start, start + len(cdr)))
    return indices


def antibody_cdr_prompt(fv_sequence: str) -> str:
    r"""
    Mark the CDR residues of an antibody Fv sequence as designable.

    Args:
        fv_sequence: Antibody Fv amino-acid sequence.

    Returns:
        A sequence-length prompt with each Chothia CDR residue replaced by ``#`` and
            each framework residue preserved.
    """
    cdr_indices = set(antibody_cdr_indices(fv_sequence))
    return "".join(_MUTABLE_TOKEN if i in cdr_indices else residue for i, residue in enumerate(fv_sequence))


def _standard_slots(system: MolecularSystem, slots: SlotMap, lossy: NDArray[np.int64]) -> NDArray[np.bool_]:
    r"""Identify unmodified polymer slots without inheriting the parent residue's charge table."""
    component = slots.layout.token_component
    entity = system.instance_entity[pointer_to_index(system.instance_component_ptr)[component]]
    polymer = known(system.entity_type_state[entity]) & (system.entity_type[entity] == EntityType.POLYMER)
    names = system.text("component", system.component_symbol[component])
    explicit_unknown = np.isin(names, ("UNK", "N", "DN", "MSE"))
    standard = (
        polymer
        & np.isin(slots.layout.token_class, _STANDARD_RESIDUES)
        & (~np.isin(component, lossy) | explicit_unknown)
    )
    return standard[slots.token]


def _msa_rows(
    msa: Mapping[str, MSA] | MsaCollection | None, system: MolecularSystem, layout: TokenLayout
) -> MsaRows | None:
    r"""Pair protein MSA pools onto the token layout and reject nucleic alignment rows."""
    if msa is None:
        return None
    plan = msa if isinstance(msa, MsaCollection) else pair_msas(msa, system, layout)
    if plan is None:
        return None
    rows = msa_rows(plan, system, layout)
    if (CLASS_MONOMER[rows.token[1:]] > _PROTEIN).any():
        fail("model_capacity", RequestRef("msa", "a nucleic alignment"))
    return rows


def _msa_features(
    rows: MsaRows | None,
    tokens: NDArray[np.int64],
    *,
    msa_conditioning: bool,
    dtype: torch.dtype,
) -> dict[str, Tensor]:
    r"""Encode paired MSA tokens, deletion flags, and scaled deletion counts."""
    if rows is None:
        if not msa_conditioning:
            return {"deletion_mean": torch.zeros(len(tokens), dtype=dtype)}
        # MSA-conditioned checkpoints (including msa_encoder_overwrite=True) always run
        # the MSA encoder on a depth-1 query-only alignment when no external MSA is supplied.
        token = torch.from_numpy(tokens.astype(np.int64)).unsqueeze(0)
        return {
            "msa_tokens": token,
            "has_deletion": torch.zeros_like(token, dtype=torch.bool),
            "deletion_value": torch.zeros(token.shape, dtype=dtype),
            "deletion_mean": torch.zeros(len(tokens), dtype=dtype),
            "msa_mask": torch.ones_like(token, dtype=torch.bool),
        }
    token = torch.from_numpy(rows.token.astype(np.int64))
    calc_dtype = dtype
    np_dtype = np.float64 if calc_dtype == torch.float64 else np.float32
    deletions = torch.from_numpy(rows.deletions.astype(np_dtype))
    deletion_value = (math.pi / 2) * torch.atan(deletions / 3)
    return {
        "msa_tokens": token,
        "has_deletion": torch.from_numpy(rows.deletions > 0),
        "deletion_value": deletion_value.to(dtype=dtype),
        "deletion_mean": deletion_value.mean(dim=0).to(dtype=dtype),
        "msa_mask": torch.ones_like(token, dtype=torch.bool),
    }


def _atom_names(system: MolecularSystem, atoms: NDArray[np.int64]) -> list[str]:
    r"""Format atom names into four printable characters, abbreviating non-conforming names by element."""
    norm_names, norm_numbers = normalized_atom_identities(system, atoms, mse_to_met=True)
    names = norm_names.tolist()
    instance = pointer_to_index(system.instance_component_ptr)[
        pointer_to_index(system.component_atom_ptr)[atoms]
    ].tolist()
    elements = norm_numbers.tolist()
    counts: dict[tuple[int, str], int] = {}
    encoded = []
    for name, owner, number in zip(names, instance, elements):
        if len(name) > 4 or any(not 32 <= ord(character) < 96 for character in name):
            element = ELEMENTS[number].upper()
            counts[owner, element] = counts.get((owner, element), 0) + 1
            name = f"{element}{counts[owner, element]}"[:4]
        encoded.append(name)
    return encoded


def _token_bonds(system: MolecularSystem, layout: TokenLayout, *, dtype: torch.dtype) -> Tensor:
    r"""
    ``[N, N, 1]``: 1 between two tokens a KNOWN covalent edge joins (upstream's per-atom component bonds and covalent
    connections), except polymer junctions -- an edge from one component's next port to another's previous port in
    the same instance -- which upstream never lists between residue tokens.
    """
    s = system.arrays()
    first, second = s["edge_index"].astype(np.int64)
    component = pointer_to_index(s["component_atom_ptr"])
    left, right = component[first], component[second]
    port = s["component_port"].astype(np.int64)
    junction = ((port[left, 1] == first) & (port[right, 0] == second)) | (
        (port[left, 0] == first) & (port[right, 1] == second)
    )
    instance = pointer_to_index(s["instance_component_ptr"])
    junction &= (left != right) & (instance[left] == instance[right])
    covalent = known(s["bond_kind_state"]) & (s["bond_kind"] == BondKind.COVALENT)
    a, b = layout.atom_token[first], layout.atom_token[second]
    linked = covalent & ~junction & (a >= 0) & (b >= 0) & (a != b)
    bonds = torch.zeros(len(layout.token_component), len(layout.token_component), dtype=dtype)
    bonds[torch.from_numpy(a[linked]), torch.from_numpy(b[linked])] = 1
    bonds[torch.from_numpy(b[linked]), torch.from_numpy(a[linked])] = 1
    return bonds.unsqueeze(-1)


def _esm_features(system: MolecularSystem, layout: TokenLayout, molecule_type: NDArray[np.int64]) -> dict[str, Tensor]:
    r"""Encode per-instance protein sequences with canonical ``TOKENS`` IDs for ESMC."""
    pointer = system.instance_component_ptr
    token_instance = pointer_to_index(pointer)[layout.token_component]
    proteins = np.unique(token_instance[molecule_type == 0])
    classes = token_classes(system).token
    width = int(np.diff(pointer)[proteins].max()) + 2 if len(proteins) else 2
    tokens = torch.full((max(len(proteins), 1), width), TOKEN_INDEX["<pad>"], dtype=torch.long)
    mask = torch.zeros(tokens.shape, dtype=torch.bool)
    rows = [[TOKEN_INDEX["<cls>"], TOKEN_INDEX["<eos>"]]] if not len(proteins) else []
    standard_aa = frozenset(TOKEN_INDEX[token] for token in STANDARD_AMINO_ACID_TOKENS)
    for instance in proteins.tolist():
        token_ids = [
            int(k) if int(k) in standard_aa else TOKEN_INDEX["X"]
            for k in classes[pointer[instance] : pointer[instance + 1]]
        ]
        rows.append([TOKEN_INDEX["<cls>"], *token_ids, TOKEN_INDEX["<eos>"]])
    for row, ids in enumerate(rows):
        tokens[row, : len(ids)] = torch.tensor(ids, dtype=torch.long)
        mask[row, : len(ids)] = True
    row_of = np.full(len(pointer) - 1, -1, dtype=np.int64)
    row_of[proteins] = np.arange(len(proteins))
    has_esmc = molecule_type == 0
    position = row_of[token_instance] * width + layout.token_component - pointer[token_instance] + 1
    return {
        "esm_tokens": tokens,
        "esm_mask": mask,
        "token_to_esmc": torch.from_numpy(np.where(has_esmc, position, 0)),
        "token_has_esmc": torch.from_numpy(has_esmc),
    }


def _features(
    system: MolecularSystem,
    slots: SlotMap,
    tokens: NDArray[np.int64],
    references: NDArray[np.float64],
    charges: NDArray[np.int8],
    rows: MsaRows | None,
    *,
    msa_conditioning: bool,
    device: torch.device,
    dtype: torch.dtype,
) -> EsmFold2Input:
    r"""Assemble the ESMFold2 input tensor container over the prepared slot axis."""
    s = system.arrays()
    layout = slots.layout
    atom = slots.atom
    num_atoms, num_tokens = len(atom), len(layout.token_component)
    atom_component = pointer_to_index(s["component_atom_ptr"])
    pointer = s["instance_component_ptr"]
    token_instance = pointer_to_index(pointer)[layout.token_component]
    entity = s["instance_entity"]
    copy = system.instance_entity_ordinal
    molecule_type = np.array(
        [ESMFOLD2_LAYOUT.monomer_types.get(MonomerType(m), _NONPOLYMER) for m in CLASS_MONOMER[tokens].tolist()],
        dtype=np.int64,
    )
    slot_of = np.full(len(s["atom_symbol"]), -1, dtype=np.int64)
    slot_of[atom] = np.arange(num_atoms)
    space = atom_component[atom]
    names = _atom_names(system, atom)
    _, norm_numbers = normalized_atom_identities(system, atom, mse_to_met=True)
    tensors: dict[str, Tensor] = {
        "token_index": torch.arange(num_tokens),
        "residue_index": torch.from_numpy(layout.token_component - pointer[token_instance]),
        "chain_index": torch.from_numpy(token_instance),
        "symmetry_index": torch.from_numpy(copy[token_instance]),
        "entity_index": torch.from_numpy(entity[token_instance].astype(np.int64)),
        "molecule_type": torch.from_numpy(molecule_type),
        "residue_type_ids": torch.from_numpy(tokens),
        "token_bonds": _token_bonds(system, layout, dtype=dtype),
        "reference_positions": torch.from_numpy(references),
        "reference_elements": torch.from_numpy(norm_numbers),
        "reference_charges": torch.from_numpy(charges).to(dtype=dtype),
        "reference_atom_name_characters": torch.tensor(
            [[ord(c) - 32 if c != " " else 0 for c in name.ljust(4)] for name in names], dtype=torch.long
        ).reshape(num_atoms, 4),
        "reference_space_id": torch.from_numpy(space),
        "atom_to_token": torch.from_numpy(slots.token),
        "token_representative_atom_index": torch.from_numpy(
            slot_of[token_representatives(system, layout, ESMFOLD2_LAYOUT)]
        ),
        **_msa_features(rows, tokens, msa_conditioning=msa_conditioning, dtype=dtype),
    }
    esm = _esm_features(system, layout, molecule_type)
    tensors["token_has_esmc"] = esm.pop("token_has_esmc")
    tensors["token_to_esmc"] = esm.pop("token_to_esmc")
    placed = {
        name: (
            project_model_features(
                value, torch.ones_like(value, dtype=torch.bool), dtype=dtype, feature=f"ESMFold2 prepared {name}"
            ).to(device=device)
            if value.is_floating_point()
            else value.to(device=device)
        )
        for name, value in tensors.items()
    }
    return EsmFold2Input(  # type: ignore[call-arg]
        **{name: value.unsqueeze(0) for name, value in placed.items()},
        **{name: value.to(device=device) for name, value in esm.items()},
    )


def _antibody_domains(sequence: str) -> list[Chain]:
    r"""Number antibody domains with the released ANARCI workflow."""
    try:
        return Chain.multiple_domains(
            sequence,
            scheme=_ANTIBODY_CDR_SCHEME,
            cdr_definition=_ANTIBODY_CDR_SCHEME,
            allowed_species=None,
            use_anarcii=False,
        )
    except FileNotFoundError as error:
        if error.filename != "hmmscan":
            raise
        raise FileNotFoundError(
            "ANARCI requires HMMER 3: install HMMER and make its hmmscan executable available on PATH."
        ) from error
