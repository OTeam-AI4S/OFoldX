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

r"""Input preparation for RoseTTAFold2NA."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Self, cast

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from torch import Tensor

from ...chemistry.payload import ChemistryProfile
from ...chemistry.profile import NTOTAL, NTOTALDOFS, canonical_chemistry_rows, get_chem_data
from ...data.molecular import EntityType, MolecularSystem, MonomerType
from ...data.structure import Structure
from ...data.tokenization import (
    CLASS_MONOMER,
    STANDARD_AMINO_ACID_TOKENS,
    TOKEN_INDEX,
    TOKENS,
    TokenLayout,
    select_tokens,
)
from ...data.validation import pointer_to_index
from ...errors import RequestRef, StructureRef, fail
from ...functions.chemistry import is_nucleic_token
from ...functions.kinematics.nucleic import template_pair_features
from ...msa import MSA, MsaCollection, msa_rows, pair_msas
from ...msa.alignment import instance_monomer
from ...provenance import Records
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
    component_records,
    gate,
    missing_reference,
    reference_conformer_features,
)
from ..processing import preparation_generator, project_model_features
from ..targets import SymmetryPolicy, TruthState, prepare_target
from .config import RosettaFoldNAProcessorConfig
from .model import (
    RosettaFoldNACoordinateConverter,
    RosettaFoldNAInput,
    RosettaFoldNAModel,
    RosettaFoldNAStructureTarget,
)

_NA_CHEMISTRY = get_chem_data(ChemistryProfile.NUCLEIC_ACID)
_NA_CHEMICAL_ROWS = canonical_chemistry_rows(ChemistryProfile.NUCLEIC_ACID)
_NA_ROW_BY_NAME = {str(name).strip(): index for index, name in enumerate(_NA_CHEMISTRY.num2aa)}
_GAP = TOKEN_INDEX["-"]
_MAX_MSA_CYCLES = 10
_MSA_TOKEN_ALIASES = np.arange(len(TOKENS), dtype=np.int64)
_MSA_TOKEN_ALIASES[[TOKEN_INDEX[letter] for letter in "BZUJO"]] = [TOKEN_INDEX[letter] for letter in "DECXX"]


ROSETTAFOLD_NA_RESIDUE_SLOTS = {
    component: tuple(None if atom is None else str(atom).strip() for atom in _NA_CHEMISTRY.aa2long[index])
    for component, index in _NA_ROW_BY_NAME.items()
}
ROSETTAFOLD_NA_RESIDUE_SLOTS.update(
    {
        "DU": ROSETTAFOLD_NA_RESIDUE_SLOTS["DT"],
        "ADE": ROSETTAFOLD_NA_RESIDUE_SLOTS["A"],
        "CYT": ROSETTAFOLD_NA_RESIDUE_SLOTS["C"],
        "GUA": ROSETTAFOLD_NA_RESIDUE_SLOTS["G"],
        "URA": ROSETTAFOLD_NA_RESIDUE_SLOTS["U"],
    }
)

#: Layout declaring how OFoldX structures map onto RoseTTAFold2NA's token and slot axes.
ROSETTAFOLD_NA_LAYOUT = LayoutTable(
    family="rosettafoldna",
    monomer_types={
        MonomerType.PROTEIN: 0,
        MonomerType.RNA: 1,
        MonomerType.DNA: 2,
    },
    residue_slots=ROSETTAFOLD_NA_RESIDUE_SLOTS,
    monomer_slots={
        MonomerType.PROTEIN: ROSETTAFOLD_NA_RESIDUE_SLOTS["UNK"],
        MonomerType.RNA: ROSETTAFOLD_NA_RESIDUE_SLOTS["N"],
        MonomerType.DNA: ROSETTAFOLD_NA_RESIDUE_SLOTS["DX"],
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
        MonomerType.RNA: ("OP1", "P", "OP2"),
        MonomerType.DNA: ("OP1", "P", "OP2"),
    },
    representative={},
    representative_default={
        MonomerType.PROTEIN: "CA",
        MonomerType.RNA: "C4'",
        MonomerType.DNA: "C4'",
    },
    exclude_water=True,
)
ROSETTAFOLD_NA_GATING = GatingPolicy(
    required_states=frozenset({"atomic_number"}),
    allow_unresolved_protonation=True,
)

#: Canonical token classes admitted to the residue token axis.
_RESIDUE_CLASS_MASK = np.isin(
    CLASS_MONOMER,
    (int(MonomerType.PROTEIN), int(MonomerType.RNA), int(MonomerType.DNA)),
)

#: Canonical token whose shared chemistry row is the generic unknown residue (UNK).
_TEMPLATE_UNKNOWN_TOKEN = _NA_CHEMICAL_ROWS.index(_NA_ROW_BY_NAME["UNK"])


def _template_pair_features(coordinates: Tensor, pair_mask: Tensor) -> Tensor:
    r"""Run shared template pair featurization, promoting only low-precision distance kernels."""
    dtype = coordinates.dtype
    if dtype in (torch.float16, torch.bfloat16):
        promoted = torch.promote_types(dtype, torch.float32)
        result = template_pair_features(coordinates.to(dtype=promoted), pair_mask.to(dtype=promoted))[0]
        return result.to(dtype=dtype)
    return template_pair_features(coordinates, pair_mask)[0]


class RosettaFoldNAProcessor(Processor):
    r"""
    Prepare protein, RNA, and DNA complexes for RoseTTAFold2NA.

    Args:
        config: Input-processing configuration. Defaults to a new instance of ``config_class``.
        device: Device of the prepared tensors. ``None`` selects CPU.
        dtype: Floating-point dtype of the prepared tensors. ``None`` selects ``torch.float32``.
        seed: Optional override for the reference-conformer seed.

    Notes:
        Retains the supplied configuration instance when ``seed`` is ``None``.
        Copies a supplied configuration before applying an explicit seed.

        Polymer residue tokens for protein, RNA, and DNA chains are prepared through the
        OFoldX layout and slot-map APIs. Non-polymer components and non-standard per-atom
        components are excluded from the model token axis and lose their coordinates on
        decode. Supplied MSAs are paired with ``pair_msas`` and capped at the configured
        depth; with no MSA the query sequence is used as the single clustered and extra row.
    """

    config_class = RosettaFoldNAProcessorConfig
    config: RosettaFoldNAProcessorConfig

    def __init__(
        self,
        config: RosettaFoldNAProcessorConfig | None = None,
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
        Construct a processor validated against a RoseTTAFold2NA model.

        Args:
            model: Model whose architecture the processor must match.
            device: Device of the prepared tensors. ``None`` selects CPU.
            dtype: Floating-point dtype of the prepared tensors. ``None`` selects ``torch.float32``.

        Returns:
            A processor with the matching loader and template feature layout.
        """
        if not isinstance(model, RosettaFoldNAModel):
            fail("value_invalid", RequestRef("model", type(model).__name__))
        model_config = cast(RosettaFoldNAModel, model).config
        defaults = cls.config_class()
        config = cls.config_class(
            loader=model_config.loader.copy(),
            max_templates=min(defaults.max_templates, model_config.loader.num_templates),
            template_1d_channels=model_config.template_1d_channels,
            template_2d_channels=model_config.template_2d_channels,
            template_torsion_channels=model_config.template_torsion_channels,
        )
        processor = cls(config, device=device, dtype=dtype)
        processor.validate_model_input_layout(model)
        return processor

    def validate_model_input_layout(self, model: Model) -> None:
        r"""Require the model architecture and loader limits to match the prepared features."""
        if not isinstance(model, RosettaFoldNAModel):
            fail("value_invalid", RequestRef("model", type(model).__name__))
        model_config = model.config
        model_loader = model_config.loader
        for name in ("num_templates", "max_latent_rows", "max_extra_rows"):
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
    ) -> PreparedInput[RosettaFoldNAInput]:
        r"""
        Prepare model features for a protein-RNA-DNA complex.

        Args:
            structure: The target; non-polymer and non-standard components are not
                model inputs and lose their coordinates on decode. Every supplied DNA
                chain is an explicit strand (upstream ``S`` single-strand convention);
                upstream ``D`` double-strand auto-complement behavior is reproduced by
                supplying both complementary DNA strands as chains.
            msa: Optional MSA pools by instance (paired with ``pair_msas``), an exact
                row plan, or ``None`` for query-only input.
            templates: Optional aligned protein template evidence. Canonical alignments
                are resolved through :func:`ofoldx.templates.resolve_template`,
                placement frames through
                :func:`ofoldx.templates.template_alignment_frames`, and per-chain
                evidence fills up to ``config.max_templates`` slots. Without template
                evidence one canonical blank slot is emitted. The template 1D confidence
                channel is the canonical residue-backbone availability mask (the
                canonical ``Template`` protocol carries coordinates and alignments, not
                upstream alignment scores).
            generator: Optional NumPy or PyTorch random generator controlling
                preparation randomness (reference embedding, MSA row sampling/masking,
                template realignment, and blank-template noise). ``None`` uses the
                configured processor seed.

        Returns:
            The prepared single-item input and its target correspondence. Cycle-stacked
            MSA features and token indices carry a 10-cycle axis; supplied templates use
            upstream coordinate, torsion, confidence, pair-mask, frame, and realignment
            rules, while omitted templates use one upstream blank template slot.

        Raises:
            UnsupportedError: ``model_capacity`` for a structure without a supported
                protein, RNA, or DNA residue token.
            InvalidRequestError: ``msa_plan_too_deep`` for an exact plan deeper than
                ``config.max_msa_depth``.
        """
        if generator is not None and not isinstance(generator, (np.random.Generator, torch.Generator)):
            fail(
                "value_invalid",
                RequestRef("generator", type(generator).__name__),
                expected="NumPy or PyTorch generator",
            )
        torch_generator = preparation_generator(generator)
        if torch_generator is None:
            torch_generator = torch.Generator(device="cpu").manual_seed(self.seed)
        system = structure.system
        full = token_layout(system, ROSETTAFOLD_NA_LAYOUT)
        classes = full.token_class.astype(np.int64, copy=False)
        arrays = system.arrays()
        entity = arrays["instance_entity"]
        polymer = (arrays["entity_type_state"][entity] > 0) & (arrays["entity_type"][entity] == EntityType.POLYMER)
        token_instance = pointer_to_index(system.instance_component_ptr)[full.token_component]
        keep = full.token_is_residue & _RESIDUE_CLASS_MASK[classes] & polymer[token_instance]
        layout = full if bool(keep.all()) else select_tokens(full, keep)
        if not len(layout.token_component):
            fail(
                "model_capacity",
                StructureRef(),
                item="no protein, RNA, or DNA residue tokens",
            )
        token_instance = pointer_to_index(system.instance_component_ptr)[layout.token_component]

        canonical, losses = model_tokens(system, layout)
        canonical_tokens = canonical.astype(np.int64, copy=False)
        length = len(layout.token_component)

        slots = slot_map(system, layout, ROSETTAFOLD_NA_LAYOUT)
        accepted = gate(structure, slots, ROSETTAFOLD_NA_GATING)
        embed = missing_reference(system)
        embedding_seed = self.seed
        if self.config.augment_reference_positions and generator is not None and np.any(embed):
            embedding_seed = int(
                torch.randint(
                    2**31 - 1,
                    (),
                    generator=torch_generator,
                    device=torch_generator.device,
                ).item()
            )
        _coordinates, _charges, sources, reference_records = reference_conformer_features(
            structure,
            slots,
            embed=embed,
            seed=embedding_seed,
        )
        converter = RosettaFoldNACoordinateConverter().to(device=self.device, dtype=self.dtype)

        chain_ids = _chain_ids(system, layout)
        plan = _msa_plan(
            msa,
            system,
            layout,
            max_msa_depth=self.config.max_msa_depth,
            min_evidence_chain_length=self.config.min_evidence_chain_length,
        )
        if plan is None:
            msa_class = canonical_tokens[None, :].copy()
            deletions = np.zeros((1, length), dtype=np.float32)
        else:
            rows = msa_rows(plan, system, layout)
            if rows.token.shape[0] > self.config.max_msa_depth:
                fail(
                    "msa_plan_too_deep",
                    RequestRef("msa", str(rows.token.shape[0])),
                    limit=self.config.max_msa_depth,
                )
            msa_class = rows.token.astype(np.int64)
            deletions = rows.deletions.astype(np.float32)
        msa_tokens, deletions = _canonical_msa_tokens(
            msa_class,
            deletions,
            canonical_tokens,
            system=system,
            layout=layout,
            token_instance=token_instance,
            min_evidence_chain_length=self.config.min_evidence_chain_length,
        )
        residue_index, same_chain_indicator = _chain_features(chain_ids, length)
        term_info = _terminal_features(chain_ids, length)
        p_mask = float(self.config.loader.msa_mask)
        (
            token_cycle_index,
            masked_token_mask,
            clustered_msa_features,
            extra_msa_features,
        ) = _prepare_msa_features(
            torch.from_numpy(msa_tokens),
            torch.from_numpy(deletions),
            max_latent_rows=self.config.loader.max_latent_rows,
            max_extra_rows=self.config.loader.max_extra_rows,
            num_msa_cycles=_MAX_MSA_CYCLES,
            p_mask=p_mask,
            term_info=torch.from_numpy(term_info),
            generator=torch_generator,
            dtype=self.dtype,
        )
        token_cycle_np = token_cycle_index.detach().cpu().numpy().astype(np.int64, copy=False)
        masked_cycle_np = masked_token_mask.detach().cpu().numpy().astype(bool, copy=False)

        (
            template_1d_features,
            template_2d_features,
            template_coordinates,
            template_torsion_features,
            template_pair_mask,
            initial_coordinates,
        ) = _template_features(
            templates,
            canonical_tokens,
            system=system,
            layout=layout,
            token_instance=token_instance,
            same_chain_indicator=same_chain_indicator,
            max_templates=self.config.max_templates,
            num_template_slots=self.config.loader.num_templates,
            min_evidence_chain_length=self.config.min_evidence_chain_length,
            random_noise=self.config.random_noise,
            generator=torch_generator,
            template_1d_channels=self.config.template_1d_channels,
            template_torsion_channels=self.config.template_torsion_channels,
            converter=converter,
            device=self.device,
            dtype=self.dtype,
        )
        initial_torsions = torch.zeros((length, NTOTALDOFS, 2), dtype=self.dtype, device=self.device)
        unmasked_cycle_np = np.broadcast_to(canonical_tokens[None, :], token_cycle_np.shape).copy()

        values: dict[str, Tensor] = {
            "clustered_msa_features": clustered_msa_features,
            "extra_msa_features": extra_msa_features,
            "token_index": torch.from_numpy(token_cycle_np),
            "unmasked_token_index": torch.from_numpy(unmasked_cycle_np),
            "masked_token_mask": torch.from_numpy(masked_cycle_np),
            "initial_coordinates": initial_coordinates,
            "initial_torsions": initial_torsions,
            "residue_index": torch.from_numpy(residue_index),
            "template_1d_features": template_1d_features,
            "template_2d_features": template_2d_features,
            "template_coordinates": template_coordinates,
            "template_torsion_features": template_torsion_features,
            "template_pair_mask": template_pair_mask,
            "same_chain_indicator": torch.from_numpy(same_chain_indicator),
        }
        placed = _placed(values, device=self.device, dtype=self.dtype)
        features = RosettaFoldNAInput(**placed, batch_size=[])  # type: ignore[call-arg]

        conformers = np.zeros(len(system.component_symbol), dtype=np.uint8)
        bound = slots.atom >= 0
        conformers[pointer_to_index(system.component_atom_ptr)[slots.atom[bound]]] = sources[bound]
        records = Records.concat(
            (
                component_records("encoding_loss", losses.component),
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
        prepared: PreparedInput[RosettaFoldNAInput],
    ) -> RosettaFoldNAStructureTarget:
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
        return RosettaFoldNAStructureTarget(  # type: ignore[call-arg]
            coordinates=torch.from_numpy(coordinates).to(self.device).unsqueeze(0),
            coordinate_mask=torch.from_numpy(coordinate_mask).to(self.device).unsqueeze(0),
            token_mask=torch.from_numpy(token_mask).to(self.device).unsqueeze(0),
            resolution=torch.tensor([truth.resolution if stated else -1.0], dtype=self.dtype, device=self.device),
            resolution_mask=torch.tensor([stated], device=self.device),
            batch_size=[1],
        )

    @property
    def seed(self) -> int:
        r"""Deterministic seed for reference embedding and the fixed preparation stream."""
        return self.config.seed

    @seed.setter
    def seed(self, seed: int) -> None:
        self.config.seed = seed


def _residue_slot_table() -> dict[str, tuple[str | None, ...]]:
    r"""Return the 36-slot atom-name table for every protein, RNA, and DNA residue."""
    table = {
        component: tuple(None if atom is None else str(atom).strip() for atom in _NA_CHEMISTRY.aa2long[index])
        for component, index in _NA_ROW_BY_NAME.items()
    }
    table["DU"] = table["DT"]
    table["ADE"] = table["A"]
    table["CYT"] = table["C"]
    table["GUA"] = table["G"]
    table["URA"] = table["U"]
    return table


def _chemistry_token_index(chemistry_name: str) -> int:
    r"""Return the canonical token index mapped to one shared chemistry residue name."""
    return _NA_CHEMICAL_ROWS.index(_NA_ROW_BY_NAME[chemistry_name])


#: Canonical atom slots for each supported residue component.


def _msa_plan(
    msa: Mapping[str, MSA] | MsaCollection | None,
    system: MolecularSystem,
    layout: TokenLayout,
    *,
    max_msa_depth: int,
    min_evidence_chain_length: int,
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
    lengths = np.diff(pointer)
    names = system.symbols()["instance"]
    eligible = {
        str(names[int(system.instance_symbol[instance])])
        for instance in participating.tolist()
        if int(lengths[instance]) >= min_evidence_chain_length
    }
    pools = {name: pool for name, pool in msa.items() if name in eligible}
    plan = pair_msas(pools, system, layout, max_rows=max_msa_depth)
    if plan is not None and plan.row_pairing.shape[0] > max_msa_depth:
        fail(
            "msa_plan_too_deep",
            RequestRef("msa", str(plan.row_pairing.shape[0])),
            limit=max_msa_depth,
        )
    return plan


def _canonical_msa_tokens(
    msa_tokens: NDArray[np.int64],
    deletions: NDArray[np.float32],
    canonical_tokens: NDArray[np.int64],
    *,
    system: MolecularSystem,
    layout: TokenLayout,
    token_instance: NDArray[np.int64],
    min_evidence_chain_length: int,
) -> tuple[NDArray[np.int64], NDArray[np.float32]]:
    r"""Apply canonical MSA aliases, chain eligibility, query forcing, and non-protein fills."""
    token = _MSA_TOKEN_ALIASES[np.clip(msa_tokens, 0, len(TOKENS) - 1)].astype(np.int64, copy=True)
    cleared = np.array(deletions, dtype=np.float32, copy=True)
    monomer = instance_monomer(system)
    lengths = np.diff(system.instance_component_ptr)
    used = np.isin(monomer, (MonomerType.PROTEIN, MonomerType.RNA, MonomerType.DNA)) & (
        lengths >= min_evidence_chain_length
    )
    used_tokens = used[token_instance]
    token[1:, ~used_tokens] = _GAP
    cleared[:, ~used_tokens] = 0.0
    token[0] = canonical_tokens
    for instance in np.unique(token_instance[monomer[token_instance] != MonomerType.PROTEIN]).tolist():
        columns = np.flatnonzero(token_instance == instance)
        gapped = (token[:, columns] == _GAP).all(axis=1)
        token[np.ix_(gapped, columns)] = token[0, columns]
    return token.astype(np.int64, copy=False), cleared


def _terminal_features(chain_ids: NDArray[np.int64], length: int) -> NDArray[np.float32]:
    r"""Flag each chain's first and last token as N- and C-terminal."""
    features = np.zeros((length, 2), dtype=np.float32)
    if not length:
        return features
    for chain in np.unique(chain_ids).tolist():
        columns = np.flatnonzero(chain_ids == chain)
        if len(columns):
            features[columns[0], 0] = 1.0
            features[columns[-1], 1] = 1.0
    return features


def _cluster_feature_sums(
    data: Tensor, assignment: Tensor, num_clusters: int, length: int, *, dtype: torch.dtype
) -> Tensor:
    r"""Sum sequence feature vectors into their assigned MSA clusters."""
    return torch.zeros(num_clusters, length, data.shape[-1], device=data.device, dtype=dtype).scatter_add(
        0,
        assignment.view(-1, 1, 1).expand(-1, length, data.shape[-1]),
        data.to(dtype=dtype),
    )


def _prepare_msa_features(
    msa: Tensor,
    deletions: Tensor,
    *,
    max_latent_rows: int,
    max_extra_rows: int,
    num_msa_cycles: int,
    p_mask: float,
    term_info: Tensor,
    generator: torch.Generator,
    dtype: torch.dtype,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    r"""Build cycle-stacked 72-class seed and extra MSA features matching upstream MSAFeaturize."""
    device = generator.device
    msa = msa.to(device=device, dtype=torch.long)
    deletions = deletions.to(device=device, dtype=dtype)
    term_info = term_info.to(device=device, dtype=dtype)
    num_sequences, length = msa.shape
    vocabulary_size = len(TOKENS)
    gap = _GAP
    mask_index = TOKEN_INDEX["<mask>"]
    eps = 1e-6
    raw_profile = F.one_hot(msa, num_classes=vocabulary_size).to(dtype=dtype).mean(dim=0)
    num_clusters = min(num_sequences, max_latent_rows)
    random_amino_acid = torch.zeros(vocabulary_size, dtype=dtype, device=device)
    random_amino_acid[[TOKEN_INDEX[token] for token in STANDARD_AMINO_ACID_TOKENS]] = 0.05
    masked_token_sequences: list[Tensor] = []
    masked_token_masks: list[Tensor] = []
    seed_msa_features: list[Tensor] = []
    extra_msa_features: list[Tensor] = []
    for _ in range(num_msa_cycles):
        if num_sequences > 1:
            sample = torch.randperm(num_sequences - 1, device=device, generator=generator)
        else:
            sample = torch.empty(0, dtype=torch.long, device=device)
        selected = sample[: max(num_clusters - 1, 0)]
        clustered_msa = torch.cat((msa[:1], msa[1:][selected]), dim=0)
        clustered_deletions = torch.cat((deletions[:1], deletions[1:][selected]), dim=0)
        same_amino_acid = F.one_hot(clustered_msa, num_classes=vocabulary_size).to(dtype=dtype)
        probabilities = 0.1 * random_amino_acid[None, None, :] + 0.1 * raw_profile[None, :, :] + 0.1 * same_amino_acid
        probabilities[..., mask_index] = 0.7
        mask_samples = torch.multinomial(
            probabilities.clamp_min(eps).reshape(-1, vocabulary_size),
            1,
            generator=generator,
        ).reshape(probabilities.shape[:2])
        masked_positions = torch.rand(clustered_msa.shape, device=device, generator=generator) < p_mask
        masked_positions = masked_positions & ~is_nucleic_token(clustered_msa)
        masked_msa = torch.where(masked_positions, mask_samples, clustered_msa)
        masked_token_sequences.append(masked_msa[0].clone())
        masked_token_masks.append(masked_positions[0].clone())
        if num_sequences - num_clusters >= max_extra_rows:
            extra_count = max_extra_rows
            extra_msa = torch.cat((masked_msa[:1], msa[1:][sample[max(num_clusters - 1, 0) :]]), dim=0)
            extra_deletions = torch.cat(
                (clustered_deletions[:1], deletions[1:][sample[max(num_clusters - 1, 0) :]]), dim=0
            )
            extra_mask = torch.full(extra_msa.shape, False, device=device)
            extra_mask[0] = masked_positions[0]
        elif num_sequences - num_clusters < 1:
            extra_count = num_clusters
            extra_msa = masked_msa.clone()
            extra_deletions = clustered_deletions.clone()
            extra_mask = masked_positions.clone()
        else:
            extra_count = min(num_sequences, max_extra_rows)
            added_msa = msa[1:][sample[max(num_clusters - 1, 0) :]]
            added_deletions = deletions[1:][sample[max(num_clusters - 1, 0) :]]
            added_mask = torch.full(added_msa.shape, False, device=device)
            extra_msa = torch.cat((masked_msa, added_msa), dim=0)
            extra_deletions = torch.cat((clustered_deletions, added_deletions), dim=0)
            extra_mask = torch.cat((masked_positions, added_mask), dim=0)
        extra_pool = extra_msa.shape[0]
        clustered_onehot = F.one_hot(masked_msa, num_classes=vocabulary_size).to(dtype=dtype)
        extra_onehot = F.one_hot(extra_msa, num_classes=vocabulary_size).to(dtype=dtype)
        clustered_counts = torch.logical_and(~masked_positions, clustered_msa != gap).to(dtype=dtype)
        extra_counts = torch.logical_and(~extra_mask, extra_msa != gap).to(dtype=dtype)
        agreement = torch.matmul(
            (extra_counts[:, :, None] * extra_onehot).view(extra_pool, -1),
            (clustered_counts[:, :, None] * clustered_onehot).view(num_clusters, -1).T,
        )
        assignment = torch.argmax(agreement, dim=-1)
        clustered_valid = ~masked_positions
        clustered_profile = _cluster_feature_sums(
            (~extra_mask)[:, :, None] * extra_onehot,
            assignment,
            num_clusters,
            length,
            dtype=dtype,
        )
        clustered_profile = clustered_profile + clustered_valid[:, :, None] * clustered_profile
        profile_counts = _cluster_feature_sums(
            (~extra_mask)[:, :, None].to(dtype=dtype),
            assignment,
            num_clusters,
            length,
            dtype=dtype,
        ).view(num_clusters, length)
        profile_counts = profile_counts + clustered_valid.to(dtype=dtype)
        profile_counts = profile_counts + eps
        clustered_profile = clustered_profile / profile_counts[:, :, None]
        clustered_mean_deletions = _cluster_feature_sums(
            ((~extra_mask) * extra_deletions)[:, :, None],
            assignment,
            num_clusters,
            length,
            dtype=dtype,
        ).view(num_clusters, length)
        clustered_mean_deletions = clustered_mean_deletions + clustered_valid * clustered_deletions
        clustered_mean_deletions = clustered_mean_deletions / profile_counts
        scaled_clustered_deletions = (2.0 / np.pi) * torch.arctan(clustered_deletions / 3.0)
        scaled_clustered_mean_deletions = (2.0 / np.pi) * torch.arctan(clustered_mean_deletions / 3.0)
        seed_deletions = torch.stack((scaled_clustered_deletions, scaled_clustered_mean_deletions), dim=-1)
        seed_msa = torch.cat(
            (
                clustered_onehot,
                clustered_profile,
                seed_deletions,
                term_info[None].expand(num_clusters, -1, -1),
            ),
            dim=-1,
        )
        scaled_extra_deletions = (2.0 / np.pi) * torch.arctan(extra_deletions[:extra_count] / 3.0)
        extra_features = torch.cat(
            (
                extra_onehot[:extra_count],
                scaled_extra_deletions[:, :, None],
                term_info[None].expand(extra_count, -1, -1),
            ),
            dim=-1,
        )
        seed_msa_features.append(seed_msa)
        extra_msa_features.append(extra_features)
    return (
        torch.stack(masked_token_sequences),
        torch.stack(masked_token_masks),
        torch.stack(seed_msa_features),
        torch.stack(extra_msa_features),
    )


def _template_features(
    templates: Sequence[Template],
    token_index: NDArray[np.int64],
    *,
    system: MolecularSystem,
    layout: TokenLayout,
    token_instance: NDArray[np.int64],
    same_chain_indicator: NDArray[np.int64],
    max_templates: int,
    num_template_slots: int,
    min_evidence_chain_length: int,
    random_noise: float,
    generator: torch.Generator | None = None,
    template_1d_channels: int,
    template_torsion_channels: int,
    converter: RosettaFoldNACoordinateConverter,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    r"""Build blank or canonical-template descriptors, frame masks, and slot-zero seed coordinates."""
    if isinstance(templates, (str, bytes)) or not isinstance(templates, Sequence):
        fail("value_invalid", RequestRef("templates", type(templates).__name__), expected="Sequence")
    template_list = tuple(templates)
    for template in template_list:
        if not isinstance(template, Template):
            fail("value_invalid", RequestRef("templates", type(template).__name__), expected="Template")
    length = token_index.shape[0]
    slot_limit = max(1, min(max_templates if max_templates > 0 else 1, num_template_slots))
    pointer = system.instance_component_ptr
    lengths = np.diff(pointer)
    position = layout.token_component - pointer[token_instance]
    chosen: dict[int, list[tuple[Template, tuple]]] = {}
    if template_list and max_templates > 0:
        for template in template_list:
            resolved = resolve_template(template, system, monomer_types=(MonomerType.PROTEIN,))
            frames = template_alignment_frames(resolved) if resolved else ()
            placed: dict[int, list[tuple[Any, int]]] = {}
            for alignment, frame in zip(resolved, frames, strict=True):
                placed.setdefault(alignment.target_instance_index, []).append((alignment, frame))
            for instance, template_alignments in placed.items():
                if lengths[instance] < min_evidence_chain_length:
                    continue
                slots = chosen.setdefault(instance, [])
                if len(slots) < slot_limit:
                    slots.append((template, tuple(template_alignments)))
    max_chosen = max((len(slots) for slots in chosen.values()), default=0)
    num_templates = max(1, max_chosen) if chosen else 1

    rng = generator if generator is not None else torch.Generator(device="cpu").manual_seed(0)
    protein_template = _NA_CHEMISTRY.INIT_CRDS.detach().to(device=device, dtype=dtype).reshape(NTOTAL, 3)
    nucleic_template = cast(Any, _NA_CHEMISTRY).INIT_NA_CRDS.detach().to(device=device, dtype=dtype).reshape(NTOTAL, 3)
    is_protein_np = CLASS_MONOMER[token_index] == int(MonomerType.PROTEIN)
    is_protein = torch.from_numpy(is_protein_np).to(device=device)
    coordinates = protein_template.unsqueeze(0).unsqueeze(0).expand(num_templates, length, NTOTAL, 3).clone()
    if (~is_protein).any():
        coordinates[:, ~is_protein] = nucleic_template
    if random_noise > 0.0 and is_protein.any():
        protein_count = int(is_protein_np.sum())
        shifts = (
            torch.empty((num_templates, protein_count, 1, 3), dtype=dtype, device=rng.device)
            .uniform_(-0.5 * random_noise, 0.5 * random_noise, generator=rng)
            .to(device=device)
        )
        coordinates[:, is_protein] = coordinates[:, is_protein] + shifts
    atom_mask = torch.zeros((num_templates, length, NTOTAL), dtype=torch.bool, device=device)
    template_1d = torch.zeros((num_templates, length, template_1d_channels), dtype=dtype, device=device)
    template_1d[:, :, _GAP] = 1.0
    frame_of = torch.full((num_templates, length), -1, dtype=torch.long, device=device)

    for instance, selected in chosen.items():
        tokens_np = np.flatnonzero(token_instance == instance)
        if not len(tokens_np):
            continue
        token_positions = position[tokens_np]
        for slot, (template, slot_alignments) in enumerate(selected):
            if slot >= num_templates:
                break
            chain_coordinates = coordinates[slot, tokens_np].clone()
            chain_mask = atom_mask[slot, tokens_np].clone()
            for alignment, frame in slot_alignments:
                chain = template.coordinates.chains[alignment.template_instance_id]
                for target_position, source_position in alignment.residue_pairs:
                    hits = np.flatnonzero(token_positions == target_position)
                    if not len(hits):
                        continue
                    local = int(hits[0])
                    token_global = int(tokens_np[local])
                    template_class = int(chain.token_class[source_position])
                    chemistry_row = _NA_CHEMICAL_ROWS[template_class]
                    atom_names = tuple(
                        None if atom is None else str(atom).strip() for atom in _NA_CHEMISTRY.aa2long[chemistry_row]
                    )
                    atom_coordinates, atom_present = chain.gather((source_position,), atom_names)
                    chain_coordinates[local] = torch.from_numpy(atom_coordinates).to(device=device, dtype=dtype)
                    chain_mask[local] = torch.from_numpy(atom_present).to(device=device)
                    template_1d[slot, token_global].zero_()
                    template_1d[slot, token_global, template_class] = 1.0
                    frame_of[slot, token_global] = int(frame)
            chain_coordinates = center_template(chain_coordinates, chain_mask)
            coordinates[slot, tokens_np] = chain_coordinates
            atom_mask[slot, tokens_np] = chain_mask

    same_chain = torch.from_numpy(same_chain_indicator).to(device=device, dtype=torch.bool)
    backbone_valid = atom_mask[..., :3].all(dim=-1)
    template_1d[..., -1] = backbone_valid.to(dtype=template_1d.dtype)
    same_frame = (frame_of[:, :, None] == frame_of[:, None, :]) & (frame_of[:, :, None] >= 0)
    pair_mask = backbone_valid[:, :, None] & backbone_valid[:, None, :] & same_chain[None] & same_frame
    pair_mask_dtype = pair_mask.to(dtype=dtype)
    backbone = coordinates[:, :, :3, :].view(1, num_templates, length, 3, 3).to(dtype=dtype)
    template_2d = _template_pair_features(backbone, pair_mask_dtype.unsqueeze(0))
    template_tokens = template_1d[..., :-1].argmax(dim=-1).to(dtype=torch.long)
    converter.to(dtype=dtype)
    torsion_coordinates = coordinates.to(device=converter.torsion_indices.device, dtype=dtype)
    torsion_tokens = template_tokens.to(device=converter.torsion_indices.device)
    torsion_mask_in = atom_mask.to(device=converter.torsion_indices.device)
    torsions, _alternative, torsion_mask, _planar = converter.get_torsions(
        torsion_coordinates,
        torsion_tokens,
        mask_in=torsion_mask_in,
    )
    torsion_mask = torsion_mask & ~torch.isnan(torsions[..., 0])
    torsions = torch.nan_to_num(torsions, nan=0.0)
    torsions = torsions.reshape(num_templates, length, NTOTALDOFS, 2)
    torsion_mask = torsion_mask.reshape(num_templates, length, NTOTALDOFS, 1)
    template_torsion_features = torch.cat(
        (torsions, torsion_mask.to(dtype=torsions.dtype)),
        dim=-1,
    ).reshape(num_templates, length, template_torsion_channels)
    return (
        template_1d,
        template_2d,
        coordinates[:, :, 1, :].clone(),
        template_torsion_features,
        pair_mask_dtype,
        torch.nan_to_num(coordinates[0]),
    )


def _chain_ids(system: MolecularSystem, layout: TokenLayout) -> NDArray[np.int64]:
    r"""Return a contiguous chain index for every token."""
    token_instance = pointer_to_index(system.instance_component_ptr)[layout.token_component]
    _unique, chain_ids = np.unique(token_instance, return_inverse=True)
    return chain_ids.astype(np.int64, copy=False)


def _chain_features(
    chain_ids: NDArray[np.int64],
    length: int,
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    r"""Return residue indices with chain gaps and the same-chain pair indicator."""
    residue_index = np.zeros(length, dtype=np.int64)
    num_chains = int(chain_ids.max()) + 1
    counts = np.bincount(chain_ids, minlength=num_chains)
    offsets = np.zeros(num_chains, dtype=np.int64)
    chain_gap = int(get_chem_data(ChemistryProfile.NUCLEIC_ACID).CHAIN_GAP)
    running = 0
    for chain in range(num_chains):
        offsets[chain] = running
        running += int(counts[chain]) + chain_gap
    seen = np.zeros(num_chains, dtype=np.int64)
    for position, chain in enumerate(chain_ids.tolist()):
        residue_index[position] = offsets[chain] + seen[chain]
        seen[chain] += 1
    same_chain_indicator = (chain_ids[:, None] == chain_ids[None, :]).astype(np.int64)
    return residue_index, same_chain_indicator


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
                feature=f"RoseTTAFold2NA prepared {name}",
            )
        placed[name] = value.to(device=device).unsqueeze(0)
    return placed
