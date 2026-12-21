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

r"""Input preparation for RoseTTAFold3."""

from __future__ import annotations

from collections.abc import Mapping
from itertools import combinations
from math import sqrt
from typing import Self, cast

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from torch import Tensor

from ...chemistry.rdkit import component_to_rdkit
from ...data.crop import Cropper, crop_token_layout
from ...data.molecular import BondKind, MolecularSystem, MonomerType
from ...data.structure import Structure
from ...data.tokenization import CLASS_MONOMER, TOKEN_INDEX, TOKENS, Encoding, TokenLayout, token_classes
from ...data.validation import pointer_to_index
from ...errors import RequestRef, fail
from ...functions.geometry import dihedral_angle
from ...msa import MSA, MsaCollection, msa_rows, pair_msas
from ...provenance import Records, known
from ..base import Model, Processor
from ..layout import (
    DENSE_ATOM_SLOTS,
    LEAVING_ATOM_NAMES,
    UPSTREAM_STANDARD_COMPONENTS,
    LayoutTable,
    model_tokens,
    slot_map,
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
    reference_definitions,
)
from ..processing import augment_reference_positions, preparation_generator, project_model_coordinates
from ..targets import StructureTarget, SymmetryPolicy, TruthState, prepare_target
from .config import (
    ROSETTAFOLD3_ATOM_1D_FEATURES,
    ROSETTAFOLD3_DEFAULT_DISTOGRAM_BINS,
    RosettaFold3AtomFeaturesConfig,
    RosettaFold3ConditioningConfig,
    RosettaFold3ProcessorConfig,
)
from .model import (
    ROSETTAFOLD3_STANDARD_CHAINS,
    RosettaFold3Input,
    RosettaFold3Model,
    RosettaFold3StructureTarget,
    RosettaFold3TemplateFeatures,
    rosettafold3_chain_types,
)

_PROTEIN, _RNA, _DNA = MonomerType.PROTEIN, MonomerType.RNA, MonomerType.DNA

ROSETTAFOLD3_LAYOUT = LayoutTable(
    family="rosettafold3",
    monomer_types={},
    residue_slots=None,
    monomer_slots=None,
    hydrogens="exclude",
    per_atom_components="nonstandard",
    exclude_designated_leaving=True,
    centre_atom={_PROTEIN: "CA", _RNA: "C1'", _DNA: "C1'"},
    frame_atoms={
        _PROTEIN: ("N", "CA", "C"),
        _RNA: ("O4'", "C1'", "C2'"),
        _DNA: ("O4'", "C1'", "C2'"),
    },
    representative={
        TOKEN_INDEX[token]: name
        for token, name in (("G", "CA"), *((f"{prefix}{base}", "C4") for prefix in ("RNA_", "DNA_") for base in "AG"))
    },
    representative_default={_PROTEIN: "CB", _RNA: "C2", _DNA: "C2"},
    exclude_water=True,
    exclude_unknown_ligands=True,
    standard_components=UPSTREAM_STANDARD_COMPONENTS,
)
ROSETTAFOLD3_GATING = GatingPolicy(
    required_states=frozenset({"atomic_number"}),
    allow_unresolved_protonation=True,
    allow_unresolved_attachments=True,
)
ROSETTAFOLD3_SYMMETRY = SymmetryPolicy(components="ligands", resonance=False, pin_unobserved=True)

_MSA_CHAINS = ("polypeptide(L)", "polyribonucleotide")
_FRAMED_CHAINS = (
    "cyclic-pseudo-peptide",
    "polypeptide(D)",
    "polypeptide(L)",
    "peptide nucleic acid",
    "polyribonucleotide",
    "polydeoxyribonucleotide",
    "polydeoxyribonucleotide/polyribonucleotide hybrid",
)
_NONPOLYMER_CHAINS = ("branched", "macrolide", "non-polymer", "water")

_GAP = TOKEN_INDEX["-"]
_IDEAL_DIHEDRAL_ANGLE = float(np.arcsin(1 / sqrt(3)))

#: RF3's 23-slot confidence atom order: the shared canonical CCD heavy-atom order with terminal
#: leaving fragments ``OXT``/``HXT`` and ``OP3``/``HOP3`` omitted, then reindexed contiguously.
#: Omitting them lets every standard residue (including RNA guanosine, whose shared 24-slot row
#: ends at ``C4`` slot 23) fit ``NHEAVY=23``.
ROSETTAFOLD3_ATOM_SLOTS: dict[str, dict[str, int]] = {
    name: {atom: slot for slot, atom in enumerate(atom for atom in slots if atom not in LEAVING_ATOM_NAMES)}
    for name, slots in DENSE_ATOM_SLOTS.items()
}


class RosettaFold3Processor(Processor):
    r"""
    Prepare structures for RoseTTAFold3.

    Args:
        config: Input-processing configuration. Defaults to a new instance of ``config_class``.
        device: Device of the prepared tensors. ``None`` selects CPU.
        dtype: Floating-point dtype of the prepared tensors. ``None`` selects ``torch.float32``.
        seed: Optional override for the reference-conformer and conditioning seed.

    Notes:
        Retains the supplied configuration instance when ``seed`` is ``None``.
        Copies a supplied configuration before applying an explicit seed.
    """

    config_class = RosettaFold3ProcessorConfig
    config: RosettaFold3ProcessorConfig

    def __init__(
        self,
        config: RosettaFold3ProcessorConfig | None = None,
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
        model: RosettaFold3Model,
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
        config = model.config
        encoder = config.input_embeddings.input_feature_embedder.atom_attention_encoder
        bins = int(config.trunk.template_embedder.raw_template_size) - 2
        processor_config = cls.config_class(
            atom_features=config.atom_features.copy(),
            max_msa_depth=int(config.msa_max_depth),
            num_distogram_bins=bins,
            use_atom_level_embedding=bool(encoder.use_atom_level_embedding),
            atom_level_embedding_size=int(encoder.atom_level_embedding_size),
            atom_level_embedding_conformers=int(encoder.atom_level_embedding_conformers),
            max_atoms_per_token=int(config.confidence.max_atoms_per_token),
            sigma_data=float(config.denoiser.sigma_data),
            chirality=bool(config.denoiser.atom_encoder.use_chiral_features),
            conditioning=config.conditioning.copy(),
        )
        processor = cls(processor_config, device=device, dtype=dtype)
        processor.validate_model_input_layout(model)
        return processor

    def validate_model_input_layout(self, model: Model) -> None:
        r"""Require the processor and model to agree on the input feature layout."""
        config = cast(RosettaFold3Model, model).config
        encoder = config.input_embeddings.input_feature_embedder.atom_attention_encoder
        diffusion_encoder = config.denoiser.atom_encoder
        width = int(config.atom_feature_size)
        if self.config.atom_features != config.atom_features:
            fail(
                "value_invalid",
                RequestRef("atom_features", str(self.config.atom_features.dict())),
                model_atom_features=config.atom_features.dict(),
            )
        self.config.atom_features.validate()
        if self.config.atom_features.size != width:
            fail(
                "value_invalid",
                RequestRef("atom_features", str(self.config.atom_features.size)),
                model=width,
            )
        use_chiral_features = bool(config.denoiser.atom_encoder.use_chiral_features)
        if bool(self.config.chirality) != use_chiral_features:
            fail(
                "value_invalid",
                RequestRef("chirality", str(self.config.chirality)),
                model_use_chiral_features=use_chiral_features,
            )
        expected_names = list(ROSETTAFOLD3_ATOM_1D_FEATURES)
        for name, names in (
            ("input_embeddings.atom_features", list(encoder.atom_features)),
            ("denoiser.atom_encoder.atom_features", list(diffusion_encoder.atom_features)),
        ):
            if names != expected_names:
                fail("value_invalid", RequestRef(name, str(names)), model=expected_names)
        for name, use_embedding in (
            ("input_embeddings.atom_attention_encoder.use_atom_level_embedding", encoder.use_atom_level_embedding),
            (
                "denoiser.atom_encoder.use_atom_level_embedding",
                diffusion_encoder.use_atom_level_embedding,
            ),
        ):
            if bool(use_embedding) != bool(self.config.use_atom_level_embedding):
                fail(
                    "value_invalid",
                    RequestRef(name, str(use_embedding)),
                    model_use_atom_level_embedding=self.config.use_atom_level_embedding,
                )
        dim = int(encoder.atom_level_embedding_size)
        if self.config.atom_level_embedding_size != dim:
            fail(
                "value_invalid",
                RequestRef("atom_level_embedding_size", str(self.config.atom_level_embedding_size)),
                model=dim,
            )
        if int(diffusion_encoder.atom_level_embedding_size) != dim:
            fail(
                "value_invalid",
                RequestRef(
                    "denoiser.atom_encoder.atom_level_embedding_size",
                    str(diffusion_encoder.atom_level_embedding_size),
                ),
                model=dim,
            )
        conformers = int(encoder.atom_level_embedding_conformers)
        if self.config.atom_level_embedding_conformers != conformers:
            fail(
                "value_invalid",
                RequestRef(
                    "atom_level_embedding_conformers",
                    str(self.config.atom_level_embedding_conformers),
                ),
                model=conformers,
            )
        if int(diffusion_encoder.atom_level_embedding_conformers) != conformers:
            fail(
                "value_invalid",
                RequestRef(
                    "denoiser.atom_encoder.atom_level_embedding_conformers",
                    str(diffusion_encoder.atom_level_embedding_conformers),
                ),
                model=conformers,
            )
        max_atoms = int(config.confidence.max_atoms_per_token)
        if self.config.max_atoms_per_token != max_atoms:
            fail(
                "value_invalid",
                RequestRef("max_atoms_per_token", str(self.config.max_atoms_per_token)),
                model=max_atoms,
            )
        if float(self.config.sigma_data) != float(config.denoiser.sigma_data):
            fail(
                "value_invalid",
                RequestRef("sigma_data", str(self.config.sigma_data)),
                model_sigma_data=config.denoiser.sigma_data,
            )
        if self.config.conditioning != config.conditioning:
            fail(
                "value_invalid",
                RequestRef("conditioning", str(self.config.conditioning.dict())),
                model_conditioning=config.conditioning.dict(),
            )
        bins = int(config.trunk.template_embedder.raw_template_size) - 2
        if self.config.num_distogram_bins != bins:
            fail(
                "value_invalid",
                RequestRef("num_distogram_bins", str(self.config.num_distogram_bins)),
                model=bins,
            )
        if len(ROSETTAFOLD3_DEFAULT_DISTOGRAM_BINS) + 1 != self.config.num_distogram_bins:
            fail(
                "value_invalid",
                RequestRef("num_distogram_bins", str(self.config.num_distogram_bins)),
                edges=len(ROSETTAFOLD3_DEFAULT_DISTOGRAM_BINS),
            )
        raw_msa_size = int(config.trunk.msa_module.msa_embedder.raw_msa_size)
        if raw_msa_size not in (
            len(TOKENS) + 2,
            len(TOKENS) + 3,
        ):
            fail(
                "value_invalid",
                RequestRef("trunk.msa_module.msa_embedder.raw_msa_size", str(raw_msa_size)),
                supported=(len(TOKENS) + 2, len(TOKENS) + 3),
            )

    def prepare_input(
        self,
        structure: Structure,
        *,
        msa: Mapping[str, MSA] | MsaCollection | None = None,
        atom_level_embedding: Tensor | NDArray[np.floating] | None = None,
        atom_level_embedding_mask: Tensor | NDArray[np.bool_] | None = None,
        cropper: Cropper | None = None,
        generator: np.random.Generator | None = None,
    ) -> PreparedInput[RosettaFold3Input]:
        r"""
        Prepare model features from one structure.

        Reference charges come from the reference molecule. A definition charge stated as ``?`` is
        encoded as zero and recorded. The structure retains its own charge and protonation states.

        Args:
            structure: Structure to fold.
            msa: MSA pools by instance, an exact plan, or ``None``. Only protein and RNA chains with more than four
                represented residues use alignment rows.
            atom_level_embedding: Optional caller-provided conformer embeddings with shape
                ``(C, A, atom_level_embedding_size)``. ``C`` must equal
                ``config.atom_level_embedding_conformers`` and ``A`` must match either the prepared model atom
                slot axis or the structure atom axis. Unmasked values must be finite floating-point data.
            atom_level_embedding_mask: Optional boolean per-atom mask with shape ``(A,)`` aligned with
                ``atom_level_embedding``. Masked-out atoms are ignored and encoded as missing.
            cropper: Optional training crop. Requires ``generator``.
            generator: Optional NumPy generator for reference augmentation, conditioning noise and cropping.

        Returns:
            Model features and their correspondence to the input structure.

        Notes:
            Conformer conditioning is opt-in through ``atom_level_embedding``. The atom feature
            ``has_atom_level_embedding`` records the valid per-atom mask. When no embeddings are supplied,
            ``RosettaFold3Input.atom_level_embedding`` is ``None`` and the mask is zero; the processor
            does not fill placeholder zero embeddings.

            This method prepares one structure. Prepared inputs can be batched with
            ``ofoldx.models.training.collate`` or the sequence forms of
            ``RosettaFold3Pipeline.forward``/``postprocess``/``fold``.
        """
        if (cropper is not None or generator is not None) and not isinstance(generator, np.random.Generator):
            fail("request_invalid_generator", RequestRef("generator", str(generator)), expected="NumPy generator")
        preparation_rng = generator if generator is not None else np.random.default_rng(self.seed)
        system = structure.system
        classes = token_classes(system)
        atom_component = pointer_to_index(system.component_atom_ptr)
        arrays = system.arrays()
        standard_polymer = (classes.encoding == Encoding.EXACT) & (CLASS_MONOMER[classes.token] > 0)
        atom_names = system.reference_atom_names()
        leaving = np.isin(atom_names, tuple(LEAVING_ATOM_NAMES)) | (arrays["atom_designation"] != 0)
        atom_mask = np.ones(len(system.atom_symbol), dtype=bool)
        atom_mask &= ~(standard_polymer[atom_component] & leaving)
        layout = token_layout(system, ROSETTAFOLD3_LAYOUT, atom_mask=atom_mask)
        if cropper is not None:
            assert generator is not None
            layout = crop_token_layout(structure, layout, cropper, generator=generator)
        slots = slot_map(system, layout, ROSETTAFOLD3_LAYOUT)
        accepted = gate(structure, slots, ROSETTAFOLD3_GATING)
        references, charges, sources, reference_records = reference_conformer_features(
            structure, slots, embed=missing_reference(system), seed=self.seed
        )
        embedded = _reference_positions(system, slots, references, sources, generator=preparation_rng)
        prepared_embedding, embedding_mask = _prepare_atom_level_embedding(
            atom_level_embedding,
            atom_level_embedding_mask,
            slots=slots,
            system=system,
            use_atom_level_embedding=bool(self.config.use_atom_level_embedding),
            num_conformers=int(self.config.atom_level_embedding_conformers),
            width=int(self.config.atom_level_embedding_size),
            dtype=self.dtype,
        )
        tokens, losses = model_tokens(system, layout)
        chain = rosettafold3_chain_types(system)
        fed = _msa_fed(system, layout, chain)
        plan = _msa_plan(msa, system, layout, fed, cropped=cropper is not None, max_msa_depth=self.config.max_msa_depth)
        torch_generator = preparation_generator(preparation_rng) if self.config.augment_reference_positions else None
        features = _features(
            structure,
            slots,
            tokens,
            references,
            charges,
            sources,
            chain,
            fed,
            plan,
            atom_level_embedding=prepared_embedding,
            atom_level_embedding_mask=embedding_mask,
            atom_features_config=self.config.atom_features,
            conditioning=self.config.conditioning,
            num_distogram_bins=self.config.num_distogram_bins,
            chirality=self.config.chirality,
            max_atoms_per_token=self.config.max_atoms_per_token,
            sigma_data=self.config.sigma_data,
            rng=preparation_rng,
            generator=torch_generator,
            augment=self.config.augment_reference_positions,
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
                    Records.concat(
                        (component_records("encoding_loss", losses.component), accepted, reference_records, embedded)
                    ),
                    conformers,
                ),
                spec=self.preparation_spec,
            ),
        )

    def prepare_target(
        self,
        target: Structure,
        *,
        prepared: PreparedInput[RosettaFold3Input],
    ) -> RosettaFold3StructureTarget:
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
            symmetry=ROSETTAFOLD3_SYMMETRY,
        )
        return self._target_tensors(prepared, truth)

    @property
    def seed(self) -> int:
        r"""Seed used to sample reference conformers and conditioning noise."""
        return self.config.seed

    @seed.setter
    def seed(self, seed: int) -> None:
        self.config.seed = seed

    def _target_tensors(
        self, prepared: PreparedInput[RosettaFold3Input], target: StructureTarget
    ) -> RosettaFold3StructureTarget:
        r"""The model's tensor target: canonical truth and its observed mask on the full atom axis."""
        observed = torch.from_numpy(target.truth == TruthState.OBSERVED)
        return RosettaFold3StructureTarget(  # type: ignore[call-arg]
            coordinates=project_model_coordinates(
                torch.from_numpy(target.coordinates.copy()), observed, feature="RoseTTAFold3 truth"
            )
            .to(self.device)
            .unsqueeze(0),
            coordinate_mask=observed.to(self.device).unsqueeze(0),
            batch_size=[1],
        )


def _rosettafold3_atom_token_index(
    system: MolecularSystem,
    slots: SlotMap,
    table: LayoutTable,
    *,
    component_mask: NDArray[np.bool_] | None = None,
) -> NDArray[np.int64]:
    r"""Per-atom RF3 23-slot confidence index within its token.

    Standard polymer residue tokens use :data:`ROSETTAFOLD3_ATOM_SLOTS`, the shared dense CCD order
    with terminal leaving fragments ``OXT``/``HXT`` and ``OP3``/``HOP3`` omitted and reindexed to
    23 slots. Per-atom tokens occupy slot 0.
    """
    layout = slots.layout
    num_atoms = len(slots.atom)
    offsets = np.arange(num_atoms, dtype=np.int64) - layout.token_atom_ptr[slots.token]
    offsets[~layout.token_is_residue[slots.token]] = 0
    if num_atoms == 0:
        return offsets
    s = system.arrays()
    atom_names = system.reference_atom_names()
    component_names = system.text("component", s["component_symbol"]).tolist()
    classes = token_classes(system)
    monomer = CLASS_MONOMER[classes.token]
    standard_component = (monomer > 0) & (classes.encoding == Encoding.EXACT)
    if component_mask is not None:
        standard_component &= np.asarray(component_mask, dtype=bool)
    token_tables: list[dict[str, int] | None] = [None] * len(layout.token_component)
    for token_index, comp in enumerate(layout.token_component.tolist()):
        if not layout.token_is_residue[token_index] or not standard_component[comp]:
            continue
        wanted_centre = table.centre_atom.get(MonomerType(int(monomer[comp])), "")
        if wanted_centre and str(atom_names[layout.token_centre_atom[token_index]]) != wanted_centre:
            continue
        token_tables[token_index] = ROSETTAFOLD3_ATOM_SLOTS.get(component_names[comp])
    for position in range(num_atoms):
        atom_table = token_tables[int(slots.token[position])]
        if atom_table is None:
            continue
        atom_index = int(slots.atom[position])
        if atom_index < 0:
            continue
        mapped = atom_table.get(str(atom_names[atom_index]))
        if mapped is not None:
            offsets[position] = mapped
    return offsets


def _msa_fed(system: MolecularSystem, layout: TokenLayout, chain: NDArray[np.str_]) -> NDArray[np.bool_]:
    r"""Protein/RNA instances with more than four residues represented in the layout."""
    pointer = system.instance_component_ptr
    residues = np.bincount(pointer_to_index(pointer)[np.unique(layout.token_component)], minlength=len(pointer) - 1)
    return np.isin(chain, _MSA_CHAINS) & (residues > 4)


def _msa_plan(
    msa: Mapping[str, MSA] | MsaCollection | None,
    system: MolecularSystem,
    layout: TokenLayout,
    fed: NDArray[np.bool_],
    *,
    cropped: bool,
    max_msa_depth: int,
) -> MsaCollection | None:
    r"""Pair eligible pools or use an explicit plan unchanged."""
    if msa is None:
        return None
    if isinstance(msa, MsaCollection):
        if cropped:
            fail("msa_plan_with_crop", RequestRef("msa", "MsaCollection"))
        if msa.row_pairing.shape[0] > max_msa_depth:
            fail("msa_plan_too_deep", RequestRef("msa", str(msa.row_pairing.shape[0])), limit=max_msa_depth)
        return msa
    names = set(system.text("instance", system.instance_symbol[fed]).tolist())
    pools = {name: msa[name] for name in msa if name in names}
    return pair_msas(pools, system, layout, max_rows=max_msa_depth)


def _msa_features(
    plan: MsaCollection | None,
    system: MolecularSystem,
    layout: TokenLayout,
    chain: NDArray[np.str_],
    fed: NDArray[np.bool_],
) -> tuple[NDArray[np.int64], NDArray[np.int32], NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_]]:
    r"""
    MSA rows, deletion counts, profile, deletion mean and paired-row mask for the prepared MSA plan.

    A token of a fed protein-(L) or RNA chain reads its row 0 class; any other token reads a gap in every
    row. Rows absent from a token's column (``row_pairing == -1``) are padding and excluded from its
    profile and deletion mean. Deletion counts are kept raw. The profile and insertion mean of a covered
    token are computed over every valid merged row (paired and unpaired); the mean raw insertion count is
    transformed by ``2/pi * arctan(count / 3)`` as in AF3/RF3. Every other token's profile is the one-hot
    of its row 0 and its deletion mean zero. Without an alignment, the query is unpaired.
    """
    token_instance = pointer_to_index(system.instance_component_ptr)[layout.token_component]
    standard = np.isin(chain, ROSETTAFOLD3_STANDARD_CHAINS)[token_instance]
    fed_tokens = fed[token_instance]
    covered = np.zeros(len(token_instance), dtype=bool)
    valid_rows: NDArray[np.bool_] | None = None
    spread = None
    if plan is None:
        rows = layout.token_class[None].astype(np.int64)
        deletions = np.zeros(rows.shape, dtype=np.int32)
        paired = np.zeros(rows.shape, dtype=bool)
    else:
        spread = msa_rows(plan, system, layout)
        rows = spread.token.astype(np.int64)
        deletions = spread.deletions.astype(np.int32)
        paired = np.array(spread.paired, dtype=bool, copy=True)
        covered = (spread.column >= 0) & fed_tokens & standard
        if covered.any():
            columns = np.where(covered, spread.column, 0)
            valid_rows = np.zeros(rows.shape, dtype=bool)
            valid_rows[:, covered] = plan.row_pairing[:, columns[covered]] >= 0
    rows[1:, ~fed_tokens] = _GAP
    deletions[:, ~fed_tokens] = 0
    rows[:, ~standard] = _GAP
    paired[1:, ~(fed_tokens & standard & layout.token_is_residue)] = False
    size = len(TOKENS)
    eps = 1e-6
    profile = np.eye(size, dtype=np.float64)[rows[0]] / (1.0 + eps)
    deletion_mean = np.zeros(len(token_instance), dtype=np.float64)
    if spread is not None and valid_rows is not None and covered.any():
        chosen = np.flatnonzero(covered)
        valid = valid_rows[:, chosen]
        counts = valid.sum(axis=0)
        keep = counts > 0
        chosen = chosen[keep]
        valid = valid[:, keep]
        counts = counts[keep]
        if chosen.size:
            values = rows[:, chosen]
            column_ids = np.broadcast_to(np.arange(chosen.size)[None, :], values.shape)[valid]
            codes = values[valid].astype(np.int64) + size * column_ids
            histogram = np.bincount(codes, minlength=size * chosen.size).reshape(chosen.size, size)
            profile[chosen] = histogram / (counts[:, None] + eps)
            deletion_sum = np.where(valid, spread.deletions[:, chosen], 0).sum(axis=0)
            deletion_mean[chosen] = deletion_sum / (counts + eps)
    deletion_mean = (2.0 / np.pi) * np.arctan(deletion_mean / 3.0)
    return rows, deletions, profile, deletion_mean, paired


def _frame_mask(
    system: MolecularSystem, layout: TokenLayout, centres: NDArray[np.float64], chain: NDArray[np.str_]
) -> NDArray[np.bool_]:
    r"""
    Per token, whether it has a confidence frame: every token of a peptide or
    nucleic chain; a ligand token when its component has at least three tokens and its two nearest tokens (by
    reference distance) are not colinear with it (``1 - |cos| >= 0.0937``, identical points colinear); no other
    token.
    """
    token_chain = chain[pointer_to_index(system.instance_component_ptr)[layout.token_component]]
    mask = np.isin(token_chain, _FRAMED_CHAINS)
    points = centres.astype(np.float32)
    for component in np.unique(layout.token_component[np.isin(token_chain, _NONPOLYMER_CHAINS)]).tolist():
        members = np.flatnonzero(layout.token_component == component)
        if len(members) < 3:
            continue
        local = points[members]
        cost = np.linalg.norm(local[:, None] - local[None], axis=-1) + 1e8 * np.eye(len(members), dtype=np.float32)
        nearest = np.argsort(cost, axis=1)[:, :2]
        first, second = local[nearest[:, 0]] - local, local[nearest[:, 1]] - local
        first_norm, second_norm = np.linalg.norm(first, axis=-1), np.linalg.norm(second, axis=-1)
        degenerate = np.isclose(first_norm, 0) | np.isclose(second_norm, 0)
        safe_first, safe_second = np.where(degenerate, 1, first_norm), np.where(degenerate, 1, second_norm)
        cosine = ((first / safe_first[:, None]) * (second / safe_second[:, None])).sum(axis=-1)
        mask[members] = ~degenerate & (1 - np.abs(cosine) >= 0.0937)
    return mask


def _token_bonds(
    structure: Structure,
    layout: TokenLayout,
    slot_of: NDArray[np.int64],
    *,
    dtype: torch.dtype,
) -> tuple[Tensor, NDArray[np.int64]]:
    r"""
    ``[N, N]`` RF3 token-bond adjacency and per-token cyclic chain period.

    Any KNOWN covalent bond between two distinct model atoms links their tokens, then diagonal
    and residue-residue token pairs are cleared. Head-to-tail cyclic peptide bonds whose terminal
    N and C atoms lie between 0.5 and 1.5 angstroms are added symmetrically.
    """
    system = structure.system
    s = system.arrays()
    first, second = s["edge_index"].astype(np.int64)
    covalent = known(s["bond_kind_state"]) & (s["bond_kind"] == BondKind.COVALENT)
    a, b = layout.atom_token[first], layout.atom_token[second]
    num_tokens = len(layout.token_component)
    linked = covalent & (a >= 0) & (b >= 0) & (a != b)
    bonds = np.zeros((num_tokens, num_tokens), dtype=bool)
    bonds[a[linked], b[linked]] = True
    bonds = bonds | bonds.T
    np.fill_diagonal(bonds, False)
    residues = layout.token_is_residue
    bonds[np.outer(residues, residues)] = False

    # Cyclic (head-to-tail) peptide bonds within each protein instance.
    names = system.reference_atom_names()
    instance_atom_ptr = system.instance_component_ptr
    component_instance = pointer_to_index(instance_atom_ptr)
    chain = rosettafold3_chain_types(system)
    coordinates = structure.coordinates
    cyclic_period = np.zeros(num_tokens, dtype=np.int64)
    topology_period = system.instance_cyclic_period
    for instance in np.unique(component_instance[layout.token_component]).tolist():
        tokens = np.flatnonzero(component_instance[layout.token_component] == instance)
        residue_tokens = tokens[layout.token_is_residue[tokens]]
        if int(topology_period[instance]) > 0 and len(residue_tokens) >= 2:
            cyclic_period[tokens] = len(residue_tokens)
        if not str(chain[instance]).startswith(("polypeptide", "cyclic-pseudo-peptide", "peptide nucleic acid")):
            continue
        if len(residue_tokens) < 2:
            continue
        ordered = residue_tokens[np.argsort(layout.token_component[residue_tokens], kind="stable")]
        first_token, last_token = int(ordered[0]), int(ordered[-1])

        def named_atom(token: int, name: str) -> int:
            atoms = layout.token_atoms[layout.token_atom_ptr[token] : layout.token_atom_ptr[token + 1]]
            for atom in atoms.tolist():
                if atom >= 0 and str(names[atom]) == name:
                    return int(atom)
            return -1

        nitrogen, carbon = named_atom(first_token, "N"), named_atom(last_token, "C")
        if nitrogen >= 0 and carbon >= 0 and slot_of[nitrogen] >= 0 and slot_of[carbon] >= 0:
            delta = coordinates[nitrogen] - coordinates[carbon]
            distance = float(np.linalg.norm(delta))
            if np.isfinite(distance) and 0.5 < distance < 1.5:
                bonds[first_token, last_token] = True
                bonds[last_token, first_token] = True
                cyclic_period[tokens] = len(ordered)
    return torch.from_numpy(bonds).to(dtype=dtype), cyclic_period


def _chiral_features(
    system: MolecularSystem,
    slots: SlotMap,
    references: NDArray[np.float64],
    slot_of: NDArray[np.int64],
    *,
    dtype: torch.dtype,
) -> tuple[Tensor, Tensor]:
    r"""
    Plane-pair chiral features from stereocentre metadata and reference coordinates.

    Each known stereocentre with three or four mapped explicit heavy-atom neighbors produces
    3 or 12 plane-pair rows, sorted globally by tuple while preserving internal tuple order.
    """
    s = system.arrays()
    centers = s["stereocentre_atom"]
    neighbors = s["stereocentre_neighbors"]
    states = s["stereocentre_state"]
    if not len(centers):
        return (
            torch.zeros((0, 4), dtype=torch.long),
            torch.zeros((0,), dtype=dtype),
        )
    rows: list[tuple[int, int, int, int]] = []
    for k in range(len(centers)):
        if not bool(known(states[k : k + 1])[0]):
            continue
        center_atom = int(centers[k])
        if center_atom < 0 or slot_of[center_atom] < 0:
            continue
        explicit: list[int] = []
        valid = True
        for neighbor in neighbors[k].tolist():
            if neighbor == -1:
                continue
            if neighbor < 0:
                valid = False
                break
            if slot_of[neighbor] < 0:
                continue
            explicit.append(int(neighbor))
        if not valid or len(explicit) not in (3, 4):
            continue
        bonded = sorted(explicit)
        for side in combinations(bonded, 3):
            for pair in combinations(side, 2):
                remaining = next(atom for atom in side if atom not in pair)
                rows.append((center_atom, pair[0], pair[1], remaining))
    if not rows:
        return (
            torch.zeros((0, 4), dtype=torch.long),
            torch.zeros((0,), dtype=dtype),
        )
    rows.sort()
    mapped = torch.tensor([[slot_of[atom] for atom in key] for key in rows], dtype=torch.long)
    coordinates = torch.from_numpy(references).to(dtype=torch.float64)
    sign = torch.sign(
        dihedral_angle(
            coordinates[mapped[:, 0]],
            coordinates[mapped[:, 1]],
            coordinates[mapped[:, 2]],
            coordinates[mapped[:, 3]],
            eps=1e-4,
        )
    )
    angles = sign.to(dtype=dtype) * _IDEAL_DIHEDRAL_ANGLE
    return mapped, angles


def _frame_atom_index(
    system: MolecularSystem,
    layout: TokenLayout,
    chain: NDArray[np.str_],
    slot_of: NDArray[np.int64],
    centre_slots: NDArray[np.int64],
) -> NDArray[np.int64]:
    r"""
    Per-token ``(N, CA, C)`` or ``(O4', C1', C2')`` model atom indices for polymer residues and
    ``[0, own_atom, 0]`` for per-atom tokens, falling back to token centre/zero for missing atoms.
    """
    num_tokens = len(layout.token_component)
    token_instance = pointer_to_index(system.instance_component_ptr)[layout.token_component]
    token_chain = chain[token_instance]
    names = system.reference_atom_names()
    result = np.zeros((num_tokens, 3), dtype=np.int64)
    for token in range(num_tokens):
        centre_slot = int(centre_slots[token])
        if not layout.token_is_residue[token]:
            result[token, 1] = centre_slot
            continue
        chain_type = str(token_chain[token])
        if chain_type.startswith(("polypeptide", "cyclic-pseudo-peptide", "peptide nucleic acid")):
            wanted = ("N", "CA", "C")
        elif chain_type in {
            "polyribonucleotide",
            "polydeoxyribonucleotide",
            "polydeoxyribonucleotide/polyribonucleotide hybrid",
        } or chain_type.startswith(("polyribonucleotide", "polydeoxyribonucleotide")):
            wanted = ("O4'", "C1'", "C2'")
        else:
            result[token, 1] = centre_slot
            continue
        atoms = layout.token_atoms[layout.token_atom_ptr[token] : layout.token_atom_ptr[token + 1]]
        by_name = {str(names[atom]): int(atom) for atom in atoms.tolist() if atom >= 0}
        for column, name in enumerate(wanted):
            atom = by_name.get(name, -1)
            if atom >= 0 and slot_of[atom] >= 0:
                result[token, column] = int(slot_of[atom])
            elif column == 1:
                result[token, column] = centre_slot
    return result


def _conditioning_chain_aliases() -> dict[str, str]:
    r"""Normalize upstream/AtomWorks chain-type spellings to OFoldX chain type names."""
    names = (
        "polypeptide(L)",
        "polypeptide(D)",
        "cyclic-pseudo-peptide",
        "peptide nucleic acid",
        "polyribonucleotide",
        "polydeoxyribonucleotide",
        "polydeoxyribonucleotide/polyribonucleotide hybrid",
        "non-polymer",
        "branched",
        "macrolide",
        "water",
    )
    aliases = {name.lower(): name for name in names}
    aliases.update(
        {
            "protein": "polypeptide(L)",
            "polypeptide": "polypeptide(L)",
            "rna": "polyribonucleotide",
            "dna": "polydeoxyribonucleotide",
            "ligand": "non-polymer",
            "non_polymer": "non-polymer",
        }
    )
    return aliases


def _allowed_conditioning_chains(
    token_chain: NDArray[np.str_], allowed: list[str] | tuple[str, ...] | None
) -> NDArray[np.bool_]:
    r"""Per token, whether its chain type is eligible for conditioning."""
    if allowed is None or len(allowed) == 0:
        return np.zeros(len(token_chain), dtype=bool)
    aliases = _conditioning_chain_aliases()
    wanted = {aliases.get(str(chain).lower(), str(chain)) for chain in allowed}
    return np.isin(token_chain, tuple(wanted))


def _conditioning_molecule_ids(system: MolecularSystem, token_instance: NDArray[np.int64]) -> NDArray[np.int64]:
    r"""Assign molecule IDs, joining instances linked by known covalent external bonds."""
    instance_count = len(system.instance_component_ptr) - 1
    parent = np.arange(instance_count, dtype=np.int64)

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = int(parent[index])
        return index

    def union(first: int, second: int) -> None:
        if first < 0 or second < 0 or first >= instance_count or second >= instance_count:
            return
        left, right = find(first), find(second)
        if left != right:
            parent[max(left, right)] = min(left, right)

    s = system.arrays()
    covalent = known(s["external_kind_state"]) & (s["external_kind"] == BondKind.COVALENT)
    if len(s["external_atom"]):
        atom_instance = pointer_to_index(s["instance_component_ptr"])[
            pointer_to_index(s["component_atom_ptr"])[s["external_atom"].astype(np.int64)]
        ]
        partner_symbols = s["external_partner_instance"][covalent]
        own_instances = atom_instance[covalent]
        instance_symbols = s["instance_symbol"].astype(np.int64)
        for own, symbol in zip(own_instances.tolist(), partner_symbols.tolist(), strict=True):
            if symbol == -1:
                continue
            matches = np.flatnonzero(instance_symbols == symbol)
            for partner in matches.tolist():
                union(int(own), int(partner))
    roots = np.array([find(index) for index in range(instance_count)], dtype=np.int64)
    return roots[token_instance]


def _conditioning_features(
    structure: Structure,
    layout: TokenLayout,
    chain: NDArray[np.str_],
    slot_of: NDArray[np.int64],
    references: NDArray[np.float64],
    *,
    config: RosettaFold3ConditioningConfig,
    num_distogram_bins: int,
    sigma_data: float,
    rng: np.random.Generator,
    device: torch.device,
    dtype: torch.dtype,
    is_unconditional: bool = False,
) -> RosettaFold3TemplateFeatures | None:
    r"""
    Build upstream noised ground-truth distogram conditioning.

    Uses observed target token-center coordinates, per-token-group noise scales,
    chain-type eligibility, per-token conditioning probability, and
    inter-molecule masking. Disabled or all-unconditioned examples return an
    all-masked template feature mapping.
    """
    del slot_of, references
    if len(ROSETTAFOLD3_DEFAULT_DISTOGRAM_BINS) + 1 != num_distogram_bins:
        fail("value_invalid", RequestRef("num_distogram_bins", str(num_distogram_bins)))
    system = structure.system
    num_tokens = len(layout.token_component)
    if num_tokens == 0:
        return None
    token_instance = pointer_to_index(system.instance_component_ptr)[layout.token_component]
    token_chain = chain[token_instance]
    centers_raw = layout.token_centre_atom
    valid_center = centers_raw >= 0
    safe_centers = np.maximum(centers_raw, 0)
    observed = structure.coordinate_mask
    occupancy = structure.occupancy
    target_coordinates = structure.coordinates
    resolved = np.zeros(num_tokens, dtype=bool)
    finite_center = np.zeros(num_tokens, dtype=bool)
    center_coordinates_numpy = np.zeros((num_tokens, 3), dtype=np.float64)
    if valid_center.any():
        resolved[valid_center] = (occupancy[safe_centers[valid_center]] > 0) & observed[safe_centers[valid_center]]
        center_coordinates_numpy[valid_center] = target_coordinates[safe_centers[valid_center]]
        finite_center[valid_center] = np.isfinite(center_coordinates_numpy[valid_center]).all(axis=-1)
    center_coordinates = torch.from_numpy(center_coordinates_numpy)

    atomized = ~layout.token_is_residue
    noise_scales = np.full(num_tokens, np.nan, dtype=np.float64)
    for group, mask in (("atomized", atomized), ("not_atomized", ~atomized)):
        if not mask.any():
            continue
        configured = config.template_noise_scales.get(group)
        if configured is None:
            continue
        configured_scale = float(configured)
        if config.inference:
            group_scale = configured_scale
        else:
            upper_level = (np.log(max(configured_scale, 1e-8) / sigma_data) + 1.2) / 1.5
            level = rng.normal(0.0, 1.0)
            wrapped = upper_level - abs(level - upper_level)
            group_scale = float(sigma_data * np.exp(1.5 * wrapped - 1.2))
        noise_scales[mask] = group_scale

    noise = rng.normal(0.0, 1.0, size=(num_tokens, 3)) * noise_scales[:, None]
    noisy = center_coordinates + torch.from_numpy(noise)
    allowed = _allowed_conditioning_chains(token_chain, config.allowed_chain_types_for_conditioning)
    finite_noise = np.isfinite(noise).all(axis=-1)
    eligible = allowed & resolved & finite_center & finite_noise

    fill = np.zeros(num_tokens, dtype=bool)
    if not is_unconditional:
        should_condition = rng.random(num_tokens) < float(config.p_condition_per_token)
        fill = eligible & should_condition
    chosen = np.flatnonzero(fill)
    distances = torch.full((num_tokens, num_tokens), float("nan"), dtype=torch.float64)
    if len(chosen):
        chosen_tensor = torch.from_numpy(chosen.astype(np.int64))
        block = torch.cdist(noisy[chosen], noisy[chosen], compute_mode="donot_use_mm_for_euclid_dist")
        distances[chosen_tensor.unsqueeze(1), chosen_tensor.unsqueeze(0)] = block
    pair_fill = np.outer(fill, fill)
    if rng.random() > float(config.p_provide_inter_molecule_distances):
        molecule_ids = _conditioning_molecule_ids(system, token_instance)
        inter_molecule_mask = molecule_ids[:, None] != molecule_ids[None, :]
        pair_fill &= ~inter_molecule_mask
        distances[torch.from_numpy(inter_molecule_mask)] = float("nan")
    boundaries = torch.tensor(ROSETTAFOLD3_DEFAULT_DISTOGRAM_BINS, dtype=torch.float64)
    binned = torch.bucketize(distances, boundaries)
    onehot = F.one_hot(binned, num_classes=num_distogram_bins).to(dtype=dtype)
    last = torch.eye(num_distogram_bins, dtype=dtype)[-1].view(1, 1, num_distogram_bins)
    onehot = torch.where(torch.from_numpy(pair_fill).unsqueeze(-1), onehot, last.expand(num_tokens, num_tokens, -1))
    expanded_noise = torch.from_numpy(np.where(fill, noise_scales, 0.0)).to(dtype=dtype)
    return RosettaFold3TemplateFeatures(  # type: ignore[call-arg]
        distogram_condition=onehot.to(device=device, dtype=dtype).unsqueeze(0),
        has_distogram_condition=torch.from_numpy(pair_fill).to(device=device, dtype=dtype).unsqueeze(0),
        distogram_condition_noise_scale=expanded_noise.to(device=device, dtype=dtype).unsqueeze(0),
        batch_size=[1],
    )


def _prepare_atom_level_embedding(
    embedding: Tensor | NDArray[np.floating] | None,
    mask: Tensor | NDArray[np.bool_] | None,
    *,
    slots: SlotMap,
    system: MolecularSystem,
    use_atom_level_embedding: bool,
    num_conformers: int,
    width: int,
    dtype: torch.dtype,
) -> tuple[Tensor | None, NDArray[np.bool_]]:
    r"""Validate optional conformer embeddings and align them to model atom slots.

    Missing embeddings are represented by ``None`` and an all-false mask; no placeholder zero
    tensor is synthesized. Supplied embeddings require the exact configured conformer count and
    width, floating dtype, and finite values on valid atoms.
    """
    atom_slots = slots.atom
    num_slots = len(atom_slots)
    system_atoms = len(system.atom_symbol)
    if embedding is None:
        if mask is not None:
            fail(
                "value_invalid",
                RequestRef("atom_level_embedding_mask", "supplied without atom_level_embedding"),
            )
        return None, np.zeros(num_slots, dtype=bool)
    if not use_atom_level_embedding:
        fail(
            "value_invalid",
            RequestRef("atom_level_embedding", "supplied"),
            expected="model use_atom_level_embedding=True",
        )
    if isinstance(embedding, np.ndarray):
        if not np.issubdtype(embedding.dtype, np.floating):
            fail(
                "value_invalid",
                RequestRef("atom_level_embedding", str(embedding.dtype)),
                expected="floating point ndarray",
            )
        value = torch.from_numpy(embedding)
    elif isinstance(embedding, torch.Tensor):
        if not torch.is_floating_point(embedding):
            fail(
                "value_invalid",
                RequestRef("atom_level_embedding", str(embedding.dtype)),
                expected="floating point tensor",
            )
        value = embedding.detach()
    else:
        fail(
            "value_invalid",
            RequestRef("atom_level_embedding", type(embedding).__name__),
            expected="floating point tensor or ndarray",
        )
    if value.ndim != 3:
        fail(
            "value_invalid",
            RequestRef("atom_level_embedding", str(tuple(value.shape))),
            expected=(num_conformers, num_slots, width),
        )
    if value.shape[0] != num_conformers:
        fail(
            "value_invalid",
            RequestRef("atom_level_embedding", str(tuple(value.shape))),
            expected=(num_conformers, value.shape[1], width),
        )
    if value.shape[2] != width:
        fail(
            "value_invalid",
            RequestRef("atom_level_embedding", str(tuple(value.shape))),
            expected=(num_conformers, value.shape[1], width),
        )
    embedding_atoms = value.shape[1]
    if embedding_atoms == num_slots:
        aligned = value
        prepared_axis = True
    elif embedding_atoms == system_atoms:
        aligned = value.new_zeros((num_conformers, num_slots, width))
        bound = atom_slots >= 0
        if bool(bound.any()):
            aligned[:, bound, :] = value[:, atom_slots[bound], :]
        prepared_axis = False
    else:
        fail(
            "value_invalid",
            RequestRef("atom_level_embedding", str(tuple(value.shape))),
            expected=(num_conformers, f"{num_slots} model slots or {system_atoms} structure atoms", width),
        )
    if mask is None:
        mask_array = np.ones(num_slots, dtype=bool)
    else:
        if isinstance(mask, torch.Tensor):
            if mask.dtype != torch.bool:
                fail("value_invalid", RequestRef("atom_level_embedding_mask", str(mask.dtype)), expected="boolean")
            mask_array_raw = mask.detach().cpu().numpy()
        elif isinstance(mask, np.ndarray):
            if mask.dtype != np.bool_:
                fail("value_invalid", RequestRef("atom_level_embedding_mask", str(mask.dtype)), expected="boolean")
            mask_array_raw = mask
        else:
            fail(
                "value_invalid",
                RequestRef("atom_level_embedding_mask", type(mask).__name__),
                expected="boolean tensor or ndarray",
            )
        if mask_array_raw.shape != (embedding_atoms,):
            fail(
                "value_invalid",
                RequestRef("atom_level_embedding_mask", str(tuple(mask_array_raw.shape))),
                expected=(embedding_atoms,),
            )
        if prepared_axis:
            mask_array = np.array(mask_array_raw, dtype=bool, copy=True)
        else:
            mask_array = np.zeros(num_slots, dtype=bool)
            bound = atom_slots >= 0
            if bool(bound.any()):
                mask_array[bound] = mask_array_raw[atom_slots[bound]]
    mask_array &= atom_slots >= 0
    if not bool(mask_array.any()):
        return None, mask_array
    mask_tensor = torch.from_numpy(mask_array).to(aligned.device)
    if not bool(torch.isfinite(aligned[:, mask_tensor, :]).all()):
        fail("value_invalid", RequestRef("atom_level_embedding", "non-finite"))
    aligned = torch.where(
        mask_tensor[None, :, None],
        aligned,
        torch.zeros((), dtype=aligned.dtype, device=aligned.device),
    )
    return aligned.detach().to(device="cpu", dtype=dtype), mask_array


def _reference_positions(
    system: MolecularSystem,
    slots: SlotMap,
    references: NDArray[np.float64],
    sources: NDArray[np.uint8],
    *,
    generator: np.random.Generator,
) -> Records:
    r"""Sample free-component conformers with ETKDGv3 and UFF, grouping identical definitions."""
    from rdkit import Chem
    from rdkit.Chem import rdDistGeom, rdForceFieldHelpers

    definitions = reference_definitions(system)
    components = system.text("component", system.component_symbol)
    atom_names = system.text("atom", system.atom_symbol)
    space = pointer_to_index(system.component_atom_ptr)[slots.atom]
    groups: dict[tuple[str, int], list[NDArray[np.int64]]] = {}
    bound = np.flatnonzero(sources == ConformerSource.REFERENCE)
    order = bound[np.argsort(space[bound], kind="stable")]
    components_used, starts = np.unique(space[order], return_index=True)
    for component, rows in zip(components_used, np.split(order, starts[1:]), strict=False):
        digest = int(system.component_definition_digest[component])
        groups.setdefault((str(components[component]), digest), []).append(rows)

    embedded, seeds = [], []
    for (_, digest), occurrences in sorted(groups.items()):
        definition = definitions.get(digest)
        if definition is None:
            continue
        molecule = component_to_rdkit(definition, conformer=False)
        if molecule is None:
            continue
        for atom, atom_name in zip(molecule.GetAtoms(), definition.atom_names, strict=True):
            atom.SetProp("atom_name", atom_name)
        molecule = Chem.AddHs(Chem.RemoveHs(molecule))
        options = rdDistGeom.ETKDGv3()
        options.randomSeed = int(generator.integers(1, 1 << 31))
        options.maxIterations = 10
        conformers = rdDistGeom.EmbedMultipleConfs(molecule, numConfs=len(occurrences), params=options)
        if not conformers:
            continue
        rdForceFieldHelpers.UFFOptimizeMoleculeConfs(molecule)
        lookup = {atom.GetProp("atom_name"): atom.GetIdx() for atom in molecule.GetAtoms() if atom.GetAtomicNum() != 1}
        for rows, conformer in zip(occurrences, conformers, strict=False):
            coordinates = molecule.GetConformer(conformer).GetPositions()
            references[rows] = coordinates[[lookup[a] for a in atom_names[slots.atom[rows]]]]
            sources[rows] = ConformerSource.EMBEDDED
            embedded.append(space[rows[0]])
            seeds.append(options.randomSeed)
    return component_records("reference_embedded", np.asarray(embedded, dtype=np.int64), seeds)


def _features(
    structure: Structure,
    slots: SlotMap,
    tokens: NDArray[np.int64],
    references: NDArray[np.float64],
    charges: NDArray[np.int8],
    sources: NDArray[np.uint8],
    chain: NDArray[np.str_],
    fed: NDArray[np.bool_],
    plan: MsaCollection | None,
    *,
    atom_level_embedding: Tensor | None,
    atom_level_embedding_mask: NDArray[np.bool_],
    atom_features_config: RosettaFold3AtomFeaturesConfig,
    conditioning: RosettaFold3ConditioningConfig,
    num_distogram_bins: int,
    chirality: bool,
    max_atoms_per_token: int,
    sigma_data: float,
    rng: np.random.Generator,
    generator: torch.Generator | None,
    augment: bool,
    device: torch.device,
    dtype: torch.dtype,
) -> RosettaFold3Input:
    r"""Build the model tensors for one prepared structure."""
    system = structure.system
    s = system.arrays()
    layout = slots.layout
    atom = slots.atom
    num_atoms, num_tokens = len(atom), len(layout.token_component)
    atom_component = pointer_to_index(s["component_atom_ptr"])
    token_instance = pointer_to_index(s["instance_component_ptr"])[layout.token_component]
    entity = s["instance_entity"]
    copy = system.instance_entity_ordinal
    bound = atom >= 0
    slot_of = np.full(len(s["atom_symbol"]), -1, dtype=np.int64)
    slot_of[atom[bound]] = np.arange(num_atoms, dtype=np.int64)[bound]

    space = np.zeros(num_atoms, dtype=np.int64)
    space[bound] = atom_component[atom[bound]]
    reference_mask_np = bound & (sources != int(ConformerSource.NONE)) & np.isfinite(references).all(axis=-1)
    reference_mask = torch.from_numpy(reference_mask_np)
    if augment:
        augment_reference_positions(
            torch.from_numpy(references),
            torch.from_numpy(space),
            reference_mask,
            center=False,
            generator=generator,
        )
    is_unconditional = rng.random() < conditioning.p_unconditional
    reference_position_ground_truth = np.zeros((num_atoms, 3), dtype=np.float64)
    names = system.text("atom", s["atom_symbol"][np.where(bound, atom, 0)]).tolist()
    for slot_index in range(len(names)):
        if not bool(bound[slot_index]):
            names[slot_index] = ""
    name_character_count = atom_features_config.atom_name_character_count
    name_character_offset = atom_features_config.atom_name_character_offset
    atom_name_vocab_size = atom_features_config.atom_name_vocab_size
    characters = torch.tensor(
        [
            [
                min(atom_name_vocab_size - 1, max(0, ord(c) - name_character_offset))
                for c in name[:name_character_count].ljust(name_character_count)
            ]
            for name in names
        ],
        dtype=torch.long,
    ).reshape(num_atoms, name_character_count)
    atomic_number_np = np.where(bound, s["atomic_number"][np.where(bound, atom, 0)], 0).astype(np.int64)
    atomic_number = torch.from_numpy(atomic_number_np)
    element_vocab_size = atom_features_config.element_vocab_size
    element_features = F.one_hot(atomic_number, element_vocab_size).to(dtype=dtype)
    name_features = (
        F.one_hot(characters, atom_name_vocab_size)
        .reshape(num_atoms, name_character_count * atom_name_vocab_size)
        .to(dtype=dtype)
    )
    reference_positions = torch.from_numpy(references).to(dtype=dtype)
    reference_charges = torch.from_numpy(charges).to(dtype=dtype)[:, None]
    reference_mask_column = reference_mask.to(dtype=dtype)[:, None]
    atom_feature_parts = {
        "ref_pos": reference_positions,
        "ref_charge": reference_charges,
        "ref_mask": reference_mask_column,
        "ref_element": element_features,
        "ref_atom_name_chars": name_features,
        "ref_pos_ground_truth": torch.from_numpy(reference_position_ground_truth).to(dtype=dtype),
        "has_atom_level_embedding": torch.from_numpy(atom_level_embedding_mask).to(dtype=dtype)[:, None],
    }
    atom_feature_slices = atom_features_config.slices(ROSETTAFOLD3_ATOM_1D_FEATURES)
    atom_features = torch.cat(
        tuple(
            atom_feature_parts[name][..., : atom_feature_slices[name].stop - atom_feature_slices[name].start]
            for name in atom_feature_slices
        ),
        dim=-1,
    )
    if atom_features.shape[-1] != atom_features_config.size:
        fail(
            "value_invalid",
            RequestRef("atom_features", str(atom_features.shape[-1])),
            expected=atom_features_config.size,
        )

    rows, deletions, profile, deletion_mean, paired = _msa_features(plan, system, layout, chain, fed)
    token_features = torch.cat(
        (
            F.one_hot(torch.from_numpy(tokens), len(TOKENS)).to(dtype=dtype),
            torch.from_numpy(profile).to(dtype=dtype),
            torch.from_numpy(deletion_mean)[:, None].to(dtype=dtype),
        ),
        dim=-1,
    )
    centres_raw = layout.token_centre_atom
    valid_centre = centres_raw >= 0
    safe_centres = np.maximum(centres_raw, 0)
    centres = np.where(valid_centre & (slot_of[safe_centres] >= 0), slot_of[safe_centres], 0)
    centre_valid = valid_centre & (slot_of[safe_centres] >= 0)
    centre_positions = np.where(centre_valid[:, None], references[centres], 0.0)
    frame_mask = _frame_mask(system, layout, centre_positions, chain)
    token_bonds, cyclic_period = _token_bonds(structure, layout, slot_of, dtype=dtype)
    frame_atom_index = _frame_atom_index(system, layout, chain, slot_of, centres)
    if chirality:
        chiral_centers, chiral_angles = _chiral_features(system, slots, references, slot_of, dtype=dtype)
    else:
        chiral_centers = torch.zeros((0, 4), dtype=torch.long)
        chiral_angles = torch.zeros((0,), dtype=dtype)
    template = _conditioning_features(
        structure,
        layout,
        chain,
        slot_of,
        references,
        config=conditioning,
        num_distogram_bins=num_distogram_bins,
        sigma_data=sigma_data,
        rng=rng,
        device=device,
        dtype=dtype,
        is_unconditional=is_unconditional,
    )

    atom_slots = _rosettafold3_atom_token_index(
        system,
        slots,
        ROSETTAFOLD3_LAYOUT,
        component_mask=np.isin(chain[pointer_to_index(s["instance_component_ptr"])], ROSETTAFOLD3_STANDARD_CHAINS),
    )
    if atom_slots.size:
        if (atom_slots < 0).any():
            fail("value_invalid", RequestRef("atom_token_index", "negative"))
        if (atom_slots >= max_atoms_per_token).any():
            fail("model_capacity", RequestRef("atom_token_index", f"not below {max_atoms_per_token}"))

    def floating(value: Tensor) -> Tensor:
        return value.to(device=device, dtype=dtype).unsqueeze(0)

    def discrete(value: Tensor | NDArray) -> Tensor:
        value = torch.from_numpy(value) if isinstance(value, np.ndarray) else value
        return value.to(device=device).unsqueeze(0)

    return RosettaFold3Input(  # type: ignore[call-arg]
        token_mask=discrete(torch.ones(num_tokens, dtype=torch.bool)),
        frame_mask=discrete(frame_mask),
        residue_index=discrete(layout.token_component - system.instance_component_ptr[token_instance]),
        chain_index=discrete(token_instance.astype(np.int64)),
        entity_index=discrete(entity[token_instance].astype(np.int64)),
        symmetry_index=discrete(copy[token_instance].astype(np.int64)),
        token_index=discrete(torch.arange(num_tokens, dtype=torch.int64)),
        atom_features=floating(atom_features),
        atom_to_token=discrete(slots.token),
        atom_mask=discrete(torch.ones(num_atoms, dtype=torch.bool)),
        reference_positions=floating(torch.from_numpy(references)),
        reference_space_id=discrete(space),
        atom_token_index=discrete(atom_slots),
        token_representative_atom_index=discrete(slot_of[token_representatives(system, layout, ROSETTAFOLD3_LAYOUT)]),
        token_features=floating(token_features),
        reference_mask=discrete(reference_mask),
        reference_charges=floating(reference_charges),
        token_bonds=floating(token_bonds),
        msa_tokens=discrete(rows),
        msa_deletion_counts=discrete(deletions),
        msa_mask=discrete(torch.ones(rows.shape, dtype=torch.bool)),
        msa_pairing=discrete(paired),
        cyclic_period=discrete(cyclic_period),
        atom_index=discrete(atom.copy()),
        template_features=template,
        seq=discrete(tokens.astype(np.int64)),
        chiral_centers=discrete(chiral_centers),
        chiral_center_dihedral_angles=floating(chiral_angles),
        atom_level_embedding=None if atom_level_embedding is None else floating(atom_level_embedding),
        frame_atom_index=discrete(frame_atom_index),
        batch_size=[],
    )
