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

r"""Input preparation for RoseTTAFold2."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, Self

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from ...chemistry.profile import aa2long as _PROTEIN_AA2LONG
from ...chemistry.profile import canonical_protein_chemistry_rows
from ...chemistry.profile import num2aa as _PROTEIN_NUM2AA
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
    SlotMap,
    component_records,
    gate,
    missing_reference,
    reference_conformer_features,
)
from ..processing import preparation_generator, project_model_features
from ..targets import SymmetryPolicy, TruthState, prepare_target
from .config import RosettaFold2ProcessorConfig
from .model import (
    RosettaFold2CoordinateConverter,
    RosettaFold2Input,
    RosettaFold2Model,
    RosettaFold2StructureTarget,
    _find_symmetry_subunits,
    _symmetry_subunit_matrix,
)

_PROTEIN = MonomerType.PROTEIN
_NUM_ATOMS = 27
_UNKNOWN = TOKEN_INDEX["X"]
_MASK = TOKEN_INDEX["<mask>"]


#: Canonical per-residue protein slot table in upstream RoseTTAFold2 order.
def _residue_slot_table() -> dict[str, tuple[str | None, ...]]:
    r"""Return the exact 27-slot protein atom table for every released residue row."""
    return {
        str(name): tuple(None if atom is None else str(atom).strip() for atom in _PROTEIN_AA2LONG[index][:_NUM_ATOMS])
        for index, name in enumerate(_PROTEIN_NUM2AA)
    }


ROSETTAFOLD2_RESIDUE_SLOTS: dict[str, tuple[str | None, ...]] = _residue_slot_table()

ROSETTAFOLD2_LAYOUT = LayoutTable(
    family="rosettafold2",
    monomer_types={_PROTEIN: 0},
    residue_slots=ROSETTAFOLD2_RESIDUE_SLOTS,
    monomer_slots={_PROTEIN: ROSETTAFOLD2_RESIDUE_SLOTS["UNK"]},
    hydrogens="exclude",
    per_atom_components="nonstandard",
    exclude_designated_leaving=False,
    centre_atom={_PROTEIN: "CA"},
    frame_atoms={_PROTEIN: ("N", "CA", "C")},
    representative={},
    representative_default={_PROTEIN: "CA"},
    exclude_water=True,
)
ROSETTAFOLD2_GATING = GatingPolicy(
    required_states=frozenset({"atomic_number"}),
    allow_unresolved_protonation=True,
)

_PROTEIN_CHEMISTRY_ROWS: tuple[int, ...] = canonical_protein_chemistry_rows()

#: Map canonical token classes onto the twenty protein residues plus unknown/gap.
_MSA_TOKEN_MAP = np.full(len(TOKENS), _UNKNOWN, dtype=np.int64)
for _token in STANDARD_AMINO_ACID_TOKENS:
    _MSA_TOKEN_MAP[TOKEN_INDEX[_token]] = TOKEN_INDEX[_token]
_MSA_TOKEN_MAP[_UNKNOWN] = _UNKNOWN
_MSA_TOKEN_MAP[_MASK] = _MASK


#: Local ideal backbone coordinates used by upstream RoseTTAFold2 templates.
_RF2_INIT_CRDS = torch.zeros((_NUM_ATOMS, 3))
_RF2_INIT_CRDS[0] = torch.tensor([-0.5272, 1.3593, 0.0])
_RF2_INIT_CRDS[1] = torch.zeros(3)
_RF2_INIT_CRDS[2] = torch.tensor([1.5233, 0.0, 0.0])


class RosettaFold2Processor(Processor):
    r"""
    Prepare one protein target for RoseTTAFold2.

    Args:
        config: Input-processing configuration. Defaults to a new instance of ``config_class``.
        device: Device of the prepared tensors. ``None`` selects CPU.
        dtype: Floating-point dtype of the prepared tensors. ``None`` selects ``torch.float32``.
        seed: Optional override for the reference-conformer seed.

    Notes:
        Retains the supplied configuration instance when ``seed`` is ``None``. Copies a supplied
        configuration before applying an explicit seed.

        Only protein polymer chains are prepared. Non-protein polymer instances are refused;
        water is excluded by the layout and other non-polymer or non-standard per-atom
        components are excluded from the residue token axis. ``prepare_input`` returns one
        single-item batch-leading feature collection; combine multiple preparations with
        :func:`ofoldx.models.training.collate`.

        MSA features follow upstream ``MSAFeaturize``: clustered rows are sampled from the
        paired plan, clustered features contain canonical token one-hot, cluster profile,
        insertion/deletion statistics and per-chain terminal flags, and extra-row features
        contain canonical token one-hot, insertion statistic and terminal flags. Template
        slots are always present: the configured slot count is emitted, unfilled slots are
        centered noise-amplified blanks, and supplied templates are aligned per chain.
        Masked query tokens are retained in ``token_index`` for embedding while the
        unmasked query sequence is retained in ``unmasked_token_index`` for trunk and
        all-atom chemistry reconstruction. Initial coordinates use observed target atoms
        where available and the shared reference conformer for missing heavy atoms;
        unavailable slot atoms are zero.
    """

    config_class = RosettaFold2ProcessorConfig
    config: RosettaFold2ProcessorConfig

    def __init__(
        self,
        config: RosettaFold2ProcessorConfig | None = None,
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
        model: RosettaFold2Model,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> Self:
        r"""
        Construct a processor with input features matching the model.

        Args:
            model: Model whose configuration determines MSA, template, and feature limits.
            device: Device of the prepared tensors. ``None`` selects CPU.
            dtype: Floating-point dtype of the prepared tensors. ``None`` selects ``torch.float32``.

        Returns:
            A processor with the matching input feature layout.
        """
        model_config = model.config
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
        r"""Require the processor and model to agree on MSA, template, and feature settings."""
        if not isinstance(model, RosettaFold2Model):
            fail("value_invalid", RequestRef("model", type(model).__name__))
        model_loader = model.config.loader
        for name in ("num_templates", "max_latent_msa_rows", "max_extra_msa_rows", "num_msa_resampling_cycles"):
            expected = getattr(model_loader, name)
            actual = getattr(self.config.loader, name)
            if actual != expected:
                fail("value_invalid", RequestRef(name, str(actual)), model=expected)
        for name in ("template_1d_channels", "template_2d_channels", "template_torsion_channels"):
            expected = getattr(model.config, name)
            actual = getattr(self.config, name)
            if actual != expected:
                fail("value_invalid", RequestRef(name, str(actual)), model=expected)

    def prepare_input(
        self,
        structure: Structure,
        *,
        msa: Mapping[str, MSA] | MsaCollection | None = None,
        templates: Sequence[Template] = (),
        generator: torch.Generator | np.random.Generator | None = None,
    ) -> PreparedInput[RosettaFold2Input]:
        r"""
        Prepare model features for one protein structure.

        Args:
            structure: The target; non-protein polymers are refused and non-polymer components
                other than water are excluded from the residue token axis.
            msa: Optional protein MSA pools by instance, an exact row plan, or ``None`` for a
                query-only MSA.
            templates: Optional canonical protein template evidence aligned per chain.
            generator: Optional generator used for reference-conformer embedding, MSA
                sampling/masking, and blank-template coordinate noise. ``None`` uses the
                configured seed.

        Returns:
            The prepared input and its target correspondence.

        Raises:
            UnsupportedError: ``model_capacity`` for a structure without protein chains or for a
                non-protein polymer instance.
            InvalidRequestError: ``msa_plan_too_deep`` for an exact plan deeper than
                ``config.max_msa_depth`` or ``request_invalid_generator`` for an unsupported
                generator type.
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
        protein_instances = _protein_instances(system)
        full = token_layout(system, ROSETTAFOLD2_LAYOUT)
        token_classes = full.token_class.astype(np.int64, copy=False)
        token_instance_full = pointer_to_index(system.instance_component_ptr)[full.token_component]
        arrays = system.arrays()
        entity = arrays["instance_entity"]
        polymer = (arrays["entity_type_state"][entity] > 0) & (arrays["entity_type"][entity] == EntityType.POLYMER)
        keep = (
            np.asarray(full.token_is_residue, dtype=bool)
            & (CLASS_MONOMER[token_classes] == int(_PROTEIN))
            & np.isin(token_instance_full, protein_instances)
            & polymer[token_instance_full]
        )
        layout = full if bool(keep.all()) else select_tokens(full, keep)
        if not len(layout.token_component):
            fail("model_capacity", StructureRef(), item="no protein residues")
        slots = slot_map(system, layout, ROSETTAFOLD2_LAYOUT)
        accepted = gate(structure, slots, ROSETTAFOLD2_GATING)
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
        reference_coordinates, _, _sources, reference_records = reference_conformer_features(
            structure, slots, embed=embed, seed=embedding_seed
        )
        canonical, losses = model_tokens(system, layout)
        query_tokens = canonical.astype(np.int64, copy=False)
        length = len(query_tokens)

        plan = _msa_plan(
            msa,
            system,
            layout,
            max_msa_depth=self.config.max_msa_depth,
        )
        if plan is None:
            msa_tokens_np = query_tokens[None, :]
            deletions_np = np.zeros((1, length), dtype=np.float32)
        else:
            rows = msa_rows(plan, system, layout)
            if rows.token.shape[0] > self.config.max_msa_depth:
                fail(
                    "msa_plan_too_deep",
                    RequestRef("msa", str(rows.token.shape[0])),
                    limit=self.config.max_msa_depth,
                )
            msa_tokens_np = rows.token.astype(np.int64, copy=False)
            msa_tokens_np[0] = query_tokens
            deletions_np = rows.deletions.astype(np.float32, copy=False)

        token_instance = pointer_to_index(system.instance_component_ptr)[layout.token_component]
        chain_index = _chain_index(token_instance)
        initial_coordinates = _initial_coordinates(
            structure,
            slots,
            length,
            reference_coordinates=reference_coordinates,
        )
        same_chain_np = (chain_index[:, None] == chain_index[None, :]).astype(np.int64)
        converter = RosettaFold2CoordinateConverter().to(device=self.device, dtype=self.dtype)
        template_features = _template_features(
            templates,
            tokens=query_tokens,
            system=system,
            layout=layout,
            token_instance=token_instance,
            same_chain_indicator=same_chain_np,
            max_templates=min(self.config.max_templates, self.config.loader.num_templates),
            num_template_slots=int(self.config.loader.num_templates),
            random_noise=float(self.config.random_noise),
            generator=torch_generator,
            template_1d_channels=int(self.config.template_1d_channels),
            template_2d_channels=int(self.config.template_2d_channels),
            template_torsion_channels=int(self.config.template_torsion_channels),
            converter=converter,
            device=self.device,
            dtype=self.dtype,
        )

        symmetry_group = self.config.symmetry if self.config.symmetry != "C1" else self.config.loader.symmetry
        symmids, symmrs, symmmeta, offset = _symmetry_subunit_matrix(
            symmetry_group, radius=float(self.config.loader.symmetry_radius)
        )
        groups, counts = _normalize_symm_meta(symmmeta)
        has_symmetry = symmids.shape[0] > 1
        symmetry_fields: dict[str, Any] = {}
        if has_symmetry:
            asym_length = len(query_tokens)
            placed = torch.from_numpy(initial_coordinates).to(dtype=self.dtype)
            placed = placed + offset.to(dtype=self.dtype) * math.sqrt(asym_length)
            selected_coordinates, symmetry_subunit_map = _find_symmetry_subunits(
                placed.unsqueeze(0),
                symmrs,
                (groups, counts),
            )
            order = int(symmetry_subunit_map.shape[0])
            initial_coordinates = selected_coordinates[0].to(dtype=self.dtype).numpy()
            query_tokens = np.tile(query_tokens, order)
            original_chains = int(chain_index.max()) + 1 if len(chain_index) else 0
            chain_index = np.concatenate([chain_index + copy * original_chains for copy in range(order)])
            msa_tokens_np, deletions_np = _merge_a3m_homo_diag(
                msa_tokens_np,
                deletions_np,
                order,
                _UNKNOWN,
            )
            expanded: dict[str, torch.Tensor] = {}
            base_1d = template_features["template_1d_features"]
            base_2d = template_features["template_2d_features"]
            base_coordinates = template_features["template_coordinates"]
            base_torsion = template_features["template_torsion_features"]
            base_mask = template_features["template_pair_mask"]
            count = int(base_1d.shape[0])
            expanded["template_1d_features"] = torch.cat([base_1d] * order, dim=1)
            expanded["template_torsion_features"] = torch.cat([base_torsion] * order, dim=1)
            expanded["template_coordinates"] = torch.cat([base_coordinates] * order, dim=1)
            full_mask = torch.zeros((count, order * asym_length, order * asym_length), dtype=base_mask.dtype)
            full_2d = torch.zeros(
                (count, order * asym_length, order * asym_length, int(base_2d.shape[-1])),
                dtype=base_2d.dtype,
            )
            for copy in range(order):
                start = copy * asym_length
                stop = start + asym_length
                full_mask[:, start:stop, start:stop] = base_mask
                full_2d[:, start:stop, start:stop] = base_2d
            expanded["template_pair_mask"] = full_mask
            expanded["template_2d_features"] = full_2d
            template_features = expanded
            symmetry_fields = {
                "symmetry_ids": symmids.to(dtype=torch.long),
                "symmetry_subunit_map": symmetry_subunit_map.to(dtype=torch.long),
                "symmetry_rotations": symmrs.to(dtype=self.dtype),
                "symmetry_metadata": (groups, counts),
            }

        residue_index = _residue_indices(chain_index, self.config.chain_index_gap)
        term_info = _terminal_features(chain_index, len(query_tokens))
        masked_query, clustered_msa_features, extra_msa_features = _prepare_msa_features(
            torch.from_numpy(msa_tokens_np),
            torch.from_numpy(deletions_np),
            max_latent_rows=int(self.config.loader.max_latent_msa_rows),
            max_extra_rows=int(self.config.loader.max_extra_msa_rows),
            num_msa_cycles=int(self.config.loader.num_msa_resampling_cycles),
            p_mask=float(self.config.loader.msa_mask),
            term_info=torch.from_numpy(term_info),
            generator=torch_generator,
            dtype=self.dtype,
        )
        same_chain_indicator = (chain_index[:, None] == chain_index[None, :]).astype(np.int64)
        if isinstance(masked_query, Tensor):
            token_index_tensor = masked_query.detach().cpu().to(dtype=torch.long)
            cycles = int(masked_query.shape[0])
        else:
            token_index_tensor = torch.from_numpy(np.asarray(masked_query, dtype=np.int64))
            cycles = int(token_index_tensor.shape[0])
        unmasked_token_index_tensor = torch.from_numpy(
            np.broadcast_to(np.asarray(query_tokens, dtype=np.int64)[None, :], (cycles, len(query_tokens))).copy()
        )
        values: dict[str, Any] = {
            "clustered_msa_features": _as_tensor(clustered_msa_features, self.dtype),
            "extra_msa_features": _as_tensor(extra_msa_features, self.dtype),
            "token_index": token_index_tensor,
            "unmasked_token_index": unmasked_token_index_tensor,
            "initial_coordinates": torch.from_numpy(np.asarray(initial_coordinates, dtype=np.float32)),
            "residue_index": torch.from_numpy(np.asarray(residue_index, dtype=np.int64)),
            "same_chain_indicator": torch.from_numpy(np.asarray(same_chain_indicator, dtype=np.int64)),
            "template_1d_features": _as_tensor(template_features["template_1d_features"], self.dtype),
            "template_2d_features": _as_tensor(template_features["template_2d_features"], self.dtype),
            "template_coordinates": _as_tensor(template_features["template_coordinates"], self.dtype),
            "template_torsion_features": _as_tensor(template_features["template_torsion_features"], self.dtype),
            "template_pair_mask": _as_tensor(template_features["template_pair_mask"], self.dtype),
            "recycle_coordinate_mask": _as_tensor(template_features["template_pair_mask"][0], self.dtype),
            **symmetry_fields,
        }
        placed_features = _placed(values, device=self.device, dtype=self.dtype)
        features = RosettaFold2Input(**placed_features, batch_size=[])  # type: ignore[call-arg]
        conformers = np.zeros(len(system.component_symbol), dtype=np.uint8)
        bound = slots.atom >= 0
        conformers[pointer_to_index(system.component_atom_ptr)[slots.atom[bound]]] = _sources[bound]
        context = PreparationContext(
            structure,
            slots,
            RegenerationScope.all(system),
            PreparationRecord(
                Records.concat(
                    (
                        component_records("encoding_loss", losses.component),
                        accepted,
                        reference_records,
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
        prepared: PreparedInput[RosettaFold2Input],
    ) -> RosettaFold2StructureTarget:
        r"""
        Align independent all-atom coordinate truth to a prepared batch-of-one input.

        Args:
            target: Independent truth structure in the task's coordinate frame.
            prepared: Input features and correspondence returned by :meth:`prepare_input`.

        Returns:
            Slot-layout target coordinates and masks with shape ``(1, L, 27)``.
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
        coordinates = np.zeros((length, _NUM_ATOMS, 3), dtype=np.float32)
        coordinate_mask = np.zeros((length, _NUM_ATOMS), dtype=bool)
        local = np.full(length, -1, dtype=np.int64)
        for slot_index, atom in enumerate(slots.atom.tolist()):
            token = int(slots.token[slot_index])
            if token < 0 or token >= length:
                continue
            local[token] += 1
            atom_slot = int(local[token])
            if atom_slot >= _NUM_ATOMS or atom < 0 or atom >= len(system.atom_symbol):
                continue
            if int(truth.truth[atom]) != int(TruthState.OBSERVED):
                continue
            coordinates[token, atom_slot] = truth.coordinates[atom].astype(np.float32)
            coordinate_mask[token, atom_slot] = True
        token_mask = np.ones(length, dtype=bool)
        return RosettaFold2StructureTarget(
            coordinates=torch.from_numpy(coordinates).to(self.device).unsqueeze(0),
            coordinate_mask=torch.from_numpy(coordinate_mask).to(self.device).unsqueeze(0),
            token_mask=torch.from_numpy(token_mask).to(self.device).unsqueeze(0),
            batch_size=[1],
        )  # type: ignore[call-arg]

    @property
    def seed(self) -> int:
        r"""Seed used to embed missing reference conformers and draw preparation noise."""
        return self.config.seed

    @seed.setter
    def seed(self, seed: int) -> None:
        self.config.seed = seed


def _protein_instances(system: MolecularSystem) -> np.ndarray:
    r"""Return polymer instance indices that are proteins."""
    s = system.arrays()
    entity = s["instance_entity"]
    polymer = (s["entity_type_state"][entity] > 0) & (s["entity_type"][entity] == EntityType.POLYMER)
    instances = np.flatnonzero(polymer)
    if not len(instances):
        fail("model_capacity", StructureRef(), item="no protein polymer")
    monomer = instance_monomer(system)
    protein = instances[monomer[instances] == int(_PROTEIN)]
    if len(protein) != len(instances):
        non_protein = instances[monomer[instances] != int(_PROTEIN)]
        fail(
            "model_capacity",
            *(StructureRef(instance=int(i)) for i in non_protein),
            item="non-protein polymer",
        )
    return protein


def _one_hot(indices: np.ndarray, classes: int) -> np.ndarray:
    r"""Encode integer class indices as a float32 one-hot tensor."""
    array = np.asarray(indices, dtype=np.int64)
    encoded = np.zeros(array.shape + (classes,), dtype=np.float32)
    np.put_along_axis(encoded, array[..., None], 1.0, axis=-1)
    return encoded


def _chain_index(token_instance: np.ndarray) -> np.ndarray:
    r"""Return contiguous chain identifiers in token order."""
    if not len(token_instance):
        return np.zeros(0, dtype=np.int64)
    _unique, inverse = np.unique(token_instance, return_inverse=True)
    return inverse.astype(np.int64, copy=False)


def _residue_indices(chain_index: np.ndarray, chain_gap: int = 100) -> np.ndarray:
    r"""Assign per-chain residue indices separated by ``chain_gap``."""
    indices = np.zeros(len(chain_index), dtype=np.int64)
    if not len(chain_index):
        return indices
    unique, inverse = np.unique(np.asarray(chain_index), return_inverse=True)
    offsets = np.zeros(len(unique), dtype=np.int64)
    offset = 0
    for chain in range(len(unique)):
        rows = int(np.count_nonzero(inverse == chain))
        offsets[chain] = offset
        offset += rows + int(chain_gap)
    seen = np.zeros(len(unique), dtype=np.int64)
    for position, chain in enumerate(inverse.tolist()):
        indices[position] = offsets[chain] + seen[chain]
        seen[chain] += 1
    return indices


def _terminal_features(chain_index: np.ndarray, length: int) -> np.ndarray:
    r"""Flag each protein chain's first and last token as N- and C-terminal."""
    features = np.zeros((length, 2), dtype=np.float32)
    if not length:
        return features
    for chain in np.unique(chain_index).tolist():
        rows = np.flatnonzero(chain_index == chain)
        features[int(rows[0]), 0] = 1.0
        features[int(rows[-1]), 1] = 1.0
    return features


def _slot_coordinates(
    structure: Structure,
    slots: SlotMap,
    length: int,
    *,
    reference_coordinates: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Gather old/reference coordinates into per-residue 27-slot layout."""
    system = structure.system
    coordinates = np.asarray(structure.coordinates, dtype=np.float64)
    observed = np.asarray(structure.coordinate_mask, dtype=bool)
    atom_names = system.reference_atom_names()
    atom_coordinates = np.zeros((length, _NUM_ATOMS, 3), dtype=np.float32)
    mask = np.zeros((length, _NUM_ATOMS), dtype=bool)
    reference = None if reference_coordinates is None else np.asarray(reference_coordinates, dtype=np.float64)
    local = np.full(length, -1, dtype=np.int64)
    for slot in range(len(slots.atom)):
        atom = int(slots.atom[slot])
        token = int(slots.token[slot])
        if token < 0 or token >= length:
            continue
        local[token] += 1
        index = int(local[token])
        if index >= _NUM_ATOMS:
            index = (slot - int(np.flatnonzero(slots.token == token)[0])) % _NUM_ATOMS
        if reference is not None and slot < len(reference) and np.isfinite(reference[slot]).all():
            atom_coordinates[token, index] = reference[slot].astype(np.float32, copy=False)
        if atom < 0 or atom >= len(atom_names):
            continue
        if not observed[atom] or not np.isfinite(coordinates[atom]).all():
            continue
        atom_coordinates[token, index] = coordinates[atom]
        mask[token, index] = True
    return atom_coordinates, mask


def _initial_coordinates(
    structure: Structure,
    slots: SlotMap,
    length: int,
    *,
    reference_coordinates: np.ndarray | None = None,
) -> np.ndarray:
    r"""Place observed and reference heavy-atom coordinates into the 27-slot layout."""
    atom_coordinates, _ = _slot_coordinates(
        structure,
        slots,
        length,
        reference_coordinates=reference_coordinates,
    )
    return atom_coordinates


def _cluster_sum(data: Tensor, assignment: Tensor, num_clusters: int, length: int, *, dtype: torch.dtype) -> Tensor:
    r"""Sum row features into their assigned MSA clusters."""
    return torch.zeros(
        num_clusters,
        length,
        data.shape[-1],
        device=data.device,
        dtype=dtype,
    ).scatter_add(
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
) -> tuple[Tensor, Tensor, Tensor]:
    r"""Build cycle-stacked upstream MSAFeaturize clustered and extra features in canonical token space."""
    device = generator.device
    mapped = torch.as_tensor(_MSA_TOKEN_MAP, dtype=torch.long, device=device)
    msa = msa.to(device=device, dtype=torch.long).clamp(0, len(TOKENS) - 1)
    msa = mapped[msa]
    deletions = deletions.to(device=device, dtype=dtype)
    term_info = term_info.to(device=device, dtype=dtype)
    num_sequences, length = msa.shape
    vocab = len(TOKENS)
    eps = 1e-6
    raw_profile = F.one_hot(msa, num_classes=vocab).to(dtype=dtype).mean(dim=0)
    num_clusters = min(num_sequences, max_latent_rows)
    random_amino_acid = torch.zeros(vocab, dtype=dtype, device=device)
    random_amino_acid[[TOKEN_INDEX[token] for token in STANDARD_AMINO_ACID_TOKENS]] = 0.05
    masked_queries: list[Tensor] = []
    seed_features_cycles: list[Tensor] = []
    extra_features_cycles: list[Tensor] = []
    for _cycle in range(num_msa_cycles):
        if num_sequences > 1:
            sample = torch.randperm(num_sequences - 1, device=device, generator=generator)
        else:
            sample = torch.empty(0, dtype=torch.long, device=device)
        selected = sample[: max(num_clusters - 1, 0)]
        clustered_msa = torch.cat((msa[:1], msa[1:][selected]), dim=0)
        clustered_deletions = torch.cat((deletions[:1], deletions[1:][selected]), dim=0)
        same_amino_acid = F.one_hot(clustered_msa, num_classes=vocab).to(dtype=dtype)
        probabilities = 0.1 * random_amino_acid[None, None, :] + 0.1 * raw_profile[None, :, :] + 0.1 * same_amino_acid
        probabilities[..., _MASK] = 0.7
        mask_samples = torch.multinomial(
            probabilities.clamp_min(eps).reshape(-1, vocab),
            1,
            generator=generator,
        ).reshape(probabilities.shape[:2])
        masked_positions = torch.rand(clustered_msa.shape, device=device, generator=generator) < p_mask
        masked_msa = torch.where(masked_positions, mask_samples, clustered_msa)
        masked_query = masked_msa[0].clone()

        if num_sequences - num_clusters >= max_extra_rows:
            nextra = max_extra_rows
            extra_msa = torch.cat((masked_msa[:1], msa[1:][sample[max(num_clusters - 1, 0) :]]), dim=0)
            extra_deletions = torch.cat(
                (clustered_deletions[:1], deletions[1:][sample[max(num_clusters - 1, 0) :]]),
                dim=0,
            )
            extra_mask = torch.full(extra_msa.shape, False, dtype=torch.bool, device=device)
            extra_mask[0] = masked_positions[0]
        elif num_sequences - num_clusters < 1:
            nextra = num_clusters
            extra_msa = masked_msa.clone()
            extra_deletions = clustered_deletions.clone()
            extra_mask = masked_positions.clone()
        else:
            nextra = min(num_sequences, max_extra_rows)
            added_msa = msa[1:][sample[max(num_clusters - 1, 0) :]]
            added_deletions = deletions[1:][sample[max(num_clusters - 1, 0) :]]
            added_mask = torch.full(added_msa.shape, False, dtype=torch.bool, device=device)
            extra_msa = torch.cat((masked_msa, added_msa), dim=0)
            extra_deletions = torch.cat((clustered_deletions, added_deletions), dim=0)
            extra_mask = torch.cat((masked_positions, added_mask), dim=0)
        extra_pool = extra_msa.shape[0]
        clustered_onehot = F.one_hot(masked_msa, num_classes=vocab).to(dtype=dtype)
        extra_onehot = F.one_hot(extra_msa, num_classes=vocab).to(dtype=dtype)
        clustered_counts = torch.logical_and(~masked_positions, clustered_msa != _UNKNOWN).to(dtype=dtype)
        extra_counts = torch.logical_and(~extra_mask, extra_msa != _UNKNOWN).to(dtype=dtype)
        agreement = torch.matmul(
            (extra_counts[:, :, None] * extra_onehot).view(extra_pool, -1),
            (clustered_counts[:, :, None] * clustered_onehot).view(num_clusters, -1).T,
        )
        assignment = torch.argmax(agreement, dim=-1)
        clustered_profile = _cluster_sum(
            (~extra_mask)[:, :, None].to(dtype=dtype) * extra_onehot,
            assignment,
            num_clusters,
            length,
            dtype=dtype,
        )
        clustered_profile = clustered_profile + (~masked_positions)[:, :, None].to(dtype=dtype) * clustered_onehot
        profile_counts = _cluster_sum(
            (~extra_mask)[:, :, None].to(dtype=dtype),
            assignment,
            num_clusters,
            length,
            dtype=dtype,
        ).view(num_clusters, length)
        profile_counts = profile_counts + (~masked_positions).to(dtype=dtype)
        profile_counts = profile_counts + eps
        clustered_profile = clustered_profile / profile_counts[:, :, None]
        clustered_mean_deletions = _cluster_sum(
            ((~extra_mask).to(dtype=dtype) * extra_deletions)[:, :, None],
            assignment,
            num_clusters,
            length,
            dtype=dtype,
        ).view(num_clusters, length)
        clustered_mean_deletions = clustered_mean_deletions + (~masked_positions).to(dtype=dtype) * clustered_deletions
        clustered_mean_deletions = clustered_mean_deletions / profile_counts
        scaled_clustered_deletions = (2.0 / np.pi) * torch.arctan(clustered_deletions / 3.0)
        scaled_clustered_mean_deletions = (2.0 / np.pi) * torch.arctan(clustered_mean_deletions / 3.0)
        seed_deletions = torch.stack((scaled_clustered_deletions, scaled_clustered_mean_deletions), dim=-1)
        seed_features = torch.cat(
            (
                clustered_onehot,
                clustered_profile,
                seed_deletions,
                term_info[None].expand(num_clusters, -1, -1),
            ),
            dim=-1,
        )
        scaled_extra_deletions = (2.0 / np.pi) * torch.arctan(extra_deletions[:nextra] / 3.0)
        extra_features = torch.cat(
            (
                extra_onehot[:nextra],
                scaled_extra_deletions[:, :, None],
                term_info[None].expand(nextra, -1, -1),
            ),
            dim=-1,
        )
        masked_queries.append(masked_query)
        seed_features_cycles.append(seed_features)
        extra_features_cycles.append(extra_features)
    return torch.stack(masked_queries), torch.stack(seed_features_cycles), torch.stack(extra_features_cycles)


def _merge_a3m_homo_diag(
    msa: np.ndarray,
    deletions: np.ndarray,
    nmer: int,
    gap: int,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Expand an MSA into ``nmer`` homomeric diagonal blocks matching upstream ``mode="diag"``."""
    num_sequences, length = msa.shape
    new_sequences = 1 + (num_sequences - 1) * nmer
    new_length = length * nmer
    expanded = np.full((new_sequences, new_length), gap, dtype=msa.dtype)
    expanded_deletions = np.zeros((new_sequences, new_length), dtype=deletions.dtype)
    for copy in range(nmer):
        block = slice(copy * length, (copy + 1) * length)
        expanded[0, block] = msa[0]
        expanded_deletions[0, block] = deletions[0]
        if num_sequences > 1:
            rows = slice(1 + copy * (num_sequences - 1), 1 + (copy + 1) * (num_sequences - 1))
            expanded[rows, block] = msa[1:]
            expanded_deletions[rows, block] = deletions[1:]
    return expanded, expanded_deletions


def _normalize_symm_meta(metasymm: Any) -> tuple[list[Tensor], list[int]]:
    r"""Return symmetry metadata as subgroup tensors and neighbor counts."""
    groups, counts = metasymm
    return [torch.as_tensor(group, dtype=torch.long) for group in groups], [int(count) for count in counts]


def _template_pair_features(coordinates: Tensor, pair_mask: Tensor) -> Tensor:
    r"""Run shared template pair featurization, promoting only low-precision distance kernels."""
    dtype = coordinates.dtype
    if dtype in (torch.float16, torch.bfloat16):
        promoted = torch.promote_types(dtype, torch.float32)
        result = template_pair_features(coordinates.to(dtype=promoted), pair_mask.to(dtype=promoted))[0]
        return result.to(dtype=dtype)
    return template_pair_features(coordinates, pair_mask)[0]


def _template_features(
    templates: Sequence[Template],
    *,
    tokens: np.ndarray,
    system: MolecularSystem,
    layout: TokenLayout,
    token_instance: np.ndarray,
    same_chain_indicator: np.ndarray,
    max_templates: int,
    num_template_slots: int,
    random_noise: float,
    generator: torch.Generator,
    template_1d_channels: int,
    template_2d_channels: int,
    template_torsion_channels: int,
    converter: RosettaFold2CoordinateConverter,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, Tensor]:
    r"""Build canonical template descriptors from ``Template`` evidence or blank slots."""
    if templates is None:
        templates = ()
    if isinstance(templates, (str, bytes)) or not isinstance(templates, Sequence):
        fail("value_invalid", RequestRef("templates", type(templates).__name__), expected="Sequence[Template]")
    template_list = tuple(templates)
    for template in template_list:
        if not isinstance(template, Template):
            fail("value_invalid", RequestRef("templates", type(template).__name__), expected="Template")
    length = len(tokens)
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
                if lengths[instance] < 1:
                    continue
                slots = chosen.setdefault(instance, [])
                if len(slots) < slot_limit:
                    slots.append((template, tuple(template_alignments)))
    num_templates = slot_limit

    init = _RF2_INIT_CRDS.to(device=generator.device, dtype=dtype)
    coordinates = init.reshape(1, 1, _NUM_ATOMS, 3).repeat(num_templates, length, 1, 1)
    if random_noise > 0.0:
        shifts = (
            torch.rand(
                num_templates,
                length,
                1,
                3,
                device=generator.device,
                dtype=dtype,
                generator=generator,
            )
            - 0.5
        ) * random_noise
        coordinates = coordinates + shifts
    atom_mask = torch.zeros((num_templates, length, _NUM_ATOMS), dtype=torch.bool, device=coordinates.device)
    template_1d = torch.zeros(
        (num_templates, length, template_1d_channels),
        dtype=dtype,
        device=coordinates.device,
    )
    template_1d[..., _UNKNOWN] = 1.0
    frame_of = torch.full((num_templates, length), -1, dtype=torch.long, device=coordinates.device)
    same_chain = torch.from_numpy(same_chain_indicator).to(device=coordinates.device, dtype=torch.bool)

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
                    chemistry_row = int(_PROTEIN_CHEMISTRY_ROWS[template_class])
                    atom_names = tuple(
                        None if atom is None else str(atom).strip()
                        for atom in _PROTEIN_AA2LONG[chemistry_row][:_NUM_ATOMS]
                    )
                    atom_coordinates, atom_present = chain.gather((source_position,), atom_names)
                    chain_coordinates[local] = torch.from_numpy(atom_coordinates[0]).to(
                        device=coordinates.device,
                        dtype=dtype,
                    )
                    chain_mask[local] = torch.from_numpy(atom_present[0]).to(device=coordinates.device)
                    template_1d[slot, token_global].zero_()
                    template_1d[slot, token_global, template_class] = 1.0
                    frame_of[slot, token_global] = int(frame)
            valid_backbone = chain_mask[:, :3].all(dim=-1)
            if bool(valid_backbone.any()):
                chain_coordinates = center_template(chain_coordinates, chain_mask)
            else:
                chain_coordinates = chain_coordinates - chain_coordinates[:, 1].mean(dim=0, keepdim=True)
            coordinates[slot, tokens_np] = chain_coordinates
            atom_mask[slot, tokens_np] = chain_mask

    for template_index in range(num_templates):
        if not bool(atom_mask[template_index].any()):
            center = coordinates[template_index, :, 1].mean(dim=0, keepdim=True)
            coordinates[template_index] = coordinates[template_index] - center

    backbone_valid = atom_mask[:, :, :3].all(dim=-1).to(dtype=dtype)
    template_1d[..., -1] = backbone_valid.to(dtype=template_1d.dtype)
    same_frame = (frame_of[:, :, None] == frame_of[:, None, :]) & (frame_of[:, :, None] >= 0)
    pair_mask = backbone_valid[:, :, None] * backbone_valid[:, None, :] * same_chain[None] * same_frame
    backbone = coordinates[:, :, :3, :].contiguous().view(1, num_templates, length, 3, 3).to(dtype=dtype)
    template_2d = _template_pair_features(backbone, pair_mask.unsqueeze(0).to(dtype=dtype))
    if int(template_2d.shape[-1]) != template_2d_channels:
        fail(
            "value_invalid",
            RequestRef("template_2d_features", str(template_2d.shape[-1])),
            expected=template_2d_channels,
        )

    template_tokens = template_1d[..., :-1].argmax(dim=-1).to(dtype=torch.long)
    torsion_coordinates = coordinates.to(device=converter.torsion_indices.device, dtype=dtype)
    torsion_tokens = template_tokens.to(device=converter.torsion_indices.device)
    torsion_mask_in = atom_mask.to(device=converter.torsion_indices.device)
    torsions, _alternative, torsion_mask, _planar = converter.get_torsions(
        torsion_coordinates,
        torsion_tokens,
        mask_in=torsion_mask_in,
    )
    torsion_mask = torsion_mask & ~torch.isnan(torsions[..., 0])
    torsions = torch.nan_to_num(torsions)
    torsion_features = torch.cat((torsions, torsion_mask.to(dtype=torsions.dtype).unsqueeze(-1)), dim=-1).reshape(
        num_templates,
        length,
        template_torsion_channels,
    )
    template_coordinates = coordinates[:, :, 1, :].contiguous()
    return {
        "template_1d_features": template_1d.detach().cpu(),
        "template_2d_features": template_2d.detach().cpu(),
        "template_coordinates": template_coordinates.detach().cpu(),
        "template_torsion_features": torsion_features.detach().cpu(),
        "template_pair_mask": pair_mask.detach().cpu(),
    }


def _as_tensor(value: Tensor | np.ndarray, dtype: torch.dtype) -> Tensor:
    r"""Return one prepared feature as a tensor without changing its layout."""
    if isinstance(value, Tensor):
        return value if value.dtype == dtype else value.to(dtype=dtype)
    return torch.as_tensor(np.asarray(value), dtype=dtype)


def _msa_plan(
    msa: Mapping[str, MSA] | MsaCollection | None,
    system: MolecularSystem,
    layout: TokenLayout,
    *,
    max_msa_depth: int,
) -> MsaCollection | None:
    r"""Pair supplied pools or validate an exact plan; query-only mode ignores supplied evidence."""
    if msa is None:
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
    values: Mapping[str, Any],
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, Any]:
    r"""Place prepared tensors on ``device`` with a leading batch axis, projecting floating features."""
    placed: dict[str, Any] = {}
    for name, value in values.items():
        if value is None:
            placed[name] = None
            continue
        if name == "symmetry_metadata":
            placed[name] = value
            continue
        if not isinstance(value, Tensor):
            value = torch.as_tensor(value)
        if name == "symmetry_rotations":
            placed[name] = project_model_features(
                value,
                torch.ones_like(value, dtype=torch.bool),
                dtype=dtype,
                feature="RoseTTAFold2 prepared symmetry rotations",
            ).to(device=device)
            continue
        if name in {"symmetry_ids", "symmetry_subunit_map"}:
            placed[name] = value.to(device=device, dtype=torch.long)
            continue
        if value.is_floating_point():
            value = project_model_features(
                value,
                torch.ones_like(value, dtype=torch.bool),
                dtype=dtype,
                feature=f"RoseTTAFold2 prepared {name}",
            )
        placed[name] = value.to(device=device).unsqueeze(0)
    return placed
