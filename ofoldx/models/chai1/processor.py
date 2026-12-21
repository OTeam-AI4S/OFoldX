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

r"""Input preparation for Chai-1."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Self

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from ...data.crop import Cropper, crop_token_layout
from ...data.molecular import BondKind, EntityType, MolecularSystem, MonomerType
from ...data.structure import Structure
from ...data.tokenization import (
    TOKEN_INDEX,
    TOKENS,
    Encoding,
    TokenLayout,
    encode_sequence,
    token_classes,
)
from ...data.validation import pointer_to_index
from ...errors import RequestRef, StructureRef, fail
from ...functions.diffusion.sampling import draw_normal
from ...functions.geometry import uniform_random_rotation
from ...modules.atom import LocalAtomWindowing
from ...msa import MSA, MsaCollection, msa_rows, pair_msas, unique_rows
from ...msa.alignment import instance_monomer
from ...msa.pairing import _species
from ...pipelines.generator import draw_numpy_generator
from ...provenance import Records, known
from ...templates import Template, resolve_template, template_alignment_frames, template_atoms
from ..base import Model, Processor
from ..layout import (
    UPSTREAM_STANDARD_COMPONENTS,
    LayoutTable,
    atom_token_index,
    model_tokens,
    nonstandard_unknown_tokens,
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
    esm_features,
    gate,
    missing_reference,
    reference_conformer_features,
)
from ..processing import preparation_generator, project_model_coordinates
from ..targets import SymmetryPolicy, TruthState, prepare_target
from .config import (
    DENSE_ATOM_SLOT_COUNT,
    Chai1AtomFeaturesConfig,
    Chai1ProcessorConfig,
    Chai1TemplateDistogramConfig,
)
from .model import Chai1Input, Chai1Model, Chai1StructureTarget, chai1_plddt_atom_rows

_PROTEIN, _RNA, _DNA = MonomerType.PROTEIN, MonomerType.RNA, MonomerType.DNA

CHAI1_LAYOUT = LayoutTable(
    family="chai1",
    monomer_types={_PROTEIN: 0, _RNA: 1, _DNA: 2},
    residue_slots=None,
    monomer_slots=None,
    hydrogens="exclude",
    per_atom_components="nonstandard",
    exclude_designated_leaving=True,
    centre_atom={_PROTEIN: "CA", _RNA: "C1'", _DNA: "C1'"},
    frame_atoms={_PROTEIN: ("N", "CA", "C"), _RNA: ("C1'", "C3'", "C4'"), _DNA: ("C1'", "C3'", "C4'")},
    representative={
        TOKEN_INDEX[token]: name
        for token, name in (
            ("G", "CA"),
            *((f"{prefix}{base}", "C4") for prefix in ("RNA_", "DNA_") for base in "AG"),
        )
    },
    representative_default={_PROTEIN: "CB", _RNA: "C2", _DNA: "C2"},
    exclude_water=True,
    standard_components=UPSTREAM_STANDARD_COMPONENTS,
)
CHAI1_GATING = GatingPolicy(
    required_states=frozenset({"atomic_number"}),
    allow_unknown_element=True,
    allow_unresolved_protonation=True,
    allow_unresolved_attachments=True,
)
CHAI1_SYMMETRY = SymmetryPolicy(components="ligands", resonance=False, pin_unobserved=True)

_GAP = TOKEN_INDEX["-"]
_PAD = TOKEN_INDEX["<pad>"]
_GLY = TOKEN_INDEX["G"]
_ENTITY_CHAINS = {
    EntityType.NONPOLYMER: "non-polymer",
    EntityType.BRANCHED: "branched",
    EntityType.MACROLIDE: "macrolide",
    EntityType.WATER: "water",
}
_PROTEIN_CHAINS = ("polypeptide(L)", "polypeptide(D)")
_TEMPLATE_ATOMS = ("N", "CA", "C", "CB")
_CHAIN_SHORT = 4
_CONTACT_THRESHOLD = 6.0
_MSA_SOURCE_NONE = 4
_MSA_SOURCE_CLASSES = 6
#: Per-monomer-type letter decoder matching the released MSA tokenization.
_DECODE = np.stack(
    [np.full(128, TOKEN_INDEX["<unk>"], dtype=np.uint8)]
    + [
        encode_sequence("".join(map(chr, range(128))), monomer)
        for monomer in (MonomerType.PROTEIN, MonomerType.RNA, MonomerType.DNA)
    ]
)
# Protein-letter aliases matching canonical MSA featurisation: B/Z/U/J/O read as D/E/C/X.
_MSA_TOKEN_ALIASES = np.arange(len(TOKENS), dtype=np.uint8)
_MSA_TOKEN_ALIASES[[TOKEN_INDEX[letter] for letter in "BZUJO"]] = [TOKEN_INDEX[letter] for letter in "DECXX"]
_MSA_LETTER_CLASSES = {
    monomer: _MSA_TOKEN_ALIASES[encode_sequence("".join(map(chr, range(128))), monomer)]
    for monomer in (MonomerType.PROTEIN, MonomerType.RNA, MonomerType.DNA)
}


class Chai1Processor(Processor):
    r"""
    Prepare all-atom biomolecular structures for Chai-1.

    Args:
        config: Input-processing configuration. Defaults to a new instance of ``config_class``.
        device: Device of the prepared tensors. ``None`` selects CPU.
        dtype: Floating-point dtype of the prepared tensors. ``None`` selects ``torch.float32``.
        seed: Optional override for the reference-conformer seed.

    Notes:
        Retains the supplied configuration instance when ``seed`` is ``None``. Copies a supplied
        configuration before applying an explicit seed.

        Standard protein residues are represented by one token per residue on their CA atom;
        standard RNA and DNA residues use one token per residue on C1'. Modified polymer
        components and non-polymer components such as small molecules and ions use one token
        per heavy atom, so their chemistry is represented through the prepared chemical graph.
        Water and hydrogens are excluded by the layout.

        Protein, RNA, and DNA chains use supplied alignments unless ``config.single_sequence`` is set.
        Without an alignment the MSA mask and profile are zero. Protein chains longer than four
        tokens consume template rows up to ``config.max_templates``.

    Examples:
        Construct a processor with explicit tensor placement and seed settings.

        >>> import torch
        >>> from ofoldx.models.chai1 import Chai1Processor
        >>> processor = Chai1Processor(seed=7, dtype=torch.float64)
        >>> processor.device.type, processor.dtype, processor.config.seed
        ('cpu', torch.float64, 7)
    """

    config_class = Chai1ProcessorConfig
    config: Chai1ProcessorConfig

    def __init__(
        self,
        config: Chai1ProcessorConfig | None = None,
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
        model: Chai1Model,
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
        if not isinstance(model, Chai1Model):
            fail("value_invalid", RequestRef("model", type(model).__name__))
        cfg = model.config
        distogram = cfg.template_distogram
        config = cls.config_class(
            atom_features=cfg.atom_features.dict(),
            augment_reference_positions=True,
            template_distogram=Chai1TemplateDistogramConfig(
                num_distogram_bins=cfg.template.num_distogram_bins,
                min_distance=distogram.min_distance,
                max_distance=distogram.max_distance,
            ).dict(),
            max_atoms_per_token=DENSE_ATOM_SLOT_COUNT,
            esm_embedding_size=cfg.esm_embedding_size,
            num_query_atoms=cfg.input_embeddings.num_query_atoms,
            num_key_atoms=cfg.input_embeddings.num_key_atoms,
            atom_pair_distance_bin_edges=cfg.atom_pair_distance_bin_edges,
        )
        processor = cls(config, device=device, dtype=dtype)
        processor.validate_model_input_layout(model)
        return processor

    def validate_model_input_layout(self, model: Model) -> None:
        r"""Require the processor and model to agree on the input feature layout."""
        if not isinstance(model, Chai1Model):
            fail("value_invalid", RequestRef("model", type(model).__name__))
        cfg = model.config
        for processor_name, actual, expected in (
            ("esm_embedding_size", self.config.esm_embedding_size, cfg.esm_embedding_size),
            ("num_query_atoms", self.config.num_query_atoms, cfg.input_embeddings.num_query_atoms),
            ("num_key_atoms", self.config.num_key_atoms, cfg.input_embeddings.num_key_atoms),
            ("max_atoms_per_token", self.config.max_atoms_per_token, DENSE_ATOM_SLOT_COUNT),
        ):
            if int(actual) != int(expected):
                fail("value_invalid", RequestRef(processor_name, str(actual)), model=int(expected))
        if self.config.atom_features.dict() != cfg.atom_features.dict():
            fail("value_invalid", RequestRef("atom_features", str(self.config.atom_features.dict())))
        distogram = self.config.template_distogram
        expected_bins = cfg.template.num_distogram_bins
        actual_bins = None if distogram is None else distogram.num_distogram_bins
        if actual_bins != expected_bins:
            fail(
                "value_invalid",
                RequestRef("template_distogram.num_distogram_bins", str(actual_bins)),
                model=expected_bins,
            )
        if tuple(self.config.atom_pair_distance_bin_edges) != tuple(cfg.atom_pair_distance_bin_edges):
            fail(
                "value_invalid",
                RequestRef("atom_pair_distance_bin_edges", str(self.config.atom_pair_distance_bin_edges)),
            )

    def prepare_input(
        self,
        structure: Structure,
        *,
        msa: Mapping[str, MSA] | MsaCollection | None = None,
        templates: Sequence[Template] = (),
        esm_embeddings: Tensor | NDArray[np.floating] | None = None,
        cropper: Cropper | None = None,
        generator: torch.Generator | np.random.Generator | None = None,
    ) -> PreparedInput[Chai1Input]:
        r"""
        Prepare model features from one structure.

        Args:
            structure: Structure to fold. Standard protein, RNA, and DNA residues are tokenized
                per residue; modified polymers and non-polymer components are tokenized per heavy
                atom.
            msa: MSA pools by instance, an exact plan, or ``None``. Ignored when
                ``config.single_sequence`` is true. When cropping with MSA evidence, supply pools.
            templates: Template evidence aligned to protein chains. Only protein chains with more
                than four model tokens consume template slots.
            esm_embeddings: Optional per-token ESM embedding channel aligned to the prepared
                token axis. Missing embeddings are represented by a zero channel.
            cropper: Optional training crop. Requires ``generator``.
            generator: PyTorch or NumPy generator controlling cropping and the embedding seed for
                missing reference conformers. ``None`` uses the configured ``seed`` for reference
                embedding.

        Returns:
            The prepared single-item model input and its target correspondence. Batch preparations
            with :func:`ofoldx.models.training.collate` using the declared field metadata for
            native ragged ``NestedTensor`` execution; dense batches with caller-owned padding are
            also accepted directly.
        """
        if generator is not None and not isinstance(generator, (torch.Generator, np.random.Generator)):
            fail(
                "request_invalid_generator",
                RequestRef("generator", type(generator).__name__),
                expected="PyTorch or NumPy generator",
            )
        if cropper is not None and generator is None:
            fail("request_invalid_generator", RequestRef("generator", "None"), expected="NumPy generator")
        if self.config.max_templates == 0 and templates:
            fail(
                "value_invalid", RequestRef("templates", str(len(templates))), invariant="template_preparation_disabled"
            )
        if self.config.template_distogram is None and templates:
            fail("value_invalid", RequestRef("templates", "provided"), invariant="template_distogram_configured")
        system = structure.system
        layout = token_layout(system, CHAI1_LAYOUT)
        if cropper is not None:
            if isinstance(generator, np.random.Generator):
                crop_generator = generator
            else:
                candidate_generator = draw_numpy_generator(generator)
                if candidate_generator is None:
                    fail("request_invalid_generator", RequestRef("generator", "None"), expected="NumPy generator")
                crop_generator = candidate_generator
            layout = crop_token_layout(structure, layout, cropper, generator=crop_generator)
        if len(layout.token_component) > self.config.max_tokens:
            fail(
                "model_capacity",
                RequestRef("max_tokens", str(len(layout.token_component))),
                limit=self.config.max_tokens,
            )
        _check_atoms_per_token(layout, self.config.max_atoms_per_token)
        slots = slot_map(system, layout, CHAI1_LAYOUT)
        accepted = gate(structure, slots, CHAI1_GATING)
        embed = missing_reference(system)
        references, charges, sources, reference_records = reference_conformer_features(
            structure, slots, embed=embed, seed=self.seed
        )
        canonical_tokens, losses = model_tokens(system, layout)
        canonical_tokens = nonstandard_unknown_tokens(
            system, layout, canonical_tokens, CHAI1_LAYOUT, rna_unknown="RNA_X", dna_unknown="DNA_X"
        )
        chain = _chain_types(system)
        plan = _msa_plan(
            msa,
            system,
            layout,
            cropped=cropper is not None,
            max_msa_depth=self.config.max_msa_depth,
            single_sequence=self.config.single_sequence,
        )
        torch_generator = preparation_generator(generator) if self.config.augment_reference_positions else None
        template_distogram = self.config.template_distogram
        max_templates = self.config.max_templates
        if template_distogram is None:
            template_distogram = Chai1TemplateDistogramConfig()
            max_templates = 0
        features = _features(
            structure,
            slots,
            canonical_tokens,
            references,
            charges,
            chain,
            plan,
            tuple(templates),
            esm_embeddings=esm_embeddings,
            esm_embedding_size=self.config.esm_embedding_size,
            max_templates=max_templates,
            augment=self.config.augment_reference_positions,
            atom_features_config=self.config.atom_features,
            template_distogram=template_distogram,
            windowing=LocalAtomWindowing(self.config.num_query_atoms, self.config.num_key_atoms),
            atom_pair_distance_bin_edges=self.config.atom_pair_distance_bin_edges,
            device=self.device,
            dtype=self.dtype,
            generator=torch_generator,
        )
        conformers = np.zeros(len(system.component_symbol), dtype=np.uint8)
        bound = slots.atom >= 0
        conformers[pointer_to_index(system.component_atom_ptr)[slots.atom[bound]]] = sources[bound]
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
        prepared: PreparedInput[Chai1Input],
    ) -> Chai1StructureTarget:
        r"""
        Align coordinate truth to an existing prepared input.

        Args:
            target: Independent truth in the task's Cartesian frame.
            prepared: Input features and correspondence returned by ``prepare_input``.

        Returns:
            The coordinate target with measured coordinates in ``float64`` precision. This step
            uses the existing input correspondence.
        """
        self._validate_prepared(prepared)
        truth = prepare_target(prepared, target, symmetry=CHAI1_SYMMETRY)
        observed = torch.from_numpy(truth.truth == TruthState.OBSERVED)
        coordinates = torch.from_numpy(truth.coordinates.copy())
        return Chai1StructureTarget(  # type: ignore[call-arg]
            coordinates=project_model_coordinates(coordinates, observed, feature="Chai1 truth")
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


def _check_atoms_per_token(layout: TokenLayout, limit: int) -> None:
    r"""Refuse a token carrying more heavy atoms than the configured confidence capacity."""
    counts = np.diff(layout.token_atom_ptr)
    if len(counts) and int(counts.max()) > limit:
        token = int(np.argmax(counts))
        fail(
            "model_capacity",
            StructureRef(component=int(layout.token_component[token])),
            atoms=int(counts[token]),
            limit=limit,
        )


def _chain_types(system: MolecularSystem) -> NDArray[np.str_]:
    r"""Per instance, its stated polymer type or non-polymer entity kind."""
    s = system.arrays()
    entity = s["instance_entity"]
    stated = known(s["entity_type_state"])
    polymer = stated & (s["entity_type"] == EntityType.POLYMER)
    for column, missing in (
        ("entity_type", ~stated),
        ("entity_polymer_type", polymer & ~known(s["entity_polymer_type_state"])),
    ):
        if missing[entity].any():
            fail("prepare_unknown_feature", StructureRef(instance=int(np.argmax(missing[entity]))), column=column)
    polymer_type = system.text("polymer_type", np.where(polymer, s["entity_polymer_type"], -1)).tolist()
    kinds = s["entity_type"].tolist()
    names = [polymer_type[e] if polymer[e] else _ENTITY_CHAINS[EntityType(k)] for e, k in enumerate(kinds)]
    return np.array(names, dtype=np.str_)[entity]


def _msa_chains(system: MolecularSystem) -> NDArray[np.bool_]:
    r"""Per instance, whether its MSA is read: protein and RNA chains of more than four residues."""
    return np.isin(instance_monomer(system), (_PROTEIN, _RNA)) & (np.diff(system.instance_component_ptr) > _CHAIN_SHORT)


def _msa_plan(
    msa: Mapping[str, MSA] | MsaCollection | None,
    system: MolecularSystem,
    layout: TokenLayout,
    *,
    cropped: bool,
    max_msa_depth: int,
    single_sequence: bool,
) -> MsaCollection | None:
    r"""Pair eligible pools or use an explicit plan unchanged."""
    if single_sequence or msa is None:
        return None
    if isinstance(msa, MsaCollection):
        if cropped:
            fail("msa_plan_with_crop", RequestRef("msa", "MsaCollection"))
        if msa.row_pairing.shape[0] > max_msa_depth:
            fail("msa_plan_too_deep", RequestRef("msa", str(msa.row_pairing.shape[0])), limit=max_msa_depth)
        return msa
    names = system.symbols()["instance"]
    instances = np.unique(pointer_to_index(system.instance_component_ptr)[layout.token_component])
    read = {names[int(system.instance_symbol[i])] for i in instances[_msa_chains(system)[instances]]}
    pools = {name: msa[name] for name in msa if name in read}
    return pair_msas(pools, system, layout, max_rows=max_msa_depth)


def _paired_species(pool: MSA) -> tuple[tuple[str, str] | None, ...]:
    r"""Per paired-pool row, its normalized species pairing key, or ``None`` when absent."""
    if pool.paired_headers is None or not pool.paired_headers:
        return tuple(None for _ in pool.paired_sequences)
    return tuple(_species(header) for header in pool.paired_headers)


def _msa_features(
    plan: MsaCollection | None,
    system: MolecularSystem,
    layout: TokenLayout,
    tokens: NDArray[np.int64],
) -> dict[str, NDArray]:
    r"""Chai-1 MSA rows, deletion features, unique-unpaired profile, pairing flags, mask, and source classes."""
    pointer = system.instance_component_ptr
    token_instance = pointer_to_index(pointer)[layout.token_component]
    position = layout.token_component - pointer[token_instance]
    monomer = instance_monomer(system)
    used = _msa_chains(system)
    num_tokens = len(tokens)
    width = len(TOKENS)
    entity = system.text("entity", system.entity_symbol)[system.instance_entity]
    if plan is None:
        token = np.full((1, num_tokens), _PAD, dtype=np.int64)
        mask = np.zeros((1, num_tokens), dtype=bool)
        deletions = np.zeros((1, num_tokens), dtype=np.float64)
        paired = np.zeros((1, num_tokens), dtype=bool)
        profile = np.zeros((num_tokens, width), dtype=np.float64)
        deletion_mean = np.zeros(num_tokens, dtype=np.float64)
        source = np.full((1, num_tokens), _MSA_SOURCE_NONE, dtype=np.int64)
    else:
        spread = msa_rows(plan, system, layout)
        raw_token = spread.token.astype(np.int64).copy()
        raw_token[0] = tokens
        token = _MSA_TOKEN_ALIASES[raw_token].astype(np.int64)
        deletions = spread.deletions.astype(np.float64).copy()
        columns = spread.column
        mask = np.zeros(token.shape, dtype=bool)
        mask[0] = True
        pair_keys = np.full(token.shape, -1, dtype=np.int64)
        species_ids: dict[tuple[str, str], int] = {}
        pool_species = [_paired_species(pool) for pool in plan.msas]
        for col, pool in enumerate(plan.msas):
            selected = np.flatnonzero(columns == col)
            if not len(selected):
                continue
            for row in range(1, token.shape[0]):
                if plan.row_pairing[row, col] < 0:
                    continue
                mask[row, selected] = True
                index = int(plan.row_pairing[row, col])
                if bool(plan.row_is_paired[row, col]) and 0 <= index < len(pool_species[col]):
                    key = pool_species[col][index]
                    if key is not None:
                        pair_keys[row, selected] = species_ids.setdefault(key, len(species_ids))
        token[1:, ~used[token_instance]] = _GAP
        deletions[:, ~used[token_instance]] = 0
        mask[1:, ~used[token_instance]] = False
        pair_keys[~mask] = -1
        paired = mask & (pair_keys >= 0) & (pair_keys == pair_keys[:, :1])
        token[~mask] = _PAD
        deletions[~mask] = 0.0
        # Upstream drops duplicate token rows after pairing, preserving first occurrence.
        if token.shape[0] > 1:
            _, first = np.unique(token, axis=0, return_index=True)
            keep = np.sort(first.astype(np.int64))
            token = token[keep]
            mask = mask[keep]
            deletions = deletions[keep]
            paired = paired[keep]
        source = np.full(token.shape, _MSA_SOURCE_NONE, dtype=np.int64)
        profile = np.eye(width, dtype=np.float64)[_MSA_TOKEN_ALIASES[tokens]]
        deletion_mean = np.zeros(num_tokens, dtype=np.float64)
        target_instance_ids = None if plan is None else plan.target_instance_ids
        for column, pool in enumerate(plan.msas if plan is not None else ()):
            if target_instance_ids is None:
                instances = np.flatnonzero(entity == pool.entity_id)
            else:
                instances = system.instance_index([target_instance_ids[column]])
            unique = unique_rows(np.array(pool.unpaired_sequences, dtype="S"))
            letters = np.frombuffer("".join(pool.unpaired_sequences[r] for r in unique).encode(), dtype=np.uint8)
            letters = letters.reshape(len(unique), -1)
            for instance in instances[used[instances]].tolist():
                classes = _MSA_LETTER_CLASSES[MonomerType(int(monomer[instance]))][letters]
                token_width = classes.shape[1]
                counts = np.bincount((np.arange(token_width) * width + classes).ravel(), minlength=token_width * width)
                covered = np.flatnonzero(token_instance == instance)
                profile[covered] = (counts.reshape(token_width, width) / len(unique))[position[covered]]
                deletion_mean[covered] = pool.unpaired_deletion_counts[unique].mean(axis=0)[position[covered]]
        for instance in np.unique(token_instance[monomer[token_instance] != _PROTEIN]).tolist():
            cols = np.flatnonzero(token_instance == instance)
            gapped = (token[:, cols] == _GAP).all(axis=1)
            token[np.ix_(gapped, cols)] = token[0, cols]
    scaled = (2.0 / np.pi) * np.arctan(deletions / 3.0)
    one_hot = np.eye(width, dtype=np.float64)[token]
    source_one_hot = np.eye(_MSA_SOURCE_CLASSES, dtype=np.float64)[source]
    return {
        "msa_one_hot": one_hot.astype(np.float64),
        "deletion_value": scaled[..., None],
        "has_deletion": (deletions > 0).astype(np.float64)[..., None],
        "deletion_mean": deletion_mean.astype(np.float64)[:, None],
        "msa_profile": profile.astype(np.float64),
        "msa_paired": paired.astype(np.float64)[..., None],
        "msa_source_features": source_one_hot,
        "msa_mask": mask.astype(np.bool_),
    }


def _atom_features(
    system: MolecularSystem,
    slots: SlotMap,
    reference_positions: Tensor,
    reference_space_id: Tensor,
    charges: NDArray[np.int8],
    *,
    atom_features_config: Chai1AtomFeaturesConfig,
    windowing: LocalAtomWindowing,
    distance_bin_edges: Sequence[float],
) -> dict[str, Tensor]:
    r"""Raw atom, blocked-pair, and reference-conformer tensors on the slot axis."""
    s = system.arrays()
    atom = slots.atom
    count = len(atom)
    bound = atom >= 0
    canonical_atom = np.where(bound, atom, 0)
    names = system.text("atom", s["atom_symbol"][canonical_atom]).tolist()
    name_classes = atom_features_config.atom_name_classes
    name_mask_class = name_classes - 1
    characters = np.full((count, 4), name_mask_class, dtype=np.int64)
    for index, (name, valid) in enumerate(zip(names, bound.tolist(), strict=True)):
        if not valid:
            continue
        characters[index] = [min(name_mask_class, max(0, ord(c) - 32)) for c in name.ljust(4)[:4]]
    name_features = np.eye(name_classes, dtype=np.float32)[characters].reshape(count, 4 * name_classes)
    element_vocab = atom_features_config.element_vocab_size
    element_mask_class = element_vocab - 1
    atomic_number = np.where(bound, s["atomic_number"][canonical_atom], element_mask_class).astype(np.int64)
    if atomic_number.size and int(atomic_number.max()) >= element_vocab:
        fail("value_invalid", RequestRef("atomic_number", str(int(atomic_number.max()))))
    element_features = np.eye(element_vocab, dtype=np.float32)[atomic_number]
    charge = np.where(bound, charges, 0).astype(np.float32)
    mask = torch.from_numpy(bound)
    positions = reference_positions.masked_fill(~mask[:, None], 0.0)
    geometry = windowing(positions, reference_space_id, mask)
    pair_mask = geometry.distance_mask.squeeze(-1).bool()
    distances = torch.linalg.vector_norm(geometry.distance_vectors, dim=-1)
    edges = torch.tensor(distance_bin_edges, dtype=distances.dtype)
    classes = torch.searchsorted(edges, distances).masked_fill(~pair_mask, len(distance_bin_edges) + 1)
    return {
        "atom_name_features": torch.from_numpy(name_features),
        "reference_charges": torch.from_numpy(charge)[:, None],
        "reference_elements": torch.from_numpy(element_features),
        "reference_mask": mask,
        "reference_positions": positions,
        "atom_pair_distance_class": classes,
        "atom_pair_inverse_squared_distance": 1.0 / (1.0 + distances.square()),
        "atom_pair_mask": pair_mask,
    }


def _template_rigid(nitrogen: Tensor, alpha: Tensor, carbon: Tensor, *, eps: float = 1e-12) -> tuple[Tensor, Tensor]:
    r"""Upstream Rigid.make_transform_from_reference for template unit vectors."""
    translation = -alpha
    n_xyz = nitrogen + translation
    c_xyz = carbon + translation
    c_x, c_y, c_z = c_xyz[..., 0], c_xyz[..., 1], c_xyz[..., 2]
    norm = torch.sqrt(eps + c_x.square() + c_y.square())
    sin_c1 = -c_y / norm
    cos_c1 = c_x / norm
    c1 = sin_c1.new_zeros((*sin_c1.shape, 3, 3))
    c1[..., 0, 0] = cos_c1
    c1[..., 0, 1] = -sin_c1
    c1[..., 1, 0] = sin_c1
    c1[..., 1, 1] = cos_c1
    c1[..., 2, 2] = 1.0
    norm = torch.sqrt(eps + c_xyz.square().sum(dim=-1))
    sin_c2 = c_z / norm
    cos_c2 = torch.sqrt(c_x.square() + c_y.square()) / norm
    c2 = sin_c2.new_zeros((*sin_c2.shape, 3, 3))
    c2[..., 0, 0] = cos_c2
    c2[..., 0, 2] = sin_c2
    c2[..., 1, 1] = 1.0
    c2[..., 2, 0] = -sin_c2
    c2[..., 2, 2] = cos_c2
    c_rots = torch.einsum("...ij,...jk->...ik", c2, c1)
    n_xyz = torch.einsum("...ij,...j->...i", c_rots, n_xyz)
    _, n_y, n_z = n_xyz[..., 0], n_xyz[..., 1], n_xyz[..., 2]
    norm = torch.sqrt(eps + n_y.square() + n_z.square())
    sin_n = -n_z / norm
    cos_n = n_y / norm
    n_rot = sin_c2.new_zeros((*sin_c2.shape, 3, 3))
    n_rot[..., 0, 0] = 1.0
    n_rot[..., 1, 1] = cos_n
    n_rot[..., 1, 2] = -sin_n
    n_rot[..., 2, 1] = sin_n
    n_rot[..., 2, 2] = cos_n
    rots = torch.einsum("...ij,...jk->...ik", n_rot, c_rots)
    rots = rots.transpose(-1, -2)
    return rots, -translation


def _template_features(
    templates: tuple[Template, ...],
    system: MolecularSystem,
    layout: TokenLayout,
    chain: NDArray[np.str_],
    *,
    max_templates: int,
    template_distogram: Chai1TemplateDistogramConfig,
    dtype: torch.dtype,
) -> dict[str, Tensor]:
    r"""Pack template slots into released template feature tensors."""
    count = len(layout.token_component)
    pointer = system.instance_component_ptr
    token_instance = pointer_to_index(pointer)[layout.token_component]
    token_position = layout.token_component - pointer[token_instance]
    instance_tokens = np.bincount(token_instance, minlength=len(pointer) - 1)
    protein = np.isin(chain, _PROTEIN_CHAINS)
    eligible = protein & (instance_tokens > _CHAIN_SHORT)
    residue = np.full((max_templates, count), _GAP, dtype=np.int64)
    positions = np.zeros((max_templates, count, 4, 3), dtype=np.float64)
    present = np.zeros((max_templates, count, 4), dtype=bool)
    aligned = np.zeros((max_templates, count), dtype=bool)
    frame = np.full((max_templates, count), -1, dtype=np.int64)
    used = np.zeros(max(1, len(pointer) - 1), dtype=np.int64)
    offset = 0
    for template in templates:
        resolved = resolve_template(template, system, monomer_types=(_PROTEIN,))
        frames = template_alignment_frames(resolved)
        slot_of: dict[int, int | None] = {}
        for alignment, placement in zip(resolved, frames):
            instance = alignment.target_instance_index
            if instance not in slot_of:
                free = bool(eligible[instance]) and int(used[instance]) < max_templates
                slot_of[instance] = int(used[instance]) if free else None
                if free:
                    residue[int(used[instance]), token_instance == instance] = _GAP
                    used[instance] += 1
            k = slot_of[instance]
            if k is None:
                continue
            source = np.full(int(pointer[instance + 1] - pointer[instance]), -1, dtype=np.int64)
            target, hit = np.array(alignment.residue_pairs, dtype=np.int64).T
            source[target] = hit
            tokens = np.flatnonzero(token_instance == instance)
            tokens = tokens[source[token_position[tokens]] >= 0]
            hits = source[token_position[tokens]]
            chain_coordinates = template.coordinates.chains[alignment.template_instance_id]
            atom_values = [template_atoms(chain_coordinates, int(position), _TEMPLATE_ATOMS) for position in hits]
            if atom_values:
                coords = np.stack([item[0] for item in atom_values], axis=0)
                masks = np.stack([item[1] for item in atom_values], axis=0)
                positions[k, tokens] = coords
                present[k, tokens] = masks
                aligned[k, tokens] = True
            chain_classes = chain_coordinates.token_class.astype(np.int64)
            residue[k, tokens] = chain_classes[hits]
            frame[k, tokens] = offset + placement
        offset += max(frames, default=-1) + 1

    if max_templates == 0:
        return {
            "template_distogram": torch.zeros((0, count, count, template_distogram.num_classes), dtype=dtype),
            "template_mask": torch.zeros((0, count, count, 2), dtype=dtype),
            "template_residue_type": torch.from_numpy(residue).long(),
            "template_unit_vector": torch.zeros((0, count, count, 3), dtype=dtype),
        }
    work_dtype = torch.promote_types(dtype, torch.float32)
    mask = torch.from_numpy(present)
    coordinates = torch.from_numpy(positions).to(dtype=work_dtype) * mask[..., None]
    nitrogen, alpha, carbon, beta = coordinates.unbind(dim=-2)
    glycine = torch.from_numpy(residue == _GLY)
    pseudo_beta = torch.where(glycine[..., None], alpha, beta)
    pseudo_beta_mask = torch.where(glycine, mask[..., 1], mask[..., 3])
    frame_ids = torch.from_numpy(frame)
    aligned_ids = torch.from_numpy(aligned)
    same_frame = (frame_ids[..., :, None] == frame_ids[..., None, :]) & (frame_ids[..., :, None] >= 0)
    same_instance = torch.from_numpy(token_instance[:, None] == token_instance[None, :])[None]
    same_asym = same_instance.expand(max_templates, count, count)
    same_place = same_frame & same_asym
    both_aligned = aligned_ids[..., :, None] & aligned_ids[..., None, :]
    pseudo_beta_mask_2d = pseudo_beta_mask[..., :, None] & pseudo_beta_mask[..., None, :] & same_place
    # Released template distogram: 37 thresholds = linspace(3.25,50.75,38)[1:],
    # searchsorted class 0..37, class 38 for pairs crossing asym ids or placement frames.
    # Pairs where a token is absent from the alignment remain distance zero (class 0), as
    # upstream align_2d leaves them; aligned pairs with missing pseudo-beta coordinates use
    # distance 100 and land in the final real distance class (37).
    pair_distances = torch.cdist(
        pseudo_beta.to(work_dtype),
        pseudo_beta.to(work_dtype),
        compute_mode="donot_use_mm_for_euclid_dist",
    )
    missing_geometry = ~pseudo_beta_mask_2d
    pair_distances = torch.where(missing_geometry, torch.full_like(pair_distances, 100.0), pair_distances)
    unaligned_pair = same_asym & ~both_aligned
    pair_distances = torch.where(unaligned_pair, torch.zeros_like(pair_distances), pair_distances)
    thresholds = torch.tensor(template_distogram.thresholds, dtype=pair_distances.dtype)
    dist_classes = torch.searchsorted(thresholds, pair_distances).long()
    masked_pair = ~same_asym | (both_aligned & ~same_place)
    dist_classes = dist_classes.masked_fill(masked_pair, template_distogram.num_classes - 1)
    distogram = torch.nn.functional.one_hot(dist_classes, num_classes=template_distogram.num_classes).to(dtype=dtype)
    backbone_mask = mask[..., 0] & mask[..., 1] & mask[..., 2]
    backbone_mask_2d = backbone_mask[..., :, None] & backbone_mask[..., None, :] & same_place
    template_mask = torch.stack((backbone_mask_2d, pseudo_beta_mask_2d), dim=-1).to(dtype=dtype)
    rotation, _translation = _template_rigid(nitrogen, alpha, carbon, eps=1e-12)
    inv_rotation = rotation.transpose(-1, -2)
    displacement = alpha.unsqueeze(-3) - alpha.unsqueeze(-2)
    vectors = torch.einsum("tixy,tijy->tijx", inv_rotation, displacement)
    inv_distance = torch.rsqrt(1e-12 + vectors.square().sum(dim=-1))
    inv_distance = inv_distance * (backbone_mask_2d & same_place).to(dtype=inv_distance.dtype)
    unit_vector = (vectors * inv_distance[..., None]).to(dtype=dtype)
    return {
        "template_distogram": distogram,
        "template_mask": template_mask,
        "template_residue_type": torch.from_numpy(residue).long(),
        "template_unit_vector": unit_vector,
    }


def _missing_chain_contact(
    structure: Structure,
    slots: SlotMap,
    references: NDArray[np.float64],
    token_asym_id: NDArray[np.int64],
) -> NDArray[np.float32]:
    r"""Per-token indicator that its chain has no atom within 6 A of another chain.

    Follows upstream ``MissingChainContact``: observed coordinates and their observation
    mask participate for a structure carrying coordinates. A sequence-only structure
    (no observed model atom) uses its reference conformers with every model atom present,
    matching upstream's inference tokenizer (``atom_gt_coords = ref_conformer_data.position``).
    """
    layout = slots.layout
    num_tokens = len(layout.token_component)
    token_exists = np.ones(num_tokens, dtype=bool)
    atom = slots.atom
    if not len(atom):
        return np.zeros((num_tokens, 1), dtype=np.float32)
    bound = atom >= 0
    observed = np.zeros(len(atom), dtype=bool)
    observed[bound] = structure.coordinate_mask[atom[bound]].astype(bool)
    positions = np.zeros((len(atom), 3), dtype=np.float32)
    if observed.any():
        positions[bound] = structure.coordinates[atom[bound]]
        valid = bound & observed
    else:
        positions[bound] = np.asarray(references, dtype=np.float32)[bound]
        valid = bound
    atom_token = slots.token
    atom_asym = np.where(bound, token_asym_id[np.maximum(atom_token, 0)], 0)
    contacted = np.zeros(num_tokens, dtype=bool)
    asym_all = np.unique(token_asym_id[token_exists])
    if len(asym_all) > 1:
        unique_asyms = set(asym_all.tolist())
        valid_points = positions[valid]
        valid_asym = atom_asym[valid]
        if len(valid_points):
            block = 1024
            touched_asyms: set[int] = set()
            for start in range(0, len(valid_points), block):
                stop = min(start + block, len(valid_points))
                query = valid_points[start:stop]
                query_asym = valid_asym[start:stop]
                distances = np.linalg.norm(query[:, None, :] - valid_points[None, :, :], axis=-1)
                other = query_asym[:, None] != valid_asym[None, :]
                hit = (distances < _CONTACT_THRESHOLD) & other
                touched = hit.any(axis=1)
                if touched.any():
                    touched_asyms.update(np.unique(query_asym[touched]).tolist())
            without = sorted(unique_asyms - touched_asyms)
        else:
            without = sorted(unique_asyms)
        if without:
            wanted = set(without)
            token_contact = np.array([int(asym) in wanted for asym in token_asym_id], dtype=bool)
            contacted = token_contact
    return contacted.astype(np.float32)[:, None]


def _frame_data(
    system: MolecularSystem,
    slots: SlotMap,
    references: NDArray[np.float64],
) -> tuple[NDArray[np.bool_], NDArray[np.int64]]:
    r"""Per token, confidence-frame eligibility and ``(a, b, c)`` model atom indices."""
    layout = slots.layout
    atom = slots.atom
    bound = atom >= 0
    canonical = np.where(bound, atom, 0)
    slot_of = np.full(len(system.atom_symbol), -1, dtype=np.int64)
    slot_of[atom[bound]] = np.flatnonzero(bound)
    frames = slot_of[token_frames(system, layout, CHAI1_LAYOUT)]
    named = (frames[:, 0] != frames[:, 1]) & (frames[:, 1] != frames[:, 2]) & (frames[:, 0] != frames[:, 2])
    frames[layout.token_is_residue & ~named] = -1
    coordinates = np.asarray(references, dtype=np.float64)
    space = pointer_to_index(system.component_atom_ptr)[canonical]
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
    selected = np.maximum(frames, 0)
    first = coordinates[selected[:, 0]] - coordinates[selected[:, 1]]
    second = coordinates[selected[:, 2]] - coordinates[selected[:, 1]]
    length = np.linalg.norm(first, axis=-1) * np.linalg.norm(second, axis=-1)
    sine = np.where(layout.token_is_residue, 1e-8, (1.0 - (1.0 - 0.0937) ** 2) ** 0.5)
    usable = (length > 1e-16) & (np.linalg.norm(np.cross(first, second), axis=-1) >= sine * length)
    mask = (usable & (frames >= 0).all(axis=1)).astype(np.bool_)
    return mask, frames.astype(np.int64)


def _token_features(
    structure: Structure,
    slots: SlotMap,
    tokens: NDArray[np.int64],
    positions: NDArray[np.float64],
    plan: MsaCollection | None,
    esm_embeddings: Tensor | NDArray[np.floating] | None,
    chain: NDArray[np.str_],
    *,
    esm_embedding_size: int,
) -> dict[str, NDArray | Tensor]:
    r"""Token-level features on the prepared token axis."""
    system = structure.system
    s = system.arrays()
    layout = slots.layout
    num_tokens = len(layout.token_component)
    pointer = system.instance_component_ptr
    component_instance = pointer_to_index(pointer)
    token_instance = component_instance[layout.token_component]
    residue_index = layout.token_component - pointer[token_instance]
    entity = s["instance_entity"]
    token_entity = entity[token_instance].astype(np.int64)
    token_sym = system.instance_entity_ordinal[token_instance].astype(np.int64)
    token_asym = token_instance.astype(np.int64) + 1
    token_index = np.arange(num_tokens, dtype=np.int64)
    msa = _msa_features(plan, system, layout, tokens)
    if esm_embeddings is None:
        esm = np.zeros((num_tokens, esm_embedding_size), dtype=np.float32)
    else:
        value = torch.as_tensor(esm_embeddings)
        if tuple(value.shape) != (num_tokens, esm_embedding_size):
            fail(
                "value_invalid",
                RequestRef("esm_embeddings", str(tuple(value.shape))),
                expected=(num_tokens, esm_embedding_size),
            )
        esm = value.detach().cpu().to(torch.promote_types(value.dtype, torch.float32)).numpy()
    residue_type = np.eye(len(TOKENS), dtype=np.float32)[tokens]
    is_distillation = np.zeros((num_tokens, 2), dtype=np.float32)
    is_distillation[:, 0] = 1.0
    b_factor = np.zeros((num_tokens, 3), dtype=np.float32)
    b_factor[:, 2] = 1.0
    plddt = np.zeros((num_tokens, 4), dtype=np.float32)
    plddt[:, 3] = 1.0
    minus_one = np.full((num_tokens, num_tokens, 1), -1.0, dtype=np.float32)
    docking = np.zeros((num_tokens, num_tokens, 6), dtype=np.float32)
    docking[..., 5] = 1.0
    relative = _relative_features(token_index, residue_index, token_entity, token_sym, token_instance)
    missing_contact = _missing_chain_contact(structure, slots, positions, token_asym)
    atom_token = atom_token_index(system, slots, CHAI1_LAYOUT)
    plddt_rows = chai1_plddt_atom_rows(tokens[slots.token], atom_token)
    plddt_rows = np.where(slots.atom >= 0, plddt_rows, 0)
    frame_mask, frame_atom_index = _frame_data(system, slots, positions)
    return {
        "chain_crop_mask": np.zeros((num_tokens, 1), dtype=np.float32),
        "esm_embeddings": esm,
        "distillation_features": is_distillation,
        "deletion_mean": msa["deletion_mean"],
        "msa_profile": msa["msa_profile"],
        "missing_chain_contact": missing_contact,
        "residue_type": residue_type,
        "b_factor_features": b_factor,
        "token_plddt_features": plddt,
        "msa_paired": msa["msa_paired"],
        "msa_source_features": msa["msa_source_features"],
        "deletion_value": msa["deletion_value"],
        "has_deletion": msa["has_deletion"],
        "msa_one_hot": msa["msa_one_hot"],
        "msa_mask": msa["msa_mask"],
        "docking_features": docking,
        "relative_chain_features": relative["relative_chain"],
        "relative_entity_features": relative["relative_entity"],
        "relative_sequence_features": relative["relative_sequence_separation"],
        "relative_token_features": relative["relative_token_separation"],
        "distance_restraint": minus_one,
        "pocket_restraint": minus_one,
        "frame_mask": frame_mask,
        "frame_atom_index": frame_atom_index,
        "atom_token_index": plddt_rows.astype(np.int64),
    }


def _relative_features(
    token_index: NDArray[np.int64],
    residue_index: NDArray[np.int64],
    entity: NDArray[np.int64],
    symmetry_id: NDArray[np.int64],
    instance: NDArray[np.int64],
) -> dict[str, NDArray[np.float32]]:
    r"""One-hot relative chain, entity, sequence-separation, and token-separation features."""
    _, entity_zero = np.unique(entity, return_inverse=True)
    _, sym_zero = np.unique(symmetry_id, return_inverse=True)
    entity_diff = entity_zero[:, None] - entity_zero[None, :]
    sym_diff = sym_zero[:, None] - sym_zero[None, :]
    rel_entity = np.clip(entity_diff + 1, 0, 2)
    rel_chain = np.clip(sym_diff + 2, 0, 4)
    rel_chain = np.where(entity_diff == 0, rel_chain, 5)
    entity_one_hot = np.eye(3, dtype=np.float32)[rel_entity]
    chain_one_hot = np.eye(6, dtype=np.float32)[rel_chain]
    residue_diff = residue_index[:, None] - residue_index[None, :]
    chain_diff = instance[:, None] - instance[None, :]
    bins = np.arange(-32, 33)
    seq_class = np.searchsorted(bins, residue_diff + 1e-4)
    seq_class = np.where(chain_diff == 0, seq_class, 66)
    seq_one_hot = np.eye(67, dtype=np.float32)[seq_class]
    token_diff = token_index[:, None] - token_index[None, :]
    same_residue = (residue_diff == 0) & (chain_diff == 0)
    token_class = np.clip(token_diff + 32, 0, 65)
    token_class = np.where(same_residue, token_class, 66)
    token_one_hot = np.eye(67, dtype=np.float32)[token_class]
    return {
        "relative_chain": chain_one_hot,
        "relative_entity": entity_one_hot,
        "relative_sequence_separation": seq_one_hot,
        "relative_token_separation": token_one_hot,
    }


def _reference_positions(
    references: NDArray[np.float64],
    space: NDArray[np.int64],
    *,
    augment: NDArray[np.bool_],
    generator: torch.Generator | None,
) -> Tensor:
    r"""Centre reference conformers and augment nonstandard components independently."""
    spaces, group = np.unique(space, return_inverse=True)
    centres = np.zeros((len(spaces), 3))
    np.add.at(centres, group, references)
    positions = torch.from_numpy(references - (centres / np.bincount(group)[:, None])[group])
    selected = (space >= 0) & augment[np.maximum(space, 0)]
    if selected.any():
        active, rows = np.unique(space[selected], return_inverse=True)
        rotation = uniform_random_rotation(
            len(active), device=positions.device, dtype=positions.dtype, generator=generator
        )
        translation = draw_normal((len(active), 3), device=positions.device, dtype=positions.dtype, generator=generator)
        index = torch.from_numpy(rows)
        positions[selected] = torch.einsum("aj,akj->ak", positions[selected], rotation[index]) + translation[index]
    return positions


def _token_bonds(system: MolecularSystem, layout: TokenLayout) -> NDArray[np.float32]:
    r"""``[N, N, 1]`` inter-component non-junction covalent bonds (upstream ``TokenBondRestraint``)."""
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
    linked = covalent & (left != right) & ~junction & (a >= 0) & (b >= 0) & (a != b)
    count = len(layout.token_component)
    bonds = np.zeros((count, count, 1), dtype=np.float32)
    bonds[a[linked], b[linked], 0] = 1.0
    bonds[b[linked], a[linked], 0] = 1.0
    return bonds


def _features(
    structure: Structure,
    slots: SlotMap,
    tokens: NDArray[np.int64],
    references: NDArray[np.float64],
    charges: NDArray[np.int8],
    chain: NDArray[np.str_],
    plan: MsaCollection | None,
    templates: tuple[Template, ...],
    *,
    esm_embeddings: Tensor | NDArray[np.floating] | None,
    esm_embedding_size: int,
    max_templates: int,
    augment: bool,
    atom_features_config: Chai1AtomFeaturesConfig,
    template_distogram: Chai1TemplateDistogramConfig,
    windowing: LocalAtomWindowing,
    atom_pair_distance_bin_edges: Sequence[float],
    device: torch.device,
    dtype: torch.dtype,
    generator: torch.Generator | None,
) -> Chai1Input:
    r"""Build the model tensors for one prepared structure."""
    system = structure.system
    s = system.arrays()
    layout = slots.layout
    atom = slots.atom
    pointer = system.instance_component_ptr
    token_instance = pointer_to_index(pointer)[layout.token_component]
    slot_of = np.full(len(system.atom_symbol), -1, dtype=np.int64)
    slot_of[atom[atom >= 0]] = np.flatnonzero(atom >= 0)
    representatives = token_representatives(system, layout, CHAI1_LAYOUT)
    token_representative_atom_index = slot_of[representatives]
    atom_component = pointer_to_index(system.component_atom_ptr)
    component_instance = pointer_to_index(pointer)
    safe_atom = np.maximum(atom, 0)
    space = np.where(atom >= 0, atom_component[safe_atom], -1)
    entity = s["instance_entity"]
    polymer = known(s["entity_type_state"][entity]) & (s["entity_type"][entity] == EntityType.POLYMER)
    atom_is_polymer = np.where(
        atom >= 0,
        polymer[component_instance[np.maximum(space, 0)]],
        False,
    )
    nonstandard = token_classes(system).encoding != Encoding.EXACT
    positions = _reference_positions(references, space, augment=augment & nonstandard, generator=generator)
    atom_dict = _atom_features(
        system,
        slots,
        positions.to(dtype=torch.promote_types(dtype, torch.float32)),
        torch.from_numpy(space),
        charges,
        atom_features_config=atom_features_config,
        windowing=windowing,
        distance_bin_edges=atom_pair_distance_bin_edges,
    )
    token_dict = _token_features(
        structure,
        slots,
        tokens,
        positions.numpy(),
        plan,
        esm_embeddings,
        chain,
        esm_embedding_size=esm_embedding_size,
    )
    template_dict = _template_features(
        templates,
        system,
        layout,
        chain,
        max_templates=max_templates,
        template_distogram=template_distogram,
        dtype=dtype,
    )

    def floating(value: Tensor | NDArray) -> Tensor:
        tensor = torch.from_numpy(np.asarray(value)) if isinstance(value, np.ndarray) else value
        return tensor.to(device=device, dtype=dtype).unsqueeze(0)

    def discrete(value: Tensor | NDArray) -> Tensor:
        tensor = torch.from_numpy(np.asarray(value)) if isinstance(value, np.ndarray) else value
        return tensor.to(device=device).unsqueeze(0)

    num_tokens = len(layout.token_component)
    token_mask = torch.ones(num_tokens, dtype=torch.bool)
    token_pair_mask = token_mask[:, None] & token_mask[None, :]
    atom_mask = torch.from_numpy(atom >= 0)
    sequence = esm_features(system, layout.token_component) if esm_embeddings is None else {}
    return Chai1Input(  # type: ignore[call-arg]
        template_distogram=floating(template_dict["template_distogram"]),
        template_mask=floating(template_dict["template_mask"]),
        template_residue_type=discrete(template_dict["template_residue_type"]),
        template_unit_vector=floating(template_dict["template_unit_vector"]),
        chain_crop_mask=floating(token_dict["chain_crop_mask"]),
        esm_embeddings=floating(token_dict["esm_embeddings"]),
        distillation_features=floating(token_dict["distillation_features"]),
        deletion_mean=floating(token_dict["deletion_mean"]),
        msa_profile=floating(token_dict["msa_profile"]),
        missing_chain_contact=floating(token_dict["missing_chain_contact"]),
        residue_type=floating(token_dict["residue_type"]),
        b_factor_features=floating(token_dict["b_factor_features"]),
        token_plddt_features=floating(token_dict["token_plddt_features"]),
        atom_pair_distance_class=discrete(atom_dict["atom_pair_distance_class"]),
        atom_pair_inverse_squared_distance=floating(atom_dict["atom_pair_inverse_squared_distance"]),
        atom_pair_mask=discrete(atom_dict["atom_pair_mask"]),
        msa_paired=floating(token_dict["msa_paired"]),
        msa_source_features=floating(token_dict["msa_source_features"]),
        deletion_value=floating(token_dict["deletion_value"]),
        has_deletion=floating(token_dict["has_deletion"]),
        msa_one_hot=floating(token_dict["msa_one_hot"]),
        msa_mask=discrete(token_dict["msa_mask"]),
        docking_features=floating(token_dict["docking_features"]),
        relative_chain_features=floating(token_dict["relative_chain_features"]),
        relative_entity_features=floating(token_dict["relative_entity_features"]),
        relative_sequence_features=floating(token_dict["relative_sequence_features"]),
        relative_token_features=floating(token_dict["relative_token_features"]),
        distance_restraint=floating(token_dict["distance_restraint"]),
        pocket_restraint=floating(token_dict["pocket_restraint"]),
        atom_name_features=floating(atom_dict["atom_name_features"]),
        reference_charges=floating(atom_dict["reference_charges"]),
        reference_elements=floating(atom_dict["reference_elements"]),
        reference_mask=discrete(atom_dict["reference_mask"]),
        reference_positions=floating(atom_dict["reference_positions"]),
        atom_to_token=discrete(slots.token.astype(np.int64)),
        atom_token_index=discrete(token_dict["atom_token_index"]),
        token_representative_atom_index=discrete(token_representative_atom_index.astype(np.int64)),
        token_mask=discrete(token_mask),
        token_pair_mask=discrete(token_pair_mask),
        atom_mask=discrete(atom_mask),
        atom_index=discrete(slots.atom.copy().astype(np.int64)),
        **{key: discrete(value) for key, value in sequence.items()},
        frame_mask=discrete(token_dict["frame_mask"]),
        frame_atom_index=discrete(token_dict["frame_atom_index"]),
        chain_index=discrete(token_instance.astype(np.int64)),
        atom_is_polymer=discrete(atom_is_polymer),
        token_bonds=floating(_token_bonds(system, layout)),
        batch_size=[],
    )
