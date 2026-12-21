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

r"""Input preparation for BioEmu."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence
from os import PathLike
from pathlib import Path
from typing import Any, Self, TypeAlias, cast

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from ...chemistry.construction import PolymerSequence
from ...data import residue_constants
from ...data.molecular import MonomerType
from ...data.structure import Structure
from ...data.tokenization import (
    CLASS_MONOMER,
    STANDARD_AMINO_ACID_TOKENS,
    TOKEN_INDEX,
    TOKENS,
    TokenLayout,
    token_classes,
)
from ...data.validation import pointer_to_index
from ...errors import RequestRef, StructureRef, fail
from ...pipelines.input import resolve_polymer_input
from ...provenance import Records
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
from ..targets import SymmetryPolicy, TruthState, prepare_target
from .config import BioEmuEmbeddingConfig, BioEmuProcessorConfig
from .model import BioEmuInput, BioEmuModel, BioEmuStructureTarget

_PROTEIN = MonomerType.PROTEIN
_PROTEIN_TOKENS = frozenset(token for token, monomer in zip(TOKENS, CLASS_MONOMER) if monomer == int(_PROTEIN))
_STANDARD_RESIDUES = frozenset(STANDARD_AMINO_ACID_TOKENS)

BIOEMU_LAYOUT = LayoutTable(
    family="bioemu",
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
BIOEMU_GATING = GatingPolicy(
    refuse_undetermined_in_slots=False,
    refuse_unknown_kind_in_slots=False,
    refuse_incomplete_topology_in_slots=False,
    refuse_valence_excess=False,
)
BIOEMU_SYMMETRY = SymmetryPolicy(components="ligands", resonance=False, pin_unobserved=True)
_ANGSTROM_TO_NM = 0.1

EmbeddingEncoder = Callable[[str], tuple[Tensor | NDArray[Any], Tensor | NDArray[Any]]]
StructureInput: TypeAlias = Structure | PolymerSequence | Sequence[PolymerSequence] | str | PathLike[str]


class BioEmuProcessor(Processor):
    r"""
    Prepare one protein chain for BioEmu sequence-conditioned ensemble sampling.

    Args:
        config: Input-processing configuration. Defaults to a new ``config_class`` instance.
        device: Device of the prepared tensors. ``None`` selects CPU.
        dtype: Floating-point dtype of the prepared tensors. ``None`` selects ``torch.float32``.
        embedding_encoder: Optional callable used when ``config.embedding.encoder_kind`` is
            ``"callable"``. Kept outside the config so the preparation spec stays serializable.

    Notes:
        The processor consumes the single protein monomer, constructs canonical residue-type
        token IDs of ``ofoldx.data.tokenization.TOKENS``, and resolves the Evoformer-compatible
        single ``(L, single_dim)`` and pair ``(L*L, pair_dim)`` embeddings either explicitly, from
        a precomputed cache, from a configured callable, or from the deterministic offline
        encoder. Widths come from ``config.embedding`` (384 and 128 by default). Non-standard
        protein residues accepted by default, including canonical unknown ``X``, are recorded as
        read-as-unknown in the ``encoding_loss`` provenance record and use the upstream ALA
        geometry fallback during backbone reconstruction. It rejects non-protein components,
        missing C-alpha atoms, multiple protein chains, and the unsupported ``J`` symbol.
    """

    config_class = BioEmuProcessorConfig
    config: BioEmuProcessorConfig

    def __init__(
        self,
        config: BioEmuProcessorConfig | None = None,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        embedding_encoder: EmbeddingEncoder | None = None,
    ) -> None:
        self.config = self.config_class() if config is None else config
        if embedding_encoder is not None and self.config.embedding.encoder_kind != "callable":
            fail(
                "value_invalid",
                RequestRef("embedding_encoder", "supplied"),
                expected='embedding.encoder_kind="callable"',
            )
        self.embedding_encoder = embedding_encoder
        super().__init__(device=device, dtype=dtype)

    @classmethod
    def from_model(
        cls,
        model: BioEmuModel,
        *,
        config: BioEmuProcessorConfig | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        embedding_encoder: EmbeddingEncoder | None = None,
    ) -> Self:
        r"""
        Construct a processor whose embedding widths match ``model``.

        Args:
            model: Model whose configuration determines the input feature layout.
            config: Optional input-processing configuration.
            device: Device of the prepared tensors. ``None`` selects CPU.
            dtype: Floating-point dtype of the prepared tensors. ``None`` selects ``torch.float32``.
            embedding_encoder: Optional callable encoder for ``encoder_kind="callable"``.

        Returns:
            A processor validated against ``model``.
        """
        if config is None:
            config = cls.config_class(embedding=BioEmuEmbeddingConfig(dict(model.config.embedding)))
        processor = cls(config, device=device, dtype=dtype, embedding_encoder=embedding_encoder)
        processor.validate_model_input_layout(model)
        return processor

    def validate_model_input_layout(self, model: Model) -> None:
        r"""Require the processor embedding widths and model input widths to agree."""
        model_embedding = cast(BioEmuModel, model).config.embedding
        for name in ("single_dim", "pair_dim"):
            actual = getattr(self.config.embedding, name)
            expected = getattr(model_embedding, name)
            if actual != expected:
                fail(
                    "value_invalid",
                    RequestRef(f"embedding.{name}", str(actual)),
                    model=expected,
                )

    def prepare_input(
        self,
        structure: StructureInput,
        *,
        single_embeds: Tensor | NDArray[Any] | None = None,
        pair_embeds: Tensor | NDArray[Any] | None = None,
        encoder: EmbeddingEncoder | None = None,
    ) -> PreparedInput[BioEmuInput]:
        r"""
        Prepare one protein monomer for BioEmu sampling.

        Args:
            structure: Target structure, typed protein polymer sequence, protein sequence text,
                or protein FASTA path resolved with ``resolve_polymer_input``.
            single_embeds: Optional explicit single embeddings with shape
                ``(L, embedding.single_dim)``. Must be supplied together with ``pair_embeds``.
            pair_embeds: Optional explicit pair embeddings with shape
                ``(L, L, embedding.pair_dim)`` or flattened ``(L * L, embedding.pair_dim)``
                in row-major order. Must be supplied together with ``single_embeds``.
            encoder: Optional callable overriding the configured encoder for this call.

        Returns:
            The prepared model input and its target correspondence.

        Raises:
            UnsupportedError: ``model_capacity`` for non-protein components, missing C-alpha atoms,
                multiple protein instances, oversized sequences, or disallowed non-standard
                residues.
            InvalidRequestError: ``request_invalid_sequence`` for ``J``, or ``value_invalid`` for
                malformed embeddings or an unconfigured callable encoder.
        """
        if (single_embeds is None) != (pair_embeds is None):
            fail(
                "value_invalid",
                RequestRef("single_embeds" if single_embeds is None else "pair_embeds", "missing"),
                expected="both single_embeds and pair_embeds",
            )
        if single_embeds is not None and encoder is not None:
            fail(
                "value_invalid",
                RequestRef("encoder", "supplied with explicit embeddings"),
                expected="exactly one embedding source",
            )
        if encoder is not None and self.config.embedding.encoder_kind != "callable":
            fail(
                "value_invalid",
                RequestRef("embedding.encoder_kind", self.config.embedding.encoder_kind),
                expected="callable when encoder is supplied",
            )
        structure = resolve_polymer_input(structure)
        system = structure.system
        classes = token_classes(system)
        monomer = CLASS_MONOMER[classes.token]
        non_protein = np.flatnonzero(monomer != int(_PROTEIN))
        if len(non_protein):
            fail(
                "model_capacity",
                StructureRef(component=int(non_protein[0])),
                item="non-protein component",
            )
        protein_components = np.flatnonzero(monomer == int(_PROTEIN))
        if not len(protein_components):
            fail("model_capacity", StructureRef(item="no protein components"))
        full = _residue_layout(system)
        tokenized = np.unique(full.token_component)
        missing_ca = np.setdiff1d(protein_components, tokenized)
        if len(missing_ca):
            fail("model_capacity", StructureRef(component=int(missing_ca[0])), item="missing CA atom")
        layout = full
        instances = np.unique(pointer_to_index(system.instance_component_ptr)[layout.token_component])
        if len(instances) != 1:
            fail(
                "model_capacity",
                *(StructureRef(instance=int(instance)) for instance in instances.tolist()),
                instances=int(len(instances)),
            )
        sequence, _ = _sequence(layout)
        _validate_sequence(sequence, layout, self.config)
        length = len(sequence)
        slots = slot_map(system, layout, BIOEMU_LAYOUT)
        accepted = gate(structure, slots, BIOEMU_GATING)
        if single_embeds is not None and pair_embeds is not None:
            single, pair = _validate_embeddings(
                single_embeds,
                pair_embeds,
                length=length,
                single_dim=self.config.embedding.single_dim,
                pair_dim=self.config.embedding.pair_dim,
                device=self.device,
                dtype=self.dtype,
            )
        else:
            single, pair = self._embed(sequence, encoder=encoder)
        node_labels = torch.as_tensor(layout.token_class, dtype=torch.long, device=self.device).unsqueeze(0)
        features = BioEmuInput(  # type: ignore[call-arg]
            single_embeds=single.unsqueeze(0),
            pair_embeds=pair.unsqueeze(0),
            node_labels=node_labels,
            residue_mask=torch.ones((1, length), dtype=torch.bool, device=self.device),
        )
        context = PreparationContext(
            structure,
            slots,
            RegenerationScope.all(system),
            _record(system, layout, accepted),
            spec=self.preparation_spec,
        )
        return PreparedInput(features, context)

    def prepare_target(
        self,
        target: Structure,
        *,
        prepared: PreparedInput[BioEmuInput],
    ) -> BioEmuStructureTarget:
        r"""
        Align clean backbone residue frames ``(N, CA, C)`` to a prepared BioEmu input.

        Coordinates are converted from angstroms to BioEmu's nanometer SDE unit and centered
        over observed residues. Rotation matrices follow the AlphaFold2/BioEmu local backbone
        frame convention (``CA`` origin, ``CA -> C`` along ``+x``, ``N - CA`` in the ``+y``
        half-plane, and right-handed ``e3 = e1 x e2``).

        Args:
            target: Ground-truth structure in angstroms.
            prepared: Input features and correspondence returned by ``prepare_input``.

        Returns:
            Aligned [`BioEmuStructureTarget`][] with leading batch size one.
        """
        self._validate_prepared(prepared)
        truth = prepare_target(prepared, target, symmetry=BIOEMU_SYMMETRY)
        system = prepared.context.structure.system
        layout = prepared.context.slots.layout
        atom_ptr = system.component_atom_ptr
        atom_names = system.reference_atom_names()
        observed_atoms = truth.truth == int(TruthState.OBSERVED)
        length = len(layout.token_component)
        n_coords = np.zeros((length, 3), dtype=np.float64)
        ca_coords = np.zeros((length, 3), dtype=np.float64)
        c_coords = np.zeros((length, 3), dtype=np.float64)
        valid = np.zeros(length, dtype=bool)
        for index, component in enumerate(layout.token_component.tolist()):
            start, stop = int(atom_ptr[component]), int(atom_ptr[component + 1])
            local_names = atom_names[start:stop]
            lookup: dict[str, int] = {}
            for offset, name in enumerate(local_names.tolist()):
                if name in ("N", "CA", "C") and name not in lookup:
                    lookup[name] = start + offset
            if len(lookup) != 3:
                continue
            i_n, i_ca, i_c = lookup["N"], lookup["CA"], lookup["C"]
            if not (observed_atoms[i_n] and observed_atoms[i_ca] and observed_atoms[i_c]):
                continue
            p_n, p_ca, p_c = truth.coordinates[i_n], truth.coordinates[i_ca], truth.coordinates[i_c]
            if not (np.isfinite(p_n).all() and np.isfinite(p_ca).all() and np.isfinite(p_c).all()):
                continue
            n_coords[index] = p_n
            ca_coords[index] = p_ca
            c_coords[index] = p_c
            valid[index] = True

        n_t = torch.from_numpy(n_coords).to(device=self.device, dtype=torch.float64)
        ca_t = torch.from_numpy(ca_coords).to(device=self.device, dtype=torch.float64)
        c_t = torch.from_numpy(c_coords).to(device=self.device, dtype=torch.float64)
        mask_t = torch.from_numpy(valid).to(device=self.device, dtype=torch.bool)
        rotations = _backbone_frames_from_n_ca_c(n_t, ca_t, c_t, mask_t)
        pos_nm = ca_t * _ANGSTROM_TO_NM
        if bool(mask_t.any()):
            center = pos_nm[mask_t].mean(dim=0, keepdim=True)
            pos_nm = torch.where(mask_t.unsqueeze(-1), pos_nm - center, torch.zeros_like(pos_nm))
        return BioEmuStructureTarget(  # type: ignore[call-arg]
            pos=pos_nm.to(dtype=self.dtype).unsqueeze(0),
            node_orientations=rotations.to(dtype=self.dtype).unsqueeze(0),
            residue_mask=mask_t.unsqueeze(0),
            batch_size=[],
        )

    def _embed(
        self,
        sequence: str,
        *,
        encoder: EmbeddingEncoder | None,
    ) -> tuple[Tensor, Tensor]:
        r"""Resolve configured embeddings and validate their shapes and finiteness."""
        config = self.config.embedding
        kind = config.encoder_kind
        length = len(sequence)
        if kind == "precomputed":
            cache_dir = config.cache_dir
            if cache_dir is None:
                fail(
                    "value_invalid",
                    RequestRef("embedding.cache_dir", "None"),
                    expected="directory containing precomputed embeddings",
                )
            directory = Path(cache_dir).expanduser()
            digest = hashlib.sha256(sequence.encode("utf-8")).hexdigest()
            single_path = directory / f"{digest}_single.npy"
            pair_path = directory / f"{digest}_pair.npy"
            if not single_path.is_file() or not pair_path.is_file():
                fail(
                    "value_invalid",
                    RequestRef("embedding.cache_dir", str(directory)),
                    missing=tuple(path.name for path in (single_path, pair_path) if not path.is_file()),
                )
            single_value = np.load(single_path)
            pair_value = np.load(pair_path)
        elif kind == "deterministic":
            seed_text = f"{config.deterministic_seed}:{sequence}".encode()
            seed = int.from_bytes(hashlib.sha256(seed_text).digest()[:8], "little")
            rng = np.random.default_rng(seed)
            np_dtype = np.float64 if self.dtype == torch.float64 else np.float32
            single_value = rng.standard_normal((length, config.single_dim), dtype=np_dtype)
            pair_value = rng.standard_normal((length, length, config.pair_dim), dtype=np_dtype)
        elif kind == "callable":
            selected = encoder if encoder is not None else self.embedding_encoder
            if selected is None:
                fail(
                    "value_invalid",
                    RequestRef("embedding.encoder_kind", "callable"),
                    expected="configured embedding_encoder or encoder argument",
                )
            result = selected(sequence)
            if not isinstance(result, tuple) or len(result) != 2:
                fail(
                    "value_invalid",
                    RequestRef("encoder", type(result).__name__),
                    expected="(single_embeds, pair_embeds)",
                )
            single_value, pair_value = result
        else:
            fail("value_invalid", RequestRef("embedding.encoder_kind", str(kind)))
        return _validate_embeddings(
            single_value,
            pair_value,
            length=length,
            single_dim=config.single_dim,
            pair_dim=config.pair_dim,
            device=self.device,
            dtype=self.dtype,
        )


def _backbone_frames_from_n_ca_c(
    nitrogen: Tensor,
    alpha_carbon: Tensor,
    carbon: Tensor,
    mask: Tensor,
    *,
    eps: float = 1e-8,
) -> Tensor:
    r"""Build proper right-handed ``(N, CA, C)`` rotation matrices matching AlphaFold2/BioEmu."""
    with torch.autocast(device_type=nitrogen.device.type, enabled=False):
        v1 = carbon - alpha_carbon
        v2 = nitrogen - alpha_carbon
        e1 = v1 / torch.linalg.vector_norm(v1, dim=-1, keepdim=True).clamp_min(eps)
        u2 = v2 - (e1 * v2).sum(dim=-1, keepdim=True) * e1
        e2 = u2 / torch.linalg.vector_norm(u2, dim=-1, keepdim=True).clamp_min(eps)
        e3 = torch.cross(e1, e2, dim=-1)
        rotations = torch.stack((e1, e2, e3), dim=-1)
        identity = torch.eye(3, device=nitrogen.device, dtype=nitrogen.dtype).expand_as(rotations)
        return torch.where(mask[..., None, None], rotations, identity)


def _residue_layout(system: Any) -> TokenLayout:
    r"""Build one residue token per protein component holding a C-alpha atom."""
    component = pointer_to_index(system.component_atom_ptr)
    holds = np.zeros(len(system.component_symbol), dtype=bool)
    holds[component[system.reference_atom_names() == "CA"]] = True
    return token_layout(system, BIOEMU_LAYOUT, atom_mask=holds[component])


def _sequence(layout: TokenLayout) -> tuple[str, list[str]]:
    r"""Read the one-letter protein sequence and its letters from the prepared token axis."""
    letters = [TOKENS[int(code)] for code in layout.token_class.tolist()]
    for position, letter in enumerate(letters):
        if letter not in _PROTEIN_TOKENS:
            fail(
                "request_invalid_sequence",
                RequestRef("sequence", letter),
                position=position,
            )
    return "".join(letters), letters


def _validate_sequence(sequence: str, layout: TokenLayout, config: BioEmuProcessorConfig) -> None:
    r"""Apply BioEmu capacity and residue-alphabet rules."""
    length = len(sequence)
    if length == 0:
        fail("model_capacity", StructureRef(item="no protein residues"))
    limit = config.max_sequence_length
    if limit is not None and length > limit:
        fail("model_capacity", RequestRef("max_sequence_length", str(length)), limit=limit)
    position = sequence.find("J")
    if position >= 0:
        fail("request_invalid_sequence", RequestRef("sequence", "J"), position=position)
    if not config.allow_nonstandard_residues:
        for position, letter in enumerate(sequence):
            if letter not in _STANDARD_RESIDUES:
                fail(
                    "model_capacity",
                    StructureRef(component=int(layout.token_component[position])),
                    item="non-standard residue",
                )


def _validate_embeddings(
    single: Tensor | NDArray[Any],
    pair: Tensor | NDArray[Any],
    *,
    length: int,
    single_dim: int,
    pair_dim: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[Tensor, Tensor]:
    r"""
    Validate explicit or encoded embeddings and return channel-layout single and pair tensors.

    Returns the single embedding as ``(L, single_dim)`` and the pair embedding as
    ``(L, L, pair_dim)`` on ``device`` with ``dtype``.
    """
    single_tensor = _as_float_tensor(single, device=device, dtype=dtype)
    pair_tensor = _as_float_tensor(pair, device=device, dtype=dtype)
    if tuple(single_tensor.shape) != (length, single_dim):
        fail(
            "value_invalid",
            RequestRef("single_embeds", str(tuple(single_tensor.shape))),
            expected=(length, single_dim),
        )
    if pair_tensor.ndim == 2:
        if tuple(pair_tensor.shape) != (length * length, pair_dim):
            fail(
                "value_invalid",
                RequestRef("pair_embeds", str(tuple(pair_tensor.shape))),
                expected=(length * length, pair_dim),
            )
        pair_tensor = pair_tensor.reshape(length, length, pair_dim)
    elif pair_tensor.ndim == 3:
        if tuple(pair_tensor.shape) != (length, length, pair_dim):
            fail(
                "value_invalid",
                RequestRef("pair_embeds", str(tuple(pair_tensor.shape))),
                expected=(length, length, pair_dim),
            )
    else:
        fail(
            "value_invalid",
            RequestRef("pair_embeds", str(tuple(pair_tensor.shape))),
            expected="rank 2 or 3",
        )
    single_tensor = project_model_features(
        single_tensor,
        torch.ones_like(single_tensor, dtype=torch.bool),
        dtype=dtype,
        feature="BioEmu single embeddings",
    )
    pair_tensor = project_model_features(
        pair_tensor,
        torch.ones_like(pair_tensor, dtype=torch.bool),
        dtype=dtype,
        feature="BioEmu pair embeddings",
    )
    return single_tensor.contiguous(), pair_tensor.contiguous()


def _as_float_tensor(value: Tensor | NDArray[Any], *, device: torch.device, dtype: torch.dtype) -> Tensor:
    r"""Convert an array or tensor to a tensor on ``device`` and ``dtype``."""
    if isinstance(value, Tensor):
        tensor = value
    else:
        tensor = torch.as_tensor(np.asarray(value))
    return tensor.to(device=device, dtype=dtype)


def _target_classes(token_classes_array: NDArray[np.uint8]) -> NDArray[np.int64]:
    r"""Map standard amino-acid token classes to themselves and others to ``X``."""
    standard = np.isin(token_classes_array, residue_constants.AMINO_ACID_TOKEN_IDS)
    return np.where(standard, token_classes_array.astype(np.int64), TOKEN_INDEX["X"])


def _record(system: Any, layout: TokenLayout, accepted: Records) -> PreparationRecord:
    r"""Assemble encoding-loss provenance for non-standard residues and accepted gating checks.

    Non-standard protein classes, including canonical unknown ``X``, are recorded as read-as-unknown
    under the existing ``encoding_loss`` record code rather than a separate read-as-unknown code.
    """
    _, losses = model_tokens(system, layout)
    nonstandard = (_target_classes(layout.token_class) != layout.token_class) | (layout.token_class == TOKEN_INDEX["X"])
    read_as_unknown = layout.token_component[nonstandard]
    lossy = np.union1d(losses.component, read_as_unknown)
    records = Records.concat((component_records("encoding_loss", lossy), accepted))
    return PreparationRecord(records, np.zeros(len(system.component_symbol), dtype=np.uint8))  # type: ignore[arg-type]
