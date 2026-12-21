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

r"""Input preparation for DiffDock-L.

Protein residue identity features are emitted as canonical 72-class indices of
``ofoldx.data.tokenization.TOKENS``. Ligand and atom geometry features use fixed released-order
categorical vocabularies. All represented protein and ligand atoms pass through the canonical
token-layout, slot-map, gating, and reference-conformer pipeline.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Any, Self, cast

import numpy as np
import torch
from multimolecule.graph import knn_graph
from numpy.typing import NDArray
from torch import Tensor

from ...chemistry.rdkit import to_rdkit
from ...chemistry.topology import torsion_masks
from ...data.molecular import MonomerType
from ...data.residue_constants import AMINO_ACID_ATOM14_NAMES, chi_angles_atoms
from ...data.structure import Structure
from ...data.tokenization import AMINO_ACID_ONE_TO_THREE, TOKEN_INDEX, TOKENS, encode_sequence
from ...data.validation import pointer_to_index
from ...errors import RequestRef, fail
from ...provenance import Records, known
from ..base import Model, Processor
from ..layout import LayoutTable, slot_map, token_layout
from ..preparation import (
    GatingPolicy,
    PreparationContext,
    PreparationRecord,
    PreparedInput,
    RegenerationScope,
    esm_features,
    gate,
    missing_reference,
    reference_conformers,
)
from ..processing import project_model_coordinates
from ..targets import SymmetryPolicy, TruthState, prepare_target
from .config import DiffDockProcessorConfig
from .model import DiffDockInput, DiffDockModel, DiffDockStructureTarget

DIFFDOCK_LAYOUT = LayoutTable(
    family="diffdock",
    monomer_types={},
    residue_slots=None,
    monomer_slots=None,
    hydrogens="exclude",
    per_atom_components="all",
    exclude_designated_leaving=False,
    centre_atom={},
    frame_atoms={},
    representative={},
    representative_default={},
    exclude_water=True,
)

DIFFDOCK_GATING = GatingPolicy(
    required_states=frozenset({"atomic_number"}),
    allow_unknown_element=True,
    allow_unresolved_protonation=True,
    allow_unresolved_attachments=True,
)
DIFFDOCK_SYMMETRY = SymmetryPolicy(components="ligands", resonance=False, pin_unobserved=True)

# Residue-name maps are used only to recover geometry slots and canonical protein token letters.
_AA_LONG2SHORT: dict[str, str] = {long: short for short, long in AMINO_ACID_ONE_TO_THREE.items()}
_AA_LONG2SHORT["MSE"] = "M"
_BOND_TYPE_BY_ORDER: dict[int, int] = {1: 0, 2: 1, 3: 2}

_ATOM_ORDER: dict[str, list[str]] = {
    letter: [name for name in AMINO_ACID_ATOM14_NAMES[three] if name]
    for letter, three in AMINO_ACID_ONE_TO_THREE.items()
}
_ATOM_ORDER["X"] = ["N", "CA", "C", "O"]
# Tryptophan atom slots follow the released DiffDock ``atom_order`` ordering.
_ATOM_ORDER["W"] = ["N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "CE2", "CE3", "NE1", "CZ2", "CZ3", "CH2"]

# Fixed released-order categorical vocabularies for ligand and receptor atom features.
_LIGAND_ATOM_FEATURE_VOCABULARIES: dict[str, tuple[Any, ...]] = {
    "atomic_num": tuple(range(1, 119)) + ("misc",),
    "chirality": ("CHI_UNSPECIFIED", "CHI_TETRAHEDRAL_CW", "CHI_TETRAHEDRAL_CCW", "CHI_OTHER"),
    "degree": (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, "misc"),
    "formal_charge": (-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, "misc"),
    "implicit_valence": (0, 1, 2, 3, 4, 5, 6, "misc"),
    "num_hydrogens": (0, 1, 2, 3, 4, 5, 6, 7, 8, "misc"),
    "num_radical_electrons": (0, 1, 2, 3, 4, "misc"),
    "hybridization": ("SP", "SP2", "SP3", "SP3D", "SP3D2", "misc"),
    "is_aromatic": (False, True),
    "num_rings": (0, 1, 2, 3, 4, 5, 6, "misc"),
    "is_in_ring3": (False, True),
    "is_in_ring4": (False, True),
    "is_in_ring5": (False, True),
    "is_in_ring6": (False, True),
    "is_in_ring7": (False, True),
    "is_in_ring8": (False, True),
}

_RECEPTOR_ATOM_VOCABULARIES: dict[str, tuple[Any, ...]] = {
    "amino_acids": tuple(TOKENS),
    "atomic_num": _LIGAND_ATOM_FEATURE_VOCABULARIES["atomic_num"],
    "atom_type_2": (
        "C*",
        "CA",
        "CB",
        "CD",
        "CE",
        "CG",
        "CH",
        "CZ",
        "N*",
        "ND",
        "NE",
        "NH",
        "NZ",
        "O*",
        "OD",
        "OE",
        "OG",
        "OH",
        "OX",
        "S*",
        "SD",
        "SG",
        "misc",
    ),
    "atom_type_3": (
        "C",
        "CA",
        "CB",
        "CD",
        "CD1",
        "CD2",
        "CE",
        "CE1",
        "CE2",
        "CE3",
        "CG",
        "CG1",
        "CG2",
        "CH2",
        "CZ",
        "CZ2",
        "CZ3",
        "N",
        "ND1",
        "ND2",
        "NE",
        "NE1",
        "NE2",
        "NH1",
        "NH2",
        "NZ",
        "O",
        "OD1",
        "OD2",
        "OE1",
        "OE2",
        "OG",
        "OG1",
        "OH",
        "OXT",
        "SD",
        "SG",
        "misc",
    ),
}


class DiffDockProcessor(Processor):
    r"""
    Prepare a protein-ligand complex for DiffDock-L docking.

    Args:
        config: Input-processing configuration. Defaults to a new instance of ``config_class``.
        device: Device of prepared tensors. ``None`` selects CPU.
        dtype: Floating-point dtype of prepared tensors. ``None`` selects ``torch.float32``.
        seed: Optional override for the reference-conformer seed.

    Notes:
        Retains the supplied configuration instance when ``seed`` is ``None``; copies a supplied
        configuration before applying an explicit seed.

        Every represented protein and ligand heavy atom participates in the canonical token layout,
        slot map, gating, reference-conformer resolution, preparation record, and context; the
        regeneration scope covers represented ligand atoms only. Observed structure coordinates
        are authoritative for receptor, ligand, and confidence atom features, with resolved
        reference or embedded conformers providing coordinates only for unobserved slots. Ligand
        geometry features are derived from OFoldX structure arrays and RDKit projection.
    """

    config_class = DiffDockProcessorConfig
    config: DiffDockProcessorConfig

    def __init__(
        self,
        config: DiffDockProcessorConfig | None = None,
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
        Construct a processor whose feature layout matches ``model``.

        Args:
            model: DiffDock model whose score and confidence configurations define the feature layout.
            device: Device of prepared tensors. ``None`` selects CPU.
            dtype: Floating-point dtype of prepared tensors. ``None`` selects ``torch.float32``.

        Returns:
            A processor with matching feature layout.
        """
        model_config = cast(DiffDockModel, model).config
        score = model_config.score
        confidence = model_config.confidence
        processor = model_config.processor
        config = cls.config_class(
            atom_features=score.atom_features.dict(),
            receptor_radius=float(processor.receptor_radius),
            receptor_max_neighbors=int(processor.receptor_max_neighbors),
            ligand_max_radius=float(processor.ligand_max_radius),
            remove_hydrogens=bool(processor.remove_hydrogens),
            receptor_atom_radius=float(processor.receptor_atom_radius),
            receptor_atom_max_neighbors=int(processor.receptor_atom_max_neighbors),
            use_knn_graph=bool(processor.use_knn_graph),
            residue_feature_size=_residue_feature_size(score),
            confidence_residue_feature_size=_residue_feature_size(confidence),
            seed=int(processor.seed),
        )
        instance = cls(config, device=device, dtype=dtype)
        instance.validate_model_input_layout(model)
        return instance

    def validate_model_input_layout(self, model: Model) -> None:
        r"""Require the processor and model to agree on feature and geometry layout."""
        config = cast(DiffDockModel, model).config
        score = config.score
        confidence = config.confidence
        processor = config.processor
        if self.config.atom_features.dict() != score.atom_features.dict() or (
            self.config.atom_features.dict() != confidence.atom_features.dict()
        ):
            fail(
                "value_invalid",
                RequestRef("atom_features", str(self.config.atom_features.dict())),
                model_atom_features=score.atom_features.dict(),
            )
        expected = {
            "receptor_radius": float(processor.receptor_radius),
            "receptor_max_neighbors": int(processor.receptor_max_neighbors),
            "ligand_max_radius": float(processor.ligand_max_radius),
            "remove_hydrogens": bool(processor.remove_hydrogens),
            "receptor_atom_radius": float(processor.receptor_atom_radius),
            "receptor_atom_max_neighbors": int(processor.receptor_atom_max_neighbors),
            "use_knn_graph": bool(processor.use_knn_graph),
            "residue_feature_size": _residue_feature_size(score),
            "confidence_residue_feature_size": _residue_feature_size(confidence),
        }
        for name, model_value in expected.items():
            processor_value = getattr(self.config, name)
            if processor_value != model_value:
                fail(
                    "value_invalid",
                    RequestRef(name, str(processor_value)),
                    **{f"model_{name}": model_value},
                )

    @property
    def seed(self) -> int:
        r"""Seed used for deterministic reference-conformer coordinates."""
        return int(self.config.seed)

    @seed.setter
    def seed(self, seed: int) -> None:
        self.config.seed = seed

    def prepare_input(
        self,
        structure: Structure,
        *,
        lm_embeddings: Tensor | NDArray[np.floating] | None = None,
        confidence_lm_embeddings: Tensor | NDArray[np.floating] | None = None,
        generator: torch.Generator | np.random.Generator | None = None,
    ) -> PreparedInput[DiffDockInput]:
        r"""
        Prepare one DiffDock protein-ligand complex.

        Args:
            structure: Resolved OFoldX structure containing protein and ligand components.
            lm_embeddings: Optional residue-axis precomputed embeddings for the score graph with
                shape ``(num_residues, residue_feature_size)``.
            confidence_lm_embeddings: Optional residue-axis embeddings for the confidence graph.
                Defaults to ``lm_embeddings`` when omitted.
            generator: Optional preparation RNG used to seed missing reference conformers.

        Returns:
            Prepared batch-first model input and its canonical target correspondence.
        """
        if not isinstance(structure, Structure):
            fail(
                "value_invalid",
                RequestRef("structure", type(structure).__name__),
                expected="Structure",
            )
        system = structure.system
        arrays = system.arrays()
        protein_components, ligand_components = _extract_protein_and_ligand(system)
        if not np.any(protein_components):
            fail("value_invalid", RequestRef("structure", "no protein components"))
        if not np.any(ligand_components):
            fail("value_invalid", RequestRef("structure", "no ligand components"))

        num_atoms = len(arrays["atom_symbol"])
        atom_component = pointer_to_index(arrays["component_atom_ptr"])
        atomic_numbers = np.asarray(arrays["atomic_number"], dtype=np.int64)
        represented_mask = np.isin(
            atom_component,
            np.flatnonzero(protein_components | ligand_components),
        )
        if bool(self.config.remove_hydrogens):
            represented_mask &= atomic_numbers != 1
        table = DIFFDOCK_LAYOUT if bool(self.config.remove_hydrogens) else replace(DIFFDOCK_LAYOUT, hydrogens="include")
        layout = token_layout(system, table, atom_mask=represented_mask)
        slots = slot_map(system, layout, table)
        accepted = gate(structure, slots, DIFFDOCK_GATING)
        seed = _preparation_seed(generator, self.seed)
        slot_coordinates, sources, reference_records = reference_conformers(
            structure,
            slots,
            embed=missing_reference(system),
            method="etkdg_v2",
            seed=seed,
        )
        bound = slots.atom >= 0
        observed_coordinates = np.asarray(structure.coordinates, dtype=np.float64)
        observed_mask = np.asarray(structure.coordinate_mask, dtype=bool)
        observed_slots = np.zeros(len(slots.atom), dtype=bool)
        if np.any(bound):
            slot_atoms = slots.atom[bound]
            observed_slots[bound] = observed_mask[slot_atoms] & np.isfinite(observed_coordinates[slot_atoms]).all(
                axis=1
            )
        resolved_slot_coordinates = slot_coordinates.copy()
        resolved_slot_coordinates[observed_slots] = observed_coordinates[slots.atom[observed_slots]]
        slot_coords_by_atom = np.zeros((num_atoms, 3), dtype=np.float64)
        slot_coords_by_atom[slots.atom[bound]] = resolved_slot_coordinates[bound]

        protein_coords, sequence, component_to_residue = _build_protein_arrays(
            structure,
            protein_components,
            slot_coords_by_atom,
        )
        score_lm = _embedding_matrix(
            lm_embeddings,
            rows=len(sequence),
            feature_size=int(self.config.residue_feature_size),
            name="lm_embeddings",
            dtype=self.dtype,
        )
        confidence_source = confidence_lm_embeddings if confidence_lm_embeddings is not None else lm_embeddings
        confidence_lm = _embedding_matrix(
            confidence_source,
            rows=len(sequence),
            feature_size=int(self.config.confidence_residue_feature_size),
            name="confidence_lm_embeddings",
            dtype=self.dtype,
        )
        score_receptor = _build_receptor_tensors(
            protein_coords,
            sequence,
            lm_embeddings=score_lm,
            neighbor_cutoff=float(self.config.receptor_radius),
            max_neighbors=int(self.config.receptor_max_neighbors),
            knn_only=bool(self.config.use_knn_graph),
            dtype=self.dtype,
        )
        confidence_receptor = _build_receptor_tensors(
            protein_coords,
            sequence,
            lm_embeddings=confidence_lm,
            neighbor_cutoff=float(self.config.receptor_radius),
            max_neighbors=int(self.config.receptor_max_neighbors),
            knn_only=bool(self.config.use_knn_graph),
            dtype=self.dtype,
        )
        (
            atom_features,
            atom_positions,
            atom_edge_index,
            atom_receptor_edge_index,
            atom_index,
        ) = _build_receptor_atom_tensors(
            structure,
            slots,
            resolved_slot_coordinates,
            protein_components,
            sequence,
            component_to_residue,
            atom_cutoff=float(self.config.receptor_atom_radius),
            atom_max_neighbors=int(self.config.receptor_atom_max_neighbors),
            knn_only=bool(self.config.use_knn_graph),
            dtype=self.dtype,
        )
        ligand_all_atoms = np.flatnonzero(np.isin(atom_component, np.flatnonzero(ligand_components)))
        ligand = _build_ligand_tensors(
            system,
            slot_coords_by_atom,
            ligand_all_atoms,
            remove_hs=bool(self.config.remove_hydrogens),
            dtype=self.dtype,
        )

        protein_center = score_receptor["positions"].mean(dim=0, keepdim=True)
        ligand_center = ligand["positions"].mean(dim=0, keepdim=True)
        score_receptor["positions"] = score_receptor["positions"] - protein_center
        confidence_receptor["positions"] = confidence_receptor["positions"] - protein_center
        atom_positions = atom_positions - protein_center
        ligand_positions = ligand["positions"] - ligand_center

        def floating(value: Any) -> Tensor:
            tensor = torch.as_tensor(value)
            return tensor.to(device=self.device, dtype=self.dtype)

        def discrete(value: Any) -> Tensor:
            return torch.as_tensor(value).to(device=self.device)

        sequence_features = esm_features(system, np.flatnonzero(protein_components)) if lm_embeddings is None else {}
        features = DiffDockInput(  # type: ignore[call-arg]
            receptor_tokens=floating(score_receptor["tokens"]).unsqueeze(0),
            receptor_embeddings=floating(score_receptor["embeddings"]).unsqueeze(0),
            receptor_positions=floating(score_receptor["positions"]).unsqueeze(0),
            receptor_edge_index=discrete(score_receptor["edge_index"]).unsqueeze(0),
            receptor_side_chain_vecs=floating(score_receptor["side_chain_vecs"]).unsqueeze(0),
            ligand_features=floating(ligand["features"]).unsqueeze(0),
            ligand_positions=floating(ligand_positions).unsqueeze(0),
            ligand_atom_index=discrete(ligand["atom_index"]).unsqueeze(0),
            ligand_atom_mask=torch.ones((1, len(ligand["atom_index"])), dtype=torch.bool, device=self.device),
            ligand_bond_edge_index=discrete(ligand["edge_index"]).unsqueeze(0),
            ligand_bond_features=floating(ligand["edge_attr"]).unsqueeze(0),
            ligand_rotatable_bond_mask=discrete(ligand["edge_mask"]).unsqueeze(0),
            ligand_torsion_masks=discrete(ligand["mask_rotate"]).unsqueeze(0),
            reference_center=floating(protein_center).reshape(1, 3),
            confidence_receptor_embeddings=(
                None
                if confidence_lm_embeddings is None
                and self.config.residue_feature_size == self.config.confidence_residue_feature_size
                else floating(confidence_receptor["embeddings"]).unsqueeze(0)
            ),
            confidence_receptor_atom_features=floating(atom_features).unsqueeze(0),
            confidence_receptor_atom_positions=floating(atom_positions).unsqueeze(0),
            confidence_receptor_atom_edge_index=discrete(atom_edge_index).unsqueeze(0),
            confidence_atom_receptor_edge_index=discrete(atom_receptor_edge_index).unsqueeze(0),
            confidence_receptor_atom_index=discrete(atom_index).unsqueeze(0),
            translation_time=torch.zeros(1, device=self.device, dtype=self.dtype),
            rotation_time=torch.zeros(1, device=self.device, dtype=self.dtype),
            torsion_time=torch.zeros(1, device=self.device, dtype=self.dtype),
            **{key: discrete(value).unsqueeze(0) for key, value in sequence_features.items()},
            batch_size=[],
        )

        ligand_represented_mask = np.isin(atom_component, np.flatnonzero(ligand_components))
        if bool(self.config.remove_hydrogens):
            ligand_represented_mask &= atomic_numbers != 1
        conformers = np.zeros(len(system.component_symbol), dtype=np.uint8)
        slot_components = atom_component[slots.atom[bound]]
        for component in np.unique(slot_components).tolist():
            conformers[component] = int(np.max(sources[bound][slot_components == component]))
        prepared = PreparedInput(
            features,
            PreparationContext(
                structure,
                slots,
                RegenerationScope.atoms_of(system, ligand_represented_mask),
                PreparationRecord(Records.concat((accepted, reference_records)), conformers),
                spec=self.preparation_spec,
            ),
        )
        return prepared

    def prepare_target(
        self,
        target: Structure,
        *,
        prepared: PreparedInput[DiffDockInput],
    ) -> DiffDockStructureTarget:
        r"""
        Align coordinate truth to an existing prepared input.

        Args:
            target: Independent truth in the target's Cartesian frame.
            prepared: Input features and correspondence returned by ``prepare_input``.

        Returns:
            Coordinate truth on the full canonical atom axis with measured coordinates in ``float64`` precision.
        """
        self._validate_prepared(prepared)
        truth = prepare_target(prepared, target, symmetry=DIFFDOCK_SYMMETRY)
        observed = torch.from_numpy(truth.truth == TruthState.OBSERVED)
        return DiffDockStructureTarget(  # type: ignore[call-arg]
            coordinates=project_model_coordinates(
                torch.from_numpy(truth.coordinates.copy()), observed, feature="DiffDock targets"
            )
            .to(self.device)
            .unsqueeze(0),
            coordinate_mask=observed.to(self.device).unsqueeze(0),
            batch_size=[1],
        )


def _residue_feature_size(config: Any) -> int:
    r"""Resolve the configured precomputed residue-feature width."""
    return int(config.residue_feature_size)


def _preparation_seed(generator: torch.Generator | np.random.Generator | None, default: int) -> int:
    r"""Resolve the preparation seed from an optional caller generator."""
    if generator is None:
        return int(default)
    if isinstance(generator, np.random.Generator):
        return int(generator.integers(0, 2**31 - 1))
    if isinstance(generator, torch.Generator):
        return int(torch.randint(0, 2**31 - 1, (1,), generator=generator, device=generator.device).item())
    fail("value_invalid", RequestRef("generator", type(generator).__name__))


def _embedding_matrix(
    value: Tensor | NDArray[np.floating] | None,
    *,
    rows: int,
    feature_size: int,
    name: str,
    dtype: torch.dtype = torch.float32,
) -> np.ndarray:
    r"""Validate or allocate one residue-axis precomputed embedding matrix."""
    np_dtype = np.float64 if dtype == torch.float64 else np.float32
    if value is None:
        if feature_size <= 0:
            return np.zeros((rows, 0), dtype=np_dtype)
        return np.zeros((rows, feature_size), dtype=np_dtype)
    if feature_size <= 0:
        fail(
            "value_invalid",
            RequestRef(name, str(tuple(value.shape))),
            expected=0,
        )
    if isinstance(value, Tensor):
        array = value.detach().cpu().numpy()
    else:
        array = np.asarray(value)
    array = np.asarray(array, dtype=np_dtype)
    if array.ndim != 2 or array.shape[0] != rows or array.shape[1] != feature_size:
        fail(
            "value_invalid",
            RequestRef(name, str(tuple(array.shape))),
            expected=(rows, feature_size),
        )
    return array


def _safe_index(values: Sequence[Any], element: Any) -> int:
    r"""Return the index of ``element`` or the last (``"misc"``) category."""
    try:
        return list(values).index(element)
    except ValueError:
        return len(values) - 1


def _residue_chi_indices(letter: str) -> np.ndarray:
    r"""Atom14 slot indices of chi1 through chi4 for one-letter residue code."""
    three = AMINO_ACID_ONE_TO_THREE.get(letter)
    order = _ATOM_ORDER.get(letter, _ATOM_ORDER["X"])
    table = np.full((4, 4), np.nan, dtype=float)
    if three is None:
        return table
    for number, names in enumerate(chi_angles_atoms.get(three, [])[:4]):
        table[number] = [order.index(name) for name in names]
    return table


_DIHEDRAL_INDICES: dict[str, np.ndarray] = {letter: _residue_chi_indices(letter) for letter in _ATOM_ORDER}


def _residue_token_class(residue: str) -> int:
    r"""Canonical ``TOKENS`` class for a one-letter or CCD residue name (unknown residues map to ``X``)."""
    if residue == "-":
        return TOKEN_INDEX["X"]
    short = _AA_LONG2SHORT.get(residue, residue)
    if len(short) != 1:
        return TOKEN_INDEX["X"]
    character_class = int(encode_sequence(short, MonomerType.PROTEIN)[0])
    return TOKEN_INDEX["X"] if character_class == TOKEN_INDEX["<unk>"] else character_class


def _chi_angles(coords: np.ndarray, seq: str) -> np.ndarray:
    r"""Compute the four chi angles of every residue with the upstream dihedral convention."""
    indices = np.zeros((len(seq), 4, 4), dtype=float)
    for i, aa in enumerate(seq):
        short = _AA_LONG2SHORT.get(aa, aa)
        table = _DIHEDRAL_INDICES.get(short, _DIHEDRAL_INDICES.get("X"))
        if table is not None:
            indices[i] = table
    mask = np.isnan(indices)
    safe = np.where(mask, 0, indices).astype(np.int64)
    n = coords.shape[0]
    z = coords[np.arange(n)[:, None, None], safe, :]
    z[mask] = np.nan
    p = z.reshape(-1, 4, 3)
    b0 = p[:, 0] - p[:, 1]
    b1 = p[:, 1] - p[:, 2]
    b2 = p[:, 2] - p[:, 3]
    n1 = np.cross(b0, b1)
    n2 = np.cross(b1, b2)
    b1_norm = np.linalg.norm(b1, axis=1, keepdims=True)
    m1 = np.cross(n1, b1 / b1_norm)
    x = np.sum(n1 * n2, axis=1)
    y = np.sum(m1 * n2, axis=1)
    deg = np.degrees(np.arctan2(y, x))
    deg[deg < 0] += 360
    return deg.reshape(n, 4)


def _neighbor_graph(
    coords: Tensor,
    cutoff: float,
    max_neighbors: int | None,
    *,
    knn_only: bool = False,
) -> Tensor:
    r"""Distance graph matching the receptor construction with nearest-neighbor fallback."""
    n = coords.shape[0]
    if n == 0:
        return torch.empty((2, 0), dtype=torch.long, device=coords.device)
    if knn_only:
        return knn_graph(coords, k=max_neighbors if max_neighbors else 32)
    distances = torch.linalg.vector_norm(coords[:, None, :] - coords[None, :, :], dim=-1)
    rows: list[int] = []
    cols: list[int] = []
    cap = max_neighbors if max_neighbors else 1000
    for i in range(n):
        dst = torch.nonzero(distances[i] < cutoff, as_tuple=False).reshape(-1).tolist()
        dst = [int(j) for j in dst if int(j) != i]
        if len(dst) > cap:
            order = torch.argsort(distances[i]).tolist()
            dst = [int(j) for j in order if int(j) != i][:cap]
        if not dst:
            order = torch.argsort(distances[i]).tolist()
            dst = [int(j) for j in order if int(j) != i][:1]
            if not dst:
                continue
        rows.extend(dst)
        cols.extend([i] * len(dst))
    return torch.tensor([rows, cols], dtype=torch.long, device=coords.device)


def _build_receptor_tensors(
    all_coords: np.ndarray,
    seq: str,
    *,
    lm_embeddings: np.ndarray,
    neighbor_cutoff: float,
    max_neighbors: int | None,
    knn_only: bool = False,
    dtype: torch.dtype | None = None,
) -> dict[str, Tensor]:
    r"""Build receptor residue tensors from resolved residue-slot coordinates."""
    if len(seq) > 3000:
        fail("model_capacity", RequestRef("receptor", str(len(seq))), maximum=3000)
    if dtype is None:
        dtype = torch.get_default_dtype()
    coords_np = np.asarray(all_coords, dtype=np.float64)
    chi_angles = _chi_angles(coords_np, seq)
    n_rel = coords_np[:, 0, :] - coords_np[:, 1, :]
    c_rel = coords_np[:, 2, :] - coords_np[:, 1, :]
    side_chain_vecs = np.concatenate([chi_angles / 360.0, n_rel, c_rel], axis=1)
    coords = torch.tensor(coords_np[:, 1, :], dtype=dtype)
    if not torch.isfinite(coords).all():
        fail("value_invalid", RequestRef("all_coords", "non-finite"))

    np_dtype = np.float64 if dtype == torch.float64 else np.float32
    tokens = np.asarray([[_residue_token_class(residue)] for residue in seq], dtype=np_dtype).reshape(len(seq), 1)
    embeddings = np.asarray(lm_embeddings, dtype=np_dtype)
    if embeddings.ndim != 2 or embeddings.shape[0] != len(seq):
        fail(
            "value_invalid",
            RequestRef("lm_embeddings", str(tuple(embeddings.shape))),
            expected=(len(seq), embeddings.shape[1] if embeddings.ndim == 2 else "D"),
        )
    return {
        "tokens": torch.from_numpy(tokens).to(dtype=dtype),
        "embeddings": torch.from_numpy(embeddings).to(dtype=dtype),
        "positions": coords,
        "side_chain_vecs": torch.from_numpy(side_chain_vecs).to(dtype=dtype),
        "edge_index": _neighbor_graph(coords, neighbor_cutoff, max_neighbors, knn_only=knn_only),
    }


def _build_receptor_atom_tensors(
    structure: Structure,
    slots: Any,
    slot_coordinates: np.ndarray,
    protein_components: np.ndarray,
    sequence: str,
    component_to_residue: dict[int, int],
    *,
    atom_cutoff: float,
    atom_max_neighbors: int | None,
    knn_only: bool = False,
    dtype: torch.dtype | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    r"""Build all-atom receptor node tensors from represented protein slots."""
    if dtype is None:
        dtype = torch.get_default_dtype()
    system = structure.system
    arrays = system.arrays()
    names = system.text("atom", arrays["atom_symbol"])
    atom_component = pointer_to_index(arrays["component_atom_ptr"])
    atomic_numbers = np.asarray(arrays["atomic_number"], dtype=np.int64)
    bound_slots = np.flatnonzero(slots.atom >= 0)
    slot_atoms = slots.atom[bound_slots]
    protein = np.isin(atom_component[slot_atoms], np.flatnonzero(protein_components))
    selected_slots = bound_slots[protein]
    selected_atoms = slot_atoms[protein]
    positions_np = np.asarray(slot_coordinates[selected_slots], dtype=np.float64)
    features: list[list[int]] = []
    residue_rows: list[int] = []
    for atom in selected_atoms.tolist():
        component = int(atom_component[atom])
        residue = int(component_to_residue[component])
        token_class = _residue_token_class(sequence[residue])
        atom_name = str(names[atom])
        atomic_number = int(atomic_numbers[atom])
        features.append(
            [
                token_class,
                _safe_index(_RECEPTOR_ATOM_VOCABULARIES["atomic_num"], atomic_number),
                _safe_index(_RECEPTOR_ATOM_VOCABULARIES["atom_type_2"], (atom_name + "*")[:2]),
                _safe_index(_RECEPTOR_ATOM_VOCABULARIES["atom_type_3"], atom_name),
            ]
        )
        residue_rows.append(residue)
    if features:
        feature_tensor = torch.tensor(features, dtype=dtype)
    else:
        feature_tensor = torch.zeros((0, 4), dtype=dtype)
    positions = torch.tensor(positions_np, dtype=dtype)
    atom_index = torch.tensor(selected_atoms, dtype=torch.long)
    count = len(features)
    if count:
        atom_receptor = torch.stack(
            [
                torch.arange(count, dtype=torch.long),
                torch.tensor(residue_rows, dtype=torch.long),
            ]
        )
    else:
        atom_receptor = torch.empty((2, 0), dtype=torch.long)
    atom_contact = _neighbor_graph(positions, atom_cutoff, atom_max_neighbors, knn_only=knn_only)
    return feature_tensor, positions, atom_contact, atom_receptor, atom_index


def _get_array(arrays: Any, name: str, default: Any = None) -> Any:
    r"""Read one system array, falling back to ``default`` when the column is absent."""
    try:
        return arrays[name]
    except (KeyError, ValueError):
        return default


def _rdkit_ligand_feature_rows(
    system: Any,
    selected_atoms: np.ndarray,
    full_atoms: np.ndarray,
    *,
    remove_hs: bool,
) -> np.ndarray:
    r"""Build the 16-column ligand atom feature table matching upstream RDKit featurization."""
    from rdkit import Chem

    features = _LIGAND_ATOM_FEATURE_VOCABULARIES
    selected = np.asarray(selected_atoms, dtype=np.int64)
    full = np.asarray(full_atoms, dtype=np.int64)
    mol = to_rdkit(system, full)
    original_atomic = [mol.GetAtomWithIdx(index).GetAtomicNum() for index in range(mol.GetNumAtoms())]
    if remove_hs:
        heavy_globals = [int(full[index]) for index, atomic_number in enumerate(original_atomic) if atomic_number != 1]
        reduced = Chem.RemoveHs(mol)
        if reduced.GetNumAtoms() != len(heavy_globals):
            fail("model_capacity", RequestRef("ligand", "hydrogen removal changed atom order"))
        mol = reduced
        atom_index = {atom: index for index, atom in enumerate(heavy_globals)}
    else:
        atom_index = {int(full[index]): index for index in range(mol.GetNumAtoms())}
    # The system projection stores hydrogen counts explicitly. Restore only counts RDKit can infer.
    implicit = Chem.Mol(mol)
    for atom in implicit.GetAtoms():
        atom.SetNumExplicitHs(0)
        atom.SetNoImplicit(False)
    implicit.UpdatePropertyCache(strict=False)
    ringinfo = mol.GetRingInfo()
    rows: list[list[int]] = []
    for global_atom in selected.tolist():
        index = atom_index.get(int(global_atom))
        if index is None:
            fail("value_invalid", RequestRef("atoms", str(global_atom)), reason="missing ligand atom")
        atom = mol.GetAtomWithIdx(index)
        implicit_h = implicit.GetAtomWithIdx(index).GetNumImplicitHs()
        chiral_tag = str(atom.GetChiralTag())
        if chiral_tag in ("CHI_SQUAREPLANAR", "CHI_TRIGONALBIPYRAMIDAL", "CHI_OCTAHEDRAL"):
            chiral_tag = "CHI_OTHER"
        rows.append(
            [
                _safe_index(features["atomic_num"], atom.GetAtomicNum()),
                features["chirality"].index(chiral_tag),
                _safe_index(features["degree"], atom.GetTotalDegree()),
                _safe_index(features["formal_charge"], atom.GetFormalCharge()),
                _safe_index(features["implicit_valence"], implicit_h if implicit_h == atom.GetTotalNumHs() else 0),
                _safe_index(features["num_hydrogens"], atom.GetTotalNumHs()),
                _safe_index(features["num_radical_electrons"], atom.GetNumRadicalElectrons()),
                _safe_index(features["hybridization"], str(atom.GetHybridization())),
                features["is_aromatic"].index(atom.GetIsAromatic()),
                _safe_index(features["num_rings"], ringinfo.NumAtomRings(index)),
                features["is_in_ring3"].index(ringinfo.IsAtomInRingOfSize(index, 3)),
                features["is_in_ring4"].index(ringinfo.IsAtomInRingOfSize(index, 4)),
                features["is_in_ring5"].index(ringinfo.IsAtomInRingOfSize(index, 5)),
                features["is_in_ring6"].index(ringinfo.IsAtomInRingOfSize(index, 6)),
                features["is_in_ring7"].index(ringinfo.IsAtomInRingOfSize(index, 7)),
                features["is_in_ring8"].index(ringinfo.IsAtomInRingOfSize(index, 8)),
            ]
        )
    return np.asarray(rows, dtype=np.float32)


def _build_ligand_tensors(
    system: Any,
    coords: np.ndarray,
    atoms: np.ndarray,
    *,
    remove_hs: bool = True,
    dtype: torch.dtype | None = None,
) -> dict[str, Tensor]:
    r"""Build DiffDock ligand tensors and canonical atom indices from resolved coordinates."""
    if dtype is None:
        dtype = torch.get_default_dtype()
    s = system.arrays()
    full_atoms = np.asarray(atoms, dtype=np.int64)
    atomic_numbers_all = np.asarray(_get_array(s, "atomic_number"), dtype=np.int64)
    if remove_hs:
        heavy = atomic_numbers_all[full_atoms] != 1
        out_atoms = full_atoms[heavy]
    else:
        out_atoms = full_atoms
    order_to_local = {int(atom): i for i, atom in enumerate(out_atoms.tolist())}
    first, second = np.asarray(_get_array(s, "edge_index"), dtype=np.int64)
    orders = _get_array(s, "bond_order", None)
    bond_aromatic = _get_array(s, "bond_aromatic", None)
    edge_rows: list[tuple[int, int, int]] = []
    for edge_idx, (u, v) in enumerate(zip(first.tolist(), second.tolist())):
        if u not in order_to_local or v not in order_to_local or u == v:
            continue
        iu, iv = order_to_local[u], order_to_local[v]
        is_arom = (
            bool(bond_aromatic[edge_idx]) if bond_aromatic is not None and edge_idx < len(bond_aromatic) else False
        )
        order = int(orders[edge_idx]) if orders is not None and edge_idx < len(orders) else 1
        bond_type = 3 if is_arom else _BOND_TYPE_BY_ORDER.get(order, 0)
        edge_rows.append((iu, iv, bond_type))
    # Upstream stores each undirected bond in both directions (system edges are directed too).
    pair_set: set[tuple[int, int]] = set()
    rows: list[int] = []
    cols: list[int] = []
    types: list[int] = []
    for iu, iv, bond_type in edge_rows:
        if (iu, iv) not in pair_set:
            pair_set.add((iu, iv))
            rows.append(iu)
            cols.append(iv)
            types.append(bond_type)
        if (iv, iu) not in pair_set:
            pair_set.add((iv, iu))
            rows.append(iv)
            cols.append(iu)
            types.append(bond_type)
    ligand_x = _rdkit_ligand_feature_rows(system, out_atoms, full_atoms, remove_hs=remove_hs)
    ligand_pos = torch.tensor(np.asarray(coords, dtype=np.float64)[out_atoms], dtype=dtype)
    bond_edge_index = torch.tensor([rows, cols], dtype=torch.long)
    bond_edge_attr = torch.nn.functional.one_hot(torch.tensor(types, dtype=torch.long), num_classes=4).to(dtype=dtype)
    edge_mask, mask_rotate = torsion_masks(bond_edge_index, num_nodes=len(out_atoms))
    return {
        "features": torch.from_numpy(ligand_x).to(dtype=dtype),
        "positions": ligand_pos,
        "atom_index": torch.tensor(out_atoms, dtype=torch.long),
        "edge_index": bond_edge_index,
        "edge_attr": bond_edge_attr,
        "edge_mask": edge_mask,
        "mask_rotate": mask_rotate,
    }


def _extract_protein_and_ligand(system: Any) -> tuple[np.ndarray, np.ndarray]:
    r"""Return component masks for protein and ligand (non-polymer, non-water) components."""
    s = system.arrays()
    pointers = s["instance_component_ptr"]
    component_instance = np.searchsorted(pointers, np.arange(len(s["component_symbol"])), side="right") - 1
    entity = s["instance_entity"][component_instance]
    component_monomer = np.where(known(s["component_monomer_type_state"]), s["component_monomer_type"], 0)
    entity_type = s["entity_type"][entity]
    entity_known = known(s["entity_type_state"][entity])
    # EntityType: 1 = polymer, 2 = non-polymer, 3 = branched, 4 = macrolide, 5 = water.
    protein_components = (component_monomer == 1) & (~entity_known | (entity_type == 1))
    ligand_components = entity_known & np.isin(entity_type, (2, 3, 4)) & ~protein_components
    return protein_components, ligand_components


def _build_protein_arrays(
    structure: Structure,
    protein_components: np.ndarray,
    atom_coordinates: np.ndarray,
) -> tuple[np.ndarray, str, dict[int, int]]:
    r"""Extract ``(R, 14, 3)`` residue coordinates, one-letter sequence and component-to-residue map."""
    system = structure.system
    s = system.arrays()
    atom_component = pointer_to_index(s["component_atom_ptr"])
    names = system.text("atom", s["atom_symbol"])
    symbol_table = system.symbols()["component"]
    component_symbols = s["component_symbol"]
    all_res_coords: list[np.ndarray] = []
    residues: list[str] = []
    component_to_residue: dict[int, int] = {}
    for comp in np.flatnonzero(protein_components).tolist():
        comp_code = int(component_symbols[comp])
        resname = symbol_table[comp_code] if 0 <= comp_code < len(symbol_table) else "UNK"
        short = _AA_LONG2SHORT.get(resname, "X")
        atom_indices = np.flatnonzero(atom_component == comp)
        slot_coords = np.full((14, 3), np.nan, dtype=np.float64)
        order = _ATOM_ORDER.get(short, _ATOM_ORDER["X"])
        name_to_slot = {name: i for i, name in enumerate(order)}
        for atom in atom_indices.tolist():
            atom_name = str(names[atom])
            if atom_name in name_to_slot:
                slot_coords[name_to_slot[atom_name]] = atom_coordinates[atom]
        component_to_residue[int(comp)] = len(all_res_coords)
        all_res_coords.append(slot_coords)
        residues.append(short)
    if not all_res_coords:
        fail("value_invalid", RequestRef("structure", "no polymer protein residues"))
    return np.stack(all_res_coords, axis=0), "".join(residues), component_to_residue
