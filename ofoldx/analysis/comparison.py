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

r"""Pairwise structure metrics with chain, residue and ligand correspondence."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations
from typing import Any

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch import Tensor

from ..data.molecular import AtomSite, BondKind, EntityType
from ..data.structure import Structure
from ..data.tokenization import token_classes
from ..metrics.correspondence import (
    LigandAtomMapping,
    LigandGraphError,
    LigandStereo,
    LigandTopology,
    allowed_atom_swaps,
    chain_rows,
    chain_signature,
    coordinates_on_axis,
    ligand_atom_mappings,
    ligand_atom_permutations,
    ligand_stereo,
    ligand_stereo_partners,
    ligand_topology,
    mapped_polymer_sites,
    observed_atom_mask,
    placed_atom_mask,
    polymer_atom_indices,
    polymer_atoms,
    polymer_component_pairs,
    select_chain_mappings,
    symmetric_atom_pairs,
)
from ..metrics.correspondence.ligand import ligand_assignment_costs, ligand_component_map, ligand_instances
from ..metrics.correspondence.polymer import lddt_residue_index, polymer_backbone_mask
from ..metrics.interface import dockq, interchain_clash_count
from ..metrics.lddt import interchain_lddt, lddt, residue_lddt
from ..metrics.ligand import (
    lddt_lp,
    lddt_pli,
    ligand_pocket_mask,
    ligand_rmsd,
    prepare_ligand_reference_contacts,
)
from ..metrics.sequence import known_recovery_mask, token_recovery
from ..metrics.stereochemistry import CLASH_OVERLAP, CLASH_RADII
from ..metrics.superposition import aligned_rmsd, gdt_ts, tm_score
from ..provenance import known

_POLYMER_COORDINATE_METRICS = frozenset(
    {
        "lddt",
        "lddt_anchor",
        "lddt_ca",
        "rmsd",
        "rmsd_anchor",
        "rmsd_ca",
        "tm_score",
        "gdt_ts",
        "interchain_lddt",
        "dockq",
        "fnat",
        "irmsd",
        "lrmsd",
        "clash_count",
        "ligand_rmsd",
        "lddt_pli",
        "lddt_lp",
    }
)
_INTERFACE_METRICS = frozenset({"dockq", "fnat", "irmsd", "lrmsd", "clash_count"})
_LIGAND_METRICS = frozenset({"ligand_rmsd", "lddt_pli", "lddt_lp"})
_EVAL_CLASH_RADII = {**CLASH_RADII, 9: 1.47, 17: 1.75, 34: 1.90, 35: 1.85, 53: 1.98}


@dataclass(frozen=True, slots=True)
class LigandEvaluation:
    r"""Scores for one reference ligand. Each pose metric has its own predicted instance assignment."""

    reference: str
    components: tuple[str, ...]
    metrics: dict[str, float]
    predicted: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "reference": self.reference,
            "components": list(self.components),
            "metrics": {key: float(value) if math.isfinite(value) else None for key, value in self.metrics.items()},
            "predicted": self.predicted,
        }


@torch.no_grad()
def compare_structures(
    predicted: Structure,
    reference: Structure,
    metrics: Sequence[str],
    *,
    device: torch.device | str = "cpu",
) -> tuple[dict[str, float], tuple[LigandEvaluation, ...]]:
    r"""Compare a prediction with one reference and retain its per-ligand assignments.

    Return scores keyed by the requested metrics and one record per reference ligand
    when ligand metrics are requested. An unscorable metric has value NaN.
    """
    target_device = torch.device(device)
    requested = set(metrics)
    results: dict[str, float] = dict.fromkeys(metrics, float("nan"))

    ref_atoms, ref_residue, ref_names, ref_nucleic, ref_chains = polymer_atoms(reference)
    ref_system = reference.system
    ref_chain_ids = np.unique(ref_chains)
    ref_chain_names = ref_system.text("instance", ref_system.instance_symbol[ref_chain_ids]).tolist()

    chain_map, comp_pairs = _match_polymer_chains(predicted, reference, ref_chain_names)

    if "sequence_recovery" in requested and comp_pairs:
        pred_rows = np.concatenate([pair[0] for pair in comp_pairs.values()])
        ref_rows = np.concatenate([pair[1] for pair in comp_pairs.values()])
        pred_tokens = torch.as_tensor(token_classes(predicted.system).token[pred_rows], dtype=torch.long)
        ref_tokens = torch.as_tensor(token_classes(ref_system).token[ref_rows], dtype=torch.long)
        eligible = known_recovery_mask(ref_tokens, torch.ones_like(ref_tokens, dtype=torch.bool))
        results["sequence_recovery"] = float(token_recovery(pred_tokens, ref_tokens, eligible).item())

    if not (requested & _POLYMER_COORDINATE_METRICS):
        return results, ()

    resolved_pred: Tensor | None = None
    ref_tensor: Tensor | None = None
    residue_idx: Tensor | None = None
    chain_idx: Tensor | None = None
    anchor_mask: np.ndarray | None = None
    backbone_mask: np.ndarray | None = None

    if len(ref_atoms):
        refs = ref_system.component_refs(ref_residue)
        sites = [
            AtomSite(ref.instance, ref.component, name) for ref, name in zip(refs, ref_names.tolist(), strict=True)
        ]
        elements = ref_system.atomic_number[ref_atoms]
        use_observed_only = bool(observed_atom_mask(reference, ref_atoms).any())
        ref_xyz = coordinates_on_axis(reference, ref_atoms, observed_only=use_observed_only)
        ref_obs = np.isfinite(ref_xyz).all(axis=-1)

        if len(ref_chain_names) > 1:
            chain_map, comp_pairs = _refine_homomer_mapping(
                predicted,
                reference,
                ref_chain_names,
                chain_map,
                comp_pairs,
                sites,
                ref_residue,
                ref_names,
                ref_nucleic,
                elements,
                ref_xyz,
                ref_obs,
                target_device,
            )

        pred_indices = _project_polymer_atom_indices(
            predicted, reference, sites, chain_map, comp_pairs, ref_nucleic, elements, ref_obs
        )
        pred_xyz = coordinates_on_axis(predicted, pred_indices, elements=elements)

        ref_tensor = torch.as_tensor(ref_xyz, dtype=torch.float64, device=target_device)
        pred_tensor = torch.as_tensor(pred_xyz, dtype=torch.float64, device=target_device)
        residue_idx = lddt_residue_index(reference, ref_residue, ref_chains, device=target_device)
        _, compact_chains = np.unique(ref_chains, return_inverse=True)
        chain_idx = torch.as_tensor(compact_chains.reshape(-1), dtype=torch.long, device=target_device)

        symmetry = symmetric_atom_pairs(reference, ref_atoms, ref_residue)
        if len(symmetry):
            allowed = allowed_atom_swaps(predicted, pred_indices[symmetry], ref_residue[symmetry[:, 0]])
            active_swaps = torch.as_tensor(symmetry[allowed], dtype=torch.long, device=target_device)
        else:
            active_swaps = torch.empty((0, 2), dtype=torch.long, device=target_device)

        resolved_pred = pred_tensor
        if "lddt" in requested or active_swaps.numel():
            lddt_score, swapped = residue_lddt(
                pred_tensor.unsqueeze(0),
                ref_tensor,
                residue_idx,
                symmetry_pairs=active_swaps,
                return_correspondence=True,
            )
            resolved_pred = swapped[0]
            if "lddt" in requested:
                results["lddt"] = float(lddt_score[0].item())

        if "rmsd" in requested:
            paired = torch.isfinite(resolved_pred).all(dim=-1) & torch.isfinite(ref_tensor).all(dim=-1)
            if int(paired.sum().item()) >= 3:
                results["rmsd"] = float(aligned_rmsd(resolved_pred, ref_tensor, align_mask=paired).item())

        anchor_mask = np.where(ref_nucleic, ref_names == "C3'", ref_names == "CA")
        backbone_mask = polymer_backbone_mask(ref_names, ref_nucleic)

        if requested & {"lddt_anchor", "rmsd_anchor", "tm_score", "gdt_ts"} and anchor_mask.any():
            anchor_idx = torch.as_tensor(np.flatnonzero(anchor_mask), dtype=torch.long, device=target_device)
            pred_anchor = resolved_pred.index_select(0, anchor_idx)
            ref_anchor = ref_tensor.index_select(0, anchor_idx)
            paired_anchor = torch.isfinite(pred_anchor).all(dim=-1) & torch.isfinite(ref_anchor).all(dim=-1)
            if "lddt_anchor" in requested:
                results["lddt_anchor"] = float(lddt(pred_anchor, ref_anchor).item())
            if "rmsd_anchor" in requested and int(paired_anchor.sum().item()) >= 3:
                results["rmsd_anchor"] = float(aligned_rmsd(pred_anchor, ref_anchor, align_mask=paired_anchor).item())
            if "gdt_ts" in requested:
                results["gdt_ts"] = float(gdt_ts(pred_anchor, ref_anchor).item())
            if "tm_score" in requested:
                is_nucleic = bool(ref_nucleic[anchor_mask].all())
                results["tm_score"] = float(tm_score(pred_anchor, ref_anchor, nucleic_acid=is_nucleic).item())

        ca_mask = (~ref_nucleic) & (ref_names == "CA")
        if requested & {"lddt_ca", "rmsd_ca"} and ca_mask.any():
            ca_idx = torch.as_tensor(np.flatnonzero(ca_mask), dtype=torch.long, device=target_device)
            pred_ca = resolved_pred.index_select(0, ca_idx)
            ref_ca = ref_tensor.index_select(0, ca_idx)
            paired_ca = torch.isfinite(pred_ca).all(dim=-1) & torch.isfinite(ref_ca).all(dim=-1)
            if "lddt_ca" in requested:
                results["lddt_ca"] = float(lddt(pred_ca, ref_ca).item())
            if "rmsd_ca" in requested and int(paired_ca.sum().item()) >= 3:
                results["rmsd_ca"] = float(aligned_rmsd(pred_ca, ref_ca, align_mask=paired_ca).item())

        if "interchain_lddt" in requested and len(ref_chain_ids) >= 2:
            ic_result = interchain_lddt(resolved_pred.unsqueeze(0), ref_tensor, residue_idx, chain_idx)
            results["interchain_lddt"] = float(ic_result.score[0].item())

        if requested & _INTERFACE_METRICS and len(ref_chain_ids) >= 2:
            results.update(
                _score_interfaces(
                    predicted,
                    resolved_pred,
                    ref_tensor,
                    residue_idx,
                    chain_idx,
                    torch.as_tensor(backbone_mask, dtype=torch.bool, device=target_device),
                    len(ref_chain_ids),
                    frozenset(requested & _INTERFACE_METRICS),
                )
            )

    ligand_metrics = [key for key in metrics if key in _LIGAND_METRICS]
    ligands: tuple[LigandEvaluation, ...] = ()
    if ligand_metrics:
        ligands = tuple(
            LigandEvaluation(label, signature, dict.fromkeys(ligand_metrics, float("nan")), {})
            for label, signature in ligand_instances(reference).items()
        )
    if (
        ligands
        and resolved_pred is not None
        and ref_tensor is not None
        and residue_idx is not None
        and anchor_mask is not None
        and backbone_mask is not None
    ):
        _score_ligands(
            predicted,
            reference,
            resolved_pred,
            ref_tensor,
            residue_idx,
            torch.as_tensor(anchor_mask, dtype=torch.bool, device=target_device),
            torch.as_tensor(backbone_mask, dtype=torch.bool, device=target_device),
            active_swaps,
            frozenset(ligand_metrics),
            target_device,
            ligands,
        )
        for key in ligand_metrics:
            values = [ligand.metrics[key] for ligand in ligands if math.isfinite(ligand.metrics[key])]
            if values:
                results[key] = math.fsum(values) / len(values)

    return results, ligands


def _match_polymer_chains(
    predicted: Structure,
    reference: Structure,
    ref_chain_names: Sequence[str],
) -> tuple[dict[str, str], dict[str, tuple[np.ndarray, np.ndarray]]]:
    pred_sys = predicted.system
    pred_entities = pred_sys.instance_entity
    pred_poly = known(pred_sys.entity_type_state[pred_entities]) & (
        pred_sys.entity_type[pred_entities] == EntityType.POLYMER
    )
    pred_chain_names = sorted(pred_sys.text("instance", pred_sys.instance_symbol[pred_poly]).tolist())
    if not ref_chain_names or not pred_chain_names:
        return {}, {}

    ref_sigs = {name: chain_signature(reference, name) for name in ref_chain_names}
    pred_sigs = {name: chain_signature(predicted, name) for name in pred_chain_names}
    weights = np.zeros((len(ref_chain_names), len(pred_chain_names)), dtype=np.int64)
    paired_cache: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
    scale = max(len(ref_chain_names), len(pred_chain_names)) + 2

    for i, r_name in enumerate(ref_chain_names):
        r_rows = chain_rows(reference, r_name)
        r_monomer = reference.system.component_monomer_type[r_rows]
        for j, p_name in enumerate(pred_chain_names):
            p_rows = chain_rows(predicted, p_name)
            exact = ref_sigs[r_name] is not None and pred_sigs[p_name] == ref_sigs[r_name]
            paired = (p_rows, r_rows) if exact and len(p_rows) == len(r_rows) else None
            if paired is None:
                paired = polymer_component_pairs(predicted, p_rows, reference, r_rows)
            if paired is not None:
                paired_cache[r_name, p_name] = paired
                weights[i, j] = scale**3 + scale**2 * int(exact) + scale + int(r_name == p_name)
                continue
            p_monomer = pred_sys.component_monomer_type[p_rows]
            if len(p_rows) == len(r_rows) and np.array_equal(p_monomer, r_monomer):
                paired_cache[r_name, p_name] = (p_rows, r_rows)
                weights[i, j] = scale + int(r_name == p_name)

    r_idx, p_idx = linear_sum_assignment(weights, maximize=True)
    mapping: dict[str, str] = {}
    comp_pairs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for i, j in zip(r_idx.tolist(), p_idx.tolist(), strict=True):
        if weights[i, j] > 0:
            r_name, p_name = ref_chain_names[i], pred_chain_names[j]
            mapping[r_name] = p_name
            comp_pairs[r_name] = paired_cache[r_name, p_name]
    return mapping, comp_pairs


def _refine_homomer_mapping(
    predicted: Structure,
    reference: Structure,
    ref_chain_names: Sequence[str],
    chain_map: dict[str, str],
    comp_pairs: dict[str, tuple[np.ndarray, np.ndarray]],
    sites: list[AtomSite],
    ref_residue: np.ndarray,
    ref_names: np.ndarray,
    ref_nucleic: np.ndarray,
    elements: np.ndarray,
    ref_xyz: np.ndarray,
    ref_obs: np.ndarray,
    device: torch.device,
) -> tuple[dict[str, str], dict[str, tuple[np.ndarray, np.ndarray]]]:
    sigs = [chain_signature(reference, name) for name in ref_chain_names]
    if len(set(sigs)) == len(sigs) or len(chain_map) < 2:
        return chain_map, comp_pairs

    pred_indices = _project_polymer_atom_indices(
        predicted, reference, sites, chain_map, comp_pairs, ref_nucleic, elements, ref_obs
    )
    pred_xyz = coordinates_on_axis(predicted, pred_indices, elements=elements)
    coords = torch.as_tensor(np.stack([ref_xyz, pred_xyz]), dtype=torch.float64, device=device)
    components = reference.system.text("component", reference.system.component_symbol[ref_residue])
    perm = select_chain_mappings(reference, sites, ref_names, components, ref_nucleic, coords)[0]
    if not perm:
        return chain_map, comp_pairs

    new_map: dict[str, str] = {}
    new_pairs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for r_name in ref_chain_names:
        source_ref = perm.get(r_name, r_name)
        if source_ref in chain_map:
            p_name = chain_map[source_ref]
            new_map[r_name] = p_name
            p_rows = chain_rows(predicted, p_name)
            r_rows = chain_rows(reference, r_name)
            paired = polymer_component_pairs(predicted, p_rows, reference, r_rows)
            if paired is None and len(p_rows) == len(r_rows):
                paired = (p_rows, r_rows)
            if paired is not None:
                new_pairs[r_name] = paired
    return new_map, new_pairs


def _project_polymer_atom_indices(
    predicted: Structure,
    reference: Structure,
    sites: Sequence[AtomSite],
    chain_map: dict[str, str],
    comp_pairs: dict[str, tuple[np.ndarray, np.ndarray]],
    ref_nucleic: np.ndarray,
    elements: np.ndarray,
    ref_obs: np.ndarray,
) -> np.ndarray:
    mapping = {site.instance: chain_map.get(site.instance, "") for site in sites}
    mapped = mapped_polymer_sites(predicted, reference, sites, mapping, component_pairs=comp_pairs)
    return polymer_atom_indices(predicted, mapped, ref_nucleic, elements, reference_observed=ref_obs)


def _score_interfaces(
    predicted: Structure,
    resolved_pred: Tensor,
    ref_tensor: Tensor,
    residue_idx: Tensor,
    chain_idx: Tensor,
    backbone_mask: Tensor,
    num_chains: int,
    requested: frozenset[str],
) -> dict[str, float]:
    out: dict[str, float] = {}
    need_dockq = bool(requested & {"dockq", "fnat", "irmsd", "lrmsd"})
    dockq_acc: dict[str, list[float]] = {k: [] for k in ("dockq", "fnat", "irmsd", "lrmsd")}

    if need_dockq:
        chain_lengths = [int(torch.unique(residue_idx[chain_idx == c]).numel()) for c in range(num_chains)]
        for left in range(num_chains):
            for right in range(left + 1, num_chains):
                len_l, len_r = chain_lengths[left], chain_lengths[right]
                if len_l == 0 or len_r == 0:
                    continue
                ligand_c = right if len_l >= len_r else left
                receptor_c = left if ligand_c == right else right
                dq = dockq(
                    resolved_pred,
                    ref_tensor,
                    residue_idx,
                    chain_idx,
                    backbone_mask,
                    receptor_chain=receptor_c,
                    ligand_chain=ligand_c,
                    bidirectional=(len_l == len_r),
                )
                if not math.isfinite(float(dq.fnat.item())):
                    continue
                for key, tensor_val in (
                    ("dockq", dq.dockq),
                    ("fnat", dq.fnat),
                    ("irmsd", dq.irmsd),
                    ("lrmsd", dq.lrmsd),
                ):
                    scalar = float(tensor_val.item())
                    if math.isfinite(scalar):
                        dockq_acc[key].append(scalar)

        for key in ("dockq", "fnat", "irmsd", "lrmsd"):
            if key in requested:
                vals = dockq_acc[key]
                out[key] = math.fsum(vals) / len(vals) if vals else float("nan")

    if "clash_count" in requested:
        out["clash_count"] = float(_count_polymer_interchain_clashes(predicted, resolved_pred.device))

    return out


def _count_polymer_interchain_clashes(predicted: Structure, device: torch.device) -> int:
    pred_atoms, _pred_res, _pred_names, _pred_nuc, pred_chains = polymer_atoms(predicted)
    sys = predicted.system
    placed = placed_atom_mask(predicted, pred_atoms) & np.isfinite(predicted.coordinates[pred_atoms]).all(axis=-1)
    radii = np.array([_EVAL_CLASH_RADII.get(int(z), 0.0) for z in sys.atomic_number[pred_atoms]], dtype=np.float64)
    keep = placed & (radii > 0)
    kept_atoms = pred_atoms[keep]
    chains = pred_chains[keep]
    chain_ids, starts, sizes = np.unique(chains, return_index=True, return_counts=True)
    if len(chain_ids) < 2:
        return 0

    coords = torch.as_tensor(predicted.coordinates[kept_atoms], dtype=torch.float64, device=device)
    radii_t = torch.as_tensor(radii[keep], dtype=torch.float64, device=device)
    chain_index = torch.from_numpy(chains)

    # Atom selection preserves chain order and the system stores each edge low-to-high.
    index = np.full(len(sys.atom_symbol), -1, dtype=np.int64)
    index[kept_atoms] = np.arange(len(kept_atoms))
    covalent = known(sys.bond_kind_state) & (sys.bond_kind == BondKind.COVALENT)
    edges = index[sys.edge_index[:, covalent]]
    a, b = edges[:, (edges >= 0).all(axis=0)]
    cross = chains[a] != chains[b]
    a, b = a[cross], b[cross]

    total = torch.zeros((), dtype=torch.long, device=device)
    groups = zip(chain_ids.tolist(), starts, sizes, strict=True)
    for (left, i, n), (right, j, m) in combinations(groups, 2):
        cutoff = radii_t[i : i + n, None] + radii_t[None, j : j + m] - CLASH_OVERLAP
        bonded = (chains[a] == left) & (chains[b] == right)
        if bonded.any():
            cutoff[a[bonded] - i, b[bonded] - j] = 0
        total += interchain_clash_count(coords, chain_index, receptor_chain=left, ligand_chain=right, cutoff=cutoff)
    return int(total)


def _ligand_mapping(
    predicted: LigandTopology,
    pred_rows: np.ndarray,
    pred_components: tuple[str, ...],
    reference: LigandTopology,
    ref_components: tuple[str, ...],
    ref_stereo: LigandStereo,
    ref_sites: Sequence[tuple[int, str]],
) -> LigandAtomMapping | None:
    r"""Require determined chemistry and equivalent stereo declarations to bridge different component names."""
    renamed = sorted(pred_components) != sorted(ref_components)
    if renamed:
        # The partial mapping path assumes shared component identities. Only a complete,
        # self-contained molecule can establish identity from chemistry alone.
        if len(pred_components) != 1 or len(ref_components) != 1:
            return None
        if any(t.molecule is None or t.attachments for t in (predicted, reference)):
            return None
    component_map = ligand_component_map(pred_components, ref_components)
    for mapping in ligand_atom_mappings(predicted, reference, component_map):
        if not all(site in mapping.atoms for site in ref_sites):
            continue
        if renamed or ref_stereo.absolute or ref_stereo.relative:
            partners = ligand_stereo_partners(predicted, reference, mapping)
            stereo = ligand_stereo(
                predicted.system,
                pred_rows,
                atom_map={b: a for a, b in mapping.atoms.items()},
                partners={b: a for a, b in partners.items()},
            )
            if ref_stereo.conflicts_with(stereo) or (renamed and ref_stereo != stereo):
                continue
        return mapping
    return None


def _score_ligands(
    predicted: Structure,
    reference: Structure,
    resolved_receptor: Tensor,
    ref_receptor: Tensor,
    receptor_residue_idx: Tensor,
    anchor_mask: Tensor,
    backbone_mask: Tensor,
    receptor_swaps: Tensor,
    requested: frozenset[str],
    device: torch.device,
    ref_ligands: tuple[LigandEvaluation, ...],
) -> None:
    _, compact_receptor_res = torch.unique(receptor_residue_idx, return_inverse=True)
    ref_sys, pred_sys = reference.system, predicted.system
    use_obs_only = bool(observed_atom_mask(reference).any())

    pred_topos = []
    for p_label, p_sig in ligand_instances(predicted).items():
        p_rows = chain_rows(predicted, p_label)
        try:
            pred_topos.append((p_label, p_rows, p_sig, ligand_topology(pred_sys, p_rows)))
        except LigandGraphError:
            continue

    rmsd_matrix = np.full((len(ref_ligands), max(len(pred_topos), 1)), np.nan, dtype=np.float64)
    pli_matrix = np.full_like(rmsd_matrix, np.nan)

    for r_idx, ligand in enumerate(ref_ligands):
        r_rows = chain_rows(reference, ligand.reference)
        try:
            r_topo = ligand_topology(ref_sys, r_rows)
        except LigandGraphError:
            continue

        start = int(ref_sys.component_atom_ptr[r_rows[0]])
        stop = int(ref_sys.component_atom_ptr[r_rows[-1] + 1])
        heavy_atoms = np.array(
            [
                atom
                for atom in range(start, stop)
                if known(ref_sys.atomic_number_state[atom]) and ref_sys.atomic_number[atom] > 1
            ],
            dtype=np.int64,
        )
        if not len(heavy_atoms):
            continue
        r_elements = ref_sys.atomic_number[heavy_atoms]
        r_lig_xyz = coordinates_on_axis(reference, heavy_atoms, observed_only=use_obs_only)
        ref_lig_t = torch.as_tensor(r_lig_xyz, dtype=torch.float64, device=device)
        if not bool(torch.isfinite(ref_lig_t).all(dim=-1).any()):
            continue

        pocket = ligand_pocket_mask(ref_receptor, ref_lig_t, compact_receptor_res)
        if "lddt_lp" in requested:
            ligand.metrics["lddt_lp"] = float(
                lddt_lp(
                    resolved_receptor.unsqueeze(0),
                    ref_receptor,
                    compact_receptor_res,
                    pocket_mask=pocket,
                    symmetry_pairs=receptor_swaps if receptor_swaps.numel() else None,
                )[0].item()
            )
        if requested == {"lddt_lp"}:
            continue

        try:
            obs_mask = observed_atom_mask(reference) if use_obs_only else placed_atom_mask(reference)
            perms_np = ligand_atom_permutations(ref_sys, heavy_atoms, observed_atoms=obs_mask)
            perms = torch.as_tensor(perms_np, dtype=torch.long, device=device) if len(perms_np) > 1 else None
        except LigandGraphError:
            perms = None

        atom_owner = np.searchsorted(ref_sys.component_atom_ptr[r_rows + 1], heavy_atoms, side="right")
        r_refs = ref_sys.component_refs(r_rows[atom_owner])
        r_names = ref_sys.text("atom", ref_sys.atom_symbol[heavy_atoms])
        r_sites = [(int(ref.component), str(name)) for ref, name in zip(r_refs, r_names.tolist(), strict=True)]
        pli_contacts = prepare_ligand_reference_contacts(ref_receptor, ref_lig_t)

        stereo = ligand_stereo(ref_sys, r_rows, partners={partner: partner for _, partner in r_topo.attachments})
        for p_col, (p_label, p_rows, p_sig, p_topo) in enumerate(pred_topos):
            mapping = _ligand_mapping(p_topo, p_rows, p_sig, r_topo, ligand.components, stereo, r_sites)
            if mapping is None:
                continue
            p_sites = [AtomSite(p_label, *mapping.atoms[site]) for site in r_sites]
            p_lig_xyz = coordinates_on_axis(predicted, pred_sys.atom_index(p_sites), elements=r_elements)
            pred_lig_t = torch.as_tensor(p_lig_xyz, dtype=torch.float64, device=device)

            if "ligand_rmsd" in requested:
                l_rmsd = ligand_rmsd(
                    resolved_receptor.unsqueeze(0),
                    pred_lig_t.unsqueeze(0),
                    ref_receptor,
                    ref_lig_t,
                    align_mask=anchor_mask & pocket,
                    fallback_align_mask=backbone_mask & pocket,
                    permutations=perms,
                )
                rmsd_matrix[r_idx, p_col] = float(l_rmsd[0].item())

            if "lddt_pli" in requested:
                pli = lddt_pli(
                    resolved_receptor.unsqueeze(0),
                    pred_lig_t.unsqueeze(0),
                    pli_contacts,
                    permutations=perms,
                    receptor_residue_index=compact_receptor_res if receptor_swaps.numel() else None,
                    symmetry_pairs=receptor_swaps if receptor_swaps.numel() else None,
                )
                pli_matrix[r_idx, p_col] = float(pli[0].item())

    for key, matrix in (("ligand_rmsd", rmsd_matrix), ("lddt_pli", pli_matrix)):
        if key in requested and np.isfinite(matrix).any():
            costs = ligand_assignment_costs(matrix, maximize=key == "lddt_pli")
            rows, columns = linear_sum_assignment(costs)
            for row, column in zip(rows, columns, strict=True):
                if column < matrix.shape[1]:
                    ref_ligands[row].metrics[key] = float(matrix[row, column])
                    ref_ligands[row].predicted[key] = pred_topos[column][0]
