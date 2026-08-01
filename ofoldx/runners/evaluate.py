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

r"""Structure and sequence metric evaluation for ``Runner.evaluate`` and ``ofeval``."""

from __future__ import annotations

import glob
import json
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch import Tensor

from ..data.molecular import AtomSite, BondKind, EntityType
from ..data.structure import Structure
from ..data.tokenization import token_classes
from ..io import load_structure, read_input, read_structure
from ..metrics.correspondence import (
    LigandGraphError,
    allowed_atom_swaps,
    chain_rows,
    chain_signature,
    coordinates_on_axis,
    ligand_atom_mappings,
    ligand_atom_permutations,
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
from ..metrics.correspondence.polymer import NUCLEIC_BACKBONE, PROTEIN_BACKBONE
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
from ..metrics.stereochemistry import CLASH_RADII
from ..metrics.superposition import aligned_rmsd, gdt_ts, tm_score
from ..msa import MSA, IndexedMsaLoader, MsaCollection, load_msa_collection, read_msa
from ..pipelines.input import entity_pools, resolve_msa_input
from ..provenance import known
from ..results import DesignAndPackResult, DesignResult, FoldResult, PackResult
from ..templates import Template, load_templates
from .config import DatasetConfig
from .dataset import InferenceCase, _case_name, _case_stem
from .infer import InferenceRecord, InvalidCandidateError, design_ranking_score, ranking_score

LOWER_IS_BETTER_METRICS: frozenset[str] = frozenset(
    {
        "rmsd",
        "rmsd_anchor",
        "rmsd_ca",
        "irmsd",
        "lrmsd",
        "clash_count",
        "ligand_rmsd",
    }
)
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
_GLOB_MAGIC = ("*", "?", "[")
_NATIVE_SUFFIX = ".safetensors"
_MMCIF_SUFFIXES = (".cif", ".cif.gz", ".mmcif", ".mmcif.gz")
_PDB_SUFFIXES = (".pdb", ".pdb.gz")
_STRUCTURE_SUFFIXES = (_NATIVE_SUFFIX, *_MMCIF_SUFFIXES, *_PDB_SUFFIXES)
_EVAL_RECORD_KEYS = frozenset({"name", "structure", "target", "reference", "msa", "templates"})


@dataclass(frozen=True, slots=True)
class EvaluationCaseSpec:
    r"""Lazy evaluation case descriptor resolving both input evidence and ground-truth reference."""

    index: int
    name: str
    structure_path: str
    reference_path: str
    msa: str | dict[str, str] | None = None
    templates: str | None = None


@dataclass(frozen=True, slots=True)
class CandidateEvaluation:
    r"""Metric values computed for one predicted candidate of a case."""

    seed: str
    sample: str
    ranking_score: float | None
    metrics: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "seed": self.seed,
            "sample": self.sample,
            "metrics": {key: _json_metric(value) for key, value in self.metrics.items()},
        }
        if self.ranking_score is not None and math.isfinite(self.ranking_score):
            payload["ranking_score"] = self.ranking_score
        return payload


@dataclass(frozen=True, slots=True)
class CaseEvaluation:
    r"""Aggregated ``top1``, ``best``, and per-candidate metric values for one case."""

    index: int
    case_id: str
    reference_path: str
    top1: dict[str, float | None]
    best: dict[str, float | None]
    candidates: tuple[CandidateEvaluation, ...] = ()
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "case_id": self.case_id,
            "reference_path": self.reference_path,
            "top1": self.top1,
            "best": self.best,
            "candidates": [candidate.to_dict() for candidate in self.candidates],
        }
        if self.error is not None:
            payload["error"] = self.error
        return payload


def resolve_evaluation_specs(source: str | os.PathLike[str]) -> list[EvaluationCaseSpec]:
    r"""Resolve an evaluation split source (file, directory, glob, JSON array, or JSONL manifest)."""
    text = os.fspath(source)
    if any(character in text for character in _GLOB_MAGIC):
        matches = sorted(glob.glob(os.path.expanduser(text), recursive=True))
        return _specs_from_paths(_select_structure_files([p for p in matches if os.path.isfile(p)]))

    path = Path(text).expanduser()
    if path.is_dir():
        files = _select_structure_files([str(entry) for entry in sorted(path.rglob("*")) if entry.is_file()])
        return _specs_from_paths(files)
    if not path.exists():
        raise FileNotFoundError(f"evaluation source does not exist: {path}")
    if str(path).lower().endswith(_STRUCTURE_SUFFIXES):
        return _specs_from_paths([str(path)])
    return _read_eval_manifest(path)


def load_evaluation_case(
    spec: EvaluationCaseSpec,
    *,
    assembly: str | None = None,
    msa_loader: IndexedMsaLoader | None = None,
    include_msa: bool = True,
    load_input: bool = True,
) -> tuple[InferenceCase | None, Structure]:
    r"""Load the reference ``Structure`` and optional ``InferenceCase`` for one evaluation case."""
    reference = _load_structure_any(spec.reference_path, assembly=assembly)
    if not load_input:
        return None, reference

    input_structure = (
        reference
        if Path(spec.structure_path).resolve() == Path(spec.reference_path).resolve()
        else _load_structure_any(spec.structure_path, assembly=assembly)
    )
    msa: Mapping[str, MSA] | MsaCollection | None = None
    if include_msa:
        if spec.msa is not None:
            if isinstance(spec.msa, Mapping):
                msa = entity_pools(
                    read_msa(spec.msa["path"], entity_id=spec.msa["entity_id"]),
                    input_structure.system,
                )
            elif str(spec.msa).lower().endswith(_NATIVE_SUFFIX):
                msa = load_msa_collection(spec.msa)
            else:
                from ..data.molecular import MonomerType

                msa = resolve_msa_input(
                    spec.msa,
                    input_structure.system,
                    monomer_types=(MonomerType.PROTEIN, MonomerType.RNA, MonomerType.DNA),
                )
        elif msa_loader is not None:
            msa = msa_loader(input_structure)
    templates: tuple[Template, ...] | None = load_templates(spec.templates) if spec.templates is not None else None
    case = InferenceCase(
        index=spec.index,
        name=spec.name,
        structure_path=spec.structure_path,
        structure=input_structure,
        msa=msa,
        templates=templates,
    )
    return case, reference


def build_msa_loader(split_config: DatasetConfig) -> IndexedMsaLoader | None:
    r"""Build an optional ``IndexedMsaLoader`` from a split's ``DatasetConfig``."""
    if (split_config.msa_index is None) != (split_config.msa_root is None):
        raise ValueError("msa_index and msa_root must be configured together")
    if split_config.msa_index is None:
        return None
    return IndexedMsaLoader(split_config.msa_index, cast(str, split_config.msa_root))


def extract_record_candidates(
    record: InferenceRecord,
) -> list[tuple[str, str, float | None, Structure]]:
    r"""Extract ``(seed, sample, ranking_score, Structure)`` tuples from an ``InferenceRecord``."""
    extracted: list[tuple[str, str, float | None, Structure]] = []
    for seed, result in record.results.items():
        seed_label = "default" if seed is None else str(seed)
        if isinstance(result, FoldResult):
            for sample_idx, pred in enumerate(result.predictions):
                try:
                    score: float | None = ranking_score(pred)
                except InvalidCandidateError:
                    score = None
                extracted.append((seed_label, str(sample_idx), score, pred.structure))
        elif isinstance(result, PackResult):
            for sample_idx, packed in enumerate(result.predictions):
                extracted.append((seed_label, str(sample_idx), None, packed.structure))
        elif isinstance(result, DesignAndPackResult):
            sample_idx = 0
            for candidate, pack_result in zip(result.candidates, result.packs, strict=True):
                cand_score = design_ranking_score(candidate.scores)
                for packed in pack_result.predictions:
                    extracted.append((seed_label, str(sample_idx), cand_score, packed.structure))
                    sample_idx += 1
        elif isinstance(result, DesignResult):
            for sample_idx, candidate in enumerate(result.candidates):
                extracted.append(
                    (seed_label, str(sample_idx), design_ranking_score(candidate.scores), candidate.target)
                )
        else:
            raise ValueError(
                f"eval.metrics requires a fold, design, or pack Pipeline result, got {type(result).__name__}"
            )
    return extracted


def index_saved_predictions(
    predictions_source: str | os.PathLike[str],
    specs: Sequence[EvaluationCaseSpec],
) -> dict[str, list[tuple[str, str, float | None, Path]]]:
    r"""Index offline predicted structure files by ``case_id`` from ``predictions.jsonl`` or a directory."""
    source = Path(predictions_source).expanduser().resolve(strict=True)
    by_case: dict[str, list[tuple[str, str, float | None, Path]]] = {}

    manifest_path: Path | None = None
    base_dir = source
    if source.is_dir() and (source / "predictions.jsonl").is_file():
        manifest_path = source / "predictions.jsonl"
    elif source.is_file() and source.name.lower().endswith(".jsonl"):
        manifest_path = source
        base_dir = source.parent

    if manifest_path is not None:
        for raw_line in manifest_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            row = json.loads(line)
            case_id = str(row["case_id"])
            pred_path = (base_dir / str(row["prediction_path"])).resolve(strict=True)
            raw_score = row.get("ranking_score")
            score = float(raw_score) if isinstance(raw_score, (int, float)) and math.isfinite(raw_score) else None
            by_case.setdefault(case_id, []).append(
                (str(row.get("seed", "default")), str(row.get("sample", "0")), score, pred_path)
            )
        return by_case

    if source.is_file() and str(source).lower().endswith(_STRUCTURE_SUFFIXES):
        if len(specs) != 1:
            raise ValueError(f"Single prediction file {source} can only score a 1-case split, got {len(specs)} cases")
        return {specs[0].name: [("default", "0", None, source)]}

    if source.is_dir():
        files = _select_structure_files([str(entry) for entry in sorted(source.rglob("*")) if entry.is_file()])
        by_stem: dict[str, list[Path]] = {}
        for item in files:
            by_stem.setdefault(_case_stem(item), []).append(Path(item).resolve(strict=True))
        for spec in specs:
            matched = by_stem.get(spec.name) or by_stem.get(_case_stem(spec.reference_path)) or []
            if matched:
                by_case[spec.name] = [("default", str(idx), None, path) for idx, path in enumerate(matched)]
        return by_case

    raise ValueError(f"Unsupported eval.predictions source: {source}")


def evaluate_case_candidates(
    *,
    case_index: int,
    case_id: str,
    reference_path: str,
    reference: Structure,
    candidates: Sequence[tuple[str, str, float | None, Structure]],
    metrics: Sequence[str],
    device: torch.device,
) -> CaseEvaluation:
    r"""Score all candidate structures for one case and select ``top1`` and ``best`` values."""
    if not candidates:
        empty = dict.fromkeys(metrics, None)
        return CaseEvaluation(
            index=case_index,
            case_id=case_id,
            reference_path=reference_path,
            top1=empty,
            best=dict(empty),
            candidates=(),
            error="No candidate predictions available",
        )

    ordered = sorted(
        enumerate(candidates),
        key=lambda item: (
            -(item[1][2] if item[1][2] is not None and math.isfinite(item[1][2]) else -math.inf),
            item[0],
        ),
    )
    scored_candidates: list[CandidateEvaluation] = []
    for _order_idx, (seed, sample, rank_score, predicted) in ordered:
        values = score_structure_pair(predicted, reference, metrics, device=device)
        scored_candidates.append(
            CandidateEvaluation(
                seed=seed,
                sample=sample,
                ranking_score=rank_score,
                metrics=values,
            )
        )

    top1 = {metric: _json_metric(scored_candidates[0].metrics[metric]) for metric in metrics}
    best: dict[str, float | None] = {}
    for metric in metrics:
        finite_vals = [cand.metrics[metric] for cand in scored_candidates if math.isfinite(cand.metrics[metric])]
        if not finite_vals:
            best[metric] = None
        elif metric in LOWER_IS_BETTER_METRICS:
            best[metric] = min(finite_vals)
        else:
            best[metric] = max(finite_vals)

    return CaseEvaluation(
        index=case_index,
        case_id=case_id,
        reference_path=reference_path,
        top1=top1,
        best=best,
        candidates=tuple(scored_candidates),
    )


def summarize_case_evaluations(
    cases: Sequence[CaseEvaluation],
    metrics: Sequence[str],
) -> tuple[dict[str, float], dict[str, Any]]:
    r"""Aggregate per-case ``CaseEvaluation`` items into flat scalar means and a structured report."""
    ordered = sorted(cases, key=lambda item: item.index)
    multi_candidate = any(len(case.candidates) > 1 for case in ordered)

    flat: dict[str, float] = {}
    top1_summary: dict[str, dict[str, float | int | None]] = {}
    best_summary: dict[str, dict[str, float | int | None]] = {}

    for metric in metrics:
        top1_vals = [
            float(val) for case in ordered if (val := case.top1.get(metric)) is not None and math.isfinite(val)
        ]
        best_vals = [
            float(val) for case in ordered if (val := case.best.get(metric)) is not None and math.isfinite(val)
        ]
        top1_mean = math.fsum(top1_vals) / len(top1_vals) if top1_vals else float("nan")
        best_mean = math.fsum(best_vals) / len(best_vals) if best_vals else float("nan")
        if math.isfinite(top1_mean):
            flat[metric] = top1_mean
        else:
            flat[metric] = float("nan")
        if multi_candidate:
            flat[f"best_{metric}"] = best_mean if math.isfinite(best_mean) else float("nan")

        top1_summary[metric] = {
            "mean": top1_mean if top1_vals else None,
            "n_scored": len(top1_vals),
            "n_cases": len(ordered),
        }
        best_summary[metric] = {
            "mean": best_mean if best_vals else None,
            "n_scored": len(best_vals),
            "n_cases": len(ordered),
        }

    report: dict[str, Any] = {
        "n_cases": len(ordered),
        "metrics": list(metrics),
        "summary": {
            "top1": top1_summary,
            "best": best_summary,
        },
        "cases": [case.to_dict() for case in ordered],
    }
    return flat, report


@torch.no_grad()
def score_structure_pair(
    predicted: Structure,
    reference: Structure,
    metrics: Sequence[str],
    *,
    device: torch.device | str = "cpu",
) -> dict[str, float]:
    r"""Compute requested ``ofoldx.metrics`` comparing ``predicted`` against ``reference``."""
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
        return results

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
                ref_atoms,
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
        residue_idx = _unique_residue_index(reference, ref_residue, ref_chains, target_device)
        _, compact_chains = np.unique(ref_chains, return_inverse=True)
        chain_idx = torch.as_tensor(compact_chains.reshape(-1), dtype=torch.long, device=target_device)

        symmetry = symmetric_atom_pairs(reference, ref_atoms, ref_residue)
        if len(symmetry):
            allowed = allowed_atom_swaps(predicted, pred_indices[symmetry], ref_residue[symmetry[:, 0]])
            active_swaps = torch.as_tensor(symmetry[allowed], dtype=torch.long, device=target_device)
        else:
            active_swaps = torch.empty((0, 2), dtype=torch.long, device=target_device)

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
        backbone_mask = np.where(
            ref_nucleic,
            np.isin(ref_names, NUCLEIC_BACKBONE),
            np.isin(ref_names, PROTEIN_BACKBONE),
        )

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

    if (
        requested & _LIGAND_METRICS
        and resolved_pred is not None
        and ref_tensor is not None
        and residue_idx is not None
        and anchor_mask is not None
        and backbone_mask is not None
    ):
        results.update(
            _score_ligands(
                predicted,
                reference,
                resolved_pred,
                ref_tensor,
                residue_idx,
                torch.as_tensor(anchor_mask, dtype=torch.bool, device=target_device),
                torch.as_tensor(backbone_mask, dtype=torch.bool, device=target_device),
                active_swaps,
                frozenset(requested & _LIGAND_METRICS),
                target_device,
            )
        )

    return results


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
    ref_atoms: np.ndarray,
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
    mapped = mapped_polymer_sites(predicted, reference, sites, chain_map)
    # Fallback to matched ordinal table for redesigned sequences where polymer_component_pairs returns None.
    pred_sys, ref_sys = predicted.system, reference.system
    ordinal_maps: dict[str, dict[int, int]] = {}
    for r_name, (p_rows, r_rows) in comp_pairs.items():
        p_name = chain_map[r_name]
        p_start = int(pred_sys.instance_component_ptr[pred_sys.instance_index([p_name])[0]])
        r_start = int(ref_sys.instance_component_ptr[ref_sys.instance_index([r_name])[0]])
        ordinal_maps[r_name] = {
            int(r_row - r_start): int(p_row - p_start) for p_row, r_row in zip(p_rows, r_rows, strict=True)
        }

    resolved_sites: list[AtomSite] = []
    for orig, candidate_site in zip(sites, mapped, strict=True):
        if orig.instance not in chain_map:
            resolved_sites.append(AtomSite("", -1, orig.atom))
        elif candidate_site.component >= 0 and orig.instance in ordinal_maps:
            ordinal = ordinal_maps[orig.instance].get(orig.component, -1)
            resolved_sites.append(AtomSite(chain_map[orig.instance], ordinal, orig.atom))
        else:
            resolved_sites.append(candidate_site)
    return polymer_atom_indices(predicted, resolved_sites, ref_nucleic, elements, reference_observed=ref_obs)


def _unique_residue_index(
    reference: Structure, residue: np.ndarray, chains: np.ndarray, device: torch.device
) -> Tensor:
    system = reference.system
    pointer = system.instance_component_ptr
    order = np.argsort(system.text("instance", system.instance_symbol), kind="stable")
    sizes = np.diff(pointer)[order]
    starts = np.empty_like(sizes)
    starts[order] = sizes.cumsum() - sizes
    return torch.as_tensor(starts[chains] + (residue - pointer[chains]), dtype=torch.long, device=device)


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
    unique_chains, compact_chains = np.unique(pred_chains, return_inverse=True)
    if len(unique_chains) < 2:
        return 0
    sys = predicted.system
    placed = placed_atom_mask(predicted, pred_atoms) & np.isfinite(predicted.coordinates[pred_atoms]).all(axis=-1)
    radii = np.array([_EVAL_CLASH_RADII.get(int(z), 0.0) for z in sys.atomic_number[pred_atoms]], dtype=np.float64)
    keep = placed & (radii > 0)
    if not keep.any():
        return 0

    kept_atoms = pred_atoms[keep]
    kept_chains = torch.as_tensor(compact_chains.reshape(-1)[keep], dtype=torch.long, device=device)
    coords = torch.as_tensor(predicted.coordinates[kept_atoms], dtype=torch.float64, device=device)
    radii_t = torch.as_tensor(radii[keep], dtype=torch.float64, device=device)

    known_kind = known(sys.bond_kind_state)
    covalent = sys.edge_index[:, known_kind & (sys.bond_kind == BondKind.COVALENT)]
    bonded_pairs = {(int(a), int(b)) for a, b in covalent.T.tolist()} | {
        (int(b), int(a)) for a, b in covalent.T.tolist()
    }

    total_clashes = 0
    for c1 in range(len(unique_chains)):
        idx1 = np.flatnonzero(compact_chains.reshape(-1)[keep] == c1)
        if not len(idx1):
            continue
        for c2 in range(c1 + 1, len(unique_chains)):
            idx2 = np.flatnonzero(compact_chains.reshape(-1)[keep] == c2)
            if not len(idx2):
                continue
            cutoff = radii_t[idx1, None] + radii_t[None, idx2] - 1.5
            pair_mask = torch.ones((len(idx1), len(idx2)), dtype=torch.bool, device=device)
            for local_i, atom_i in enumerate(kept_atoms[idx1].tolist()):
                for local_j, atom_j in enumerate(kept_atoms[idx2].tolist()):
                    if (atom_i, atom_j) in bonded_pairs:
                        pair_mask[local_i, local_j] = False
            clashes = interchain_clash_count(
                coords,
                kept_chains,
                receptor_chain=c1,
                ligand_chain=c2,
                cutoff=cutoff,
                pair_mask=pair_mask,
            )
            total_clashes += int(clashes.item())
    return total_clashes


def _ligand_instance_names(structure: Structure) -> list[str]:
    sys = structure.system
    ent = sys.instance_entity
    lig_types = (EntityType.NONPOLYMER, EntityType.BRANCHED, EntityType.MACROLIDE)
    mask = known(sys.entity_type_state[ent]) & np.isin(sys.entity_type[ent], lig_types)
    return sys.text("instance", sys.instance_symbol[mask]).tolist()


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
) -> dict[str, float]:
    ref_ligands = _ligand_instance_names(reference)
    pred_ligands = _ligand_instance_names(predicted)
    if not ref_ligands:
        return {}

    _, compact_receptor_res = torch.unique(receptor_residue_idx, return_inverse=True)
    ref_sys, pred_sys = reference.system, predicted.system
    use_obs_only = bool(observed_atom_mask(reference).any())

    pred_topos = []
    for p_label in pred_ligands:
        p_rows = chain_rows(predicted, p_label)
        p_sig = tuple(pred_sys.text("component", pred_sys.component_symbol[p_rows]).tolist())
        try:
            pred_topos.append((p_label, p_rows, p_sig, ligand_topology(pred_sys, p_rows)))
        except LigandGraphError:
            continue

    rmsd_matrix = np.full((len(ref_ligands), max(len(pred_topos), 1)), np.nan, dtype=np.float64)
    pli_matrix = np.full_like(rmsd_matrix, np.nan)
    lp_per_ref: list[float] = []

    for r_idx, r_label in enumerate(ref_ligands):
        r_rows = chain_rows(reference, r_label)
        r_sig = tuple(ref_sys.text("component", ref_sys.component_symbol[r_rows]).tolist())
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
            lp_val = float(
                lddt_lp(
                    resolved_receptor.unsqueeze(0),
                    ref_receptor,
                    compact_receptor_res,
                    pocket_mask=pocket,
                    symmetry_pairs=receptor_swaps if receptor_swaps.numel() else None,
                )[0].item()
            )
            if math.isfinite(lp_val):
                lp_per_ref.append(lp_val)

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

        for p_col, (p_label, _p_rows, p_sig, p_topo) in enumerate(pred_topos):
            if sorted(p_sig) != sorted(r_sig):
                continue
            comp_map = _component_order_map(r_sig, p_sig)
            mapping = next(
                (m for m in ligand_atom_mappings(p_topo, r_topo, comp_map) if all(s in m.atoms for s in r_sites)),
                None,
            )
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

    out: dict[str, float] = {}
    if "lddt_lp" in requested:
        out["lddt_lp"] = math.fsum(lp_per_ref) / len(lp_per_ref) if lp_per_ref else float("nan")
    if "ligand_rmsd" in requested:
        assigned_rmsd = _assign_1to1(rmsd_matrix, maximize=False)
        out["ligand_rmsd"] = math.fsum(assigned_rmsd) / len(assigned_rmsd) if assigned_rmsd else float("nan")
    if "lddt_pli" in requested:
        assigned_pli = _assign_1to1(pli_matrix, maximize=True)
        out["lddt_pli"] = math.fsum(assigned_pli) / len(assigned_pli) if assigned_pli else float("nan")
    return out


def _assign_1to1(matrix: np.ndarray, *, maximize: bool) -> list[float]:
    if not np.isfinite(matrix).any():
        return []
    finite = np.isfinite(matrix)
    rows, cols = linear_sum_assignment(finite, maximize=True)
    unmatched = len(matrix) - int(np.count_nonzero(finite[rows, cols]))
    costs = np.where(finite, -matrix if maximize else matrix, np.inf)
    padded = np.pad(costs, ((0, 0), (0, unmatched)), constant_values=0.0)
    r_idx, c_idx = linear_sum_assignment(padded)
    return [
        float(matrix[r, c])
        for r, c in zip(r_idx.tolist(), c_idx.tolist(), strict=True)
        if c < matrix.shape[1] and np.isfinite(matrix[r, c])
    ]


def _component_order_map(reference: tuple[str, ...], model: tuple[str, ...]) -> list[int]:
    left = sorted(range(len(reference)), key=reference.__getitem__)
    right = sorted(range(len(model)), key=model.__getitem__)
    mapping = [0] * len(reference)
    for i, j in zip(left, right, strict=True):
        mapping[i] = j
    return mapping


def _load_structure_any(path: str | Path, *, assembly: str | None = None) -> Structure:
    text = os.fspath(path)
    if text.lower().endswith(_NATIVE_SUFFIX):
        return load_structure(text)
    if assembly is not None:
        return read_structure(text, assembly=assembly)[0]
    return read_input(text)


def _select_structure_files(paths: Sequence[str]) -> list[str]:
    native = [path for path in paths if path.lower().endswith(_NATIVE_SUFFIX)]
    if native:
        return native
    return [path for path in paths if path.lower().endswith((*_MMCIF_SUFFIXES, *_PDB_SUFFIXES))]


def _specs_from_paths(paths: Sequence[str]) -> list[EvaluationCaseSpec]:
    names: set[str] = set()
    specs: list[EvaluationCaseSpec] = []
    for index, structure_path in enumerate(paths):
        name = _case_name(structure_path, index, names)
        names.add(name)
        specs.append(
            EvaluationCaseSpec(
                index=index,
                name=name,
                structure_path=structure_path,
                reference_path=structure_path,
            )
        )
    return specs


def _read_eval_manifest(path: Path) -> list[EvaluationCaseSpec]:
    content = path.read_text(encoding="utf-8").strip()
    if not content:
        return []
    if content.startswith("["):
        rows = json.loads(content)
        if not isinstance(rows, list) or not rows:
            raise ValueError("Evaluation JSON manifest must be a nonempty JSON array of cases")
        return _normalize_eval_rows(rows, parent=path.parent)

    raw_rows: list[Any] = []
    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("{"):
            raw_rows.append(json.loads(line))
        else:
            raw_rows.append({"structure": line})
    return _normalize_eval_rows(raw_rows, parent=path.parent)


def _normalize_eval_rows(rows: Sequence[Any], *, parent: Path) -> list[EvaluationCaseSpec]:
    specs: list[EvaluationCaseSpec] = []
    names: set[str] = set()
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError("Every evaluation manifest entry must be a JSON object")
        unknown = sorted(set(row) - _EVAL_RECORD_KEYS)
        if unknown:
            raise ValueError(
                f"unknown evaluation record key(s) {', '.join(unknown)}; "
                f"an evaluation record accepts {', '.join(sorted(_EVAL_RECORD_KEYS))}"
            )
        raw_structure = row.get("structure")
        if not isinstance(raw_structure, str) or not raw_structure:
            raise ValueError("Every evaluation case requires a nonempty structure path")
        structure_path = str(_resolve_rel(raw_structure, parent))

        reference_path = structure_path
        if "target" in row and "reference" in row:
            raise ValueError("Evaluation manifest record cannot specify both `target` and `reference`")
        raw_target = row.get("target") if "target" in row else row.get("reference")
        if isinstance(raw_target, Mapping):
            target_file = raw_target.get("path")
            if not isinstance(target_file, str) or not target_file:
                raise ValueError("Evaluation record `target` mapping requires a nonempty `path`")
            reference_path = str(_resolve_rel(target_file, parent))
        elif isinstance(raw_target, str) and raw_target:
            reference_path = str(_resolve_rel(raw_target, parent))
        elif raw_target is not None:
            raise ValueError("Evaluation record `target`/`reference` must be a path string or `{path: ...}` object")

        if "name" in row:
            name = row["name"]
            if not isinstance(name, str) or not name or name in names:
                raise ValueError("Every evaluation case must have a unique nonempty name")
        else:
            name = _case_name(structure_path, index, names)
        names.add(name)

        msa_val: str | dict[str, str] | None = None
        if "msa" in row:
            msa = row["msa"]
            if isinstance(msa, str) and msa:
                msa_val = str(_resolve_rel(msa, parent))
            elif isinstance(msa, dict) and isinstance(msa.get("path"), str) and isinstance(msa.get("entity_id"), str):
                msa_val = {
                    "path": str(_resolve_rel(msa["path"], parent)),
                    "entity_id": msa["entity_id"],
                }
            else:
                raise ValueError(f"Case {name!r} requires a path or {{path, entity_id}} object for msa")

        templates_val: str | None = None
        if "templates" in row:
            templates = row["templates"]
            if not isinstance(templates, str) or not templates:
                raise ValueError(f"Case {name!r} requires a path for templates")
            templates_val = str(_resolve_rel(templates, parent))

        specs.append(
            EvaluationCaseSpec(
                index=index,
                name=name,
                structure_path=structure_path,
                reference_path=reference_path,
                msa=msa_val,
                templates=templates_val,
            )
        )
    return specs


def _resolve_rel(value: str, parent: Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else parent / path


def _json_metric(value: float) -> float | None:
    return float(value) if math.isfinite(value) else None
