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

r"""
Native Protenix inference for the FoldBench workflow.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from functools import partial
from math import isfinite
from pathlib import Path

import torch

from ..api.tasks import pipeline, read_input
from ..data.structure import Structure, StructureArrays
from ..io import write_structure
from ..models.protenix import ProtenixConstraintPipeline, ProtenixPipeline, ProtenixStructureConditionPipeline
from ..modules.backend import Backend
from ..msa import MsaCollection, load_msa_collection
from ..provenance import Basis, Resolution, state
from ..results import FoldPrediction
from ..templates import Template, load_templates

_DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
type _ProtenixPredictor = ProtenixPipeline | ProtenixStructureConditionPipeline | ProtenixConstraintPipeline


@dataclass(frozen=True, slots=True)
class PreparedCase:
    r"""Canonical structure and evidence shared by every seed of a case."""

    structure: Structure
    msa: MsaCollection | None
    templates: tuple[Template, ...] | None


def load_predictor(
    model: str, *, revision: str | None, device: str, dtype: str, backend: Backend | None = None
) -> _ProtenixPredictor:
    r"""Load the registered folding pipeline for an OFoldX Protenix repository."""
    precision = _DTYPES.get(dtype)
    if precision is None:
        raise ValueError(f"Unsupported FoldBench dtype: {dtype!r}")
    predictor = pipeline("fold", model=model, revision=revision, device=device, dtype=precision, backend=backend)
    if not isinstance(predictor, (ProtenixPipeline, ProtenixStructureConditionPipeline, ProtenixConstraintPipeline)):
        raise ValueError(f"Expected an OFoldX Protenix folding pipeline, got {type(predictor).__name__}")
    return predictor


def prepare_case(
    predictor: _ProtenixPredictor, *, structure: Path, msa: Path | None, templates: Path | None
) -> PreparedCase:
    r"""Load a case's structure, OFoldX MSA collection, and template artifact."""
    if templates is not None and (
        not isinstance(predictor, ProtenixPipeline) or predictor.model.config.template is None
    ):
        raise ValueError("Template evidence requires a template-capable Protenix pipeline")
    return PreparedCase(
        structure=read_input(structure),
        msa=load_msa_collection(msa) if msa is not None else None,
        templates=load_templates(templates) if templates is not None else None,
    )


def predict(
    predictor: _ProtenixPredictor,
    case: PreparedCase,
    *,
    samples: int,
    recycles: int,
    diffusion_steps: int,
    seed: int,
) -> tuple[FoldPrediction, ...]:
    r"""Run one seed and return its samples in generation order."""
    fold = (
        partial(predictor.fold, templates=case.templates)
        if isinstance(predictor, ProtenixPipeline) and case.templates is not None
        else predictor.fold
    )
    with torch.inference_mode():
        result = fold(
            case.structure,
            msa=case.msa,
            num_samples=samples,
            num_recycles=recycles,
            num_sampling_steps=diffusion_steps,
            seed=seed,
        )
    return result.predictions


def _ranking_score(prediction: FoldPrediction) -> float:
    score = prediction.scores.get("ranking_score")
    value = score.value if score is not None else float("nan")
    if not isfinite(value) and len(prediction.structure.system.instance_symbol) == 1:
        # ipTM is undefined for a monomer. Rank with the other terms of the Protenix formula.
        ptm = prediction.scores.get("ptm")
        clash = prediction.scores.get("has_clash")
        if ptm is not None and clash is not None and isfinite(ptm.value) and isfinite(clash.value):
            value = 0.2 * ptm.value - 100.0 * clash.value
    if not isfinite(value):
        raise ValueError("Prediction must contain a finite ranking_score")
    return float(value)


def _scoring_structure(structure: Structure) -> Structure:
    """Supply missing author IDs for the mmCIF readers used by FoldBench."""
    if (structure.instance_author_chain >= 0).all() and (structure.component_author_text >= 0).all():
        return structure

    system = structure.system
    arrays = structure.build()
    columns = arrays.columns
    symbols = dict(arrays.symbols)
    derived = state(Resolution.KNOWN, Basis.DERIVED)
    chains = {name: index for index, name in enumerate(symbols["chain"])}
    numbers = {name: index for index, name in enumerate(symbols["author_number"])}
    chain_ids = columns["instance_author_chain"]
    component_ids = columns["component_author_text"]
    labels = system.text("instance", system.instance_symbol)
    for index, label in enumerate(labels.tolist()):
        if chain_ids[index] < 0:
            chain_ids[index] = chains.setdefault(label, len(chains))
            columns["instance_author_chain_state"][index] = derived

    spans = list(zip(system.instance_component_ptr[:-1].tolist(), system.instance_component_ptr[1:].tolist()))
    occupied: dict[int, set[int]] = defaultdict(set)
    for chain, (start, end) in zip(chain_ids.tolist(), spans, strict=True):
        occupied[chain].update(
            int(columns["component_author_number"][index]) for index in range(start, end) if component_ids[index] >= 0
        )

    for chain, (start, end) in zip(chain_ids.tolist(), spans, strict=True):
        used = occupied[chain]
        for index in range(start, end):
            if component_ids[index] >= 0:
                continue
            number = int(columns["component_sequence_number"][index]) or index - start + 1
            while number in used:
                number += 1
            used.add(number)
            component_ids[index] = numbers.setdefault(str(number), len(numbers))
            columns["component_author_number"][index] = number
            columns["component_author_number_state"][index] = derived

    symbols["chain"] = tuple(chains)
    symbols["author_number"] = tuple(numbers)
    return Structure.from_arrays(system, StructureArrays(symbols, columns))


def write_prediction(prediction: FoldPrediction, path: Path) -> float:
    r"""Write a candidate mmCIF for FoldBench and return its ranking score."""
    score = _ranking_score(prediction)
    write_structure(_scoring_structure(prediction.structure), path, format="mmcif", identity="assign")
    return score
