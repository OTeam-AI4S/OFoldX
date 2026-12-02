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

r"""FoldBench v1.0 dataset, target scopes, and evaluation protocol."""

from __future__ import annotations

from .scope import CandidateIdentityError, FoldBenchTarget, GeometryMatch, GeometryScope, TargetGeometryError
from .suite import (
    FOLDBENCH_VERSION,
    INTERFACE_TYPES,
    LIGAND_TYPE,
    MONOMER_TYPES,
    TARGET_TYPES,
    FoldBench,
    FoldBenchEvaluation,
    load_targets,
    score_foldbench,
    summarize_cohort,
)

__all__ = [
    "CandidateIdentityError",
    "FOLDBENCH_VERSION",
    "FoldBench",
    "FoldBenchEvaluation",
    "FoldBenchTarget",
    "GeometryMatch",
    "GeometryScope",
    "INTERFACE_TYPES",
    "LIGAND_TYPE",
    "MONOMER_TYPES",
    "TARGET_TYPES",
    "TargetGeometryError",
    "load_targets",
    "score_foldbench",
    "summarize_cohort",
]
