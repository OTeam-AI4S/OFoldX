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

r"""Command-line entry point for model inference."""

from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path

from .bench import FoldBench
from .bench.workflow import FOLDBENCH_VERSION, InferenceSettings
from .errors import OFoldXError


def add_inference_arguments(parser: argparse.ArgumentParser) -> None:
    r"""Add the model and output options for FoldBench inference."""
    parser.add_argument("--model", required=True, help="OFoldX Protenix model directory or Hub repository")
    parser.add_argument("--revision", help="Hub model revision")
    parser.add_argument("--output", type=Path, required=True, help="Benchmark run directory")
    parser.add_argument("--device", default="cuda", help="PyTorch inference device")
    parser.add_argument("--dtype", choices=("float32", "float16", "bfloat16"), default="bfloat16")
    parser.add_argument("--backend", help="OFoldX operator backend, for example eager, auto, or oops")


def main(argv: list[str] | None = None) -> int:
    r"""Run inference for the selected workload."""
    parser = argparse.ArgumentParser(prog="ofinfer", description="Run OFoldX model inference.")
    workloads = parser.add_subparsers(dest="workload", required=True)
    foldbench = workloads.add_parser("foldbench", help="Predict structures for the installed FoldBench cases")
    add_inference_arguments(foldbench)
    foldbench.add_argument(
        "--version", default=FOLDBENCH_VERSION, help=f"FoldBench version (default: {FOLDBENCH_VERSION})"
    )
    foldbench.add_argument("--rank-plan", type=Path, help="Optional input-hash-bound list of case indices by rank")
    args = parser.parse_args(argv)

    try:
        FoldBench(version=args.version)._predict_rank(
            settings=InferenceSettings(
                model=args.model, revision=args.revision, device=args.device, dtype=args.dtype, backend=args.backend
            ),
            output_dir=args.output,
            rank=int(os.environ.get("RANK", "0")),
            world_size=int(os.environ.get("WORLD_SIZE", "1")),
            local_rank=int(os.environ.get("LOCAL_RANK", "0")),
            rank_plan=args.rank_plan,
        )
    except (OSError, ValueError, OFoldXError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
