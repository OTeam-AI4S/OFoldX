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

r"""Command-line entry point for OFoldX benchmarks."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from ..errors import OFoldXError
from ..infer import add_inference_arguments
from . import FoldBench
from .workflow import FOLDBENCH_VERSION


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ofbench", description="Run OFoldX benchmarks.")
    phases = parser.add_subparsers(dest="phase", required=True)
    run_phase = phases.add_parser("run", help="Predict and score benchmark cases")
    run = run_phase.add_subparsers(dest="benchmark", required=True).add_parser("foldbench")
    add_inference_arguments(run)
    run.add_argument("--score-device", help="Tensor device or comma-separated CUDA devices for scoring")
    score_phase = phases.add_parser("score", help="Evaluate saved benchmark predictions")
    score = score_phase.add_subparsers(dest="benchmark", required=True).add_parser("foldbench")
    inputs = score.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--run-dir", type=Path, help="OFoldX inference directory with terminal rank receipts")
    inputs.add_argument("--predictions", type=Path, help="FoldBench prediction JSONL")
    score.add_argument("--output", type=Path, help="Score output directory")
    score.add_argument("--device", default="cuda", help="Tensor device or comma-separated CUDA devices for scoring")
    for command in (run, score):
        command.add_argument("--workers", type=int, default=1, help="Total number of local scoring workers")
        command.add_argument(
            "--version", default=FOLDBENCH_VERSION, help=f"FoldBench version (default: {FOLDBENCH_VERSION})"
        )
        command.add_argument("--allow-incomplete", action="store_true", help="Score available data in a terminal run")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        bench = FoldBench(version=args.version)
        if int(os.environ.get("WORLD_SIZE", "1")) != 1:
            raise ValueError("Run rank-parallel inference with 'ofinfer foldbench', then run 'ofbench score foldbench'")
        if args.phase == "run":
            report = bench.run(
                model=args.model,
                output_dir=args.output,
                revision=args.revision,
                device=args.device,
                dtype=args.dtype,
                backend=args.backend,
                allow_incomplete=args.allow_incomplete,
                workers=args.workers,
                score_device=args.score_device,
            )
        else:
            report = bench.evaluate(
                args.run_dir or args.predictions,
                output_dir=args.output,
                allow_incomplete=args.allow_incomplete,
                device=args.device,
                workers=args.workers,
            )
        print(f"FoldBench reports written to {report}", flush=True)
    except (OSError, ValueError, OFoldXError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
