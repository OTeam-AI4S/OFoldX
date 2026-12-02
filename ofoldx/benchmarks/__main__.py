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

r"""Command-line entry point for OFoldX benchmarks (``ofbench``)."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from ..errors import OFoldXError
from .foldbench import FOLDBENCH_VERSION, FoldBench


def add_benchmark_inference_arguments(parser: argparse.ArgumentParser) -> None:
    r"""Add the model, device, and output options for benchmark inference."""
    parser.add_argument("--model", required=True, help="OFoldX folding model directory or Hub repository")
    parser.add_argument("--revision", help="Hub model revision")
    parser.add_argument("--output", type=Path, required=True, help="Benchmark run directory")
    parser.add_argument("--device", default="cuda", help="PyTorch inference device")
    parser.add_argument("--backend", help="OFoldX operator backend, for example eager, auto, or oops")
    parser.add_argument("--precision", help="Mixed-precision autocast mode, for example bf16 or fp16")
    parser.add_argument(
        "--allow-incomplete", action="store_true", help="Record case failures and keep available predictions"
    )


def main(argv: list[str] | None = None) -> int:
    r"""Execute the ``ofbench`` command-line interface."""
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        bench = FoldBench(version=args.version)
        rank = int(os.environ.get("RANK", "0"))
        if args.phase == "run":
            report = bench.run(
                model=args.model,
                output_dir=args.output,
                device=args.device,
                revision=args.revision,
                allow_incomplete=args.allow_incomplete,
                workers=args.workers,
                score_device=args.score_device,
                precision=args.precision,
                backend=args.backend,
            )
            if rank == 0:
                print(f"FoldBench reports written to {report}", flush=True)
        elif args.phase == "predict":
            predictions = bench.predict(
                model=args.model,
                output_dir=args.output,
                device=args.device,
                revision=args.revision,
                allow_incomplete=args.allow_incomplete,
                precision=args.precision,
                backend=args.backend,
            )
            if rank == 0:
                print(f"FoldBench predictions written to {predictions}", flush=True)
        else:
            if int(os.environ.get("WORLD_SIZE", "1")) != 1:
                raise ValueError("Run 'ofbench score' as a single coordinator process with --workers")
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


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ofbench", description="Run OFoldX benchmarks.")
    phases = parser.add_subparsers(dest="phase", required=True)

    run_phase = phases.add_parser("run", help="Predict and score benchmark cases")
    run = run_phase.add_subparsers(dest="benchmark", required=True).add_parser("foldbench")
    add_benchmark_inference_arguments(run)
    run.add_argument("--score-device", help="Tensor device or comma-separated CUDA devices for scoring")
    run.add_argument("--workers", type=int, default=1, help="Total number of local scoring workers")
    run.add_argument("--version", default=FOLDBENCH_VERSION, help=f"FoldBench version (default: {FOLDBENCH_VERSION})")

    predict_phase = phases.add_parser("predict", help="Predict benchmark cases without scoring")
    predict = predict_phase.add_subparsers(dest="benchmark", required=True).add_parser("foldbench")
    add_benchmark_inference_arguments(predict)
    predict.add_argument(
        "--version", default=FOLDBENCH_VERSION, help=f"FoldBench version (default: {FOLDBENCH_VERSION})"
    )

    score_phase = phases.add_parser("score", help="Evaluate saved benchmark predictions")
    score = score_phase.add_subparsers(dest="benchmark", required=True).add_parser("foldbench")
    inputs = score.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--run-dir", type=Path, help="OFoldX benchmark run directory")
    inputs.add_argument("--predictions", type=Path, help="FoldBench prediction JSONL")
    score.add_argument("--output", type=Path, help="Score output directory")
    score.add_argument("--device", default="cuda", help="Tensor device or comma-separated CUDA devices for scoring")
    score.add_argument("--allow-incomplete", action="store_true", help="Score available data in a terminal run")
    score.add_argument("--workers", type=int, default=1, help="Total number of local scoring workers")
    score.add_argument("--version", default=FOLDBENCH_VERSION, help=f"FoldBench version (default: {FOLDBENCH_VERSION})")
    return parser


if __name__ == "__main__":
    raise SystemExit(main())
