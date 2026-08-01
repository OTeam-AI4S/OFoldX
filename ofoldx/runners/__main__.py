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

r"""CLI entry points for OFoldX training (``oftrain``), evaluation (``ofeval``), and inference (``ofinfer``)."""

from __future__ import annotations

import json
import sys
from argparse import SUPPRESS, Action, ArgumentError, ArgumentParser, Namespace
from collections.abc import Mapping, Sequence
from contextlib import suppress
from itertools import chain
from typing import Any, cast

import torch.distributed as dist
from torch.distributed.tensor import DTensor

from ..base import Model
from ..hub.artifacts import save_model
from .config import RunnerConfig
from .runner import Runner, configured_split_roles, plain_dict


def train(argv: Sequence[str] | None = None) -> int:
    r"""Execute ``oftrain`` from a ``RunnerConfig`` YAML file and/or CLI flags."""
    config = _parse_runner_config(argv, training=True)
    runner = Runner(config)
    try:
        runner.train()
        if config.model_output is not None:
            _export_model(runner, config.model_output)
    except BaseException:
        with suppress(Exception):
            runner.close()
        raise
    else:
        if not runner.close():
            raise RuntimeError("training resources did not finish closing")
    return 0


def _export_model(runner: Runner, output: str) -> None:
    r"""Publish complete replicated training weights before closing the process group."""
    distributed = dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
    error: Exception | None = None
    model = None
    try:
        manager = runner.checkpoint_manager
        if not manager.wait() or manager.checkpoint_health.error_count:
            raise RuntimeError(
                "training checkpoint did not complete successfully"
            ) from manager.checkpoint_health.last_error
        if runner.is_step_mode:
            if runner.steps is None or runner.train_state.global_step < runner.steps:
                raise RuntimeError("training stopped before completing the configured optimizer steps")
        elif (
            runner.epochs is not None
            and runner.train_state.epoch < runner.epochs
            and runner.train_state.early_stop_counter <= runner.patience
        ):
            raise RuntimeError("training stopped before completing the configured epochs")
        if runner.config.stack not in {"ddp", "torch"}:
            raise ValueError("model export currently requires the replicated torch or DDP stack")
        model = runner.unwrap(runner.model)
        if any(isinstance(tensor, DTensor) for tensor in chain(model.parameters(), model.buffers())):
            raise ValueError("cannot export sharded model weights; use replicated DDP")
    except Exception as exc:
        error = exc
    if distributed:
        errors: list[str | None] = [None] * dist.get_world_size()
        dist.all_gather_object(errors, None if error is None else f"{type(error).__name__}: {error}")
        if any(item is not None for item in errors):
            raise RuntimeError(f"cannot export model: training did not complete on all ranks: {errors}") from error
    elif error is not None:
        raise error

    error = None
    if runner.is_main_process:
        try:
            save_model(output, model=cast(Model, model), processor=runner.processor)
        except Exception as exc:
            error = exc
    if distributed:
        result = [None if error is None else f"{type(error).__name__}: {error}"]
        dist.broadcast_object_list(result, src=0)
        if result[0] is not None:
            raise RuntimeError(f"model export failed on rank zero: {result[0]}") from error
    elif error is not None:
        raise error


def evaluate(argv: Sequence[str] | None = None) -> int:
    r"""Execute ``ofeval`` from a ``RunnerConfig`` YAML file and/or CLI flags."""
    config = _parse_runner_config(argv, training=False)
    if config.eval.predictions:
        # Resolve the evaluation splits before disabling unused inference in a shared config.
        _, evaluation, _ = configured_split_roles(config)
        config.evaluate_splits = sorted(evaluation)
        config.infer_splits = ()
    runner = Runner(config)
    try:
        if not runner.evaluate_splits:
            raise ValueError(
                "ofeval requires at least one evaluation split "
                "(for example `--data.val ...` or `--evaluate_splits ...`)"
            )
        results = runner.evaluate()
        if runner.is_main_process and runner._publishes_outputs and isinstance(results, Mapping):
            print(json.dumps(plain_dict(results), indent=2, sort_keys=True, allow_nan=False), flush=True)
    finally:
        runner.close()
    return 0


def infer(argv: Sequence[str] | None = None) -> int:
    r"""Execute ``ofinfer`` from a ``RunnerConfig`` YAML file and/or CLI flags."""
    config = _parse_runner_config(argv, training=False)
    runner = Runner(config)
    try:
        splits = runner.infer_splits or ["infer"]
        for split in splits:
            runner.infer(split, stream=False)
    finally:
        runner.close()
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    r"""Dispatch ``python -m ofoldx.runners [train|evaluate|eval|infer]``."""
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] in {"train", "evaluate", "eval", "infer"}:
        mode = args.pop(0)
        if mode == "infer":
            return infer(args)
        if mode in {"evaluate", "eval"}:
            return evaluate(args)
        return train(args)
    return train(args)


class _ParseSeeds(Action):
    def __call__(
        self, parser: ArgumentParser, namespace: Namespace, values: Any, option_string: str | None = None
    ) -> None:
        try:
            seeds = tuple(map(int, " ".join(values).replace(",", " ").split()))
        except ValueError as exc:
            raise ArgumentError(self, "expected integers separated by commas or spaces") from exc
        setattr(namespace, self.dest, seeds)


def _parse_runner_config(argv: Sequence[str] | None, *, training: bool) -> RunnerConfig:
    r"""Parse a command line, including the short configuration flag."""
    raw = list(sys.argv[1:] if argv is None else argv)
    normalized: list[str] = []
    for token in raw:
        if token == "-c":
            normalized.append("--config")
        elif token.startswith("-c="):
            normalized.append("--config=" + token[3:])
        else:
            normalized.append(token)
    config = RunnerConfig()
    config.add_argument("--infer.seeds", action=_ParseSeeds, nargs="+", default=SUPPRESS)
    config.parse(
        args=normalized,
        default_config="config",
        no_default_config_action="ignore",
        strict=False,
    )
    config.training = training
    return config


if __name__ == "__main__":
    raise SystemExit(main())
