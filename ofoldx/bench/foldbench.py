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

r"""Public entry points for the versioned FoldBench workflow."""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

from .workflow import (
    DEFAULT_SAMPLES,
    DEFAULT_SEEDS,
    FOLDBENCH_VERSION,
    CaseCallback,
    InferenceSettings,
    _read_json,
    collect_predictions,
    run_inference,
)

if TYPE_CHECKING:
    from ..modules.backend import Backend


class FoldBench:
    r"""Run the standard FoldBench dataset and scoring protocol.

    The versioned data installation supplies the input and reference artifacts.
    See the benchmarks guide for the installation layout and scoring environment.
    """

    def __init__(self, version: str = FOLDBENCH_VERSION) -> None:
        if version != FOLDBENCH_VERSION:
            raise ValueError(f"Unknown FoldBench version {version!r}. Available version: {FOLDBENCH_VERSION}")
        self._version = version
        if root := os.environ.get("OFOLDX_FOLDBENCH_ROOT"):
            data_root = Path(root).expanduser()
        else:
            xdg = os.environ.get("XDG_DATA_HOME")
            data_root = (Path(xdg).expanduser() if xdg else Path.home() / ".local" / "share") / "ofoldx" / "foldbench"
        self._release = data_root.resolve() / version

    @property
    def version(self) -> str:
        r"""The protocol and dataset version for this benchmark."""
        return self._version

    def _asset(self, name: str) -> Path:
        path = self._release / name
        if not path.is_file():
            raise FileNotFoundError(
                f"FoldBench {self.version} requires {path}. Install the release under OFOLDX_FOLDBENCH_ROOT."
            )
        return path

    def _predict_rank(
        self,
        *,
        settings: InferenceSettings,
        output_dir: Path,
        rank: int = 0,
        world_size: int = 1,
        local_rank: int = 0,
        rank_plan: Path | None = None,
        on_case: CaseCallback | None = None,
    ) -> None:
        run_inference(
            input_path=self._asset("cases.json"),
            output=output_dir,
            settings=settings,
            benchmark_version=self.version,
            rank=rank,
            world_size=world_size,
            local_rank=local_rank,
            rank_plan=rank_plan,
            on_case=on_case,
        )

    def _predict_local(
        self,
        *,
        model: str | os.PathLike[str],
        output_dir: str | os.PathLike[str],
        device: str,
        revision: str | None,
        dtype: str,
        on_case: CaseCallback | None = None,
        backend: Backend | None,
    ) -> Path:
        output = Path(output_dir).expanduser().resolve()
        settings = InferenceSettings(
            model=os.fspath(model), revision=revision, device=device, dtype=dtype, backend=backend
        )
        self._predict_rank(settings=settings, output_dir=output, on_case=on_case)
        return output

    def predict(
        self,
        *,
        model: str | os.PathLike[str],
        output_dir: str | os.PathLike[str],
        device: str = "cuda",
        revision: str | None = None,
        dtype: str = "bfloat16",
        allow_incomplete: bool = False,
        backend: Backend | None = None,
    ) -> Path:
        r"""Load an OFoldX model, run the standard sampling budget, and return the prediction manifest."""
        output = self._predict_local(
            model=model, output_dir=output_dir, device=device, revision=revision, dtype=dtype, backend=backend
        )
        predictions, _ = collect_predictions(output, allow_incomplete=allow_incomplete)
        return predictions

    def evaluate(
        self,
        predictions: str | os.PathLike[str],
        *,
        output_dir: str | os.PathLike[str] | None = None,
        allow_incomplete: bool = False,
        device: str = "cuda",
        workers: int = 1,
    ) -> Path:
        r"""Score saved FoldBench predictions and return the evaluation directory."""
        suite = self._asset("suite.json")
        source = Path(predictions).expanduser().resolve(strict=True)
        path = source
        settings = None
        if source.is_dir():
            settings = _read_json(source / "manifest.json")
            run = source
        else:
            run = source.parent
            metadata = run / "manifest.json"
            if source.name == "predictions.jsonl" and metadata.is_file():
                candidate = _read_json(metadata)
                if candidate.get("benchmark") == "foldbench":
                    settings = candidate
        if settings is not None:
            if settings.get("benchmark") != "foldbench" or settings.get("benchmark_version") != self.version:
                raise ValueError(f"Inference in {run} does not match FoldBench {self.version}")
            path, settings = collect_predictions(
                run, allow_incomplete=allow_incomplete, check_files=not allow_incomplete
            )
            seeds, samples = settings["seeds"], settings["samples"]
        else:
            seeds, samples = DEFAULT_SEEDS, DEFAULT_SAMPLES

        from .geometry import score_foldbench

        output = Path(output_dir).expanduser().resolve() if output_dir is not None else run / "evaluation"
        return score_foldbench(
            predictions=path,
            suite=suite,
            output=output,
            device=device,
            samples=samples,
            allow_incomplete=allow_incomplete,
            workers=workers,
            seeds=seeds,
        )

    def run(
        self,
        *,
        model: str | os.PathLike[str],
        output_dir: str | os.PathLike[str],
        device: str = "cuda",
        revision: str | None = None,
        dtype: str = "bfloat16",
        allow_incomplete: bool = False,
        workers: int = 1,
        score_device: str | None = None,
        backend: Backend | None = None,
    ) -> Path:
        r"""Score completed cases during inference, returning the evaluation directory.

        Scoring uses the inference device by default. Set ``score_device``
        to give evaluation its own devices.
        """
        if type(workers) is not int or workers < 1:
            raise ValueError("FoldBench scoring requires a positive worker count")
        if "," in device:
            raise ValueError("FoldBench run uses one inference device. Use score_device for multiple scoring devices")

        suite = self._asset("suite.json")
        self._asset("cases.json")

        from .geometry import _Evaluation

        run = Path(output_dir).expanduser().resolve()
        scoring_device = score_device if score_device is not None else ("cuda:0" if device == "cuda" else device)
        with _Evaluation(
            suite=suite,
            output=run / "evaluation",
            prediction_base=run,
            device=scoring_device,
            samples=DEFAULT_SAMPLES,
            allow_incomplete=allow_incomplete,
            workers=workers,
            seeds=DEFAULT_SEEDS,
        ) as evaluation:
            self._predict_local(
                model=model,
                output_dir=run,
                device=device,
                revision=revision,
                dtype=dtype,
                on_case=evaluation.submit,
                backend=backend,
            )
            predictions, _ = collect_predictions(
                run, allow_incomplete=allow_incomplete, check_files=not allow_incomplete
            )
            return evaluation.finish(predictions)
