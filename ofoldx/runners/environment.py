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

r"""Execution environment reported once per inference or scoring run."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from ..functions.backend.oops import OOPS_VERSION


def inference_backend(
    device: torch.device | str, *, dtype: torch.dtype | None, precision: str | None, backend: str
) -> dict[str, object]:
    r"""Record the backend request, explicit model dtype and autocast policy separately."""
    target = torch.device(device)
    info = runtime_info((target,))
    info.update(device=str(target), backend=backend, precision=precision, dtype=None if dtype is None else str(dtype))
    if target.type == "cuda":
        info["cudnn_version"] = torch.backends.cudnn.version()
    return info


def runtime_info(devices: Sequence[torch.device]) -> dict[str, object]:
    r"""Identify the installed libraries and the GPUs selected for this stage."""
    info: dict[str, object] = {"torch_version": str(torch.__version__), "oops_version": OOPS_VERSION}
    gpus = {str(device): torch.cuda.get_device_name(device) for device in devices if device.type == "cuda"}
    if gpus:
        info.update(cuda_version=torch.version.cuda, gpu_names=gpus)
    return info
