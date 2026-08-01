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

r"""Behaviour of ofoldx.modules.backend.resolve: backend validation and tensor-aware provider selection."""

from __future__ import annotations

from importlib.util import find_spec

import pytest
import torch

from ofoldx.errors import InvalidRequestError
from ofoldx.modules.backend.oops import oops_kernel
from ofoldx.modules.backend.resolve import (
    resolve_backend,
    resolve_config_backend,
    resolve_tensor_backend,
)


def available_kernel() -> object:
    return lambda *_args, **_kwargs: None


class TestResolveConfigBackend:
    @pytest.mark.parametrize("backend", ["auto", "eager", "sdpa", "oops", "cueq", "apex", "deepspeed"])
    def test_preserves_public_request(self, backend: str) -> None:
        assert resolve_config_backend(backend, supported=("oops", "eager"), public_default="eager") == backend

    def test_rejects_unknown_backend(self) -> None:
        with pytest.raises(ValueError, match="unsupported backend 'triton'"):
            resolve_config_backend("triton", supported=("oops", "eager"), public_default="eager")


class TestResolveBackend:
    @pytest.mark.parametrize(
        ("backend", "package"),
        [("cueq", "cuequivariance_torch"), ("apex", "apex"), ("deepspeed", "deepspeed")],
    )
    def test_optional_provider_availability(self, backend: str, package: str) -> None:
        expected = backend if find_spec(package) is not None else "sdpa"
        assert resolve_backend("auto", supported=(backend, "sdpa", "eager"), public_default="eager") == expected

    def test_missing_oops_fallback(self) -> None:
        resolved = resolve_backend(
            "auto",
            supported=("oops", "sdpa", "eager"),
            public_default="eager",
            oops=oops_kernel("unavailable_operator"),
        )
        assert resolved == "sdpa"

    @pytest.mark.parametrize("supported", [("oops", "eager"), ("eager", "oops")])
    def test_respects_supported_priority(self, supported: tuple[str, ...]) -> None:
        resolved = resolve_backend("auto", supported=supported, public_default="eager", oops=available_kernel())
        assert resolved == supported[0]

    @pytest.mark.parametrize("backend", ["sdpa", "oops", "cueq", "apex", "deepspeed"])
    def test_unsupported_falls_back(self, backend: str) -> None:
        assert resolve_backend(backend, supported=("eager",), public_default="eager") == "eager"

    def test_explicit_missing_oops_raises(self) -> None:
        with pytest.raises(InvalidRequestError) as raised:
            resolve_backend(
                "oops",
                supported=("oops", "eager"),
                public_default="eager",
                oops=oops_kernel("unavailable_operator"),
            )
        assert raised.value.code == "oops_operator_unavailable"
        assert raised.value.detail["operator"] == "unavailable_operator"


class TestResolveTensorBackend:
    def test_cpu_selects_default(self) -> None:
        resolved = resolve_tensor_backend(
            "auto",
            tensors=(torch.ones(1),),
            supported=("oops", "eager"),
            public_default="eager",
            oops=available_kernel(),
        )
        assert resolved == "eager"

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
    @pytest.mark.parametrize("available", [True, False])
    def test_cuda_auto_selection(self, available: bool) -> None:
        kernel = available_kernel() if available else oops_kernel("unavailable_operator")
        resolved = resolve_tensor_backend(
            "auto",
            tensors=(torch.ones(1, device="cuda"), None),
            supported=("oops", "sdpa"),
            public_default="sdpa",
            oops=kernel,
        )
        assert resolved == ("oops" if available else "sdpa")

    @pytest.mark.parametrize("backend", ["eager", "oops"])
    def test_explicit_request_preserved(self, backend: str) -> None:
        resolved = resolve_tensor_backend(
            backend,
            tensors=(torch.ones(1),),
            supported=("oops", "eager"),
            public_default="eager",
            oops=available_kernel(),
        )
        assert resolved == backend
