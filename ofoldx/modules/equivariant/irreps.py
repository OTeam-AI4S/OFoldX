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

r"""e3nn-compatible irreps, instructions, and basic helpers."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import NamedTuple


class Irrep(tuple):
    r"""Irreducible representation of :math:`O(3)` as ``(degree, parity)``."""

    def __new__(cls, irrep: int | str | tuple[int, int] | Irrep, p: int | None = None) -> Irrep:
        if p is None:
            if isinstance(irrep, Irrep):
                return irrep
            if isinstance(irrep, str):
                name = irrep.strip()
                try:
                    degree = int(name[:-1])
                    parity = {"e": 1, "o": -1, "y": (-1) ** degree}[name[-1]]
                except (KeyError, ValueError) as exc:
                    raise ValueError(f'unable to convert string "{name}" into an Irrep') from exc
                irrep, p = degree, parity
            elif isinstance(irrep, tuple):
                irrep, p = irrep
        if not isinstance(irrep, int) or irrep < 0:
            raise ValueError(f"degree must be a non-negative integer, got {irrep!r}")
        if p not in (-1, 1):
            raise ValueError(f"parity must be one of (-1, 1), got {p!r}")
        return super().__new__(cls, (irrep, p))

    @property
    def degree(self) -> int:
        return self[0]

    @property
    def p(self) -> int:
        return self[1]

    @property
    def dim(self) -> int:
        return 2 * self.degree + 1

    def is_scalar(self) -> bool:
        return self.degree == 0 and self.p == 1

    def __repr__(self) -> str:
        return f"{self.degree}{'e' if self.p == 1 else 'o'}"

    __str__ = __repr__

    # Irrep uses tuple storage, but these operators denote a tensor product,
    # multiplicity and direct sum, with different operands from tuple arithmetic.
    def __mul__(self, other: Irrep | str | tuple[int, int]) -> Iterator[Irrep]:  # type: ignore[override]
        other = Irrep(other)
        parity = self.p * other.p
        for degree in range(abs(self.degree - other.degree), self.degree + other.degree + 1):
            yield Irrep(degree, parity)

    def __rmul__(self, other: int) -> Irreps:  # type: ignore[override]
        assert isinstance(other, int)
        return Irreps([(other, self)])

    def __add__(self, other: Irrep | str | tuple[int, int]) -> Irreps:  # type: ignore[override]
        return Irreps(self) + Irreps(other)


class _MulIr(tuple):
    def __new__(cls, mul: int | tuple[int, Irrep], ir: Irrep | str | tuple[int, int] | None = None) -> _MulIr:
        if ir is None:
            if isinstance(mul, int):
                raise TypeError("a multiplicity requires an irrep")
            mul, ir = mul
        if not isinstance(mul, int) or mul < 0:
            raise ValueError(f"multiplicity must be a non-negative integer, got {mul!r}")
        if not isinstance(ir, Irrep):
            ir = Irrep(ir)
        return super().__new__(cls, (mul, ir))

    @property
    def mul(self) -> int:
        return self[0]

    @property
    def ir(self) -> Irrep:
        return self[1]

    @property
    def dim(self) -> int:
        return self.mul * self.ir.dim

    def __repr__(self) -> str:
        return f"{self.mul}x{self.ir}"


class Irreps(tuple):
    r"""Direct sum of irreducible representations."""

    def __new__(cls, irreps: Irreps | Irrep | str | Sequence | None = None) -> Irreps:
        if isinstance(irreps, Irreps):
            return super().__new__(cls, irreps)
        out: list[_MulIr] = []
        if isinstance(irreps, Irrep):
            out.append(_MulIr(1, irreps))
        elif isinstance(irreps, str):
            if irreps.strip():
                for term in irreps.split("+"):
                    term = term.strip()
                    if "x" in term:
                        mul_text, ir_text = term.split("x", 1)
                        mul = int(mul_text)
                        ir = Irrep(ir_text)
                    else:
                        mul = 1
                        ir = Irrep(term)
                    out.append(_MulIr(mul, ir))
        elif irreps is not None:
            for item in irreps:
                if isinstance(item, str):
                    out.append(_MulIr(1, Irrep(item)))
                elif isinstance(item, Irrep):
                    out.append(_MulIr(1, item))
                elif isinstance(item, _MulIr):
                    out.append(item)
                elif len(item) == 2:
                    out.append(_MulIr(int(item[0]), Irrep(item[1])))
                else:
                    out.append(_MulIr(*item))
        return super().__new__(cls, out)

    @staticmethod
    def spherical_harmonics(lmax: int, p: int = -1) -> Irreps:
        return Irreps([(1, (degree, p**degree)) for degree in range(lmax + 1)])

    def slices(self) -> list[slice]:
        result: list[slice] = []
        offset = 0
        for mul_ir in self:
            result.append(slice(offset, offset + mul_ir.dim))
            offset += mul_ir.dim
        return result

    def __getitem__(self, index):
        value = super().__getitem__(index)
        if isinstance(index, slice):
            return Irreps(value)
        return value

    def __contains__(self, ir) -> bool:
        ir = Irrep(ir)
        return any(ir == other_ir for _, other_ir in self)

    def __add__(self, other) -> Irreps:
        return Irreps(super().__add__(Irreps(other)))

    def __repr__(self) -> str:
        return "+".join(f"{mul_ir}" for mul_ir in self)

    __str__ = __repr__

    def simplify(self) -> Irreps:
        out: list[tuple[int, Irrep]] = []
        for mul, ir in self:
            if out and out[-1][1] == ir:
                out[-1] = (out[-1][0] + mul, ir)
            elif mul > 0:
                out.append((mul, ir))
        return Irreps(out)

    def sort(self):
        out = sorted((ir, i, mul) for i, (mul, ir) in enumerate(self))
        inv = tuple(i for _, i, _ in out)
        p = [0] * len(inv)
        for new_index, old_index in enumerate(inv):
            p[old_index] = new_index
        return Irreps([(mul, ir) for ir, _, mul in out]), tuple(p), inv

    @property
    def dim(self) -> int:
        return sum(mul * ir.dim for mul, ir in self)

    @property
    def num_irreps(self) -> int:
        return sum(mul for mul, _ in self)

    @property
    def ls(self) -> list[int]:
        return [ir.degree for mul, ir in self for _ in range(mul)]

    @property
    def lmax(self) -> int:
        if not len(self):
            raise ValueError("Cannot get lmax of empty Irreps")
        return max(self.ls)


class Instruction(NamedTuple):
    i_in1: int
    i_in2: int
    i_out: int
    connection_mode: str
    has_weight: bool
    path_weight: float
    path_shape: tuple[int, ...]


def irrep_sequence(
    scalar_channels: int,
    vector_channels: int,
    use_second_order_representations: bool,
    reduce_pseudoscalar_channels: bool,
) -> list[str]:
    r"""Return the four-stage irreps sequence used by equivariant graph convolutions."""
    pseudoscalar_channels = vector_channels if reduce_pseudoscalar_channels else scalar_channels
    scalars = f"{scalar_channels}x0e"
    vectors = f"{scalars} + {vector_channels}x1o"
    if use_second_order_representations:
        vectors += f" + {vector_channels}x2e"
    pseudovectors = f"{vectors} + {vector_channels}x1e"
    if use_second_order_representations:
        pseudovectors += f" + {vector_channels}x2o"
    return [scalars, vectors, pseudovectors, f"{pseudovectors} + {pseudoscalar_channels}x0o"]
