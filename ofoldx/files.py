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

r"""Atomic file publication shared by structure, template and repository writers."""

from __future__ import annotations

import os
import secrets
import stat
from os import PathLike
from pathlib import Path


def publish(path: str | PathLike, data: bytes) -> None:
    r"""
    Replace ``path`` by ``data`` only once every byte is written (a reader never sees a partial file): a new file
    has the mode the umask (and a default ACL) leaves of 0666, a replaced one keeps its mode.
    """
    destination = Path(path)
    temporary = destination.with_name(f"{destination.name}.{secrets.token_hex(8)}")
    descriptor = os.open(temporary, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o666)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            if destination.exists():
                os.fchmod(stream.fileno(), stat.S_IMODE(destination.stat().st_mode))
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise
