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

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors import safe_open
from safetensors.numpy import save_file

from ofoldx.chemistry.construction import Molecule, PolymerSequence, Recipe, build_system
from ofoldx.chemistry.definitions import (
    ChemicalComponent,
    ComponentItems,
    ComponentLibrary,
    define_component,
    load_library,
    write_artifact,
)
from ofoldx.chemistry.smiles import read_smiles
from ofoldx.data import Structure
from ofoldx.data.molecular import ELEMENTS, AtomSite, DefinitionScope
from ofoldx.data.structure import CoordinateEvidence, replace_coordinates
from ofoldx.data.validation import SYSTEM_COLUMNS, is_state_column
from ofoldx.errors import InvalidRequestError
from ofoldx.io.cif import read_cif
from ofoldx.io.mmcif.decode import decode_components
from ofoldx.io.source import parse_source
from ofoldx.models.base import Model, Processor
from ofoldx.models.registry import MODELS
from ofoldx.pipelines import PIPELINES, Pipeline

from .chemistry.builders import SUBSET, provenance
from .pipelines.repository import (
    CompositeChildPipeline,
    RepositoryCompositePipeline,
    RepositoryModel,
    RepositoryModelPipeline,
    RepositoryProcessor,
    RepositoryProcessorConfig,
    ShiftedChildPipeline,
)


@pytest.fixture(
    params=[
        pytest.param("cpu", id="cpu"),
        pytest.param(
            "cuda", id="cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
        ),
    ]
)
def device(request: pytest.FixtureRequest) -> str:
    return request.param


@pytest.fixture
def register_model(request: pytest.FixtureRequest):
    r"""Register a test model without disturbing shared Config defaults or lazy imports."""

    def register(id: str, *, model: type[Model], processor: type[Processor]):
        registration = MODELS.register(id, model=model, processor=processor)
        request.addfinalizer(lambda: MODELS.pop(registration.id))
        return registration

    return register


@pytest.fixture
def register_pipeline(request: pytest.FixtureRequest):
    r"""Register a Pipeline and its optional task default for one test."""

    def register(id: str, *, pipeline: type[Pipeline], model_architecture: str | None = None):
        registration = PIPELINES.register(id, pipeline=pipeline, model_architecture=model_architecture)
        request.addfinalizer(lambda: PIPELINES.pop(registration.id))
        return registration

    return register


@pytest.fixture
def repository_model(register_model, register_pipeline) -> RepositoryModel:
    register_model("test_repository", model=RepositoryModel, processor=RepositoryProcessor)
    register_pipeline("test_model_pipeline", pipeline=RepositoryModelPipeline, model_architecture="test_repository")
    return RepositoryModel()


@pytest.fixture
def repository_processor() -> RepositoryProcessor:
    return RepositoryProcessor(RepositoryProcessorConfig({"scale": 2}), dtype=torch.float16)


@pytest.fixture
def repository_pipeline(
    repository_model: RepositoryModel,
    repository_processor: RepositoryProcessor,
) -> RepositoryModelPipeline:
    return RepositoryModelPipeline(model=repository_model, processor=repository_processor)


@pytest.fixture
def composite_pipelines(register_pipeline) -> None:
    register_pipeline("test_composite_child", pipeline=CompositeChildPipeline)
    register_pipeline("test_shifted_child", pipeline=ShiftedChildPipeline)
    register_pipeline("test_composite_pipeline", pipeline=RepositoryCompositePipeline)


def _beta_backbone() -> np.ndarray:
    # Residues 1 and 3 have reciprocal C=O...H-N interactions, each across chains.
    # Their O--N, C--H, O--H and C--N distances are 2.8, 2.99, 1.79 and 4 A.
    return np.array(
        [
            [[100, 2, 0], [101, 2, 0], [1.3, 0, 0], [2.5, 0, 0]],
            [[0, 0, 0], [1, 0, 0], [-2.8, 0, 0], [-4, 0, 0]],
            [[-100, 2, 0], [-101, 2, 0], [-8.1, 0, 0], [-9.3, 0, 0]],
            [[-6.8, 0, 0], [-7.8, 0, 0], [-4, 0, 0], [-2.8, 0, 0]],
        ],
        dtype=np.float64,
    )


def _helix_backbone() -> np.ndarray:
    nitrogen = np.stack((np.arange(7) * 10.0, np.zeros(7), np.zeros(7)), axis=-1)
    backbone = np.stack([nitrogen + [offset, 0, 0] for offset in (0.0, 1.0, 11.3, 12.5)], axis=1)
    # Two consecutive i->i+4 bonds define an alpha helix at positions 1..4.
    backbone[0, 2:, 0] = [36.0, 37.2]
    backbone[1, 2:, 0] = [46.0, 47.2]
    return backbone


@pytest.fixture
def secondary_backbones():
    return {"beta": _beta_backbone(), "helix": _helix_backbone()}


_AMINO_ACIDS = frozenset(
    [
        "ALA",
        "ARG",
        "ASN",
        "ASP",
        "CYS",
        "GLN",
        "GLU",
        "GLY",
        "HIS",
        "ILE",
        "LEU",
        "LYS",
        "MET",
        "PHE",
        "PRO",
        "SER",
        "THR",
        "TRP",
        "TYR",
        "VAL",
    ]
)


@pytest.fixture
def invalid() -> Callable[..., None]:
    r"""Assert that a call raises ``InvalidRequestError`` with the given code."""

    def check(call, *args, code: str = "value_invalid", **kwargs) -> None:
        with pytest.raises(InvalidRequestError) as caught:
            call(*args, **kwargs)
        assert caught.value.code == code

    return check


@pytest.fixture
def polymers():
    r"""
    One canonical system from ``(instance, entity, component ids)`` chains; every component has two atoms (``CA``,
    ``CB``) and no bond. A component's monomer type comes from its id: an amino-acid id is protein, ``A C G U N`` RNA,
    ``DA DC DG DT DN`` DNA, any other id none. An entity with a typed component is a polymer, else a non-polymer.
    """
    from ofoldx.data.molecular import MolecularSystem, SystemArrays
    from ofoldx.provenance import Basis, Resolution, state

    unknown, declared, defined = (
        state(Resolution.UNKNOWN, Basis.NONE),
        state(Resolution.KNOWN, Basis.DECLARED),
        state(Resolution.KNOWN, Basis.DEFINED),
    )

    def monomer(name: str) -> int:
        if name in _AMINO_ACIDS:
            return 1
        if name in ("A", "C", "G", "U", "N"):
            return 2
        return 3 if name in ("DA", "DC", "DG", "DT", "DN") else 0

    def build(*chains: tuple[str, str, tuple[str, ...]]) -> MolecularSystem:
        entities = list(dict.fromkeys(entity for _, entity, _ in chains))
        names = [name for _, _, components in chains for name in components]
        family = tuple(dict.fromkeys(names))
        types = np.array([monomer(name) for name in names], dtype=np.uint8)
        sizes = {"system": 1, "entity": len(entities), "instance": len(chains), "component": len(names)}
        sizes |= {"atom": 2 * len(names), "transform": 1}
        columns = {}
        for name, (dtype, axis, trailing, leading, symbols) in SYSTEM_COLUMNS.items():
            rows = sizes.get(axis.removesuffix("+1"), 0) + axis.endswith("+1")
            fill = unknown if is_state_column(name) else -1 if symbols or name == "component_port" else 0
            columns[name] = np.full((*leading, rows, *trailing), fill, dtype=dtype)
        typed = dict.fromkeys(entities, False)
        for _, entity, components in chains:
            typed[entity] |= any(monomer(name) for name in components)
        lengths = [len(components) for _, _, components in chains]
        columns |= {
            "system_entity_ptr": np.array([0, len(entities)]),
            "system_instance_ptr": np.array([0, len(chains)]),
            "entity_symbol": np.arange(len(entities)),
            "entity_type": np.array([1 if typed[entity] else 2 for entity in entities]),
            "entity_type_state": np.full(len(entities), declared),
            "instance_symbol": np.arange(len(chains)),
            "instance_entity": np.array([entities.index(entity) for _, entity, _ in chains]),
            "instance_component_ptr": np.concatenate(([0], np.cumsum(lengths))),
            "instance_connections_complete": np.ones(len(chains), dtype=bool),
            "component_symbol": np.array([family.index(name) for name in names]),
            "component_monomer_type": types,
            "component_monomer_type_state": np.where(types > 0, defined, unknown),
            "component_atom_ptr": 2 * np.arange(len(names) + 1),
            "atom_symbol": np.tile([0, 1], len(names)),
            "atom_reference_row": np.full(2 * len(names), -1),
            "transform_rotation": np.eye(3)[None],
            "transform_code": np.array([-1]),
            "transform_state": np.array([defined]),
        }
        symbols = {name: () for name in ("connection_type", "parent", "polymer_type")}
        symbols |= {"entity": tuple(entities), "instance": tuple(name for name, _, _ in chains), "component": family}
        return MolecularSystem.from_arrays(SystemArrays(symbols | {"atom": ("CA", "CB")}, columns))

    return build


@pytest.fixture(scope="session")
def ccd() -> Mapping[str, ComponentItems]:
    r"""The CCD subset decoded through io, by component id."""
    cif = read_cif(SUBSET)
    return {
        block.name: decode_components(block.categories, block=block.name).components[block.name] for block in cif.blocks
    }


@pytest.fixture(scope="session")
def archive(ccd) -> Callable[[str], ChemicalComponent]:
    r"""The ARCHIVE definition of a subset id (defined once per id)."""
    cache: dict[str, ChemicalComponent] = {}

    def get(component_id: str) -> ChemicalComponent:
        if component_id not in cache:
            cache[component_id] = define_component(ccd[component_id], scope=DefinitionScope.ARCHIVE)
        return cache[component_id]

    return get


@pytest.fixture(scope="session")
def ccd_artifact(ccd, archive, tmp_path_factory) -> Path:
    r"""The CCD subset of ``tests/fixtures/ccd`` written as an artifact (ALA, GLY, SER, LYS, MSE, ACT, ZN, HOH, …)."""
    path = tmp_path_factory.mktemp("ccd") / "subset.safetensors"
    write_artifact([archive(component_id) for component_id in ccd], path, provenance("subset"))
    return path


@pytest.fixture(scope="session")
def library(ccd_artifact) -> ComponentLibrary:
    r"""The CCD subset artifact, loaded."""
    return load_library(ccd_artifact)


@pytest.fixture
def linked_phosphate(archive):
    r"""A DC–DA linkage with renamed phosphate oxygens and two models of the retained oxygen."""

    def build(partner_alt="."):
        da = archive("DA")
        names = {"OP1": "O2P", "OP2": "O1P", "OP3": "O3P", "HOP2": "H1P", "HOP3": "H3P"}
        atoms = [names.get(name, name) for name in da.atom_names]
        text = f"""data_dna
_entity.id 1
_entity.type polymer
_entity_poly.entity_id 1
_entity_poly.type polydeoxyribonucleotide
_struct_asym.id A
_struct_asym.entity_id 1
loop_
_entity_poly_seq.entity_id _entity_poly_seq.num _entity_poly_seq.mon_id
1 1 DC
1 2 DA
loop_
_atom_site.id _atom_site.type_symbol _atom_site.label_asym_id _atom_site.label_seq_id _atom_site.label_entity_id
_atom_site.label_comp_id _atom_site.label_atom_id _atom_site.Cartn_x _atom_site.Cartn_y
_atom_site.Cartn_z _atom_site.occupancy _atom_site.pdbx_PDB_model_num
1 O A 1 1 DC "O3'" -1.6 0 0 1 1
2 P A 2 1 DA P      0   0 0 1 1
3 O A 2 1 DA O1P    1.5 0 0 1 1
4 O A 1 1 DC "O3'" -1.6 0 0 1 2
5 P A 2 1 DA P      0   0 0 1 2
6 O A 2 1 DA O1P    1.5 0 0 0 2
loop_
_struct_conn.id _struct_conn.conn_type_id
_struct_conn.ptnr1_label_asym_id _struct_conn.ptnr1_label_seq_id
_struct_conn.ptnr1_label_comp_id _struct_conn.ptnr1_label_atom_id
_struct_conn.ptnr2_label_asym_id _struct_conn.ptnr2_label_seq_id
_struct_conn.ptnr2_label_comp_id _struct_conn.ptnr2_label_atom_id
_struct_conn.pdbx_ptnr1_label_alt_id _struct_conn.ptnr1_symmetry _struct_conn.ptnr2_symmetry
link covale A 1 DC "O3'" A 2 DA P {partner_alt} 1_555 1_555
loop_
_chem_comp_atom.comp_id _chem_comp_atom.atom_id _chem_comp_atom.type_symbol
"""
        for name, z in zip(atoms, da.element):
            text += f'DA "{name}" {ELEMENTS[z]}\n'
        text += """loop_
_chem_comp_bond.comp_id _chem_comp_bond.atom_id_1 _chem_comp_bond.atom_id_2 _chem_comp_bond.value_order
"""
        for (a, b), order in zip(da.bond_atoms, da.bond_order):
            text += f'DA "{atoms[a]}" "{atoms[b]}" {("sing", "doub")[order - 1]}\n'
        return parse_source(text, format="mmcif"), tuple(atoms)

    return build


@pytest.fixture
def peptide(library) -> Callable[..., Structure]:
    r"""``peptide("ALA", "MSE", ..., copies=1, ligands=("ACT",))``: chains ``A``, ``B``, … of those residues (``copies``
    instances of entity ``P``) and one instance per ligand after them, every atom placed at its reference coordinates
    shifted 4 Å per component, evidence OBSERVED.
    """

    def build(*components: str, copies: int = 1, ligands: tuple[str, ...] = ()) -> Structure:
        entities: dict = {"P": PolymerSequence("polypeptide(L)", components)}
        instances = {chr(ord("A") + k): "P" for k in range(copies)}
        for k, ligand in enumerate(ligands):
            entities[f"L{k}"] = Molecule((ligand,))
            instances[chr(ord("A") + copies + k)] = f"L{k}"
        system, _, _ = build_system(Recipe(entities, instances), library)
        reference, _ = system.reference_coordinates()
        owner = np.repeat(np.arange(len(system.component_symbol)), np.diff(system.component_atom_ptr))
        coordinates = reference + 4.0 * owner[:, None] * np.array([1.0, 0.0, 0.0])
        every = np.ones(len(owner), dtype=bool)
        structure, _ = replace_coordinates(
            Structure.unobserved(system),
            np.arange(len(owner)),
            coordinates,
            scope=every,
            evidence=CoordinateEvidence.OBSERVED,
        )
        return structure

    return build


@pytest.fixture
def ligand_complex(library):
    r"""A fixed two-residue pocket around a four-heavy-atom ligand, optionally including a zinc ion."""

    def build(code: str, smiles: str | None = None, *, zinc_shift: float | None = None) -> Structure:
        receptor = PolymerSequence("polypeptide(L)", ("GLY", "GLY"))
        entities: dict = {"P": receptor, "L": Molecule((code,))}
        instances = {"A": "P", "B": "L"}
        components = {} if smiles is None else {code: read_smiles(smiles, component_id=code).component}
        if zinc_shift is not None:
            entities["Z"] = Molecule(("ZN",))
            instances["Z"] = "Z"
        system, _, _ = build_system(Recipe(entities, instances), library, components)
        sites = [AtomSite("A", 0, name) for name in ("N", "CA", "C")] + [AtomSite("A", 1, "CA")]
        ligand_start = system.component_atom_ptr[system.instance_component_ptr[1]]
        ligand_atoms = np.flatnonzero(system.atomic_number[ligand_start:] > 1) + ligand_start
        atoms = np.concatenate((system.atom_index(sites), ligand_atoms))
        coords: list[list[float]] = [
            [0, 0, 0],
            [1, 0, 0],
            [1, 1, 0],
            [2, 1, 0],
            [0, 0, 2],
            [1, 0, 2],
            [1, 1, 2],
            [2, 1, 2],
        ]
        if zinc_shift is not None:
            coords.append([0, 0, 3 + zinc_shift])
        return replace_coordinates(
            Structure.unobserved(system),
            atoms,
            np.asarray(coords, dtype=np.float64),
            scope=np.ones(len(system.atom_symbol), dtype=bool),
            evidence=CoordinateEvidence.OBSERVED,
        )[0]

    return build


@pytest.fixture
def edit_artifact():
    r"""Damage one field of a saved artifact or truncate its container."""

    def apply(path, edit):
        if edit is None:
            path.write_bytes(path.read_bytes()[:-1])
            return
        with safe_open(str(path), framework="np") as artifact:
            metadata = artifact.metadata()
            arrays = {key: artifact.get_tensor(key) for key in artifact.keys()}
        edit(metadata, arrays)
        save_file(arrays, path, metadata=metadata)

    return apply
