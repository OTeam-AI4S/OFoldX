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

r"""Behavior of ofoldx.models.alphafold3.processor."""

from __future__ import annotations

from contextlib import nullcontext

import numpy as np
import pytest
import torch

from ofoldx.chemistry.construction import Molecule, PolymerSequence, Recipe, RecipeBond, build_system
from ofoldx.data.molecular import AtomSite, BondKind, MolecularSystem
from ofoldx.data.projection import project_arrays
from ofoldx.data.structure import Structure, StructureArrays
from ofoldx.data.tokenization import TOKEN_INDEX, TOKENS
from ofoldx.errors import InsufficientInformationError, InvalidRequestError
from ofoldx.models.alphafold3 import AlphaFold3Processor, AlphaFold3ProcessorConfig
from ofoldx.msa import MSA, IndexedMsaLoader, MsaCollection
from ofoldx.provenance import Basis, Resolution, state
from ofoldx.templates import Template, TemplateAlignment, chain_coordinates

GAP = TOKEN_INDEX["-"]


@pytest.fixture
def pool():
    r"""``pool(*rows)``: the MSA pool of entity ``P`` whose unpaired rows are ``rows`` (the first is the query)."""

    def build(*rows: str) -> MSA:
        counts = np.zeros((len(rows), len(rows[0])), dtype=np.uint32)
        return MSA("P", rows, counts, rows[:1], counts[:1])

    return build


@pytest.fixture
def template(peptide):
    r"""``template(*components)``: ``peptide(*components)`` as author chain ``T``, aligned position by position onto
    entity ``P``.
    """

    def build(*components: str) -> Template:
        structure = peptide(*components)
        arrays = structure.build()
        arrays.columns["instance_author_chain"][:] = 0
        arrays.columns["instance_author_chain_state"][:] = state(Resolution.KNOWN, Basis.DECLARED)
        source = Structure.from_arrays(
            structure.system, StructureArrays({**arrays.symbols, "chain": ("T",)}, arrays.columns)
        )
        pairs = tuple((k, k) for k in range(len(components)))
        return Template(chain_coordinates(source, ["T"]), (TemplateAlignment("P", None, "T", pairs),))

    return build


class TestPrepare:
    def test_prediction_scope(self, peptide):
        structure = peptide("ALA", "GLY")
        prepared = AlphaFold3Processor().prepare_input(structure)
        system = structure.system
        assert prepared.context.scope.rule == "all" and prepared.context.scope.frame == "new"
        assert "OXT" in system.text("atom", system.atom_symbol[prepared.context.slots.atom]).tolist()
        assert not (system.atomic_number[prepared.context.slots.atom] == 1).any()

    def test_ion_has_no_frame(self, peptide):
        prepared = AlphaFold3Processor().prepare_input(peptide("ALA", "GLY", ligands=("ZN",)))
        assert prepared.features.frame_mask[0].tolist() == [True, True, False]

    def test_ligand_reads_gaps(self, peptide):
        rows = AlphaFold3Processor().prepare_input(peptide("ALA", "GLY", ligands=("ACT",))).features.msa_tokens[0]
        assert rows[0, :2].tolist() == [TOKEN_INDEX["A"], TOKEN_INDEX["G"]]
        assert (rows[:, 2:] == GAP).all()

    def test_token_bonds(self, library):
        recipe = Recipe(
            {
                "P": PolymerSequence("polypeptide(L)", ("ALA", "MSE")),
                "L0": Molecule(("GLY",)),
                "L1": Molecule(("GLY",)),
                "L2": Molecule(("ACT",)),
            },
            {"A": "P", "B": "L0", "C": "L1", "D": "L2"},
            (
                RecipeBond(
                    AtomSite("A", 0, "N"),
                    AtomSite("B", 0, "C"),
                    1,
                    BondKind.COVALENT,
                    (("H2",), ("OXT", "HXT")),
                ),
                RecipeBond(
                    AtomSite("B", 0, "N"),
                    AtomSite("C", 0, "C"),
                    1,
                    BondKind.COVALENT,
                    (("H2",), ("OXT", "HXT")),
                ),
            ),
        )
        system, _, _ = build_system(recipe, library)
        prepared = AlphaFold3Processor().prepare_input(Structure.unobserved(system))
        bonds = prepared.features.token_bonds[0]
        atom_token = prepared.context.slots.layout.atom_token

        def token(instance: str, component: int, atom: str) -> int:
            return int(atom_token[system.atom_index([AtomSite(instance, component, atom)])[0]])

        ala = token("A", 0, "CA")
        mse_n, mse_cg, mse_se = token("A", 1, "N"), token("A", 1, "CG"), token("A", 1, "SE")
        lig0_c, lig0_n, lig1_c = token("B", 0, "C"), token("B", 0, "N"), token("C", 0, "C")
        act_c, act_o, act_oxt = token("D", 0, "C"), token("D", 0, "O"), token("D", 0, "OXT")

        # Standard intra-residue and polymer-polymer peptide bonds stay excluded.
        assert bonds.diagonal().sum().item() == 0.0
        assert bonds[ala, mse_n].item() == 0.0 and bonds[mse_n, ala].item() == 0.0
        # Intra-ligand, intra-nonstandard-polymer, polymer-ligand, and ligand-ligand bonds are set once in edge order.
        for first, second in (
            (act_c, act_o),
            (act_c, act_oxt),
            (mse_cg, mse_se),
            (ala, lig0_c),
            (lig0_n, lig1_c),
        ):
            low, high = min(first, second), max(first, second)
            assert bonds[low, high].item() == 1.0
            assert bonds[high, low].item() == 0.0

    def test_msa_depth_limit(self, peptide, pool):
        structure = peptide(*["ALA"] * 5)
        alignment = pool("AAAAA", "GAAAA")
        processor = AlphaFold3Processor(AlphaFold3ProcessorConfig(max_msa_depth=1))
        assert processor.prepare_input(structure, msa={"A": alignment}).features.msa_tokens.shape[-2] == 1

        plan = MsaCollection((alignment,), np.array([[0], [1]]), np.array([[True], [False]]))
        with pytest.raises(InvalidRequestError, match="msa_plan_too_deep"):
            processor.prepare_input(structure, msa=plan)

    @pytest.mark.parametrize("explicit_plan", [False, True], ids=["mapping", "plan"])
    def test_short_chain_query_only(self, peptide, pool, explicit_plan):
        alignment = pool("AG", "GG")
        msa = (
            MsaCollection((alignment,), np.array([[0], [1]]), np.array([[True], [False]]))
            if explicit_plan
            else {"A": alignment}
        )
        rows = AlphaFold3Processor().prepare_input(peptide("ALA", "GLY"), msa=msa).features.msa_tokens[0]
        assert rows[0].tolist() == [TOKEN_INDEX["A"], TOKEN_INDEX["G"]]
        assert len(rows) == (2 if explicit_plan else 1)
        assert (rows[1:] == GAP).all()

    @pytest.mark.parametrize(
        ("length", "cropped", "read"),
        [(2, False, False), (5, True, False), (5, False, True)],
        ids=["short-chain", "cropped-chain", "fed-chain"],
    )
    def test_lazy_msa_pools(self, library, placed, tmp_path, length, cropped, read):
        system, _, _ = build_system(
            Recipe(
                {
                    "P": PolymerSequence("polypeptide(L)", ("ALA",) * 5),
                    "Q": PolymerSequence("polypeptide(L)", ("GLY",) * length),
                },
                {"A": "P", "B": "Q"},
            ),
            library,
        )
        target = placed(system)
        directory = tmp_path / "active"
        directory.mkdir()
        (directory / "pairing.a3m").write_text(">query\nAAAAA\n")
        (directory / "non_pairing.a3m").write_text(">query\nAAAAA\n>hit\nGAAAA\n")
        pools = IndexedMsaLoader({"AAAAA": "active", "G" * length: "missing"}, tmp_path)(target)
        cropper = (lambda structure, layout, **kwargs: layout.token_component < 5) if cropped else None
        with pytest.raises(FileNotFoundError) if read else nullcontext():
            prepared = AlphaFold3Processor().prepare_input(
                target, msa=pools, cropper=cropper, generator=np.random.default_rng(1016)
            )
            assert prepared.features.msa_tokens[0, 1, 0] == TOKEN_INDEX["G"]
            profile = prepared.features.token_features[0, 0, len(TOKENS) : -1]
            assert profile[TOKEN_INDEX["A"]] == profile[TOKEN_INDEX["G"]] == 0.5

    @pytest.mark.parametrize(("length", "paired"), [(2, False), (4, False), (5, True)])
    def test_msa_pairing_admission(self, library, placed, length, paired):
        system, _, _ = build_system(
            Recipe(
                {
                    "P": PolymerSequence("polypeptide(L)", ("ALA",) * 5),
                    "Q": PolymerSequence("polypeptide(L)", ("GLY",) * length),
                },
                {"A": "P", "B": "Q"},
            ),
            library,
        )
        target = placed(system)
        pools = {}
        for name, entity, query, unpaired, paired_row in (
            ("A", "P", "AAAAA", "DDDDD", "CCCCC"),
            ("B", "Q", "G" * length, "V" * length, "T" * length),
        ):
            counts = np.zeros((2, len(query)), dtype=np.uint32)
            counts[1, 0] = 3
            pools[name] = MSA(
                entity,
                (query, unpaired),
                counts,
                (query, paired_row),
                counts.copy(),
                ("query", "UniRef100_A_9606"),
            )
        processor = AlphaFold3Processor()
        reference = processor.prepare_input(target, msa={"A": pools["A"]}).features
        actual = processor.prepare_input(target, msa=pools).features
        rows = ["AAAAA", "CCCCC", "DDDDD"] if paired else ["AAAAA", "DDDDD"]
        assert actual.msa_tokens[0, :, :5].tolist() == [[TOKEN_INDEX[letter] for letter in row] for row in rows]
        msa_features = slice(len(TOKENS), None)
        assert (
            actual.token_features[0, :5, msa_features].tolist()
            == reference.token_features[0, :5, msa_features].tolist()
        )
        if not paired:
            assert actual.msa_tokens.tolist() == reference.msa_tokens.tolist()
            assert actual.msa_deletion_counts.tolist() == reference.msa_deletion_counts.tolist()

    @pytest.mark.parametrize("length, expected", [(4, False), (5, True)])
    def test_template_coverage(self, peptide, template, length, expected):
        components = ("ALA", "GLY", "ALA", "GLY", "ALA")[:length]
        evidence = template(*components)
        processor = AlphaFold3Processor(AlphaFold3ProcessorConfig(max_templates=1, template_distogram={"num_bins": 3}))
        features = processor.prepare_input(
            peptide(*components), templates=(evidence, evidence)
        ).features.template_features
        assert features.distogram.shape == (1, 1, length, length, 3)
        assert features.backbone_frame_mask.any().item() == expected

    def test_unknown_polymer_type_refused(self, peptide):
        structure = peptide("ALA", "GLY")
        arrays = structure.system.build()
        arrays.columns["entity_polymer_type"][0] = -1
        arrays.columns["entity_polymer_type_state"][0] = state(Resolution.UNKNOWN, Basis.NONE)
        unknown = Structure.from_arrays(MolecularSystem.from_arrays(arrays), structure.build())
        with pytest.raises(InsufficientInformationError, match="prepare_unknown_feature"):
            AlphaFold3Processor().prepare_input(unknown)

    def test_crop_needs_generator(self, peptide):
        with pytest.raises(InvalidRequestError, match="request_invalid_generator"):
            AlphaFold3Processor().prepare_input(peptide("ALA"), cropper=lambda *args, **kwargs: None)

    def test_dense_ccd_atom_slots(self, library):
        recipe = Recipe(
            {
                "R": PolymerSequence("polyribonucleotide", ("A", "G")),
                "D": PolymerSequence("polydeoxyribonucleotide", ("DA", "DT")),
                "P": PolymerSequence("polypeptide(L)", ("ALA", "GLY")),
                "L": Molecule(("ACT",)),
            },
            {"A": "R", "B": "D", "C": "P", "D": "L"},
        )
        system, _, _ = build_system(recipe, library)
        prepared = AlphaFold3Processor().prepare_input(Structure.unobserved(system))
        slots = prepared.context.slots
        atom_names = system.text("atom", system.atom_symbol[slots.atom]).tolist()
        atom_to_token = prepared.features.atom_to_token[0].tolist()
        atom_token_index = prepared.features.atom_token_index[0].tolist()

        by_token: dict[int, dict[str, int]] = {}
        for token, name, slot in zip(atom_to_token, atom_names, atom_token_index):
            by_token.setdefault(token, {})[name] = slot

        # Token 0 (5'-terminal RNA A) keeps OP3 at slot 0 and P at slot 1.
        assert by_token[0]["OP3"] == 0 and by_token[0]["P"] == 1 and by_token[0]["C4"] == 22
        # Token 1 (non-5'-terminal RNA G) has no OP3, so P must still occupy slot 1 and C4 slot 23.
        assert "OP3" not in by_token[1]
        assert by_token[1]["P"] == 1 and by_token[1]["OP1"] == 2 and by_token[1]["C4"] == 23
        # Token 2 (5'-terminal DNA DA) vs Token 3 (non-5'-terminal DNA DT).
        assert by_token[2]["OP3"] == 0 and by_token[2]["P"] == 1
        assert "OP3" not in by_token[3]
        assert by_token[3]["P"] == 1 and by_token[3]["C7"] == 19 and by_token[3]["C6"] == 20
        # Protein C-terminal GLY keeps OXT at slot 4; per-atom ligand ACT tokens all use slot 0.
        assert by_token[5] == {"N": 0, "CA": 1, "C": 2, "O": 3, "OXT": 4}
        for ligand_token in range(6, len(by_token)):
            assert list(by_token[ligand_token].values()) == [0]


class TestPreparationInterface:
    def test_reordered_target(self, peptide):
        structure = peptide("ALA", copies=2)
        coordinates = structure.coordinates + [20, 30, 40]
        observations = structure.build()
        observations.columns["coordinates"][:] = coordinates
        system, observations, _ = project_arrays(
            structure.system.build(), observations, np.array([1, 0]), np.ones(len(coordinates), dtype=bool)
        )
        truth = Structure.from_arrays(MolecularSystem.from_arrays(system), observations)

        prepared, target = AlphaFold3Processor().prepare(structure, target=truth)

        assert prepared.context.structure is structure
        atoms = structure.system.atom_index([AtomSite("A", 0, "CA"), AtomSite("B", 0, "CA")])
        assert target.coordinate_mask[0, atoms].all()
        torch.testing.assert_close(target.coordinates[0, atoms], torch.from_numpy(coordinates[atoms]))

    @pytest.mark.parametrize(
        ("cropped", "expected_mask"), [(False, [True, True]), (True, [True, False])], ids=["full", "cropped"]
    )
    def test_target_mask(self, peptide, cropped, expected_mask):
        structure = peptide("ALA", "GLY")

        def first_residue(structure, layout, *, required, generator):
            keep = np.zeros(len(layout.token_component), dtype=bool)
            keep[0] = True
            return keep

        _, target = AlphaFold3Processor().prepare(
            structure,
            target=structure,
            cropper=first_residue if cropped else None,
            generator=np.random.default_rng(1016),
        )

        atoms = structure.system.atom_index([AtomSite("A", 0, "CA"), AtomSite("A", 1, "CA")])
        assert target.coordinates.shape == (1, len(structure.coordinates), 3)
        assert target.coordinate_mask[0, atoms].tolist() == expected_mask

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
    def test_target_precision(self, peptide, dtype):
        structure = peptide("ALA", "GLY")
        processor = AlphaFold3Processor(dtype=dtype)
        prepared = processor.prepare_input(structure)
        excluded = prepared.context.slots.unaddressed
        arrays = structure.build()
        arrays.columns["coordinates"][structure.coordinate_mask] += 100_000
        arrays.columns["coordinates"][excluded] = 1e300
        truth = Structure.from_arrays(structure.system, arrays)

        target = processor.prepare_target(truth, prepared=prepared)

        assert target.coordinates.dtype == torch.float64
        assert not target.coordinate_mask[0, excluded].any()
        assert torch.isfinite(target.coordinates).all()
        mask = target.coordinate_mask[0]
        torch.testing.assert_close(target.coordinates[0, mask], torch.from_numpy(truth.coordinates.copy())[mask])
