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

r"""Behavior of ofoldx.bench.predictor."""

from __future__ import annotations

import pytest

from ofoldx.bench.predictor import load_predictor, predict, prepare_case, write_prediction
from ofoldx.data.structure import Structure
from ofoldx.io import save_structure
from ofoldx.models.protenix import ProtenixConfig, ProtenixModel, ProtenixPipeline, ProtenixProcessor
from ofoldx.results import FoldPrediction, Score
from ofoldx.templates import Template, TemplateAlignment, chain_coordinates, save_templates


@pytest.mark.parametrize("with_templates", [False, True], ids=["plain", "template"])
def test_local_protenix(tmp_path, peptide, with_templates):
    model = ProtenixModel(
        ProtenixConfig(
            single_size=16,
            pair_size=8,
            trunk={"num_pairformer_blocks": 1, "num_msa_stages": 1},
            denoiser={"num_token_encoder_blocks": 1, "num_atom_encoder_blocks": 1, "num_atom_decoder_blocks": 1},
            confidence={"num_pairformer_blocks": 1},
            template={"hidden_size": 8, "num_blocks": 1} if with_templates else None,
        )
    )
    repository = tmp_path / "model"
    ProtenixPipeline(model=model, processor=ProtenixProcessor.from_model(model)).save(repository)

    peptide_structure = peptide("ALA", "GLY")
    arrays = peptide_structure.build()
    arrays.symbols["asym"] = ("A",)
    arrays.columns["instance_source_asym"][:] = 0
    structure = Structure.from_arrays(peptide_structure.system, arrays)
    source = tmp_path / "sample.safetensors"
    save_structure(structure, source)
    templates = tmp_path / "sample.templates.safetensors"
    coordinates = chain_coordinates(structure, ["A"], namespace="label")
    alignment = TemplateAlignment("P", "A", "A", ((0, 0), (1, 1)))
    save_templates((Template(coordinates, (alignment,)),), templates)

    predictor = load_predictor(str(repository), revision=None, device="cpu", dtype="float32", backend="eager")
    if not with_templates:
        with pytest.raises(ValueError, match="template-capable Protenix"):
            prepare_case(predictor, structure=source, msa=None, templates=templates)
    case = prepare_case(predictor, structure=source, msa=None, templates=templates if with_templates else None)
    (prediction,) = predict(predictor, case, seed=1016, samples=1, recycles=1, diffusion_steps=1)

    if with_templates:
        assert case.templates is not None
        assert case.templates[0].alignments == (alignment,)
    assert prediction.structure.coordinate_mask.any()


@pytest.mark.parametrize(
    ("copies", "ranking", "clash", "expected"),
    [(2, 0.78, 0.0, 0.78), (1, float("nan"), 0.0, 0.15), (1, float("nan"), 1.0, -99.85), (2, float("nan"), 0.0, None)],
    ids=["complex", "monomer", "clash", "unranked"],
)
def test_write_ranking(tmp_path, peptide, copies, ranking, clash, expected):
    structure = peptide("ALA", "GLY", copies=copies)
    prediction = FoldPrediction(
        structure, {"ranking_score": Score(ranking), "ptm": Score(0.75), "has_clash": Score(clash)}
    )
    output = tmp_path / "prediction.cif"

    if expected is None:
        with pytest.raises(ValueError, match="finite ranking_score"):
            write_prediction(prediction, output)
        assert not output.exists()
    else:
        assert write_prediction(prediction, output) == pytest.approx(expected)
        assert output.is_file()


def test_write_author_ids(tmp_path, peptide):
    import gemmi

    structure = peptide("ALA", "GLY", copies=2, ligands=("ACT",))
    output = tmp_path / "prediction.cif"
    write_prediction(FoldPrediction(structure, {"ranking_score": Score(0.5)}), output)

    block = gemmi.cif.read_file(str(output)).sole_block()
    atoms = block.get_mmcif_category("_atom_site.", raw=True)
    assert atoms["auth_asym_id"] == atoms["label_asym_id"]
    residues = set(zip(atoms["auth_asym_id"], atoms["auth_seq_id"], strict=True))
    assert residues == {("A", "1"), ("A", "2"), ("B", "1"), ("B", "2"), ("C", "1")}
    assert (structure.instance_author_chain == -1).all()
    assert (structure.component_author_text == -1).all()
