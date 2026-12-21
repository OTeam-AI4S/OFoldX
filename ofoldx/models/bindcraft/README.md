---
tags:
  - Biology
  - Protein Design
  - Binder Design
  - Composite Pipeline
license: agpl-3.0
library_name: ofoldx
pipeline_tag: other
---

# BindCraft

Composite de novo protein binder design workflow orchestrating AlphaFold 2 hallucination, ProteinMPNN sequence redesign, and multi-model AlphaFold 2 complex and monomer validation.

## Disclaimer

This is an UNOFFICIAL implementation of BindCraft, as described in [BindCraft: one-shot design of functional protein binders](https://doi.org/10.1101/2024.09.30.615802) by Martin Pacesa, Lennart Nickel, and Christian Schellhaas.

The OFFICIAL repository of BindCraft is at [martinpacesa/BindCraft](https://github.com/martinpacesa/BindCraft).

**The team releasing BindCraft did not write this model card for this model so this model card has been written by the OFoldX team.**

## Model Details

BindCraft is a composite binder-design workflow built on released AlphaFold 2 and soluble ProteinMPNN weights rather than a standalone trained network.
OFoldX provides [`BindCraftPipeline`][ofoldx.models.bindcraft.BindCraftPipeline] as a `CompositePipeline` composing five AlphaFold 2 multimer models, two template-enabled pTM AlphaFold 2 models, and one soluble ProteinMPNN model.
It optimizes binder sequences directly through AlphaFold 2, redesigns non-interface positions with ProteinMPNN, validates each candidate across the executed AlphaFold 2 models, evaluates the BindCraft filter table, and ranks accepted designs by `Average_i_pTM`.

This workflow does not invoke PyRosetta or FastRelax. PyRosetta-only interface metrics and `Relaxed_Clashes` are recorded as `None` in `statistics` and omitted from `candidate.scores` rather than approximated.

Please refer to the [Training Details](#training-details) section for more information on the underlying models.

### Variants

- **[oteam/bindcraft](https://huggingface.co/oteam/bindcraft)**: Composite pipeline bundling AlphaFold 2 multimer/pTM and soluble ProteinMPNN components.

### Model Specification

| Component                 | Count | Source Model                          |
| ------------------------- | ----- | ------------------------------------- |
| AlphaFold 2 multimer (v3) | 5     | `params_model_{1..5}_multimer_v3.npz` |
| AlphaFold 2 pTM           | 2     | `params_model_{1,2}_ptm.npz`          |
| Soluble ProteinMPNN       | 1     | `solublempnn_v_48_020.pt`             |

### Links

- **Code**: [ofoldx.models.bindcraft](https://github.com/OTeam-AI4S/OFoldX/tree/main/ofoldx/models/bindcraft)
- **Paper**: [BindCraft: one-shot design of functional protein binders](https://doi.org/10.1101/2024.09.30.615802)
- **Developed by**: Martin Pacesa, Lennart Nickel, Christian Schellhaas, Joseph Schmidt, Ekaterina Pyatova, Lucas Kissling, Patrick Barendse, Jagrity Choudhury, Srajan Kapoor, Ana Alcaraz-Serna, Yehlin Cho, Kourosh H. Ghamary, Laura Vinué, Brahm J. Yachnin, Andrew M. Wollacott, Stephen Buckley, Adrie H. Westphal, Simon Lindhoud, Sandrine Georgeon, Casper A. Goverde, Georgios N. Hatzopoulos, Pierre Gönczy, Yannick D. Muller, Gerald Schwank, Daan C. Swarts, Alex J. Vecchio, Bernard L. Schneider, Sergey Ovchinnikov, and Bruno E. Correia
- **Model type**: Composite binder-design workflow (`AlphaFold2` + `ProteinMPNN`)
- **Original Repository**: [martinpacesa/BindCraft](https://github.com/martinpacesa/BindCraft)

## Usage

The model file depends on the [`ofoldx`](https://ofoldx.valtech.ai/) library.
You can install it using pip:

```bash
pip install ofoldx
```

### Direct Use

#### Binder Design

You can use this workflow directly from the Hub for de novo protein binder design:

```python
import ofoldx
from ofoldx.io import read_structure
from ofoldx.models.bindcraft import from_binder

target, _ = read_structure("target.cif")
pipeline = ofoldx.pipeline("design", model="oteam/bindcraft")
result = pipeline(
    target,
    placement=from_binder(80, [("A", [(0, 120)])]),
    num_trajectories=4,
    seed=1016,
)
best = result.best
print(best.sequence, best.scores["Average_i_pTM"].value)
```

[`from_binder`][ofoldx.models.bindcraft.from_binder] builds the standard placement (target spans followed by one fixed-length generated protein binder).
Filters can be evaluated independently with [`check_filters`][ofoldx.models.bindcraft.check_filters].

## Training Details

BindCraft trains no new neural network and has no BindCraft-specific dataset.
It orchestrates released AlphaFold 2 weights (`params_model_{1..5}_multimer_v3.npz` and `params_model_{1,2}_ptm.npz`) and soluble ProteinMPNN weights (`solublempnn_v_48_020.pt`).
Refer to the [AlphaFold 2](https://github.com/OTeam-AI4S/OFoldX/blob/main/ofoldx/models/alphafold2/README.md) and [ProteinMPNN](https://github.com/OTeam-AI4S/OFoldX/blob/main/ofoldx/models/proteinmpnn/README.md) model cards for training details.

## Citation

```bibtex
@article{pacesa2024bindcraft,
  title = {BindCraft: one-shot design of functional protein binders},
  author = {Pacesa, Martin and Nickel, Lennart and Schellhaas, Christian and others},
  journal = {bioRxiv},
  year = {2024},
  doi = {10.1101/2024.09.30.615802}
}
```

> [!NOTE]
> The artifacts distributed in this repository are part of the OFoldX project.
> If OFoldX supports your research, please cite the OFoldX project as follows:

```bibtex
@software{chen2026ofoldx,
  author = {Chen, Zhiyuan},
  title  = {OFoldX},
  year   = {2026},
  url    = {https://github.com/OTeam-AI4S/OFoldX},
}
```

## Contact

Please use GitHub issues of [OFoldX](https://github.com/OTeam-AI4S/OFoldX/issues) for any questions or comments on the model card.

Please contact the authors of the [BindCraft paper](https://doi.org/10.1101/2024.09.30.615802) for questions or comments on the paper/model.

## License

The model weights, implementation, configuration, and documentation distributed by OFoldX are licensed under the [GNU Affero General Public License](https://github.com/OTeam-AI4S/OFoldX/blob/main/license.md).

For additional terms and clarifications, please refer to our [License FAQ](https://github.com/OTeam-AI4S/OFoldX/blob/main/license-faq.md).

```spdx
SPDX-License-Identifier: AGPL-3.0-or-later
```

[ofoldx.models.bindcraft.BindCraftPipeline]: https://ofoldx.valtech.ai/models/bindcraft/#ofoldx.models.bindcraft.BindCraftPipeline
[ofoldx.models.bindcraft.check_filters]: https://ofoldx.valtech.ai/models/bindcraft/#ofoldx.models.bindcraft.check_filters
[ofoldx.models.bindcraft.from_binder]: https://ofoldx.valtech.ai/models/bindcraft/#ofoldx.models.bindcraft.from_binder
