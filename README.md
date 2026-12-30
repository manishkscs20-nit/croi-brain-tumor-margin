# Conformal calibration of the crop margin for brain tumor ROIs

Code for the paper *Conformal calibration of the crop margin for brain tumor regions of interest in computer-aided diagnosis* by Manish Kumar Sharma and Lalatendu Behera, Department of Computer Science and Engineering, Dr B R Ambedkar National Institute of Technology Jalandhar, India.

- **C-ROI** chooses the crop margin around a predicted tumor with conformal risk control, so that the expected fraction of tumor lost from the crop stays below a chosen level (5 % in the paper).
- **PG-NestNet** is the 2.5-D segmentation network that provides the tumor masks. It builds on the tumor-aware reconstruction prior of [PE-Net](https://github.com/JosephXing/pe-net).
- The repository also contains the eight baselines, the nine ablations, the repeated training runs, the sensitivity analyses and the grading experiment.

This is research code. It is not a medical device and must not be used for clinical decisions.

## Installation

Python 3.10 or newer and a CUDA GPU are needed for training.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Check the installation on small synthetic volumes (CPU is enough, no dataset needed):

```bash
python -m pytest tests
python -m scripts.train --smoke --models PG-NestNet
python -m scripts.evaluate --smoke --models PG-NestNet
```

## Data

The code reads the original releases of the two public datasets. The images are not part of this repository.

| Dataset | Use | Source |
|---|---|---|
| BraTS 2020 training set (369 patients) | training, validation, calibration, internal test | [BraTS 2020 organizers, CBICA](https://www.med.upenn.edu/cbica/brats2020/data.html), after registration |
| UCSF-PDGM version 5 (495 patients) | external test | [The Cancer Imaging Archive](https://www.cancerimagingarchive.net/collection/ucsf-pdgm/) |

Extract both into `data/` as described in [docs/DATA.md](docs/DATA.md).

## Reproducing the paper

Run the commands from the repository folder, in this order. Every step saves its results and continues where it stopped if it is started again.

```bash
# 1. Priors and all 18 networks
python -m scripts.train --data data --out outputs

# 2. Segmentation, conformal ROI, paired tests, ablation, figures
python -m scripts.evaluate --data data --out outputs

# 3. Grading accuracy against the crop margin
python -m scripts.grading_margin --data data --out outputs

# 4. Risk level, calibration size and subgroup analyses
python -m scripts.sensitivity --data data --out outputs

# 5. Repeated training runs
for seed in 1 2; do
  python -m scripts.train    --data data --out outputs --seed $seed --models PG-NestNet PE-Net-L
  python -m scripts.evaluate --data data --out outputs --seed $seed --models PG-NestNet PE-Net-L
done
python -m scripts.seed_summary --data data --out outputs

# 6. Figures of the intermediate outputs
python -m scripts.export_figures --data data --out outputs
```

`--models` limits a step to some networks, and `--budget-hours` stops cleanly before a session limit. [notebooks/run_on_colab.ipynb](notebooks/run_on_colab.ipynb) runs the same commands on Google Colab.

Outputs:

| Folder | Content |
|---|---|
| `outputs/models` | weights of the priors and networks |
| `outputs/results` | metrics and ROI loss curves of every patient |
| `outputs/tables` | tables as CSV |
| `outputs/figures` | figures |
| `outputs/grading_margin` | grading predictions and AUCs |
| `outputs/seed_repeats` | repeated runs and their summary |

## Results reported in the paper

[reference_results](reference_results) holds the values of the paper as CSV files. Main run, mean Dice of the three regions:

| Model | Internal test (n = 74) | External test (n = 495) |
|---|---|---|
| PG-NestNet | 0.833 | 0.812 |
| PE-Net-L | 0.827 | 0.823 |
| RecAttn U-Net | 0.825 | 0.813 |
| PE-Net | 0.823 | 0.808 |

With C-ROI at a risk level of 5 %, the calibrated 3-D margin was 0, with 1.6 % of the tumor missed on the internal test set and 2.3 % on the external one.

## Reproducibility

- The patient split, slice sampling and bootstrap use seed 42. The split is stratified by grade and depends on the row order of `name_mapping.csv`.
- The paper's runs used Python 3.13, PyTorch 2.14.1, MONAI 1.6.2 and one NVIDIA T4 GPU with mixed precision. GPU training is not bitwise deterministic, so small differences are expected.
- In the repeated runs with seeds 1 and 2, PG-NestNet started from the same initial weights; these two runs differ in data order and augmentation.
- RecAttn U-Net is an unpublished in-house U-Net with recursive attention gates. Files saved by earlier runs under the name `RAUNet` are still read.
- MONAI 1.6.2 does not import with PyTorch 2.16, which is why `requirements.txt` limits the PyTorch version.
- The paper's runs read mirror copies of the two datasets: BraTS 2020 from Kaggle (awsaf49/brats20-dataset-training-validation) and UCSF-PDGM version 5 from Hugging Face (MedOtter/UCSF-PDGM). They were not compared voxel by voxel with the original releases. This repository reads the original releases instead.

## Repository

```
croi/                 package: data, networks, training, C-ROI, evaluation, grading
croi/config.py        all settings of the study
scripts/              command-line programs
tests/                unit tests
docs/DATA.md          dataset download and folder layout
reference_results/    values reported in the paper
```

## Citation

When referring to this work, please cite the paper (see [CITATION.cff](CITATION.cff)) and the two datasets (see [docs/DATA.md](docs/DATA.md)).

## Copyright

Copyright (c) 2026 Manish Kumar Sharma and Lalatendu Behera. All rights reserved. The code is public so that readers can see how the results were obtained, but no license is granted. Apart from viewing and forking on GitHub, which the GitHub Terms of Service allow, it may not be used, copied, changed or shared without prior written permission from the authors (see [LICENSE](LICENSE)).

The PE-Net baseline and prior were re-implemented in 2-D for this study, following the published method and the official code; no PE-Net source file is included. The datasets keep their own terms of use (see [docs/DATA.md](docs/DATA.md)).
