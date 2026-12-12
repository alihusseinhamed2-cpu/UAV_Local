# Leakage and Duplication Audit of Public UAV Intrusion-Detection Datasets

Code for the paper:

> A. H. Hameed and G. A. H. Alawadi, "How Leakage and Duplication Distort Intrusion Detection Results on Public UAV
> Datasets: An Audit with Controlled Re-training," *Iraqi Journal for Computers and Informatics*, under review.

The code audits six benchmarks built from four public datasets (UAV-NIDD scenarios UAV / AP / GCS, UAVIDS-2025, ISOT
drone dataset, UNSW-NB15), removes leaking columns (capture time, record indices, addresses, shifted columns detected
from their content), handles duplicate and contradictory records, and re-trains the same learners under controlled
conditions so that the effect of each step on the scores can be measured.

## Contents

| File | Purpose |
|---|---|
| `uav_leakage_audit.py` | data loading, column audit, de-duplication and class merging, preprocessing, learners, training, metrics, reports |
| `leakage_audit.ipynb` | runs the whole experiment and shows the results |
| `requirements.txt` | Python packages |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

A CUDA GPU is used automatically when PyTorch can see one; the experiment also runs on CPU (more slowly).

## Data

| Dataset | Source |
|---|---|
| UAV-NIDD | H. J. Hadi et al., *IEEE Trans. Netw. Sci. Eng.*, 2025, doi: 10.1109/TNSE.2025.3553442 |
| UAVIDS-2025 | Q. Zeng, A. Bashir and F. Nait-Abdesselam, *IEEE CNS*, 2025, doi: 10.1109/CNS66487.2025.11194990 |
| ISOT Drone Anomaly Detection Dataset | ISOT Research Lab, University of Victoria: https://onlineacademiccommunity.uvic.ca/isot/2024/12/05/drone-datasets/ |
| UNSW-NB15 | N. Moustafa and J. Slay, *MilCIS*, 2015, doi: 10.1109/MilCIS.2015.7348942 |

The datasets are not redistributed here; download them from their sources.

Expected layout:

```
data/
├── UAV-NIDDS/                                  # UAV-NIDD: Case 1 (UAV), Case 2 (access point), Case 3 (GCS) CSV files
├── UAVIDS-2025/                                # UAVIDS-2025 CSV file
├── UAV-XAI-Forensics Drone Master Dataset/     # ISOT drone dataset (DJI Tello)
└── UNSW-NB15/                                  # UNSW_NB15_training-set.csv and UNSW_NB15_testing-set.csv
```

The code finds this folder by itself on any computer: it looks next to the notebook, in `./data`, in `./datasets`,
in the parent folder and up to two levels below the notebook. To use another location, set `DEFAULT_ROOT` in the
notebook or the environment variable `UAV_DATA_ROOT`. Folder names are matched case-insensitively and files are found
recursively; if a file is still not found, give its path in the `paths` setting, e.g.
`paths={"UAVIDS-2025": "/path/to/file.csv"}`.

## Running

Open `leakage_audit.ipynb` and run the cells in order. The settings cell reproduces the paper: 20,000 records per class,
70/10/20 stratified split with data seed 2024 (official split for UNSW-NB15), 20 epochs with early stopping, seeds
42, 43 and 44.

## Outputs (`results_leakage/`)

* `<dataset>/<condition>/<task>/seed<k>/results.csv`: metrics of every learner
* `<dataset>/data_report_<condition>.json`: removed columns with reasons, duplicates, merged classes, split sizes
* `<dataset>/shortcut_single_column.csv`: single-column decision-tree test on the raw split
* `<dataset>/overlap.json`: share of test records that also occur in the training set (raw split)
* summary tables written by `build_leakage_report`, and `run_log.txt`

## Column rules (summary)

A column is removed when it is a documented time / index / address field, a Wireshark capture-time or counter field,
a text column whose values are IPv4 addresses in more than 30% of rows, or a numeric column with more than half of its
non-zero values in the Unix-time range (9×10^8 to 2.1×10^9). Two classes are merged when their identical feature
vectors cover more than half of the smaller class; remaining conflicts are resolved by majority vote.

## Integrity check

`results/MANIFEST.csv` lists every result file with its size and SHA-256 hash, computed with LF line endings
(as stored in this repository).

## Licence

Released under the MIT licence (see `LICENSE`).

## Citation

Please cite the paper above if you use this code.
