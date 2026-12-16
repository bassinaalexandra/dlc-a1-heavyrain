# DLC Assignment 1: Leakage-Free Data Preparation and MLP-Based Intrusion Detection (CIC-IDS2017)

Team: TEAMNAME · Course: Deep Learning in Cybersecurity (DLC) · Astana IT University

Binary intrusion detection (BENIGN = 0, every attack = 1) on CIC-IDS2017. The pipeline audits the data, removes duplicates **before** splitting,
fits all preprocessing on the training set only, proves with hashes that the splits share no feature vector, compares logistic regression,
HistGradientBoosting and a PyTorch MLP, and measures how much a leaky pipeline inflates the results.

## Files

| File | What it does |
|---|---|
| `01_audit_cleaning_splits.ipynb` | Tasks 1-2: audit, cleaning, de-duplication, 70/15/15 split, pipeline, hash overlap proof, manifest |
| `02_baselines_and_mlp.ipynb` | Tasks 3-4: tuning of the baselines on validation PR-AUC, own PyTorch training loop, 3 seeds, costs |
| `03_evaluation_and_error_analysis.ipynb` | Task 5: one test-set evaluation, confusion matrix, per-attack recall, misclassified flows |
| `04_leakage_experiment.ipynb` | Task 6: naive pipeline vs clean pipeline |
| `dlc_common.py` | Plumbing only: paths, seeds, loader, metric formulas, picklable transformers (all data decisions are in the notebooks) |
| `make_report.py` | Builds `report/report.tex` from the saved results (no hand-typed numbers) |
| `SCREENSHOTS.md` | Which screenshot to take from which cell |
| `pack_submission.sh` | Builds `DLC_A1_<TeamName>.zip` without the dataset |

## 1. Data (not included, never commit it)

1. Download `MachineLearningCSV.zip` and `MachineLearningCSV.md5` from the official CIC-IDS2017 page (folder `CIC-IDS-2017/CSVs`).
2. Check the archive: `md5 MachineLearningCSV.zip` (macOS) or `md5sum MachineLearningCSV.zip` (Linux) and compare with the value in the `.md5` file.
3. Unzip it into `data/MachineLearningCSV/` next to the notebooks. The folder must contain the eight `*_ISCX.csv` files.

## 2. Environment

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt            # pinned versions this code was tested with
```

Python 3.10+ is required. After the final run save the exact versions: `pip freeze > requirements-lock.txt`.
Every notebook also prints the versions it ran with in its first cell.

## 3. Run order (top to bottom, in this order)

```bash
jupyter lab        # open and run each notebook with "Restart Kernel and Run All Cells"
```

or without opening them (outputs stay inside the notebooks):

```bash
jupyter nbconvert --to notebook --execute --inplace 01_audit_cleaning_splits.ipynb
jupyter nbconvert --to notebook --execute --inplace 02_baselines_and_mlp.ipynb
jupyter nbconvert --to notebook --execute --inplace 03_evaluation_and_error_analysis.ipynb
jupyter nbconvert --to notebook --execute --inplace 04_leakage_experiment.ipynb
python make_report.py --team TeamName --authors "Name Surname, Name Surname"
```

All results go to `artifacts/` (figures in `artifacts/figures/`). Notebook 03 evaluates the test set **once**: if you change anything, re-run 02 and 03 together.

### Settings (environment variables, all optional)

| Variable | Default | Meaning |
|---|---|---|
| `DLC_DATA_DIR` | `data/MachineLearningCSV` | folder with the eight CSV files |
| `DLC_ARTIFACTS` | `artifacts` | output folder |
| `DLC_BENIGN_FRACTION` | `1.0` | reduced copy for small RAM: keep only this fraction of BENIGN rows (all attacks are kept). **State it in the report.** |
| `DLC_MAX_EPOCHS` | `40` | MLP epoch cap |

Example for a laptop with 8 GB RAM: `export DLC_BENIGN_FRACTION=0.5` before starting Jupyter (use the same value for all four notebooks).

## 4. Seeds

`SEED = 42` for the data split, sub-sampling and all scikit-learn models (`random_state`); NumPy, Python and PyTorch are seeded in `dlc_common.set_seed`.
MLP repeats use seeds 0, 1, 2 (`SEEDS` in `dlc_common.py`).

## 5. Split manifest

`artifacts/split_manifest.csv.gz` has one row per cleaned flow: `day`, `src_row` (row number inside the source file), `hash` (64-bit hash of the feature vector), `label`, `split`.
To rebuild the splits: load the files, apply the cleaning of notebook 01 and assign `split` from the manifest by (`day`, `src_row`).

## 6. Hardware and run time

Fill in after your run (the notebooks print their own timings):

- Hardware: [CPU model, cores, RAM, OS], no GPU
- Data: [full / reduced copy with BENIGN fraction ...]
- Run time per notebook: 01 [ ] min · 02 [ ] min · 03 [ ] min · 04 [ ] min

Rough expectations on a laptop with the full data (estimates, not measurements): notebook 01 about 10-20 min, notebook 02 about 1-2 h (the tuning of the baselines and the MLP runs dominate),
notebook 03 a few minutes, notebook 04 about 20-30 min.

## 7. Submission

```bash
pip freeze > requirements-lock.txt
python make_report.py --team TeamName --authors "..."      # then compile report/ on Overleaf -> report/report.pdf
./pack_submission.sh TeamName                              # creates DLC_A1_TeamName.zip
```

Do not upload the dataset to Moodle or to the repository (`.gitignore` already excludes `data/`).
