# Machine Learning-Based Network Intrusion Detection System (Capstone 2)

Classifies network traffic records as benign or malicious, names the attack category, explains predictions with
SHAP, and presents everything in a Streamlit dashboard. Dataset: UNSW-NB15 (official training and testing partitions).

## Folder contents

| File | Purpose |
|---|---|
| `NIDS_Capstone2_Full_Project.ipynb` | **The whole project in one notebook** (`QUICK_RUN = False` full run already executed; dataset description, cleaning, EDA, models, feature selection, generalization, SHAP, false positives, export) |
| `app.py` | Streamlined Streamlit dashboard (accepts `.csv` / `.parquet` uploads, applies the tuned `0.67` alert threshold automatically, and shows essential Predictions + SHAP Explain outputs) |
| `nids_utils.py` | Shared code used by the notebook and the dashboard (cleaning, preprocessing pipeline, models, metrics) |
| `data/` | Dataset files (`UNSW_NB15_training-set.parquet`, `UNSW_NB15_testing-set.parquet`, and `sample_records.csv` for quick upload testing) |
| `models/`, `outputs/` | Full-run trained pipelines, evaluation tables, figures, and `results_summary.md` |

## Setup in VS Code (Windows)

1. Install **VS Code** extensions: **Python** and **Jupyter** (both by Microsoft).
2. *File > Open Folder...* and choose the `nids_project` folder.
3. Open a terminal inside VS Code (*Terminal > New Terminal*) and run:
   ```
   python -m venv venv
   venv\Scripts\activate
   pip install -r requirements.txt
   ```
   (If PowerShell blocks the activation, run `Set-ExecutionPolicy -Scope Process Bypass` first.)
4. Copy the two dataset files into the `data` folder (drag them onto `data` in the Explorer panel).
   Supported formats: **.csv, .parquet, .feather, .xlsx, .json, .arff**, or a single CSV inside a **.zip / .gz**.
   The names only need to contain "training" and "testing". Other formats (.rar, .7z, .pcap): extract or convert first.
   Not sure what you have? In File Explorer use *View > Show > File name extensions*.
5. Open `NIDS_Capstone2_Full_Project.ipynb`, click **Select Kernel** (top right) > *Python Environments* > the `venv` you
   just created.

Official dataset page: https://research.unsw.edu.au/projects/unsw-nb15-dataset (or the Kaggle copy).

## How to run

1. **Trial run first:** in the setup cell (section 2) set `QUICK_RUN = True`, then *Kernel > Restart & Run All*.
   It uses small samples and finishes in a few minutes, so you can check that everything works.
2. **Final run:** set `QUICK_RUN = False` and run all again. The tuning of six models is the slow part; expect it to take
   a while on a laptop (tens of minutes). The settings are in `nids_utils.get_config`.
3. Launch the dashboard from a terminal in this folder: `streamlit run app.py`

## Notebook sections and where each proposal item is covered

| Section | Content | Proposal item |
|---|---|---|
| 1 | Dataset information and description: source, files, target columns, attack categories, feature dictionary | Data sources |
| 2 | Setup and loading, comparison with the official file sizes | Data collection |
| 3 | Data cleaning with a saved cleaning log: text values, infinite and missing values, targets, categories, duplicates, skew/outliers, identifiers and leakage | Data preparation |
| 4 | EDA: univariate, bivariate, multivariate (correlation, pair plot, PCA, importance) | Three types of EDA |
| 5 | Split, preprocessing and feature engineering (fit on training data only), class-imbalance strategy | Reproducible pipeline |
| 6 | Binary classification: LR, DT, RF, linear SVM, XGBoost, LightGBM, tuned with CV; all required metrics | Model comparison, evaluation |
| 7 | Multiclass classification with low-support categories flagged | Multiclass task |
| 8 | Feature selection: mutual information, RFE, model-based and permutation importance | Feature selection |
| 9 | Generalization: validation-vs-test gap, held-out attack category experiment | Generalization testing |
| 10 | Threshold tuning, SHAP (global and individual), false-positive analysis | Explainable AI, false positives |
| 11 | Export for the dashboard and `outputs/results_summary.md` | Streamlit dashboard |

## Decisions already built in (mention them in the report)

- Exact duplicates are removed from the **training** data only; the official test set is never altered.
- `id` and `attack_cat` are never used as features for the binary task (identifier / label leakage).
- The final model is chosen by **cross-validation F1 on training data**, not by the test set; the alert threshold
  is chosen on the **validation split**.
- A linear SVM replaces the kernel SVM (too slow on this data) - allowed by the proposal.
- Multiclass models use fixed settings (no tuning) to keep run time reasonable; attack categories with fewer than
  500 training rows are flagged `low_support` and should be reported cautiously.
- CICIDS2017 evaluation and concept drift are the proposal's optional extensions and are **not** included.

## Troubleshooting

- `FileNotFoundError ... data` -> the files are not in `data/`, have an unsupported extension, or their names lack "training" / "testing" (the error lists what it found).
- The dashboard says the model was not found -> run the notebook from top to bottom first.
- `ModuleNotFoundError: nids_utils` -> start Jupyter / Streamlit from inside this folder.
- Out of memory -> lower `tune_sample`, `fs_sample` and `rf_trees` in `nids_utils.get_config`.
- `required column ... not found` -> the file copy lacks `label` or `attack_cat`; use the official files.

## Citation

Moustafa, N. and Slay, J. (2015). UNSW-NB15: a comprehensive data set for network intrusion detection systems.
Military Communications and Information Systems Conference (MilCIS), IEEE.

Moustafa, N. and Slay, J. (2016). The evaluation of network anomaly detection systems: statistical analysis of the
UNSW-NB15 data set and the comparison with the KDD99 data set. Information Security Journal: A Global Perspective.
