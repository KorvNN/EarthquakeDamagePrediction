# Earthquake Building Damage Prediction

We predict how much damage buildings suffered in the 2015 Gorkha earthquake in Nepal, using information about each building's location and structure.

**Research question:** If engineers cannot visit every building after an earthquake, can we reliably prioritize which buildings to inspect first using structural information?

Scenario: Building information that is known before the earthquake (number of floors, age, material, region) goes into the model. The model predicts a damage class for each building. Teams visit buildings predicted as Severe first.

Data Science course, Tabular Data Classification project. Due: **17.12.2026**.

- Assignment: [`docs/Tabular_Data_Classification_Project_HW.pdf`](docs/Tabular_Data_Classification_Project_HW.pdf)
- Presentation: [`slides/presentation.pptx`](slides/presentation.pptx)

## Team

| Member | Role | Code | Presentation |
|---|---|---|---|
| Zeynep Yüksel | Student 1: Data and quality | Data cleaning, missing value imputation, scaling, synthetic data | Gives the full oral presentation |
| Efe Körün | Student 2: Classical and tree-based models | Perceptron, LightGBM, Optuna, cross-validation | Explains the preprocessing, imputation, Perceptron and LightGBM code |
| Şaide Yiğitalp | Student 3: TabNet and analysis | TabNet, required figures, model comparison | Explains the TabNet, figures and comparison code |

## Data

The data comes from the [Richter's Predictor](https://www.drivendata.org/competitions/57/nepal-earthquake/) competition on DrivenData. We use all 260,601 buildings.

| Class | Meaning | Buildings | Share |
|---|---|---|---|
| Low | Low damage | 25,124 | 9.6% |
| Medium | Medium damage | 148,259 | 56.9% |
| Severe | Near-complete destruction | 87,218 | 33.5% |

## Results

The test set has 52,121 buildings.

| Model | macro-F1 | weighted-F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|
| Most frequent class | 0.242 | 0.413 | 0.500 | 0.333 |
| Random | 0.330 | 0.443 | 0.498 | 0.333 |
| Perceptron | 0.680 | 0.715 | 0.851 | 0.731 |
| TabNet | 0.696 | 0.733 | 0.870 | 0.754 |
| **LightGBM** | **0.713** | **0.745** | **0.883** | **0.782** |

### Three stages

| Stage | Test buildings | LightGBM macro-F1 | LightGBM ROC-AUC | Perceptron macro-F1 |
|---|---|---|---|---|
| 1) 100k buildings | 20,000 | 0.693 | 0.868 | 0.666 |
| 2) 100k buildings + region info from 260k buildings | 20,000 | 0.703 | 0.878 | 0.677 |
| 3) 260k buildings | 52,121 | 0.713 | 0.883 | 0.680 |

The third stage uses a different test set from the first two, so the last improvement was not measured on the same buildings.

## Assignment requirements

| Requirement | Ours |
|---|---|
| At least 20,000 rows | 260,601 buildings |
| At least 20 features, at least 30% categorical | 38 features, 87% categorical |
| At least 5% missing values | 6.35% with a MAR mechanism |
| Compare advanced imputation with a simple method | Simple, KNN and MICE. MICE was chosen |
| At least 3 classes or 1:3 imbalance | 3 classes |
| 2 synthetic data methods | SMOTENC and CTGAN |
| Synthetic data quality | KS, Wasserstein, correlation difference, TSTR and TRTR |
| Models | Perceptron, LightGBM + Optuna, TabNet |
| Metrics | Macro/weighted F1, ROC-AUC, PR-AUC |

The 6 required figures are in `figures/`:

1. Missing value heatmap and dendrogram: `01_missing_heatmap.png`, `01_missing_dendrogram.png`
2. Real vs. synthetic distributions: `03_real_vs_synthetic.png`
3. Correlation difference: `03_corr_diff.png`
4. TabNet masks and LightGBM feature importance: `05_fig4a_importance.png`, `05_fig4b_masks.png`, `05_fig4c_mask_by_class.png`
5. ROC and precision-recall curves: `06_fig5_roc_pr.png`
6. Confusion matrices: `06_fig6_confusion.png`

## Notebooks

Run the notebooks in order.

| Notebook | What it does |
|---|---|
| `01_data_cleaning.ipynb` | Quality checks and missing value injection |
| `02_preprocessing_mvi.ipynb` | Train/test split, region features, imputation comparison, encoding and scaling |
| `03_synthetic_data.ipynb` | SMOTENC and CTGAN, quality metrics, TSTR/TRTR |
| `04_perceptron_lightgbm.ipynb` | Perceptron, library comparison, LightGBM + Optuna, threshold tuning |
| `05_tabnet.ipynb` | TabNet training and attention masks |
| `06_evaluation.ipynb` | Comparison of the three models |

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # if you have no GPU
pip install -r requirements.txt
```

The data files are not in the repo. Sign up for free on DrivenData, download `train_values.csv` and `train_labels.csv`, and put them in `data/raw/`.

A GPU is not required, but it speeds up KNN imputation and CTGAN a lot. On a GPU, CTGAN training took 41 minutes and the Optuna search took 51 minutes.

## Shared rules

- We use `RANDOM_STATE = 42` everywhere.
- We never pick settings by looking at the test set. Choices are made on the validation set or with cross-validation.
- Imputers, encoders, scalers and synthetic data generators are only `fit` on the training data.
- Every model saves its test predictions to `models/preds/` in the same format: `building_id`, `y_true`, `y_pred` and a `score_*` column per class.

## Folder structure

```
data/raw/          downloaded data, not in the repo
data/processed/    data produced by the notebooks, not in the repo
docs/              assignment and group info
figures/           figures
models/            model settings and test predictions
notebooks/         notebooks 01 to 06
reports/           result tables
slides/            presentation
src/               shared code used by the notebooks
```
