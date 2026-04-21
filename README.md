# End-to-End Reproduction of the Core Iris Classification Workflow

Reproduction and validation of the scikit-learn cheat sheet's instructional
workflow, reconstructed from OCR-degraded source material.

## Overview

Seven experiments validate the cheat sheet's claims about supervised learning,
preprocessing, unsupervised learning, evaluation metrics, and model selection.

| Experiment | Description |
|------------|-------------|
| Exp 1 | End-to-end Iris KNN pipeline (random_state=32, n_neighbors=5) |
| Exp 2 | Synthetic (18×52) matrix API smoke tests |
| Exp 3 | Preprocessing components (StandardScaler, Normalizer, Binarizer, LabelEncoder, SimpleImputer, PolynomialFeatures) |
| Exp 4 | Supervised estimators (KNN, SVC, GaussianNB, LinearRegression) |
| Exp 5 | Unsupervised estimators (PCA + KMeans n_clusters=5, random_state=8) |
| Exp 6 | Evaluation metrics, cross-validation, GridSearchCV, RandomizedSearchCV |
| Exp 7 | OCR reconstruction log and version-compatibility audit |

## Environment

- Python 3.12.13
- scikit-learn 1.5.1
- numpy 1.26.4
- pandas 2.2.2

## Usage

```bash
# Install dependencies
pip install -r requirements.txt

# Run all experiments
python run_all_experiments.py

# Run tests
pytest tests/ -v

# Results are saved to results/RESULTS.md
```

## Results

After running, see `results/RESULTS.md` for all metrics and outcomes.

## Key OCR Reconstructions

| OCR Token | Interpreted As | Confidence |
|-----------|---------------|------------|
| `allearn` | `sklearn` | High |
| `train_best_split` | `train_test_split` | High |
| `X_best` / `y_best` | `X_test` / `y_test` | High |
| `datasets (add_iris)` | `datasets.load_iris()` | High |
| `GaussianBB` | `GaussianNB` | High |
| `PCA(n, components=8, 95)` | `PCA(n_components=0.95)` | Medium |
| Binarizer threshold `0.92(52)` | `threshold=0.5` | Low |
