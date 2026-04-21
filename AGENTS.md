# Repository: qca-end-to-end-reproduction-of-the-core-iris-classific

## Purpose
End-to-end reproduction of the core Iris classification workflow from an OCR-degraded scikit-learn cheat sheet.
Seven experiments validate the cheat sheet's instructional claims about supervised learning, preprocessing,
unsupervised learning, evaluation metrics, and model selection.

## Environment
- Python: 3.12.13
- scikit-learn: 1.5.1
- numpy: 1.26.4
- pandas: 2.2.2

## Repository Structure
```
src/
  exp1_iris_workflow.py       - End-to-end Iris KNN pipeline
  exp2_synthetic_matrix.py    - Synthetic (18,52) matrix API smoke tests
  exp3_preprocessing.py       - Preprocessing components validation
  exp4_supervised_estimators.py - LinearRegression, SVC, GaussianNB, KNN
  exp5_unsupervised.py        - PCA + KMeans validation
  exp6_evaluation_metrics.py  - Metrics, CV, GridSearch, RandomizedSearch
  exp7_ocr_reconstruction.py  - OCR ambiguity log and version audit
tests/
  test_exp*.py                - pytest tests for each experiment
run_all_experiments.py        - Master runner, saves results/RESULTS.md
results/
  RESULTS.md                  - Generated metrics and outcomes
```

## Key Parameters (from cheat sheet)
- Exp1: random_state=32, n_neighbors=5, test_size=default (0.25 in sklearn 1.5.1)
- Exp5: KMeans n_clusters=5, random_state=8; PCA primary: n_components=0.95
- Exp6: RandomizedSearchCV n_iter=8, random_state=5

## Notes
- All OCR ambiguities are logged in exp7_ocr_reconstruction.py
- Context7 confirmed sklearn covers all needed functionality; no custom ML algorithms needed
- Results saved to results/ directory after running run_all_experiments.py
