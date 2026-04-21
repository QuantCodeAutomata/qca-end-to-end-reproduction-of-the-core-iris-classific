# Experiment Results

**Generated:** 2026-04-21T22:42:30

---

## Experiment 1: End-to-End Iris Classification Workflow

**Status:** PASS

| Metric | Value |
|--------|-------|
| Accuracy (score) | 0.9737 |
| Accuracy (metric) | 0.9737 |
| Scores agree | True |
| Train samples | 112 |
| Test samples | 38 |
| random_state | 32 |
| test_size | default (0.25) |
| n_neighbors | 5 |
| sklearn version | 1.5.1 |

**Classification Report:**
```
              precision    recall  f1-score   support

      setosa       1.00      1.00      1.00        16
  versicolor       0.92      1.00      0.96        11
   virginica       1.00      0.91      0.95        11

    accuracy                           0.97        38
   macro avg       0.97      0.97      0.97        38
weighted avg       0.98      0.97      0.97        38

```

![Confusion Matrix](exp1_confusion_matrix.png)


---

## Experiment 2: Synthetic Matrix API Validation (18×52)

**Status:** PASS

| Metric | Value |
|--------|-------|
| Tests passed | 5 / 5 |
| Matrix shape | (18, 52) |
| Distribution | standard_normal |

**Smoke Test Results:**

- [PASS] `StandardScaler.fit_transform` — Row count preserved; dtype float64
- [PASS] `KNeighborsClassifier.fit+predict` — Predicted 18 labels
- [PASS] `LinearRegression.fit+predict` — Predicted 18 continuous values
- [PASS] `PCA(n_components=5).fit_transform` — Explained variance ratio sum: 0.5299
- [PASS] `KMeans(n_clusters=3).fit_predict` — Unique clusters: 3


---

## Experiment 3: Preprocessing Components Validation

**Status:** PASS

| Metric | Value |
|--------|-------|
| Tests passed | 6 / 6 |

**Test Results:**

- [PASS] `standardization`
- [PASS] `normalization`
- [PASS] `binarization`
- [PASS] `label_encoding`
- [PASS] `imputation`
- [PASS] `polynomial_features`

**Unresolved OCR items:** ["Binarizer threshold (OCR: '0.92(52)')"]


---

## Experiment 4: Supervised Estimators Validation

**Status:** PASS

| Estimator | Task | Metric | Value |
|-----------|------|--------|-------|
| KNeighborsClassifier | classification | Accuracy | 0.9737 |
| SVC | classification | Accuracy | 0.9737 |
| GaussianNB | classification | Accuracy | 1.0000 |
| LinearRegression | regression | R² | 0.9767 |
| LinearRegression | regression | MAE | 16.9591 |
| LinearRegression | regression | MSE | 467.7251 |

---

## Experiment 5: Unsupervised Estimators (PCA + KMeans)

**Status:** PASS

| Component | Metric | Value |
|-----------|--------|-------|
| PCA primary (n_components=0.95) | Components retained | 2 |
| PCA primary | Explained variance | 0.9777 |
| PCA alternative (n_components=8) | Components actual | 4 |
| PCA alternative | Explained variance | 1.0000 |
| KMeans (n_clusters=5, rs=8) | Unique clusters | 5 |
| KMeans | Inertia | 46.4722 |
| KMeans | Adjusted Rand Index | 0.6155 |
| KMeans | Homogeneity | 0.8309 |
| KMeans | V-measure | 0.6979 |

![PCA Explained Variance](exp5_pca_variance.png)


---

## Experiment 6: Evaluation Metrics, CV, and Hyperparameter Search

**Status:** PASS

| Block | Metric | Value |
|-------|--------|-------|
| Classification | Accuracy | 0.9737 |
| Regression | MAE | 16.9591 |
| Regression | MSE | 467.7251 |
| Regression | R² | 0.9767 |
| Clustering | Adjusted Rand Index | 0.7302 |
| Clustering | Homogeneity | 0.7515 |
| Clustering | V-measure | 0.7582 |
| Cross-validation | Mean score (cv=5) | 0.9600 ± 0.0249 |
| GridSearchCV | Best CV score | 0.9557 |
| GridSearchCV | Best params | {'n_neighbors': 11} |
| RandomizedSearchCV (n_iter=8, rs=5) | Best CV score | 0.9557 |
| RandomizedSearchCV | Best params | {'n_neighbors': 11} |

![CV Fold Scores](exp6_cv_scores.png)


---

## Experiment 7: OCR Reconstruction and Version-Compatibility Audit

**Status:** PASS

| Metric | Value |
|--------|-------|
| Total OCR mappings | 23 |
| High confidence | 17 |
| Medium confidence | 5 |
| Low confidence | 1 |
| Unresolved | 2 |
| Object probes passed | 27 / 27 |

**Unresolved OCR Items:**

- **Binarizer threshold**: `0.92(52)` — Cannot reliably decode; using 0.5 as placeholder.
- **PCA parameter list**: `PCA(n, components=8, 95)` — Two interpretations implemented; primary is n_components=0.95.
- **Cross-validation fold count**: `cv argument (corrupted)` — cv=5 used as sklearn default; source text not recoverable.
- **GridSearchCV parameter grid**: `parameter grid (corrupted)` — {'n_neighbors': [3,5,7,9,11]} used as operational reconstruction.
- **RandomizedSearchCV parameter distributions**: `parameter distributions (corrupted)` — {'n_neighbors': range(1,21)} used as operational reconstruction.


---

## Overall Summary

| Experiment | Status |
|------------|--------|
| exp1 | PASS |
| exp2 | PASS |
| exp3 | PASS |
| exp4 | PASS |
| exp5 | PASS |
| exp6 | PASS |
| exp7 | PASS |

*All experiments executed at 2026-04-21T22:42:30*
