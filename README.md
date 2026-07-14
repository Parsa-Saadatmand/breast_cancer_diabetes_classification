# Breast Cancer & Diabetes Classification

Two binary classification problems, two very different challenges. Breast cancer diagnosis is a clean, well-behaved dataset where several models hit near-perfect scores — diabetes prediction is messier, imbalanced, and needed more work to get right. Doing both side by side made the contrast pretty clear: model choice matters way less than most people think, and data quality/balance matters way more.

## Part 1 — Breast Cancer (Wisconsin dataset)

Using scikit-learn's built-in breast cancer dataset (569 samples, 30 features, malignant vs. benign), five classifiers were trained and compared:

- Logistic Regression (scaled)
- Linear SVM
- RBF-kernel SVM (grid-searched over `C` and `gamma`)
- KNN (grid-searched over `n_neighbors` and distance metric)
- Decision Tree (grid-searched over `max_depth`, `min_samples_leaf`, `min_samples_split`)
- Random Forest (grid-searched over `n_estimators`, `max_depth`, `max_features`)

Distance/gradient-based models (LogReg, SVM, KNN) go through a `StandardScaler` pipeline; tree-based models skip scaling since they're invariant to it. Every model easily clears F1 > 0.80 on this dataset, with Random Forest coming out on top — the confusion matrix for it is included in the notebook.

## Part 2 — Diabetes (Pima Indians dataset)

A noisier problem. A handful of columns (`Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, `BMI`) use `0` to mean "missing" rather than an actual zero, which isn't physiologically possible — those get imputed with the column median instead. The positive class (diabetes) is also only about 35% of the data, so the pipeline includes:

- **SMOTE**, applied only inside the training folds, to balance the classes without leaking synthetic samples into validation
- **XGBoost**, tuned via `RandomizedSearchCV` (50 iterations, stratified 5-fold CV) over depth, learning rate, subsampling, and regularization params
- **Threshold tuning** — instead of using the default 0.5 cutoff, the best F1-maximizing threshold is found using out-of-fold predictions on the training set, then locked in and applied to the test set

This last step matters more than it looks: on an imbalanced dataset, the default threshold is rarely the right one, and tuning it properly (on training data, not test data) gives a real F1 boost without any data leakage.

## Regularizing decision trees

Since decision trees are the classifier most prone to overfitting in this notebook, three regularization techniques are used and explained:

1. **Limiting `max_depth`** — keeps the tree from encoding overly specific rules
2. **Raising `min_samples_leaf` / `min_samples_split`** — stops splits from being made on tiny, noisy subsets
3. **Cost-complexity pruning (`ccp_alpha`)** — grows the full tree, then prunes back branches whose complexity isn't earning its keep

## Running it

```bash
pip install -r requirements.txt
jupyter notebook breast_cancer_diabetes_classification.ipynb
```

The breast cancer dataset loads directly from scikit-learn — no download needed. The diabetes dataset is pulled from a public GitHub CSV inside the notebook, so no manual setup there either.

## Stack

pandas, numpy, scikit-learn, imbalanced-learn (SMOTE), xgboost, matplotlib, seaborn
