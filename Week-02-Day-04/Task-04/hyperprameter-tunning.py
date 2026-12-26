# TASK 2: HYPERPARAMETER TUNING

import time
import pandas as pd

from sklearn.datasets import make_classification
from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    RandomizedSearchCV
)

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)


# STEP 1: CREATE DATASET

print("Creating classification dataset...")

X, y = make_classification(
    n_samples=1500,
    n_features=10,
    n_informative=5,
    n_redundant=2,
    weights=[0.90, 0.10],
    random_state=42
)

print("Dataset created successfully!")
print("Dataset shape:", X.shape)


# STEP 2: SPLIT DATASET

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))


# STEP 3: CREATE RANDOM FOREST MODEL

rf_model = RandomForestClassifier(
    random_state=42,
    n_jobs=1,
    class_weight="balanced"
)


# STEP 4: GRID SEARCH CV

print("\n========== GRID SEARCH CV ==========")

param_grid = {
    "n_estimators": [100, 150],
    "max_depth": [None, 10, 20],
    "min_samples_leaf": [1, 2]
}

grid_search = GridSearchCV(
    estimator=rf_model,
    param_grid=param_grid,
    cv=5,
    scoring="f1",
    n_jobs=-1,
    verbose=1
)

start_time = time.time()

grid_search.fit(X_train, y_train)

grid_time = time.time() - start_time

print("\nGrid Search Best Parameters:")
print(grid_search.best_params_)

print("\nGrid Search Best F1 Score:")
print(grid_search.best_score_)

print(f"\nGrid Search Time: {grid_time:.2f} seconds")


# STEP 5: RANDOMIZED SEARCH CV

print("\n========== RANDOMIZED SEARCH CV ==========")

param_distributions = {
    "n_estimators": [100, 150, 200, 250],
    "max_depth": [None, 5, 10, 15, 20, 25],
    "min_samples_leaf": [1, 2, 3, 4, 5],
    "min_samples_split": [2, 5, 10, 15],
    "max_features": ["sqrt", "log2", None]
}

random_search = RandomizedSearchCV(
    estimator=rf_model,
    param_distributions=param_distributions,
    n_iter=20,
    cv=5,
    scoring="f1",
    random_state=42,
    n_jobs=-1,
    verbose=1
)

start_time = time.time()

random_search.fit(X_train, y_train)

random_time = time.time() - start_time

print("\nRandomized Search Best Parameters:")
print(random_search.best_params_)

print("\nRandomized Search Best F1 Score:")
print(random_search.best_score_)

print(f"\nRandomized Search Time: {random_time:.2f} seconds")


# STEP 6: COMPARE BOTH SEARCH METHODS

print("\n========== SEARCH COMPARISON ==========")

comparison = pd.DataFrame({
    "Method": ["Grid Search", "Randomized Search"],
    "Best F1 Score": [
        grid_search.best_score_,
        random_search.best_score_
    ],
    "Time (seconds)": [
        grid_time,
        random_time
    ]
})

print(comparison.round(4))

comparison.to_csv(
    "hyperparameter_comparison.csv",
    index=False
)


# STEP 7: DISPLAY GRID SEARCH CV RESULTS

print("\n========== GRID SEARCH CV RESULTS ==========")

grid_results = pd.DataFrame(grid_search.cv_results_)

grid_results = grid_results[
    [
        "params",
        "mean_test_score",
        "std_test_score",
        "rank_test_score"
    ]
]

print(grid_results.head(10))

grid_results.to_csv(
    "grid_search_results.csv",
    index=False
)


# STEP 8: DISPLAY RANDOMIZED SEARCH CV RESULTS

print("\n========== RANDOMIZED SEARCH CV RESULTS ==========")

random_results = pd.DataFrame(random_search.cv_results_)

random_results = random_results[
    [
        "params",
        "mean_test_score",
        "std_test_score",
        "rank_test_score"
    ]
]

print(random_results.head(10))

random_results.to_csv(
    "random_search_results.csv",
    index=False
)


# STEP 9: SELECT BEST MODEL

if grid_search.best_score_ >= random_search.best_score_:

    best_model = grid_search.best_estimator_

    best_method = "Grid Search"

else:

    best_model = random_search.best_estimator_

    best_method = "Randomized Search"


print("\nBest Method:", best_method)


# STEP 10: FINAL TEST SET EVALUATION

print("\n========== FINAL TEST EVALUATION ==========")

# Test set is evaluated only after tuning is complete.

y_pred = best_model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))

print("Precision:", precision_score(
    y_test, y_pred, zero_division=0
))

print("Recall:", recall_score(
    y_test, y_pred, zero_division=0
))

print("F1 Score:", f1_score(
    y_test, y_pred, zero_division=0
))

print("\nClassification Report:")

print(classification_report(
    y_test,
    y_pred,
    zero_division=0
))


# STEP 11: WHY NOT TUNE ON TEST DATA?

print("\n========== WHY NOT TUNE ON TEST DATA? ==========")

print("1. Test data must remain unseen during model selection.")

print("2. Tuning on test data causes data leakage and overfitting.")

print("3. A separate test set gives an unbiased final evaluation.")


# STEP 12: FINAL MESSAGE

print("\nTASK 2 COMPLETED SUCCESSFULLY!")
