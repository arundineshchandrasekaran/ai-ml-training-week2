# TASK 1: METRICS ON IMBALANCED DATA

import numpy as np

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)
from sklearn.linear_model import LogisticRegression


# STEP 1: CREATE IMBALANCED DATASET

X, y = make_classification(
    n_samples=1000,
    n_features=10,
    n_informative=5,
    n_redundant=2,
    n_classes=2,
    weights=[0.95, 0.05],
    random_state=42
)

print("Dataset created successfully!")
print("Total samples:", len(y))
print("Class distribution:")
print(np.bincount(y))


# STEP 2: SPLIT THE DATASET

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# STEP 3: MAJORITY CLASS MODEL

majority_class = np.bincount(y_train).argmax()

majority_predictions = np.full(
    len(y_test),
    majority_class
)

print("\n========== MAJORITY CLASS MODEL ==========")

print("Accuracy:",
      accuracy_score(y_test, majority_predictions))

print("Precision:",
      precision_score(y_test, majority_predictions, zero_division=0))

print("Recall:",
      recall_score(y_test, majority_predictions, zero_division=0))

print("F1 Score:",
      f1_score(y_test, majority_predictions, zero_division=0))


# STEP 4: LOGISTIC REGRESSION

model = LogisticRegression(random_state=42)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("\n========== LOGISTIC REGRESSION ==========")

print("\nClassification Report:")

print(classification_report(y_test, y_pred, zero_division=0))

print("Confusion Matrix:")

cm = confusion_matrix(y_test, y_pred)

print(cm)


# STEP 5: EXPLAIN CONFUSION MATRIX

tn, fp, fn, tp = cm.ravel()

print("\n========== CONFUSION MATRIX EXPLANATION ==========")

print("True Negative (TN):", tn)
print("False Positive (FP):", fp)
print("False Negative (FN):", fn)
print("True Positive (TP):", tp)


# STEP 6: LOGISTIC REGRESSION WITH BALANCED CLASS WEIGHT

balanced_model = LogisticRegression(
    class_weight="balanced",
    random_state=42
)

balanced_model.fit(X_train, y_train)

balanced_predictions = balanced_model.predict(X_test)

print("\n========== BALANCED LOGISTIC REGRESSION ==========")

print("Accuracy:",
      accuracy_score(y_test, balanced_predictions))

print("Precision:",
      precision_score(y_test, balanced_predictions, zero_division=0))

print("Recall:",
      recall_score(y_test, balanced_predictions, zero_division=0))

print("F1 Score:",
      f1_score(y_test, balanced_predictions, zero_division=0))


# STEP 7: COMPARE BOTH MODELS

print("\n========== MODEL COMPARISON ==========")

print("Metric       | Normal Model | Balanced Model")

print(
    f"Accuracy     | "
    f"{accuracy_score(y_test, y_pred):.4f}       | "
    f"{accuracy_score(y_test, balanced_predictions):.4f}"
)

print(
    f"Precision    | "
    f"{precision_score(y_test, y_pred, zero_division=0):.4f}       | "
    f"{precision_score(y_test, balanced_predictions, zero_division=0):.4f}"
)

print(
    f"Recall       | "
    f"{recall_score(y_test, y_pred, zero_division=0):.4f}       | "
    f"{recall_score(y_test, balanced_predictions, zero_division=0):.4f}"
)

print(
    f"F1 Score     | "
    f"{f1_score(y_test, y_pred, zero_division=0):.4f}       | "
    f"{f1_score(y_test, balanced_predictions, zero_division=0):.4f}"
)

print("\nTASK 1 COMPLETED SUCCESSFULLY!")
