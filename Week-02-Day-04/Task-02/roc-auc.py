# WEEK 2 - DAY 4

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from sklearn.metrics import (
    roc_curve,
    roc_auc_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    f1_score
)


# STEP 1: CREATE IMBALANCED DATASET

X, y = make_classification(
    n_samples=2000,
    n_features=10,
    n_informative=5,
    n_redundant=2,
    n_classes=2,
    weights=[0.95, 0.05],
    random_state=42
)

print("Dataset created successfully!")
print("Class distribution:", np.bincount(y))


# STEP 2: SPLIT DATASET

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# STEP 3: CREATE THREE MODELS

negative = np.sum(y_train == 0)
positive = np.sum(y_train == 1)

models = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            class_weight="balanced",
            random_state=42
        ))
    ]),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced",
        random_state=42
    ),

    "XGBoost": XGBClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=3,
        scale_pos_weight=negative / positive,
        eval_metric="logloss",
        random_state=42
    )
}


# STEP 4: TRAIN MODELS AND GET PROBABILITIES

results = {}
probabilities = {}

for name, model in models.items():

    print(f"\nTraining {name}...")

    model.fit(X_train, y_train)

    proba = model.predict_proba(X_test)[:, 1]

    probabilities[name] = proba

    auc = roc_auc_score(y_test, proba)

    predictions = (proba >= 0.5).astype(int)

    f1 = f1_score(y_test, predictions, zero_division=0)

    results[name] = {
        "AUC": auc,
        "F1": f1
    }

    print(f"{name} AUC: {auc:.4f}")
    print(f"{name} F1 Score: {f1:.4f}")


# STEP 5: PLOT ROC CURVES

plt.figure(figsize=(9, 6))

for name, proba in probabilities.items():

    fpr, tpr, thresholds = roc_curve(y_test, proba)

    auc = roc_auc_score(y_test, proba)

    plt.plot(
        fpr,
        tpr,
        label=f"{name} (AUC = {auc:.3f})"
    )

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Classifier"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate (Recall)")
plt.title("ROC Curve Comparison")

plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("roc_curve.png")
plt.show()


# STEP 6: FIND BEST THRESHOLD

def best_threshold(y_true, proba, min_recall):

    precision, recall, thresholds = precision_recall_curve(
        y_true,
        proba
    )

    best_t = None
    best_precision = -1

    for i, threshold in enumerate(thresholds):

        if recall[i] >= min_recall:

            if precision[i] > best_precision:

                best_precision = precision[i]
                best_t = threshold

    return best_t, best_precision


print("\n========== THRESHOLD SELECTION ==========")

for name, proba in probabilities.items():

    threshold, precision = best_threshold(
        y_test,
        proba,
        min_recall=0.80
    )

    if threshold is not None:

        predictions = (proba >= threshold).astype(int)

        actual_recall = recall_score(
            y_test,
            predictions,
            zero_division=0
        )

        print(f"\nModel: {name}")
        print(f"Best Threshold: {threshold:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {actual_recall:.4f}")

    else:
        print(f"\n{name}: No threshold achieves 80% recall.")


# STEP 7: PLOT PRECISION-RECALL CURVES

plt.figure(figsize=(9, 6))

for name, proba in probabilities.items():

    precision, recall, thresholds = precision_recall_curve(
        y_test,
        proba
    )

    plt.plot(
        recall,
        precision,
        label=name
    )

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve Comparison")

plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("precision_recall_curve.png")
plt.show()


# STEP 8: MODEL COMPARISON TABLE

results_df = pd.DataFrame(results).T

print("\n========== MODEL COMPARISON ==========")

print(results_df.round(4))

results_df.to_csv("model_comparison.csv")


# STEP 9: FOUR-LINE EXPLANATION

print("\n========== F1 VS AUC ==========")

print("1. Use F1 when you need a balance between precision and recall.")
print("2. F1 is useful when false positives and false negatives matter.")
print("3. Use ROC-AUC to evaluate how well a model separates classes.")
print("4. AUC compares ranking performance across different thresholds.")


# STEP 10: FINAL CONCLUSION

print("\n========== FINAL CONCLUSION ==========")

print(
    "For imbalanced data, the Precision-Recall curve "
    "is generally more informative than the ROC curve."
)

print("\nTASK 2 COMPLETED SUCCESSFULLY!")
