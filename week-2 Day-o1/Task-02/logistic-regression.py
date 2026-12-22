
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer, load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score


# ==================================================
# PART 1: BINARY LOGISTIC REGRESSION
# Breast Cancer Dataset
# ==================================================

# STEP 1: Load the dataset

cancer = load_breast_cancer()

X = cancer.data
y = cancer.target

print("BREAST CANCER DATASET")
print("Dataset Shape:", X.shape)
print("Classes:", cancer.target_names)


# STEP 2: Split dataset into training and testing

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# STEP 3: Create and train Logistic Regression

binary_model = Pipeline([
    ("scaler", StandardScaler()),
    ("logistic", LogisticRegression(max_iter=10000))
])

binary_model.fit(X_train, y_train)


# STEP 4: Predict and calculate accuracy

predictions = binary_model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\nBINARY LOGISTIC REGRESSION")
print("Test Accuracy:", round(accuracy, 4))


# STEP 5: Get probabilities for first 5 test rows

probabilities = binary_model.predict_proba(X_test[:5])

predictions_first5 = binary_model.predict(X_test[:5])

probability_table = pd.DataFrame(
    probabilities,
    columns=[
        f"Probability of {name}"
        for name in cancer.target_names
    ]
)

probability_table["Predicted Class"] = predictions_first5
probability_table["Actual Class"] = y_test[:5]

print("\nFIRST 5 TEST ROWS - PROBABILITIES")
print(probability_table.to_string(index=False))


# STEP 6: Change threshold from 0.5 to 0.3

# Probability of class 1 (Benign)
class_1_probabilities = binary_model.predict_proba(X_test)[:, 1]

# Default threshold = 0.5
predictions_05 = (class_1_probabilities >= 0.5).astype(int)

# Changed threshold = 0.3
predictions_03 = (class_1_probabilities >= 0.3).astype(int)

print("\nTHRESHOLD COMPARISON")

comparison = pd.DataFrame({
    "Actual": y_test[:10],
    "Prediction_0.5": predictions_05[:10],
    "Prediction_0.3": predictions_03[:10]
})

print(comparison.to_string(index=False))

print("\nNumber of Class 1 Predictions:")
print("Threshold 0.5:", np.sum(predictions_05 == 1))
print("Threshold 0.3:", np.sum(predictions_03 == 1))

changed = np.sum(predictions_05 != predictions_03)

print("Changed Predictions:", changed)


# ==================================================
# PART 2: MULTI-CLASS LOGISTIC REGRESSION
# IRIS DATASET
# ==================================================

# STEP 7: Load Iris dataset

iris = load_iris()

X_iris = iris.data
y_iris = iris.target

print("\nIRIS DATASET")
print("Dataset Shape:", X_iris.shape)
print("Classes:", iris.target_names)


# STEP 8: Split Iris dataset

X_iris_train, X_iris_test, y_iris_train, y_iris_test = (
    train_test_split(
        X_iris,
        y_iris,
        test_size=0.20,
        random_state=42,
        stratify=y_iris
    )
)


# STEP 9: Train multiclass Logistic Regression

multi_model = Pipeline([
    ("scaler", StandardScaler()),
    ("logistic", LogisticRegression(max_iter=10000))
])

multi_model.fit(X_iris_train, y_iris_train)


# STEP 10: Predict probabilities for 3 flowers

iris_probabilities = multi_model.predict_proba(X_iris_test[:3])

iris_predictions = multi_model.predict(X_iris_test[:3])

iris_table = pd.DataFrame(
    iris_probabilities,
    columns=[
        f"Probability of {name}"
        for name in iris.target_names
    ]
)

iris_table["Predicted Class"] = [
    iris.target_names[i] for i in iris_predictions
]

iris_table["Actual Class"] = [
    iris.target_names[i] for i in y_iris_test[:3]
]

print("\nIRIS - MULTI-CLASS PROBABILITY TABLE")
print(iris_table.to_string(index=False))


# ==================================================
# PART 3: BONUS CHALLENGE
# Threshold vs Positive Predictions
# ==================================================

thresholds = np.arange(0.1, 1.0, 0.1)

positive_counts = []

for threshold in thresholds:

    threshold_predictions = (
        class_1_probabilities >= threshold
    ).astype(int)

    positive_count = np.sum(threshold_predictions == 1)

    positive_counts.append(positive_count)


print("\nBONUS - POSITIVE PREDICTIONS")

for threshold, count in zip(thresholds, positive_counts):
    print(f"Threshold {threshold:.1f}: {count} positive predictions")


# Plot the results

plt.figure(figsize=(8, 5))

plt.plot(
    thresholds,
    positive_counts,
    marker="o"
)

plt.xlabel("Decision Threshold")
plt.ylabel("Number of Positive Predictions")

plt.title("Threshold vs Positive Predictions")

plt.xticks(thresholds)

plt.grid(True)

plt.tight_layout()

plt.savefig("threshold_predictions.png")

plt.show()


# ==================================================
# PART 4: EXPLANATION
# ==================================================

print("\nWHY ARE PROBABILITIES USEFUL?")

print("1. Probabilities show how confident the model is.")
print("2. They help us choose different decision thresholds.")
print("3. They help us make better decisions when mistakes have different costs.")