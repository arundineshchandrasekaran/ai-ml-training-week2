
import numpy as np
import pandas as pd

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score

# STEP 1: Load the breast cancer dataset

data = load_breast_cancer()

X = data.data
y = data.target

print("Dataset Shape:", X.shape)

# STEP 2: Cross-validation using cv=5


model = Pipeline([
    ("scaler", StandardScaler()),
    ("logistic", LogisticRegression(max_iter=10000))
])

cv_scores = cross_val_score(
    model,
    X,
    y,
    cv=5,
    scoring="accuracy"
)

print("\nCross-Validation Results:")
print("CV Scores:", np.round(cv_scores, 4))
print("Mean Accuracy:", round(cv_scores.mean(), 4))
print("Standard Deviation:", round(cv_scores.std(), 4))

# STEP 3: Split the dataset into training and testing

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# STEP 4: Demonstrate DATA LEAKAGE
# WRONG METHOD

wrong_scaler = StandardScaler()

X_scaled_wrong = wrong_scaler.fit_transform(X)

# Split the already scaled dataset
X_train_wrong, X_test_wrong, y_train_wrong, y_test_wrong = (
    train_test_split(
        X_scaled_wrong,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )
)

wrong_model = LogisticRegression(max_iter=10000)

wrong_model.fit(X_train_wrong, y_train_wrong)

wrong_predictions = wrong_model.predict(X_test_wrong)

wrong_accuracy = accuracy_score(
    y_test_wrong,
    wrong_predictions
)

print("\nWRONG METHOD - Data Leakage:")
print("Test Accuracy:", round(wrong_accuracy, 4))

# STEP 5: Correct method


correct_scaler = StandardScaler()

# Fit only on training data
X_train_correct = correct_scaler.fit_transform(X_train)

# Transform test data using the same scaler
X_test_correct = correct_scaler.transform(X_test)

correct_model = LogisticRegression(max_iter=10000)

correct_model.fit(X_train_correct, y_train)

correct_predictions = correct_model.predict(X_test_correct)

correct_accuracy = accuracy_score(
    y_test,
    correct_predictions
)

print("\nCORRECT METHOD - No Data Leakage:")
print("Test Accuracy:", round(correct_accuracy, 4))

# STEP 6: Compare both methods


comparison = pd.DataFrame({
    "Method": [
        "Wrong - Data Leakage",
        "Correct - No Leakage"
    ],
    "Test Accuracy": [
        wrong_accuracy,
        correct_accuracy
    ]
})

print("\nAccuracy Comparison:")
print(comparison.to_string(index=False))

# STEP 7: Supervised vs Unsupervised

print("\nLearning Type Classification:")

examples = {
    "Spam Detection": "Supervised",
    "Customer Segmentation": "Unsupervised",
    "House Price Prediction": "Supervised",
    "Anomaly Detection": "Unsupervised"
}

for example, learning_type in examples.items():
    print(f"{example}: {learning_type}")

# STEP 8: Machine Learning Workflow

print("\nMachine Learning Workflow:")

print("1. Collect - Gather the required data.")
print("2. Clean - Remove errors and handle missing values.")
print("3. Split - Divide data into training and testing sets.")
print("4. Train - Teach the model using training data.")
print("5. Evaluate - Measure model performance.")
print("6. Improve - Tune the model to get better results.")
print("7. Deploy - Make the model available for real-world use.")


# BONUS: Target Leakage


print("\nBONUS - Target Leakage Example:")

print(
    "If cancelled_date is used to predict customer churn, "
    "the model may already know that the customer cancelled."
)

print(
    "We should remove cancelled_date from the input features "
    "when predicting future churn."
)