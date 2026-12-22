
# TASK 3 - XGBOOST


import os
import pandas as pd
import matplotlib.pyplot as plt

from xgboost import XGBClassifier
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


# STEP 1: CREATE OUTPUT FOLDER

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

os.makedirs(OUTPUT_DIR, exist_ok=True)


# STEP 2: LOAD BREAST CANCER DATASET

cancer = load_breast_cancer()

X = cancer.data
y = cancer.target

feature_names = cancer.feature_names

print("\nBreast Cancer Dataset Loaded Successfully")
print("Total Records:", X.shape[0])
print("Total Features:", X.shape[1])


# STEP 3: SPLIT DATA INTO TRAIN,
# VALIDATION AND TEST DATA

X_train_full, X_test, y_train_full, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_full,
    y_train_full,
    test_size=0.25,
    random_state=42,
    stratify=y_train_full
)

print("\nTraining Records:", len(X_train))
print("Validation Records:", len(X_val))
print("Testing Records:", len(X_test))


# STEP 4: TEST DIFFERENT LEARNING RATES

learning_rates = [
    (0.3, 100),
    (0.1, 300),
    (0.03, 600)
]

results = []

trained_models = {}

print("\n--- XGBOOST MODEL COMPARISON ---")

for learning_rate, number_of_trees in learning_rates:

    print("\nTraining Model")
    print("Learning Rate:", learning_rate)
    print("Number of Trees:", number_of_trees)

    model = XGBClassifier(
        n_estimators=number_of_trees,
        learning_rate=learning_rate,
        max_depth=3,
        random_state=42,
        eval_metric="logloss",
        early_stopping_rounds=20,
        n_jobs=-1
    )

    # TRAIN WITH VALIDATION DATA

    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        verbose=False
    )

    # PREDICT TEST DATA

    predictions = model.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    best_iteration = model.best_iteration

    print("Best Iteration:", best_iteration)
    print("Test Accuracy:", round(accuracy, 4))

    results.append({
        "Learning Rate": learning_rate,
        "Best Iteration": best_iteration,
        "Test Accuracy": accuracy
    })

    trained_models[learning_rate] = model


# STEP 5: CREATE COMPARISON TABLE

results_df = pd.DataFrame(results)

print("\n--- FINAL XGBOOST COMPARISON ---")

print(results_df.to_string(index=False))

results_df.to_csv(
    os.path.join(OUTPUT_DIR, "xgboost_comparison.csv"),
    index=False
)


# STEP 6: SELECT MODEL USING VALIDATION ACCURACY

best_learning_rate = None
best_validation_accuracy = -1

for learning_rate, model in trained_models.items():

    val_predictions = model.predict(X_val)

    val_accuracy = accuracy_score(
        y_val,
        val_predictions
    )

    print(
        "\nLearning Rate:", learning_rate,
        "| Validation Accuracy:", round(val_accuracy, 4)
    )

    if val_accuracy > best_validation_accuracy:

        best_validation_accuracy = val_accuracy
        best_learning_rate = learning_rate


best_model = trained_models[best_learning_rate]

print("\nBest Model Learning Rate:", best_learning_rate)
print("Best Validation Accuracy:",
      round(best_validation_accuracy, 4))


# STEP 7: FEATURE IMPORTANCE

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": best_model.feature_importances_
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\n--- TOP 10 IMPORTANT FEATURES ---")

print(
    importance_df.head(10).to_string(index=False)
)

importance_df.to_csv(
    os.path.join(OUTPUT_DIR, "feature_importance.csv"),
    index=False
)


# STEP 8: PLOT FEATURE IMPORTANCE

top_features = importance_df.head(10)

plt.figure(figsize=(10, 7))

plt.barh(
    top_features["Feature"],
    top_features["Importance"]
)

plt.title("XGBoost - Top 10 Feature Importance")
plt.xlabel("Importance")
plt.ylabel("Features")

plt.gca().invert_yaxis()

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "feature_importance.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# STEP 9: GRADIENT BOOSTING VS RANDOM FOREST

print("\n--- GRADIENT BOOSTING VS RANDOM FOREST ---")

print("1. Gradient Boosting builds trees sequentially.")
print("2. Each new tree tries to correct previous prediction errors.")
print("3. Random Forest builds multiple trees independently.")
print("4. Random Forest combines their predictions using voting or averaging.")


# FINAL RESULT

print("\n===================================")
print("TASK 3 COMPLETED SUCCESSFULLY!")
print("===================================")
