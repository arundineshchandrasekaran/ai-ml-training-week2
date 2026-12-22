# TASK 2 - RANDOM FOREST

import os
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score


# STEP 1: CREATE OUTPUT FOLDER

os.makedirs("outputs", exist_ok=True)


# STEP 2: LOAD WINE DATASET

wine = load_wine()

X = wine.data
y = wine.target

feature_names = wine.feature_names

print("\nWine Dataset Loaded Successfully")
print("Total Records:", X.shape[0])
print("Total Features:", X.shape[1])


# STEP 3: SPLIT DATA

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# STEP 4: TRAIN SINGLE DECISION TREE

print("\n--- SINGLE DECISION TREE ---")

tree_model = DecisionTreeClassifier(
    random_state=42
)

tree_model.fit(X_train, y_train)

tree_predictions = tree_model.predict(X_test)

tree_accuracy = accuracy_score(
    y_test,
    tree_predictions
)

print("Single Tree Test Accuracy:",
      round(tree_accuracy, 4))


# STEP 5: TRAIN RANDOM FOREST

print("\n--- RANDOM FOREST ---")

rf_model = RandomForestClassifier(
    n_estimators=200,
    oob_score=True,
    random_state=42
)

rf_model.fit(X_train, y_train)

rf_predictions = rf_model.predict(X_test)

rf_accuracy = accuracy_score(
    y_test,
    rf_predictions
)

print("Random Forest Test Accuracy:",
      round(rf_accuracy, 4))

print("Random Forest OOB Score:",
      round(rf_model.oob_score_, 4))


# STEP 6: COMPARE TREE AND RANDOM FOREST

print("\n--- MODEL COMPARISON ---")

comparison = pd.DataFrame({
    "Model": [
        "Decision Tree",
        "Random Forest"
    ],
    "Test Accuracy": [
        tree_accuracy,
        rf_accuracy
    ]
})

print(comparison.to_string(index=False))

comparison.to_csv(
    "outputs/model_comparison.csv",
    index=False
)


# STEP 7: TRY DIFFERENT N_ESTIMATORS

print("\n--- N_ESTIMATORS COMPARISON ---")

estimators = [10, 50, 100, 300]

accuracies = []

for n in estimators:

    model = RandomForestClassifier(
        n_estimators=n,
        random_state=42
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    accuracies.append(accuracy)

    print(
        "Trees:", n,
        "| Test Accuracy:", round(accuracy, 4)
    )


# PLOT ACCURACY

plt.figure(figsize=(8, 5))

plt.plot(
    estimators,
    accuracies,
    marker="o"
)

plt.title("Random Forest - Number of Trees vs Accuracy")
plt.xlabel("Number of Trees (n_estimators)")
plt.ylabel("Test Accuracy")

plt.xticks(estimators)
plt.grid(True)

plt.savefig(
    "outputs/estimators_accuracy.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# STEP 8: FEATURE IMPORTANCE

print("\n--- FEATURE IMPORTANCE ---")

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": rf_model.feature_importances_
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print(importance_df.to_string(index=False))

importance_df.to_csv(
    "outputs/feature_importance.csv",
    index=False
)


# PLOT FEATURE IMPORTANCE

plt.figure(figsize=(10, 7))

plt.barh(
    importance_df["Feature"],
    importance_df["Importance"]
)

plt.title("Random Forest - Feature Importance")
plt.xlabel("Importance")
plt.ylabel("Features")

plt.gca().invert_yaxis()

plt.tight_layout()

plt.savefig(
    "outputs/feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# STEP 9: EXPLAIN BAGGING

print("\n--- BOOTSTRAP AGGREGATION (BAGGING) ---")

print("1. Bagging creates multiple random samples from training data.")
print("2. Each sample is used to train a separate decision tree.")
print("3. Random Forest combines predictions from all trees.")
print("4. Combining trees reduces variance and helps prevent overfitting.")


# STEP 10: WHY RANDOM FOREST OVERFITS LESS

print("\n--- WHY RANDOM FOREST IS BETTER ---")

print("A single decision tree can learn too much from training data.")
print("Random Forest uses multiple trees with different samples.")
print("It combines their predictions to improve stability.")
print("This generally reduces overfitting compared to one tree.")


# FINAL RESULT

print("\n===================================")
print("TASK 2 COMPLETED SUCCESSFULLY!")
print("===================================")
