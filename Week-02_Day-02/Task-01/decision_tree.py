
# TASK 1 - DECISION TREE
import os
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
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


# STEP 3: SPLIT DATA INTO TRAINING,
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


# STEP 4: COMPARE GINI AND ENTROPY

print("\n--- GINI vs ENTROPY ---")

for criterion in ["gini", "entropy"]:

    model = DecisionTreeClassifier(
        criterion=criterion,
        random_state=42
    )

    model.fit(X_train_full, y_train_full)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print(criterion, "Test Accuracy:", round(accuracy, 4))


# STEP 5: TUNE MAX_DEPTH AND MIN_SAMPLES_LEAF

print("\n--- HYPERPARAMETER TUNING ---")

best_accuracy = -1
best_depth = None
best_leaf = None

for depth in [2, 3, 4, 5, None]:

    for leaf in [1, 2, 3, 4, 5]:

        model = DecisionTreeClassifier(
            criterion="gini",
            max_depth=depth,
            min_samples_leaf=leaf,
            random_state=42
        )

        model.fit(X_train, y_train)

        predictions = model.predict(X_val)

        accuracy = accuracy_score(y_val, predictions)

        print(
            "Depth:", depth,
            "Leaf:", leaf,
            "Accuracy:", round(accuracy, 4)
        )

        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_depth = depth
            best_leaf = leaf


print("\nBest Combination:")
print("Best max_depth:", best_depth)
print("Best min_samples_leaf:", best_leaf)
print("Best Validation Accuracy:", round(best_accuracy, 4))


# STEP 6: TRAIN FINAL DECISION TREE

final_model = DecisionTreeClassifier(
    criterion="gini",
    max_depth=best_depth,
    min_samples_leaf=best_leaf,
    random_state=42
)

final_model.fit(X_train_full, y_train_full)

final_predictions = final_model.predict(X_test)

final_accuracy = accuracy_score(y_test, final_predictions)

print("\nFinal Decision Tree Test Accuracy:",
      round(final_accuracy, 4))


# STEP 7: PLOT DECISION TREE

plt.figure(figsize=(22, 12))

plot_tree(
    final_model,
    feature_names=feature_names,
    class_names=wine.target_names,
    filled=True,
    rounded=True,
    max_depth=3,
    fontsize=8
)

plt.title("Decision Tree - Wine Dataset")

plt.savefig(
    "outputs/decision_tree.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# STEP 8: EXPLAIN FIRST TWO SPLITS

print("\n--- FIRST TWO TREE SPLITS ---")

tree = final_model.tree_

for node in [0]:

    feature_index = tree.feature[node]
    threshold = tree.threshold[node]

    print(
        "First split:",
        feature_names[feature_index],
        "<=",
        round(threshold, 4)
    )

    left_node = tree.children_left[node]
    right_node = tree.children_right[node]

    for child in [left_node, right_node]:

        if tree.feature[child] >= 0:

            feature_index = tree.feature[child]
            threshold = tree.threshold[child]

            print(
                "Next split:",
                feature_names[feature_index],
                "<=",
                round(threshold, 4)
            )


# STEP 9: FEATURE IMPORTANCE

importance = final_model.feature_importances_

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

top_5 = importance_df.head(5)

print("\n--- TOP 5 IMPORTANT FEATURES ---")

print(top_5.to_string(index=False))

top_5.to_csv(
    "outputs/feature_importance.csv",
    index=False
)


# STEP 10: GINI IMPURITY EXPLANATION

print("\n--- GINI IMPURITY ---")

print("1. Gini impurity measures how mixed the classes are.")
print("2. A value of zero means the node contains one class only.")
print("3. A decision tree selects splits that reduce Gini impurity.")


print("\nTASK 1 COMPLETED SUCCESSFULLY!")
