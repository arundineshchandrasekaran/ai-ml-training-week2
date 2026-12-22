
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# STEP 1: Load the breast cancer dataset

data = load_breast_cancer()

X = data.data
y = data.target

print("Dataset Shape:", X.shape)

print("\nClass Balance:")
unique, counts = np.unique(y, return_counts=True)

for class_label, count in zip(unique, counts):
    print(f"{data.target_names[class_label]}: {count}")

# STEP 2: Split dataset into 60%, 20%, 20%

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.40,
    random_state=42,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

print("\nDataset Split:")
print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)

# STEP 3: Train Decision Tree models

depths = [1, 3, 5, 10, None]

results = []

for depth in depths:

    model = DecisionTreeClassifier(
        max_depth=depth,
        random_state=42
    )

    # Train model
    model.fit(X_train, y_train)

    train_predictions = model.predict(X_train)
    val_predictions = model.predict(X_val)

    
    train_accuracy = accuracy_score(
        y_train, train_predictions
    )

    val_accuracy = accuracy_score(
        y_val, val_predictions
    )

    results.append({
        "Depth": str(depth),
        "Train Accuracy": train_accuracy,
        "Validation Accuracy": val_accuracy
    })

    print(f"\nMax Depth: {depth}")
    print(f"Train Accuracy: {train_accuracy:.4f}")
    print(f"Validation Accuracy: {val_accuracy:.4f}")

# STEP 4: Display results in a table


df = pd.DataFrame(results)

print("\nAccuracy Comparison Table:")
print(df.to_string(index=False))

# STEP 5: Identify overfitting


validation_scores = df["Validation Accuracy"].values

best_index = np.argmax(validation_scores)

overfitting_depth = None

for i in range(best_index + 1, len(depths)):
    if validation_scores[i] < validation_scores[i - 1]:
        overfitting_depth = depths[i]
        break

if overfitting_depth is not None:
    print(
        "\nOverfitting starts becoming visible "
        f"around max_depth = {overfitting_depth}"
    )
else:
    print(
        "\nNo clear validation accuracy decline "
        "was detected after the best score."
    )


# STEP 6: Plot depth vs accuracy

depth_labels = ["1", "3", "5", "10", "None"]

train_scores = df["Train Accuracy"]
val_scores = df["Validation Accuracy"]

plt.figure(figsize=(9, 5))

plt.plot(
    depth_labels,
    train_scores,
    marker="o",
    label="Training Accuracy"
)

plt.plot(
    depth_labels,
    val_scores,
    marker="o",
    label="Validation Accuracy"
)

if overfitting_depth is not None:
    plt.axvline(
        x=depth_labels.index(str(overfitting_depth)),
        linestyle="--",
        label="Overfitting begins"
    )

plt.xlabel("Decision Tree Max Depth")
plt.ylabel("Accuracy")
plt.title("Decision Tree: Depth vs Accuracy")

plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig("overfitting_plot.png")
plt.show()

# STEP 7: Explanation


print("\nWhy do we need a separate test set?")

print("1. A test set evaluates the model on unseen data.")
print("2. It helps measure real-world generalization.")
print("3. It prevents biased evaluation from tuning the model.")