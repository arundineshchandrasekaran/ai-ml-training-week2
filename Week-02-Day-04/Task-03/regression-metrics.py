# TASK 1: REGRESSION METRICS

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.dummy import DummyRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# STEP 1: LOAD CALIFORNIA HOUSING DATASET

print("Loading California Housing Dataset...")

housing = fetch_california_housing()

X = pd.DataFrame(
    housing.data,
    columns=housing.feature_names
)

y = housing.target

print("Dataset loaded successfully!")
print("Dataset shape:", X.shape)


# STEP 2: SPLIT DATASET INTO TRAINING AND TESTING

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))


# STEP 3: CREATE THREE MODELS

models = {
    "Linear Regression": LinearRegression(),

    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    ),

    "Mean Baseline": DummyRegressor(
        strategy="mean"
    )
}


# STEP 4: TRAIN MODELS AND MAKE PREDICTIONS

results = {}
predictions = {}

for name, model in models.items():

    print(f"\nTraining {name}...")

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    predictions[name] = y_pred

    mae = mean_absolute_error(y_test, y_pred)

    rmse = np.sqrt(
        mean_squared_error(y_test, y_pred)
    )

    r2 = r2_score(y_test, y_pred)

    results[name] = {
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    }


# STEP 5: DISPLAY RESULTS TABLE

results_df = pd.DataFrame(results).T

print("\n========== REGRESSION RESULTS ==========")

print(results_df.round(4))

results_df.to_csv("regression_results.csv")


# STEP 6: PLOT ACTUAL VS PREDICTED VALUES

for name, y_pred in predictions.items():

    plt.figure(figsize=(8, 6))

    plt.scatter(
        y_test,
        y_pred,
        alpha=0.3
    )

    min_value = min(y_test.min(), y_pred.min())
    max_value = max(y_test.max(), y_pred.max())

    plt.plot(
        [min_value, max_value],
        [min_value, max_value],
        linestyle="--"
    )

    plt.xlabel("Actual Values")
    plt.ylabel("Predicted Values")

    plt.title(f"Actual vs Predicted - {name}")

    plt.tight_layout()

    filename = name.lower().replace(" ", "_")

    plt.savefig(f"{filename}_actual_vs_predicted.png")

    plt.show()


# STEP 7: PLOT RESIDUALS

for name, y_pred in predictions.items():

    residuals = y_test - y_pred

    plt.figure(figsize=(8, 6))

    plt.scatter(
        y_pred,
        residuals,
        alpha=0.3
    )

    plt.axhline(
        y=0,
        linestyle="--"
    )

    plt.xlabel("Predicted Values")
    plt.ylabel("Residuals")

    plt.title(f"Residual Plot - {name}")

    plt.tight_layout()

    filename = name.lower().replace(" ", "_")

    plt.savefig(f"{filename}_residuals.png")

    plt.show()


# STEP 8: EXPLANATION

print("\n========== CONCEPT EXPLANATION ==========")

print("MAE: Average absolute difference between actual and predicted values.")

print("RMSE: Square root of average squared prediction errors.")

print("R2: Measures how much variation in the target is explained by the model.")

print("\nMAE vs RMSE:")
print("1. MAE measures average absolute prediction error.")
print("2. RMSE gives more penalty to large prediction errors.")
print("3. MAE is easier to interpret in the target's units.")
print("4. RMSE is useful when large errors are especially costly.")

print("\nR-squared of 0.6 means the model explains 60% of the variation in the target.")

print("\nTASK COMPLETED SUCCESSFULLY!")
