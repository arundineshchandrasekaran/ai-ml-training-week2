
import numpy as np
import pandas as pd

from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split

from sklearn.linear_model import LinearRegression
from sklearn.linear_model import Ridge
from sklearn.linear_model import Lasso

from sklearn.metrics import mean_squared_error


# --------------------------------------------------
# STEP 1: Load the diabetes dataset
# --------------------------------------------------

data = load_diabetes()

X = data.data
y = data.target

feature_names = data.feature_names

print("Dataset Shape:", X.shape)

print("\nFeature Names:")
print(feature_names)


# --------------------------------------------------
# STEP 2: Split dataset into 80% training, 20% testing
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nDataset Split:")
print("Training:", X_train.shape)
print("Testing:", X_test.shape)


# --------------------------------------------------
# STEP 3: Train Linear Regression
# --------------------------------------------------

linear_model = LinearRegression()

linear_model.fit(X_train, y_train)

linear_predictions = linear_model.predict(X_test)

linear_rmse = np.sqrt(
    mean_squared_error(y_test, linear_predictions)
)

print("\nLINEAR REGRESSION")
print("Test RMSE:", round(linear_rmse, 4))


# Print 5 largest coefficients
linear_coefficients = pd.DataFrame({
    "Feature": feature_names,
    "Coefficient": linear_model.coef_
})

linear_coefficients["Absolute Coefficient"] = (
    linear_coefficients["Coefficient"].abs()
)

largest_five = linear_coefficients.sort_values(
    by="Absolute Coefficient",
    ascending=False
).head(5)

print("\nFive Largest Linear Regression Coefficients:")
print(largest_five[["Feature", "Coefficient"]].to_string(index=False))


# --------------------------------------------------
# STEP 4: Train Ridge Regression
# --------------------------------------------------

ridge_model = Ridge(alpha=1.0)

ridge_model.fit(X_train, y_train)

ridge_predictions = ridge_model.predict(X_test)

ridge_rmse = np.sqrt(
    mean_squared_error(y_test, ridge_predictions)
)

print("\nRIDGE REGRESSION")
print("Test RMSE:", round(ridge_rmse, 4))


# --------------------------------------------------
# STEP 5: Train Lasso Regression
# --------------------------------------------------

lasso_model = Lasso(alpha=0.1, max_iter=100000)

lasso_model.fit(X_train, y_train)

lasso_predictions = lasso_model.predict(X_test)

lasso_rmse = np.sqrt(
    mean_squared_error(y_test, lasso_predictions)
)

print("\nLASSO REGRESSION")
print("Test RMSE:", round(lasso_rmse, 4))


# --------------------------------------------------
# STEP 6: Compare coefficients
# --------------------------------------------------

coefficient_comparison = pd.DataFrame({
    "Feature": feature_names,
    "Linear": linear_model.coef_,
    "Ridge": ridge_model.coef_,
    "Lasso": lasso_model.coef_
})

print("\nCOEFFICIENT COMPARISON:")
print(coefficient_comparison.to_string(index=False))


# --------------------------------------------------
# STEP 7: Count Lasso zero coefficients
# --------------------------------------------------

zero_count = np.sum(lasso_model.coef_ == 0)

print("\nLASSO ZERO COEFFICIENTS")
print("Number of zero coefficients:", zero_count)

print(
    "Lasso makes some coefficients exactly zero "
    "because of L1 regularization."
)


# --------------------------------------------------
# STEP 8: Final RMSE comparison table
# --------------------------------------------------

results = pd.DataFrame({
    "Model": [
        "Linear Regression",
        "Ridge Regression",
        "Lasso Regression"
    ],
    "Test RMSE": [
        linear_rmse,
        ridge_rmse,
        lasso_rmse
    ],
    "Number of Zero Coefficients": [
        np.sum(linear_model.coef_ == 0),
        np.sum(ridge_model.coef_ == 0),
        zero_count
    ]
})

print("\nFINAL MODEL COMPARISON TABLE:")
print(results.to_string(index=False))


# --------------------------------------------------
# STEP 9: Three lines explaining coefficients
# --------------------------------------------------

print("\nHOW TO INTERPRET A COEFFICIENT:")

print("1. A positive coefficient means the prediction increases.")
print("2. A negative coefficient means the prediction decreases.")
print("3. A larger absolute coefficient indicates a stronger "
      "relationship per unit of that feature.")