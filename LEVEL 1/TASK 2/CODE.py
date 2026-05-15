# ============================================================
#  Task 2: Build a Simple Linear Regression Model
#  Dataset : House Prediction Data Set (cleaned from Task 1)
#  Tools   : Python, pandas, scikit-learn
#  Author  : JASHWANTH SAI
# ============================================================

import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler


# -------------------------------------------------------
# STEP 1: Load the Cleaned Dataset from Task 1
#
# We use the already-cleaned CSV from Task 1.
# This saves time — no need to preprocess again.
# If you don't have it, we reload and preprocess raw data.
# -------------------------------------------------------
print("=" * 50)
print("STEP 1: Loading Dataset")
print("=" * 50)

try:
    # Try loading the cleaned file from Task 1 first
    df = pd.read_csv("house_prediction_cleaned.csv")
    print("\n  Loaded: house_prediction_cleaned.csv (from Task 1)")
except FileNotFoundError:
    # If cleaned file not found, load and preprocess raw file
    print("\n  Cleaned file not found — loading raw dataset...")
    df = pd.read_csv("house_prediction.csv")

    # Fill missing values
    fill_values = {}
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            fill_values[col] = df[col].mode()[0]
        else:
            fill_values[col] = df[col].median() if df[col].skew() > 1 else df[col].mean()
    df = df.fillna(fill_values)

    # Encode categorical columns
    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    if cat_cols:
        df = pd.get_dummies(df, columns=cat_cols, drop_first=True)

    print("  Raw dataset loaded and preprocessed.")

print(f"\n  Shape: {df.shape}")
print(f"\n  Columns: {df.columns.tolist()}")


# -------------------------------------------------------
# STEP 2: Separate Features (X) and Target (y)
#
# X = everything the model learns FROM (input)
# y = what the model tries to PREDICT (house price)
# -------------------------------------------------------
print("\n" + "=" * 50)
print("STEP 2: Separating Features and Target")
print("=" * 50)

# Auto-detect price column (case-insensitive)
col_lower_map = {col.lower(): col for col in df.columns}
target_column = col_lower_map.get("price", df.columns[-1])

X = df.drop(columns=[target_column])
y = df[target_column]

# Convert any bool columns to int (pandas 2.0 fix)
bool_cols = X.select_dtypes(include=["bool"]).columns
X[bool_cols] = X[bool_cols].astype(int)

print(f"\n  Target column : '{target_column}'")
print(f"  X shape       : {X.shape}")
print(f"  y shape       : {y.shape}")


# -------------------------------------------------------
# STEP 3: Split into Train and Test Sets
#
# 80% of data → train the model (study material)
# 20% of data → test the model  (exam questions)
#
# We split BEFORE scaling to avoid data leakage.
# Data leakage = model accidentally seeing test data
# during training → gives fake good results.
# -------------------------------------------------------
print("\n" + "=" * 50)
print("STEP 3: Train-Test Split")
print("=" * 50)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"\n  Training samples : {X_train.shape[0]}")
print(f"  Testing  samples : {X_test.shape[0]}")


# -------------------------------------------------------
# STEP 4: Scale the Features
#
# StandardScaler makes all features have mean=0, std=1.
#
# IMPORTANT: We fit the scaler ONLY on training data,
# then use it to transform both train and test.
# Why? Because in real life, you don't know the test
# data ahead of time — so you can't scale using it.
# -------------------------------------------------------
print("\n" + "=" * 50)
print("STEP 4: Scaling Features")
print("=" * 50)

scaler = StandardScaler()

X_train = pd.DataFrame(
    scaler.fit_transform(X_train),   # fit + transform on train
    columns=X_train.columns
)
X_test = pd.DataFrame(
    scaler.transform(X_test),        # only transform on test
    columns=X_test.columns
)

print("\n  Scaling complete.")
print("  Fitted scaler on TRAINING data only (no data leakage).")


# -------------------------------------------------------
# STEP 5: Train the Linear Regression Model
#
# Linear Regression finds the best straight line through
# your data that minimizes prediction error.
#
# The formula it learns is:
#   price = (w1 * bedrooms) + (w2 * area) + ... + bias
#
# w1, w2... are called COEFFICIENTS (weights)
# bias is called the INTERCEPT
# -------------------------------------------------------
print("\n" + "=" * 50)
print("STEP 5: Training the Linear Regression Model")
print("=" * 50)

model = LinearRegression()
model.fit(X_train, y_train)

print("\n  Model trained successfully!")


# -------------------------------------------------------
# STEP 6: Interpret the Model Coefficients
#
# Coefficients tell us HOW MUCH each feature affects
# the predicted price.
#
# Positive coefficient → feature increases the price
# Negative coefficient → feature decreases the price
# Larger value        → stronger effect on price
# -------------------------------------------------------
print("\n" + "=" * 50)
print("STEP 6: Model Coefficients (Feature Importance)")
print("=" * 50)

coefficients = pd.DataFrame({
    "Feature"    : X_train.columns,
    "Coefficient": model.coef_
})

# Sort by absolute value to see most impactful features first
coefficients["Abs_Coefficient"] = coefficients["Coefficient"].abs()
coefficients = coefficients.sort_values("Abs_Coefficient", ascending=False)
coefficients = coefficients.drop(columns=["Abs_Coefficient"])

print(f"\n  Intercept (base price) : {model.intercept_:.2f}")
print("\n  Feature Coefficients (sorted by impact):")
print(coefficients.to_string(index=False))
print("\n  Tip: Larger absolute value = stronger effect on price")


# -------------------------------------------------------
# STEP 7: Make Predictions and Evaluate the Model
#
# R-squared (R²):
#   - Measures how well the model explains the data
#   - Range: 0 to 1  (higher is better)
#   - 0.8 means the model explains 80% of price variation
#
# Mean Squared Error (MSE):
#   - Average of squared prediction errors
#   - Lower is better
#   - Hard to interpret alone — use RMSE for readability
#
# Root Mean Squared Error (RMSE):
#   - Square root of MSE
#   - Same unit as price (easier to understand)
#   - e.g. RMSE = 50,000 means predictions are off by ~50k
# -------------------------------------------------------
print("\n" + "=" * 50)
print("STEP 7: Model Evaluation")
print("=" * 50)

# Predict on test data
y_pred = model.predict(X_test)

# Calculate metrics
r2  = r2_score(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)

print(f"\n  R-squared (R²) : {r2:.4f}")
print(f"  MSE            : {mse:.2f}")
print(f"  RMSE           : {rmse:.2f}")

# Interpret R² score automatically
print("\n  Model Performance:")
if r2 >= 0.9:
    print("  Excellent fit! Model explains 90%+ of price variation.")
elif r2 >= 0.7:
    print("  Good fit! Model explains 70-90% of price variation.")
elif r2 >= 0.5:
    print("  Moderate fit. Model explains 50-70% of price variation.")
else:
    print("  Weak fit. Model explains less than 50% of price variation.")


# -------------------------------------------------------
# STEP 8: Show Sample Predictions vs Actual Prices
#
# This helps us visually check if predictions are
# in the right ballpark compared to actual prices.
# -------------------------------------------------------
print("\n" + "=" * 50)
print("STEP 8: Sample Predictions vs Actual Prices")
print("=" * 50)

results = pd.DataFrame({
    "Actual Price"   : y_test.values[:10],
    "Predicted Price": y_pred[:10].round(2),
})
results["Difference"] = (results["Actual Price"] - results["Predicted Price"]).round(2)

print("\n")
print(results.to_string(index=False))


# -------------------------------------------------------
# STEP 9: Save Results
# -------------------------------------------------------
print("\n" + "=" * 50)
print("STEP 9: Saving Results")
print("=" * 50)

results_full = pd.DataFrame({
    "Actual Price"   : y_test.values,
    "Predicted Price": y_pred.round(2),
})
results_full["Difference"] = (
    results_full["Actual Price"] - results_full["Predicted Price"]
).round(2)

results_full.to_csv("Task2_predictions.csv", index=False)
coefficients.to_csv("Task2_coefficients.csv", index=False)

print("\n  Files saved:")
print("  Task2_predictions.csv")
print("  Task2_coefficients.csv")


# -------------------------------------------------------
# DONE
# -------------------------------------------------------
print("\n" + "=" * 50)
print("Task 2 Complete! Linear Regression Model Built.")
print(f"Final R² Score : {r2:.4f}")
print(f"Final RMSE     : {rmse:.2f}")
print("=" * 50)