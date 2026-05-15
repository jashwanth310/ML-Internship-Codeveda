# ============================================================
#  Task 3: K-Nearest Neighbors (KNN) Classifier
#  Dataset : Iris Dataset
#  Tools   : Python, pandas, scikit-learn
#  Author  : JASHWANTH SAI
# ============================================================

import pandas as pd
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    classification_report
)


# -------------------------------------------------------
# STEP 1: Load the Dataset
#
# The Iris dataset has 150 flowers with 4 measurements:
#   - sepal length, sepal width
#   - petal length, petal width
#
# The goal: classify each flower into one of 3 species:
#   - Setosa, Versicolor, Virginica
# -------------------------------------------------------
print("=" * 50)
print("STEP 1: Loading the Iris Dataset")
print("=" * 50)

df = pd.read_csv("iris.csv")

print("\n  First 5 rows:")
print(df.head())
print(f"\n  Shape : {df.shape}")
print(f"\n  Columns : {df.columns.tolist()}")
print(f"\n  Class distribution (how many of each flower):")
print(df.iloc[:, -1].value_counts())


# -------------------------------------------------------
# STEP 2: Handle Missing Values
#
# Same approach as Task 1 — check and fill if needed.
# Iris is usually clean but we check anyway.
# Good habit for real-world projects.
# -------------------------------------------------------
print("\n" + "=" * 50)
print("STEP 2: Checking for Missing Values")
print("=" * 50)

print("\n  Missing values per column:")
print(df.isnull().sum())

fill_values = {}
for col in df.columns:
    if not pd.api.types.is_numeric_dtype(df[col]):
        fill_values[col] = df[col].mode()[0]
    else:
        fill_values[col] = df[col].median() if df[col].skew() > 1 else df[col].mean()

df = df.fillna(fill_values)
print("\n  Missing values handled. Dataset is clean.")


# -------------------------------------------------------
# STEP 3: Separate Features (X) and Target (y)
#
# X = the 4 measurements (what we know)
# y = the flower species  (what we predict)
# -------------------------------------------------------
print("\n" + "=" * 50)
print("STEP 3: Separating Features (X) and Target (y)")
print("=" * 50)

# Target is the last column (species name)
target_column = df.columns[-1]

X = df.drop(columns=[target_column])
y = df[target_column]

# Convert any bool columns to int (pandas 2.0 fix)
bool_cols = X.select_dtypes(include=["bool"]).columns
X[bool_cols] = X[bool_cols].astype(int)

print(f"\n  Target column : '{target_column}'")
print(f"  X shape       : {X.shape}")
print(f"  y shape       : {y.shape}")
print(f"  Classes       : {y.unique().tolist()}")


# -------------------------------------------------------
# STEP 4: Train-Test Split
#
# 80% for training, 20% for testing.
# stratify=y ensures each class is equally represented
# in both train and test sets.
# -------------------------------------------------------
print("\n" + "=" * 50)
print("STEP 4: Train-Test Split")
print("=" * 50)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\n  Training samples : {X_train.shape[0]}")
print(f"  Testing  samples : {X_test.shape[0]}")


# -------------------------------------------------------
# STEP 5: Scale the Features
#
# KNN is a DISTANCE-based algorithm.
# It calculates how close two data points are.
# If one column has large numbers (e.g. 500) and
# another has small numbers (e.g. 2), the large one
# will dominate the distance calculation unfairly.
# Scaling fixes this.
# -------------------------------------------------------
print("\n" + "=" * 50)
print("STEP 5: Scaling Features")
print("=" * 50)

scaler = StandardScaler()

X_train = pd.DataFrame(
    scaler.fit_transform(X_train),
    columns=X_train.columns
)
X_test = pd.DataFrame(
    scaler.transform(X_test),
    columns=X_test.columns
)

print("\n  Scaling complete.")
print("  Fitted on training data only (no data leakage).")


# -------------------------------------------------------
# STEP 6: Train KNN with Different Values of K
#
# K = how many neighbours the model checks before
# making a decision.
#
# Small K (e.g. K=1) → very sensitive, can overfit
# Large K (e.g. K=20) → too smooth, can underfit
# Best K → somewhere in between (we test to find it)
#
# We test K = 1, 3, 5, 7, 9, 11, 13, 15
# and compare accuracy for each.
# -------------------------------------------------------
print("\n" + "=" * 50)
print("STEP 6: Testing Different Values of K")
print("=" * 50)

k_values = [1, 3, 5, 7, 9, 11, 13, 15]
k_results = []

print(f"\n  {'K':<6} {'Accuracy':<12} {'Precision':<12} {'Recall'}")
print("  " + "-" * 45)

for k in k_values:
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train, y_train)
    y_pred_k = knn.predict(X_test)

    acc  = accuracy_score(y_test, y_pred_k)
    prec = precision_score(y_test, y_pred_k, average="weighted", zero_division=0)
    rec  = recall_score(y_test, y_pred_k, average="weighted", zero_division=0)

    k_results.append({
        "K"        : k,
        "Accuracy" : round(acc, 4),
        "Precision": round(prec, 4),
        "Recall"   : round(rec, 4)
    })

    print(f"  {k:<6} {acc:<12.4f} {prec:<12.4f} {rec:.4f}")

# Find the best K (highest accuracy)
k_results_df = pd.DataFrame(k_results)
best_row = k_results_df.loc[k_results_df["Accuracy"].idxmax()]
best_k   = int(best_row["K"])

print(f"\n  Best K = {best_k} with Accuracy = {best_row['Accuracy']:.4f}")


# -------------------------------------------------------
# STEP 7: Train Final Model with Best K
#
# Now that we know the best K, we train the final model
# using that value and evaluate it fully.
# -------------------------------------------------------
print("\n" + "=" * 50)
print(f"STEP 7: Final Model with Best K = {best_k}")
print("=" * 50)

final_model = KNeighborsClassifier(n_neighbors=best_k)
final_model.fit(X_train, y_train)
y_pred = final_model.predict(X_test)


# -------------------------------------------------------
# STEP 8: Evaluate the Final Model
#
# Accuracy:
#   Out of all predictions, how many were correct?
#   e.g. 0.97 = 97% correct
#
# Confusion Matrix:
#   A table showing how many of each class were
#   predicted correctly vs incorrectly.
#   Rows = Actual class
#   Columns = Predicted class
#   Diagonal = correct predictions
#
# Precision:
#   Of all flowers predicted as "Setosa", how many
#   actually were Setosa?
#   High precision = low false positives
#
# Recall:
#   Of all actual "Setosa" flowers, how many did the
#   model correctly find?
#   High recall = low false negatives
# -------------------------------------------------------
print("\n" + "=" * 50)
print("STEP 8: Final Model Evaluation")
print("=" * 50)

accuracy  = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average="weighted", zero_division=0)
recall    = recall_score(y_test, y_pred, average="weighted", zero_division=0)

print(f"\n  Accuracy  : {accuracy:.4f}  ({accuracy*100:.1f}% correct)")
print(f"  Precision : {precision:.4f}")
print(f"  Recall    : {recall:.4f}")

print("\n  Confusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
cm_df = pd.DataFrame(
    cm,
    index  =[f"Actual: {c}"    for c in final_model.classes_],
    columns=[f"Predicted: {c}" for c in final_model.classes_]
)
print(cm_df)
print("\n  Tip: Diagonal numbers = correct predictions.")
print("  Off-diagonal numbers = wrong predictions.")

print("\n  Full Classification Report:")
print(classification_report(y_test, y_pred, zero_division=0))


# -------------------------------------------------------
# STEP 9: Save All Results
# -------------------------------------------------------
print("\n" + "=" * 50)
print("STEP 9: Saving Results")
print("=" * 50)

# Save K comparison table
k_results_df.to_csv("Task3_k_comparison.csv", index=False)

# Save predictions
predictions_df = pd.DataFrame({
    "Actual"   : y_test.values,
    "Predicted": y_pred
})
predictions_df["Correct"] = predictions_df["Actual"] == predictions_df["Predicted"]
predictions_df.to_csv("Task3_predictions.csv", index=False)

# Save confusion matrix
cm_df.to_csv("Task3_confusion_matrix.csv")

print("\n  Files saved:")
print("  Task3_k_comparison.csv     (accuracy for each K)")
print("  Task3_predictions.csv      (actual vs predicted)")
print("  Task3_confusion_matrix.csv (confusion matrix)")


# -------------------------------------------------------
# DONE
# -------------------------------------------------------
print("\n" + "=" * 50)
print("Task 3 Complete! KNN Classifier Built.")
print(f"Best K         : {best_k}")
print(f"Final Accuracy : {accuracy*100:.1f}%")
print(f"Precision      : {precision:.4f}")
print(f"Recall         : {recall:.4f}")
print("=" * 50)