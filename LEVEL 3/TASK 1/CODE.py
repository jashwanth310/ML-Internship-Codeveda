# ============================================================
#  Level 3 - Task 1: Random Forest Classifier
#  Dataset : Customer Churn Dataset
#  Tools   : Python, pandas, scikit-learn, matplotlib
#  Author  : JASHWANTH SAI
# ============================================================

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import (
    train_test_split,
    cross_val_score,
    GridSearchCV
)
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    roc_curve
)


# -------------------------------------------------------
# STEP 1: Load the Dataset
#
# Random Forest is an ENSEMBLE method — it builds
# many decision trees and combines their votes.
# Like asking 100 doctors for a diagnosis instead
# of just one — the majority vote is more reliable.
#
# NOTE: Update filename to match your actual CSV file.
# -------------------------------------------------------
print("=" * 50)
print("STEP 1: Loading the Churn Dataset")
print("=" * 50)

df = pd.read_csv("churn_data.csv")

print("\n  First 5 rows:")
print(df.head())
print(f"\n  Shape   : {df.shape}")
print(f"\n  Columns : {df.columns.tolist()}")
print("\n  Data Types:")
print(df.dtypes)


# -------------------------------------------------------
# STEP 2: Handle Missing Values
# -------------------------------------------------------
print("\n" + "=" * 50)
print("STEP 2: Handling Missing Values")
print("=" * 50)

print("\n  Missing values before cleaning:")
print(df.isnull().sum())

fill_values = {}
for col in df.columns:
    if not pd.api.types.is_numeric_dtype(df[col]):
        fill_values[col] = df[col].mode()[0]
    else:
        fill_values[col] = (
            df[col].median() if df[col].skew() > 1 else df[col].mean()
        )

df = df.fillna(fill_values)
print("\n  All missing values handled.")


# -------------------------------------------------------
# STEP 3: Prepare Target Column
#
# Convert Churn Yes/No to 1/0 for the model.
# -------------------------------------------------------
print("\n" + "=" * 50)
print("STEP 3: Preparing Target Column")
print("=" * 50)

col_lower_map = {col.lower(): col for col in df.columns}
target_column = col_lower_map.get("churn", df.columns[-1])

print(f"\n  Target column : '{target_column}'")
print(f"  Unique values : {df[target_column].unique()}")

if df[target_column].dtype == "object":
    le = LabelEncoder()
    df[target_column] = le.fit_transform(df[target_column])
    print(f"  Encoded       : {le.classes_} -> {le.transform(le.classes_)}")

print(f"\n  Churn rate: {df[target_column].mean()*100:.1f}% of customers churned")


# -------------------------------------------------------
# STEP 4: Encode Categorical Features and Separate X, y
# -------------------------------------------------------
print("\n" + "=" * 50)
print("STEP 4: Encoding Features")
print("=" * 50)

# Drop ID columns
id_cols = [col for col in df.columns
           if any(w in col.lower() for w in ["id", "customerid", "rownum"])]
if id_cols:
    df = df.drop(columns=id_cols)
    print(f"\n  Dropped ID columns: {id_cols}")

# Separate X and y
X = df.drop(columns=[target_column])
y = df[target_column]

# Encode text columns
cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
if cat_cols:
    print(f"\n  Encoding columns: {cat_cols}")
    X = pd.get_dummies(X, columns=cat_cols, drop_first=True)
else:
    print("\n  No categorical columns to encode.")

# Fix pandas 2.0 bool columns
bool_cols = X.select_dtypes(include=["bool"]).columns
X[bool_cols] = X[bool_cols].astype(int)

print(f"\n  Total features: {X.shape[1]}")


# -------------------------------------------------------
# STEP 5: Train-Test Split
# -------------------------------------------------------
print("\n" + "=" * 50)
print("STEP 5: Train-Test Split")
print("=" * 50)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\n  Training samples : {X_train.shape[0]}")
print(f"  Testing  samples : {X_test.shape[0]}")


# -------------------------------------------------------
# STEP 6: Train Baseline Random Forest
#
# First we train with DEFAULT settings to get a
# baseline score. Then we tune hyperparameters to
# improve it. This shows the improvement clearly.
#
# n_estimators = number of trees in the forest
# random_state = reproducibility
# -------------------------------------------------------
print("\n" + "=" * 50)
print("STEP 6: Training Baseline Random Forest")
print("=" * 50)

baseline_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1           # use all CPU cores for speed
)
baseline_model.fit(X_train, y_train)

y_pred_base = baseline_model.predict(X_test)

acc_base  = accuracy_score(y_test, y_pred_base)
f1_base   = f1_score(y_test, y_pred_base, average="weighted", zero_division=0)
prec_base = precision_score(y_test, y_pred_base, zero_division=0)
rec_base  = recall_score(y_test, y_pred_base, zero_division=0)

print(f"\n  Baseline Results (default settings):")
print(f"  Accuracy  : {acc_base:.4f}")
print(f"  Precision : {prec_base:.4f}")
print(f"  Recall    : {rec_base:.4f}")
print(f"  F1-Score  : {f1_base:.4f}")


# -------------------------------------------------------
# STEP 7: Hyperparameter Tuning with GridSearchCV
#
# Hyperparameters = settings we choose BEFORE training.
# Unlike model weights, these are NOT learned from data.
#
# GridSearchCV tries EVERY combination of settings
# and picks the best one using cross-validation.
#
# Parameters we tune:
#   n_estimators → number of trees (more = better but slower)
#   max_depth    → max depth of each tree (prevents overfit)
#   min_samples_split → min samples needed to split a node
#
# cv=5 → 5-fold cross validation for each combination
# -------------------------------------------------------
print("\n" + "=" * 50)
print("STEP 7: Hyperparameter Tuning (GridSearchCV)")
print("=" * 50)

param_grid = {
    "n_estimators"    : [50, 100, 200],
    "max_depth"       : [None, 5, 10, 15],
    "min_samples_split": [2, 5, 10]
}

total_combos = (len(param_grid["n_estimators"]) *
                len(param_grid["max_depth"]) *
                len(param_grid["min_samples_split"]))

print(f"\n  Testing {total_combos} parameter combinations...")
print("  This may take a minute — please wait...")

grid_search = GridSearchCV(
    estimator  = RandomForestClassifier(random_state=42, n_jobs=-1),
    param_grid = param_grid,
    cv         = 5,
    scoring    = "f1_weighted",
    n_jobs     = -1,
    verbose    = 0
)
grid_search.fit(X_train, y_train)

best_params = grid_search.best_params_
best_score  = grid_search.best_score_

print(f"\n  Best Parameters Found:")
for param, value in best_params.items():
    print(f"    {param} : {value}")
print(f"\n  Best CV F1-Score : {best_score:.4f}")


# -------------------------------------------------------
# STEP 8: Train Final Tuned Model
# -------------------------------------------------------
print("\n" + "=" * 50)
print("STEP 8: Training Final Tuned Model")
print("=" * 50)

tuned_model = RandomForestClassifier(
    **best_params,
    random_state=42,
    n_jobs=-1
)
tuned_model.fit(X_train, y_train)

y_pred      = tuned_model.predict(X_test)
y_pred_prob = tuned_model.predict_proba(X_test)[:, 1]

print("\n  Tuned model trained successfully!")


# -------------------------------------------------------
# STEP 9: Cross Validation on Tuned Model
#
# Cross validation gives a more honest performance
# estimate than a single train-test split.
# We use 5 different splits and average the scores.
# -------------------------------------------------------
print("\n" + "=" * 50)
print("STEP 9: Cross Validation (5-Fold)")
print("=" * 50)

cv_accuracy  = cross_val_score(tuned_model, X, y, cv=5, scoring="accuracy",  n_jobs=-1)
cv_f1        = cross_val_score(tuned_model, X, y, cv=5, scoring="f1_weighted", n_jobs=-1)
cv_precision = cross_val_score(tuned_model, X, y, cv=5, scoring="precision_weighted", n_jobs=-1)
cv_recall    = cross_val_score(tuned_model, X, y, cv=5, scoring="recall_weighted",    n_jobs=-1)

print(f"\n  Cross Validation Results (5-Fold):")
print(f"  {'Metric':<12} {'Mean':<10} {'Std':<10} {'Per Fold'}")
print("  " + "-" * 60)
print(f"  {'Accuracy':<12} {cv_accuracy.mean():<10.4f} {cv_accuracy.std():<10.4f} {cv_accuracy.round(4)}")
print(f"  {'F1-Score':<12} {cv_f1.mean():<10.4f} {cv_f1.std():<10.4f} {cv_f1.round(4)}")
print(f"  {'Precision':<12} {cv_precision.mean():<10.4f} {cv_precision.std():<10.4f} {cv_precision.round(4)}")
print(f"  {'Recall':<12} {cv_recall.mean():<10.4f} {cv_recall.std():<10.4f} {cv_recall.round(4)}")


# -------------------------------------------------------
# STEP 10: Full Evaluation and Comparison
# -------------------------------------------------------
print("\n" + "=" * 50)
print("STEP 10: Final Model Evaluation")
print("=" * 50)

accuracy  = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall    = recall_score(y_test, y_pred, zero_division=0)
f1        = f1_score(y_test, y_pred, average="weighted", zero_division=0)
auc       = roc_auc_score(y_test, y_pred_prob)

print(f"\n  {'Metric':<12} {'Baseline':<12} {'Tuned'}")
print("  " + "-" * 35)
print(f"  {'Accuracy':<12} {acc_base:<12.4f} {accuracy:.4f}")
print(f"  {'Precision':<12} {prec_base:<12.4f} {precision:.4f}")
print(f"  {'Recall':<12} {rec_base:<12.4f} {recall:.4f}")
print(f"  {'F1-Score':<12} {f1_base:<12.4f} {f1:.4f}")

print("\n  Confusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
cm_df = pd.DataFrame(
    cm,
    index  =["Actual: Stay", "Actual: Churn"],
    columns=["Predicted: Stay", "Predicted: Churn"]
)
print(cm_df)

print("\n  Full Classification Report:")
print(classification_report(y_test, y_pred, zero_division=0))


# -------------------------------------------------------
# STEP 11: Feature Importance Analysis
#
# Random Forest can tell us which features were most
# useful for making predictions.
#
# Feature importance = how much each feature reduced
# prediction error across all trees.
# Higher = more important for predicting churn.
#
# This is one of the most valuable outputs for business:
# "What actually drives customers to leave?"
# -------------------------------------------------------
print("\n" + "=" * 50)
print("STEP 11: Feature Importance Analysis")
print("=" * 50)

importance_df = pd.DataFrame({
    "Feature"   : X.columns,
    "Importance": tuned_model.feature_importances_
})
importance_df = importance_df.sort_values("Importance", ascending=False)
importance_df["Importance_Pct"] = (
    importance_df["Importance"] / importance_df["Importance"].sum() * 100
).round(2)

print("\n  Top 15 Most Important Features:")
print(importance_df.head(15).to_string(index=False))

# Plot feature importance
top_n  = min(15, len(importance_df))
top_df = importance_df.head(top_n)

plt.figure(figsize=(10, 7))
sns.barplot(
    data=top_df,
    x="Importance",
    y="Feature",
    palette="viridis"
)
plt.xlabel("Feature Importance Score")
plt.ylabel("Feature")
plt.title(f"Top {top_n} Most Important Features - Random Forest")
plt.tight_layout()
plt.savefig("Task1_L3_feature_importance.png", dpi=150)
plt.close()

print(f"\n  Feature importance chart saved as 'Task1_L3_feature_importance.png'")


# -------------------------------------------------------
# STEP 12: ROC Curve
# -------------------------------------------------------
print("\n" + "=" * 50)
print("STEP 12: Plotting ROC Curve")
print("=" * 50)

fpr, tpr, _ = roc_curve(y_test, y_pred_prob)

plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color="blue", linewidth=2,
         label=f"Random Forest (AUC = {auc:.4f})")
plt.plot([0, 1], [0, 1], color="gray", linestyle="--",
         label="Random Classifier (AUC = 0.50)")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Random Forest Churn Prediction")
plt.legend(loc="lower right")
plt.grid(True)
plt.tight_layout()
plt.savefig("Task1_L3_roc_curve.png", dpi=150)
plt.close()

print(f"\n  ROC-AUC Score : {auc:.4f}")
print("  ROC curve saved as 'Task1_L3_roc_curve.png'")


# -------------------------------------------------------
# STEP 13: Save All Results
# -------------------------------------------------------
print("\n" + "=" * 50)
print("STEP 13: Saving Results")
print("=" * 50)

# Predictions
results_df = pd.DataFrame({
    "Actual"           : y_test.values,
    "Predicted"        : y_pred,
    "Churn_Probability": y_pred_prob.round(4)
})
results_df["Correct"] = results_df["Actual"] == results_df["Predicted"]
results_df.to_csv("Task1_L3_predictions.csv", index=False)

# Feature importance
importance_df.to_csv("Task1_L3_feature_importance.csv", index=False)

# Confusion matrix
cm_df.to_csv("Task1_L3_confusion_matrix.csv")

# Metrics summary
metrics_df = pd.DataFrame([{
    "Model"         : "Random Forest (Tuned)",
    "n_estimators"  : best_params["n_estimators"],
    "max_depth"     : str(best_params["max_depth"]),
    "Accuracy"      : round(accuracy, 4),
    "Precision"     : round(precision, 4),
    "Recall"        : round(recall, 4),
    "F1_Score"      : round(f1, 4),
    "ROC_AUC"       : round(auc, 4),
    "CV_Accuracy"   : round(cv_accuracy.mean(), 4),
    "CV_F1"         : round(cv_f1.mean(), 4)
}])
metrics_df.to_csv("Task1_L3_metrics.csv", index=False)

# CV results
cv_df = pd.DataFrame({
    "Fold"    : list(range(1, 6)),
    "Accuracy": cv_accuracy.round(4),
    "F1"      : cv_f1.round(4),
    "Precision": cv_precision.round(4),
    "Recall"  : cv_recall.round(4)
})
cv_df.to_csv("Task1_L3_cv_results.csv", index=False)

print("\n  Files saved:")
print("  Task1_L3_predictions.csv")
print("  Task1_L3_feature_importance.csv")
print("  Task1_L3_confusion_matrix.csv")
print("  Task1_L3_metrics.csv")
print("  Task1_L3_cv_results.csv")
print("  Task1_L3_feature_importance.png")
print("  Task1_L3_roc_curve.png")


# -------------------------------------------------------
# DONE
# -------------------------------------------------------
print("\n" + "=" * 50)
print("Level 3 - Task 1 Complete!")
print("Random Forest Classifier Built Successfully.")
print(f"Best Parameters   : {best_params}")
print(f"Accuracy          : {accuracy*100:.1f}%")
print(f"F1-Score          : {f1:.4f}")
print(f"ROC-AUC           : {auc:.4f}")
print(f"CV Accuracy       : {cv_accuracy.mean():.4f} (+/- {cv_accuracy.std():.4f})")
print("=" * 50)