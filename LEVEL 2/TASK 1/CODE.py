# ============================================================
#  Level 2 - Task 1: Logistic Regression for Binary Classification
#  Dataset : Customer Churn Prediction Dataset
#  Tools   : Python, pandas, scikit-learn, matplotlib
#  Author  : JASHWANTH SAI
# ============================================================

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')                  # saves plots as files (works in PyCharm)
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    roc_auc_score
)


# -------------------------------------------------------
# STEP 1: Load the Dataset
#
# The Churn dataset contains customer information.
# Our goal: predict if a customer will CHURN (leave)
# or STAY based on their details.
#
# Churn = 1 (customer left)
# Stay  = 0 (customer stayed)
#
# NOTE: Check your CSV file name and update below
# if it is different (e.g. "churn_data.csv")
# -------------------------------------------------------
print("=" * 50)
print("STEP 1: Loading the Churn Dataset")
print("=" * 50)

df = pd.read_csv("churn_data.csv")

print("\n  First 5 rows:")
print(df.head())
print(f"\n  Shape : {df.shape}")
print(f"\n  Columns : {df.columns.tolist()}")
print("\n  Data Types:")
print(df.dtypes)


# -------------------------------------------------------
# STEP 2: Handle Missing Values
#
# Same strategy as Task 1:
#   Text columns   -> MODE
#   Number columns -> MEDIAN if skewed, else MEAN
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

print("\n  Missing values after cleaning (all should be 0):")
print(df.isnull().sum())


# -------------------------------------------------------
# STEP 3: Find and Prepare the Target Column
#
# We need to find the "Churn" column automatically.
# It could be named "Churn", "churn", "CHURN" etc.
#
# Logistic Regression needs numbers (0 and 1) not
# words like "Yes"/"No". So we convert:
#   "Yes" -> 1   (churned)
#   "No"  -> 0   (stayed)
# -------------------------------------------------------
print("\n" + "=" * 50)
print("STEP 3: Preparing Target Column (Churn)")
print("=" * 50)

# Auto-detect churn column
col_lower_map = {col.lower(): col for col in df.columns}
target_column = col_lower_map.get("churn", df.columns[-1])

print(f"\n  Target column detected: '{target_column}'")
print(f"\n  Unique values in target: {df[target_column].unique()}")

# Convert Yes/No to 1/0 if needed
if df[target_column].dtype == "object":
    le = LabelEncoder()
    df[target_column] = le.fit_transform(df[target_column])
    print(f"\n  Encoded: {le.classes_} -> {le.transform(le.classes_)}")

print(f"\n  Churn distribution:")
print(df[target_column].value_counts())
print(f"\n  Churn rate: {df[target_column].mean()*100:.1f}% of customers churned")


# -------------------------------------------------------
# STEP 4: Encode Categorical Features
#
# Drop columns that are just IDs (not useful for ML).
# Then encode remaining text columns to numbers.
# -------------------------------------------------------
print("\n" + "=" * 50)
print("STEP 4: Encoding Categorical Variables")
print("=" * 50)

# Drop ID-like columns that don't help prediction
id_cols = [col for col in df.columns
           if any(word in col.lower() for word in ["id", "customerid", "rownum"])]
if id_cols:
    df = df.drop(columns=id_cols)
    print(f"\n  Dropped ID columns: {id_cols}")

# Separate X and y BEFORE encoding
X = df.drop(columns=[target_column])
y = df[target_column]

# One-hot encode text columns in X only
cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
if cat_cols:
    print(f"\n  Encoding columns: {cat_cols}")
    X = pd.get_dummies(X, columns=cat_cols, drop_first=True)
else:
    print("\n  No categorical columns to encode.")

# Fix pandas 2.0 bool columns
bool_cols = X.select_dtypes(include=["bool"]).columns
X[bool_cols] = X[bool_cols].astype(int)

print(f"\n  Total features after encoding: {X.shape[1]}")


# -------------------------------------------------------
# STEP 5: Train-Test Split
#
# stratify=y keeps the same churn ratio in both
# train and test sets. Important when one class
# has far fewer samples than the other.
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
# STEP 6: Scale Features
#
# Logistic Regression converges faster and performs
# better when features are on the same scale.
# Fit scaler on train only — no data leakage.
# -------------------------------------------------------
print("\n" + "=" * 50)
print("STEP 6: Scaling Features")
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

print("\n  Scaling complete. No data leakage.")


# -------------------------------------------------------
# STEP 7: Train the Logistic Regression Model
#
# Logistic Regression predicts the PROBABILITY that
# a customer will churn (value between 0 and 1).
#
# If probability > 0.5 → predict Churn (1)
# If probability < 0.5 → predict Stay  (0)
#
# max_iter=1000 gives the model enough time to learn.
# -------------------------------------------------------
print("\n" + "=" * 50)
print("STEP 7: Training Logistic Regression Model")
print("=" * 50)

model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X_train, y_train)

print("\n  Model trained successfully!")


# -------------------------------------------------------
# STEP 8: Interpret Coefficients and Odds Ratio
#
# Coefficient:
#   How much each feature affects the log-odds of churn.
#   Positive → increases churn probability
#   Negative → decreases churn probability
#
# Odds Ratio = e^(coefficient)
#   Odds ratio > 1 → feature increases churn risk
#   Odds ratio < 1 → feature decreases churn risk
#   e.g. odds ratio 2.5 for "contract_monthly" means
#   monthly contract customers are 2.5x more likely
#   to churn than others.
# -------------------------------------------------------
print("\n" + "=" * 50)
print("STEP 8: Model Coefficients and Odds Ratios")
print("=" * 50)

coefficients = pd.DataFrame({
    "Feature"    : X_train.columns,
    "Coefficient": model.coef_[0],
    "Odds_Ratio" : np.exp(model.coef_[0])
})

coefficients["Abs_Coef"] = coefficients["Coefficient"].abs()
coefficients = coefficients.sort_values("Abs_Coef", ascending=False)
coefficients = coefficients.drop(columns=["Abs_Coef"])

print(f"\n  Intercept : {model.intercept_[0]:.4f}")
print("\n  Top 10 Most Impactful Features:")
print(coefficients.head(10).to_string(index=False))
print("\n  Tip: Odds Ratio > 1 = increases churn risk")
print("  Tip: Odds Ratio < 1 = decreases churn risk")


# -------------------------------------------------------
# STEP 9: Evaluate the Model
#
# Accuracy  : Overall correct predictions
# Precision : Of predicted churns, how many actually churned?
# Recall    : Of actual churns, how many did we catch?
# ROC-AUC   : How well model separates churners from stayers
#             0.5 = random, 1.0 = perfect
#
# For churn prediction, RECALL is very important —
# missing a churner (false negative) is costly for business.
# -------------------------------------------------------
print("\n" + "=" * 50)
print("STEP 9: Model Evaluation")
print("=" * 50)

y_pred      = model.predict(X_test)
y_pred_prob = model.predict_proba(X_test)[:, 1]

accuracy  = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall    = recall_score(y_test, y_pred, zero_division=0)
auc       = roc_auc_score(y_test, y_pred_prob)

print(f"\n  Accuracy  : {accuracy:.4f}  ({accuracy*100:.1f}% correct)")
print(f"  Precision : {precision:.4f}")
print(f"  Recall    : {recall:.4f}")
print(f"  ROC-AUC   : {auc:.4f}")

print("\n  Confusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
cm_df = pd.DataFrame(
    cm,
    index  =["Actual: Stay", "Actual: Churn"],
    columns=["Predicted: Stay", "Predicted: Churn"]
)
print(cm_df)
print("\n  Diagonal = correct predictions")
print("  Off-diagonal = wrong predictions")

print("\n  Full Classification Report:")
print(classification_report(y_test, y_pred, zero_division=0))


# -------------------------------------------------------
# STEP 10: Plot and Save the ROC Curve
#
# ROC Curve shows the trade-off between:
#   True Positive Rate  (catching actual churners)
#   False Positive Rate (wrongly flagging loyal customers)
#
# The closer the curve hugs the top-left corner,
# the better the model.
# AUC = area under this curve (higher = better)
# -------------------------------------------------------
print("\n" + "=" * 50)
print("STEP 10: Plotting ROC Curve")
print("=" * 50)

fpr, tpr, thresholds = roc_curve(y_test, y_pred_prob)

plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color="blue", linewidth=2,
         label=f"Logistic Regression (AUC = {auc:.4f})")
plt.plot([0, 1], [0, 1], color="gray", linestyle="--",
         label="Random Classifier (AUC = 0.50)")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Churn Prediction")
plt.legend(loc="lower right")
plt.grid(True)
plt.tight_layout()
plt.savefig("Task1_L2_roc_curve.png", dpi=150)
plt.close()

print("\n  ROC Curve saved as 'Task1_L2_roc_curve.png'")


# -------------------------------------------------------
# STEP 11: Save All Results
# -------------------------------------------------------
print("\n" + "=" * 50)
print("STEP 11: Saving Results")
print("=" * 50)

# Save predictions
results_df = pd.DataFrame({
    "Actual"          : y_test.values,
    "Predicted"       : y_pred,
    "Churn_Probability": y_pred_prob.round(4)
})
results_df["Correct"] = results_df["Actual"] == results_df["Predicted"]
results_df.to_csv("Task1_L2_predictions.csv", index=False)

# Save coefficients
coefficients.to_csv("Task1_L2_coefficients.csv", index=False)

# Save confusion matrix
cm_df.to_csv("Task1_L2_confusion_matrix.csv")

# Save metrics summary
metrics_df = pd.DataFrame([{
    "Accuracy" : round(accuracy, 4),
    "Precision": round(precision, 4),
    "Recall"   : round(recall, 4),
    "ROC_AUC"  : round(auc, 4)
}])
metrics_df.to_csv("Task1_L2_metrics.csv", index=False)

print("\n  Files saved:")
print("  Task1_L2_predictions.csv")
print("  Task1_L2_coefficients.csv")
print("  Task1_L2_confusion_matrix.csv")
print("  Task1_L2_metrics.csv")
print("  Task1_L2_roc_curve.png")


# -------------------------------------------------------
# DONE
# -------------------------------------------------------
print("\n" + "=" * 50)
print("Level 2 - Task 1 Complete!")
print("Logistic Regression Model Built Successfully.")
print(f"Accuracy  : {accuracy*100:.1f}%")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"ROC-AUC   : {auc:.4f}")
print("=" * 50)