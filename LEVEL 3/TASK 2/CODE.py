# ============================================================
#  Level 3 - Task 2: Support Vector Machine (SVM)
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
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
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
# SVM finds the best BOUNDARY (called a hyperplane)
# that separates two classes with the MAXIMUM margin.
#
# Think of it like drawing the widest possible road
# between two groups of points on a map.
#
# The points closest to the boundary are called
# SUPPORT VECTORS — they define the boundary.
# -------------------------------------------------------
print("=" * 50)
print("STEP 1: Loading the Churn Dataset")
print("=" * 50)

df = pd.read_csv("churn_data.csv")

print("\n  First 5 rows:")
print(df.head())
print(f"\n  Shape   : {df.shape}")
print(f"\n  Columns : {df.columns.tolist()}")


# -------------------------------------------------------
# STEP 2: Handle Missing Values
# -------------------------------------------------------
print("\n" + "=" * 50)
print("STEP 2: Handling Missing Values")
print("=" * 50)

print("\n  Missing values:")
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
elif df[target_column].dtype == "bool":
    df[target_column] = df[target_column].astype(int)

print(f"\n  Churn rate: {df[target_column].mean()*100:.1f}%")


# -------------------------------------------------------
# STEP 4: Encode Features and Separate X, y
# -------------------------------------------------------
print("\n" + "=" * 50)
print("STEP 4: Encoding Features")
print("=" * 50)

id_cols = [col for col in df.columns
           if any(w in col.lower() for w in ["id", "customerid", "rownum"])]
if id_cols:
    df = df.drop(columns=id_cols)
    print(f"\n  Dropped ID columns: {id_cols}")

X = df.drop(columns=[target_column])
y = df[target_column]

cat_cols = X.select_dtypes(include=["object", "category", "str"]).columns.tolist()
if cat_cols:
    print(f"\n  Encoding columns: {cat_cols}")
    X = pd.get_dummies(X, columns=cat_cols, drop_first=True)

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
# STEP 6: Scale Features
#
# SVM is VERY sensitive to feature scale.
# Without scaling it performs poorly because it
# calculates distances between points.
# This is the most important preprocessing step for SVM.
# -------------------------------------------------------
print("\n" + "=" * 50)
print("STEP 6: Scaling Features")
print("=" * 50)

scaler = StandardScaler()

X_train_scaled = pd.DataFrame(
    scaler.fit_transform(X_train),
    columns=X_train.columns
)
X_test_scaled = pd.DataFrame(
    scaler.transform(X_test),
    columns=X_test.columns
)

print("\n  Scaling complete. Critical for SVM performance.")


# -------------------------------------------------------
# STEP 7: Train SVM with Different Kernels
#
# A KERNEL transforms the data into a higher dimension
# so SVM can find a boundary that wasn't possible before.
#
# LINEAR kernel:
#   Draws a straight line/flat plane between classes.
#   Works well when data is linearly separable.
#   Fast and simple.
#
# RBF (Radial Basis Function) kernel:
#   Draws curved boundaries.
#   Works well when classes overlap or are complex.
#   Most popular kernel in practice.
#
# POLY (Polynomial) kernel:
#   Draws polynomial curves as boundaries.
#   Useful for complex patterns.
#
# We train all three and compare their performance.
# -------------------------------------------------------
print("\n" + "=" * 50)
print("STEP 7: Training SVM with Different Kernels")
print("=" * 50)

kernels     = ["linear", "rbf", "poly"]
kernel_results = []

print(f"\n  {'Kernel':<10} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'F1-Score'}")
print("  " + "-" * 58)

kernel_models = {}

for kernel in kernels:
    svm = SVC(kernel=kernel, probability=True, random_state=42)
    svm.fit(X_train_scaled, y_train)

    y_pred_k = svm.predict(X_test_scaled)

    acc  = accuracy_score(y_test, y_pred_k)
    prec = precision_score(y_test, y_pred_k, zero_division=0)
    rec  = recall_score(y_test, y_pred_k, zero_division=0)
    f1   = f1_score(y_test, y_pred_k, average="weighted", zero_division=0)

    kernel_results.append({
        "Kernel"   : kernel,
        "Accuracy" : round(acc, 4),
        "Precision": round(prec, 4),
        "Recall"   : round(rec, 4),
        "F1_Score" : round(f1, 4)
    })
    kernel_models[kernel] = svm

    print(f"  {kernel:<10} {acc:<12.4f} {prec:<12.4f} {rec:<12.4f} {f1:.4f}")

kernel_df  = pd.DataFrame(kernel_results)
best_kernel = kernel_df.loc[kernel_df["Accuracy"].idxmax(), "Kernel"]

print(f"\n  Best Kernel : {best_kernel}")


# -------------------------------------------------------
# STEP 8: Tune Best Kernel with GridSearchCV
#
# C parameter = how strict the boundary is
#   Small C → allow some misclassifications (smoother)
#   Large C → try to classify everything correctly (rigid)
#
# gamma (RBF only) = how far each point's influence reaches
#   Small gamma → wide influence (smoother boundary)
#   Large gamma → narrow influence (tighter boundary)
# -------------------------------------------------------
print("\n" + "=" * 50)
print(f"STEP 8: Tuning Best Kernel ({best_kernel}) with GridSearchCV")
print("=" * 50)

if best_kernel == "linear":
    param_grid = {"C": [0.01, 0.1, 1, 10]}
else:
    param_grid = {
        "C"    : [0.1, 1, 10],
        "gamma": ["scale", "auto", 0.01, 0.1]
    }

total = 1
for v in param_grid.values():
    total *= len(v)

print(f"\n  Testing {total} combinations for '{best_kernel}' kernel...")
print("  Please wait...")

grid_search = GridSearchCV(
    estimator  = SVC(kernel=best_kernel, probability=True, random_state=42),
    param_grid = param_grid,
    cv         = 5,
    scoring    = "accuracy",
    n_jobs     = -1,
    verbose    = 0
)
grid_search.fit(X_train_scaled, y_train)

best_params = grid_search.best_params_
print(f"\n  Best Parameters : {best_params}")
print(f"  Best CV Accuracy: {grid_search.best_score_:.4f}")


# -------------------------------------------------------
# STEP 9: Train Final Tuned SVM Model
# -------------------------------------------------------
print("\n" + "=" * 50)
print("STEP 9: Training Final Tuned SVM Model")
print("=" * 50)

final_svm = SVC(
    kernel=best_kernel,
    probability=True,
    random_state=42,
    **best_params
)
final_svm.fit(X_train_scaled, y_train)

y_pred      = final_svm.predict(X_test_scaled)
y_pred_prob = final_svm.predict_proba(X_test_scaled)[:, 1]

print("\n  Final SVM model trained successfully!")


# -------------------------------------------------------
# STEP 10: Full Evaluation
# -------------------------------------------------------
print("\n" + "=" * 50)
print("STEP 10: Final Model Evaluation")
print("=" * 50)

accuracy  = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall    = recall_score(y_test, y_pred, zero_division=0)
f1        = f1_score(y_test, y_pred, average="weighted", zero_division=0)
auc       = roc_auc_score(y_test, y_pred_prob)

print(f"\n  Accuracy  : {accuracy:.4f}  ({accuracy*100:.1f}% correct)")
print(f"  Precision : {precision:.4f}")
print(f"  Recall    : {recall:.4f}")
print(f"  F1-Score  : {f1:.4f}")
print(f"  ROC-AUC   : {auc:.4f}")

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
# STEP 11: Cross Validation
# -------------------------------------------------------
print("\n" + "=" * 50)
print("STEP 11: Cross Validation (5-Fold)")
print("=" * 50)

X_all_scaled = scaler.fit_transform(X)

cv_acc = cross_val_score(final_svm, X_all_scaled, y, cv=5,
                         scoring="accuracy", n_jobs=-1)
cv_f1  = cross_val_score(final_svm, X_all_scaled, y, cv=5,
                         scoring="f1_weighted", n_jobs=-1)

print(f"\n  CV Accuracy : {cv_acc.mean():.4f} (+/- {cv_acc.std():.4f})")
print(f"  Per Fold    : {cv_acc.round(4)}")
print(f"\n  CV F1-Score : {cv_f1.mean():.4f} (+/- {cv_f1.std():.4f})")
print(f"  Per Fold    : {cv_f1.round(4)}")


# -------------------------------------------------------
# STEP 12: Visualize Decision Boundary using PCA
#
# SVM works in many dimensions but we can only draw
# in 2D. PCA reduces all features down to 2 so we
# can actually SEE the decision boundary the SVM drew.
#
# The boundary shows HOW the SVM separates churners
# from non-churners in 2D space.
# -------------------------------------------------------
print("\n" + "=" * 50)
print("STEP 12: Visualizing Decision Boundary (PCA 2D)")
print("=" * 50)

pca   = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_all_scaled)

explained = pca.explained_variance_ratio_
print(f"\n  PCA variance captured:")
print(f"  PC1 = {explained[0]*100:.1f}%  |  PC2 = {explained[1]*100:.1f}%")
print(f"  Total = {sum(explained)*100:.1f}%")

# Train SVM on 2D PCA data for visualization
svm_2d = SVC(kernel=best_kernel, probability=True,
             random_state=42, **best_params)
svm_2d.fit(X_pca, y)

# Create mesh grid for boundary
x_min, x_max = X_pca[:, 0].min() - 1, X_pca[:, 0].max() + 1
y_min, y_max = X_pca[:, 1].min() - 1, X_pca[:, 1].max() + 1
xx, yy = np.meshgrid(
    np.linspace(x_min, x_max, 300),
    np.linspace(y_min, y_max, 300)
)
Z = svm_2d.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)

# Plot decision boundary
plt.figure(figsize=(10, 7))
plt.contourf(xx, yy, Z, alpha=0.3,
             cmap=plt.cm.RdYlGn)
plt.contour(xx, yy, Z, colors="black",
            linewidths=1, linestyles="--")

colors = {0: "green", 1: "red"}
labels = {0: "Stay", 1: "Churn"}

for cls in [0, 1]:
    mask = y.values == cls
    plt.scatter(
        X_pca[mask, 0], X_pca[mask, 1],
        c=colors[cls], label=labels[cls],
        alpha=0.6, s=30, edgecolors="k",
        linewidths=0.3
    )

plt.xlabel(f"PC1 ({explained[0]*100:.1f}% variance)")
plt.ylabel(f"PC2 ({explained[1]*100:.1f}% variance)")
plt.title(f"SVM Decision Boundary ({best_kernel} kernel) - PCA 2D")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("Task2_L3_decision_boundary.png", dpi=150)
plt.close()

print("\n  Decision boundary saved as 'Task2_L3_decision_boundary.png'")


# -------------------------------------------------------
# STEP 13: Kernel Comparison Bar Chart
# -------------------------------------------------------
print("\n" + "=" * 50)
print("STEP 13: Kernel Comparison Chart")
print("=" * 50)

metrics   = ["Accuracy", "Precision", "Recall", "F1_Score"]
x         = np.arange(len(kernels))
width     = 0.2
colors_bar = ["steelblue", "coral", "mediumseagreen", "gold"]

fig, ax = plt.subplots(figsize=(12, 6))

for i, metric in enumerate(metrics):
    values = [kernel_df.loc[kernel_df["Kernel"] == k, metric].values[0]
              for k in kernels]
    ax.bar(x + i * width, values, width,
           label=metric, color=colors_bar[i])

ax.set_xlabel("Kernel")
ax.set_ylabel("Score")
ax.set_title("SVM Kernel Comparison - All Metrics")
ax.set_xticks(x + width * 1.5)
ax.set_xticklabels([k.upper() for k in kernels])
ax.legend()
ax.set_ylim(0, 1.1)
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("Task2_L3_kernel_comparison.png", dpi=150)
plt.close()

print("\n  Kernel comparison chart saved as 'Task2_L3_kernel_comparison.png'")


# -------------------------------------------------------
# STEP 14: ROC Curve — All Kernels Compared
# -------------------------------------------------------
print("\n" + "=" * 50)
print("STEP 14: ROC Curve Comparison")
print("=" * 50)

plt.figure(figsize=(9, 6))
colors_roc = ["blue", "orange", "green"]

for i, kernel in enumerate(kernels):
    model    = kernel_models[kernel]
    prob     = model.predict_proba(X_test_scaled)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, prob)
    auc_k    = roc_auc_score(y_test, prob)
    plt.plot(fpr, tpr, color=colors_roc[i], linewidth=2,
             label=f"{kernel.upper()} (AUC = {auc_k:.4f})")

plt.plot([0, 1], [0, 1], color="gray", linestyle="--",
         label="Random (AUC = 0.50)")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve — SVM Kernel Comparison")
plt.legend(loc="lower right")
plt.grid(True)
plt.tight_layout()
plt.savefig("Task2_L3_roc_curve.png", dpi=150)
plt.close()

print(f"\n  Final AUC ({best_kernel}) : {auc:.4f}")
print("  ROC curve saved as 'Task2_L3_roc_curve.png'")


# -------------------------------------------------------
# STEP 15: Save All Results
# -------------------------------------------------------
print("\n" + "=" * 50)
print("STEP 15: Saving Results")
print("=" * 50)

kernel_df.to_csv("Task2_L3_kernel_comparison.csv", index=False)

results_df = pd.DataFrame({
    "Actual"           : y_test.values,
    "Predicted"        : y_pred,
    "Churn_Probability": y_pred_prob.round(4)
})
results_df["Correct"] = results_df["Actual"] == results_df["Predicted"]
results_df.to_csv("Task2_L3_predictions.csv", index=False)

cm_df.to_csv("Task2_L3_confusion_matrix.csv")

metrics_df = pd.DataFrame([{
    "Model"     : f"SVM ({best_kernel} kernel)",
    "Kernel"    : best_kernel,
    "Params"    : str(best_params),
    "Accuracy"  : round(accuracy, 4),
    "Precision" : round(precision, 4),
    "Recall"    : round(recall, 4),
    "F1_Score"  : round(f1, 4),
    "ROC_AUC"   : round(auc, 4),
    "CV_Accuracy": round(cv_acc.mean(), 4)
}])
metrics_df.to_csv("Task2_L3_metrics.csv", index=False)

print("\n  Files saved:")
print("  Task2_L3_kernel_comparison.csv")
print("  Task2_L3_predictions.csv")
print("  Task2_L3_confusion_matrix.csv")
print("  Task2_L3_metrics.csv")
print("  Task2_L3_decision_boundary.png")
print("  Task2_L3_kernel_comparison.png")
print("  Task2_L3_roc_curve.png")


# -------------------------------------------------------
# DONE
# -------------------------------------------------------
print("\n" + "=" * 50)
print("Level 3 - Task 2 Complete!")
print("SVM Classifier Built Successfully.")
print(f"Best Kernel  : {best_kernel}")
print(f"Best Params  : {best_params}")
print(f"Accuracy     : {accuracy*100:.1f}%")
print(f"F1-Score     : {f1:.4f}")
print(f"ROC-AUC      : {auc:.4f}")
print(f"CV Accuracy  : {cv_acc.mean():.4f} (+/- {cv_acc.std():.4f})")
print("=" * 50)