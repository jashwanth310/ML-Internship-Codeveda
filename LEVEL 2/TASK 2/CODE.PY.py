# ============================================================
#  Level 2 - Task 2: Decision Trees for Classification
#  Dataset : Iris Dataset
#  Tools   : Python, pandas, scikit-learn, matplotlib
#  Author  : [Your Name]
# ============================================================

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')                  # saves plots as files (works in PyCharm)
import matplotlib.pyplot as plt
from sklearn.tree import (
    DecisionTreeClassifier,
    plot_tree,
    export_text
)
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report
)


# -------------------------------------------------------
# STEP 1: Load the Dataset
#
# Iris dataset has 150 flower samples with 4 features:
#   sepal length, sepal width, petal length, petal width
#
# Goal: Classify each flower into one of 3 species:
#   Setosa, Versicolor, Virginica
# -------------------------------------------------------
print("=" * 50)
print("STEP 1: Loading the Iris Dataset")
print("=" * 50)

df = pd.read_csv("iris.csv")

print("\n  First 5 rows:")
print(df.head())
print(f"\n  Shape   : {df.shape}")
print(f"\n  Columns : {df.columns.tolist()}")
print("\n  Class Distribution:")
print(df.iloc[:, -1].value_counts())


# -------------------------------------------------------
# STEP 2: Handle Missing Values
#
# Always check even if the dataset looks clean.
# Good habit for real-world ML projects.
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
        fill_values[col] = (
            df[col].median() if df[col].skew() > 1 else df[col].mean()
        )

df = df.fillna(fill_values)
print("\n  Dataset is clean and ready.")


# -------------------------------------------------------
# STEP 3: Separate Features (X) and Target (y)
#
# X = 4 flower measurements (what we know)
# y = flower species         (what we predict)
# -------------------------------------------------------
print("\n" + "=" * 50)
print("STEP 3: Separating Features (X) and Target (y)")
print("=" * 50)

target_column = df.columns[-1]

X = df.drop(columns=[target_column])
y = df[target_column]

bool_cols = X.select_dtypes(include=["bool"]).columns
X[bool_cols] = X[bool_cols].astype(int)

print(f"\n  Target column : '{target_column}'")
print(f"  X shape       : {X.shape}")
print(f"  y shape       : {y.shape}")
print(f"  Classes       : {y.unique().tolist()}")


# -------------------------------------------------------
# STEP 4: Train-Test Split
#
# stratify=y ensures all 3 flower classes appear
# in both train and test sets proportionally.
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
# STEP 5: Train the Full (Unpruned) Decision Tree
#
# A Decision Tree splits data by asking yes/no questions:
#   "Is petal length < 2.5?"
#     YES -> likely Setosa
#     NO  -> ask another question...
#
# max_depth=None means the tree grows until it perfectly
# fits the training data — this causes OVERFITTING.
# The tree memorizes the training data but fails on
# new data it has never seen.
#
# We train this first to SHOW why pruning is needed.
# -------------------------------------------------------
print("\n" + "=" * 50)
print("STEP 5: Training Full (Unpruned) Decision Tree")
print("=" * 50)

full_tree = DecisionTreeClassifier(random_state=42)
full_tree.fit(X_train, y_train)

y_pred_full   = full_tree.predict(X_test)
acc_full      = accuracy_score(y_test, y_pred_full)
f1_full       = f1_score(y_test, y_pred_full, average="weighted", zero_division=0)
depth_full    = full_tree.get_depth()
leaves_full   = full_tree.get_n_leaves()

print(f"\n  Tree Depth   : {depth_full}")
print(f"  Leaf Nodes   : {leaves_full}")
print(f"  Accuracy     : {acc_full:.4f}")
print(f"  F1-Score     : {f1_full:.4f}")
print(f"\n  Warning: Deep tree = likely overfitting!")


# -------------------------------------------------------
# STEP 6: Prune the Tree (Try Different max_depth)
#
# Pruning = limiting how deep the tree can grow.
# This forces the tree to learn GENERAL patterns
# instead of memorizing every single training sample.
#
# We test max_depth from 1 to 10 and compare:
#   Train accuracy vs Test accuracy
#
# If train accuracy >> test accuracy = overfitting
# The best depth is where test accuracy is highest.
# -------------------------------------------------------
print("\n" + "=" * 50)
print("STEP 6: Pruning - Testing Different max_depth Values")
print("=" * 50)

depth_results = []

print(f"\n  {'Depth':<8} {'Train Acc':<12} {'Test Acc':<12} {'F1-Score'}")
print("  " + "-" * 45)

for depth in range(1, 11):
    tree = DecisionTreeClassifier(max_depth=depth, random_state=42)
    tree.fit(X_train, y_train)

    train_acc = accuracy_score(y_train, tree.predict(X_train))
    test_acc  = accuracy_score(y_test,  tree.predict(X_test))
    f1        = f1_score(y_test, tree.predict(X_test),
                         average="weighted", zero_division=0)

    depth_results.append({
        "Max_Depth" : depth,
        "Train_Acc" : round(train_acc, 4),
        "Test_Acc"  : round(test_acc, 4),
        "F1_Score"  : round(f1, 4)
    })

    print(f"  {depth:<8} {train_acc:<12.4f} {test_acc:<12.4f} {f1:.4f}")

depth_df = pd.DataFrame(depth_results)

# Pick best depth by test accuracy
best_row   = depth_df.loc[depth_df["Test_Acc"].idxmax()]
best_depth = int(best_row["Max_Depth"])

print(f"\n  Best max_depth = {best_depth}")
print(f"  Best Test Accuracy = {best_row['Test_Acc']:.4f}")


# -------------------------------------------------------
# STEP 7: Train the Final Pruned Tree
#
# Now we train using the best depth we found.
# This is our final, production-ready model.
# -------------------------------------------------------
print("\n" + "=" * 50)
print(f"STEP 7: Training Final Pruned Tree (max_depth={best_depth})")
print("=" * 50)

pruned_tree = DecisionTreeClassifier(
    max_depth=best_depth,
    random_state=42
)
pruned_tree.fit(X_train, y_train)

y_pred = pruned_tree.predict(X_test)

print("\n  Pruned tree trained successfully!")
print(f"  Tree Depth  : {pruned_tree.get_depth()}")
print(f"  Leaf Nodes  : {pruned_tree.get_n_leaves()}")


# -------------------------------------------------------
# STEP 8: Evaluate the Final Model
#
# Accuracy:
#   Overall percentage of correct predictions.
#
# F1-Score:
#   Balance between Precision and Recall.
#   Better metric than accuracy when classes are unequal.
#   Range: 0 to 1 (higher is better)
#
# Confusion Matrix:
#   Shows correct vs wrong predictions per class.
#   Diagonal = correct, Off-diagonal = errors.
# -------------------------------------------------------
print("\n" + "=" * 50)
print("STEP 8: Evaluating the Final Pruned Model")
print("=" * 50)

accuracy = accuracy_score(y_test, y_pred)
f1       = f1_score(y_test, y_pred, average="weighted", zero_division=0)

print(f"\n  Accuracy : {accuracy:.4f}  ({accuracy*100:.1f}% correct)")
print(f"  F1-Score : {f1:.4f}")

print("\n  Confusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
classes = pruned_tree.classes_
cm_df = pd.DataFrame(
    cm,
    index  =[f"Actual: {c}"    for c in classes],
    columns=[f"Predicted: {c}" for c in classes]
)
print(cm_df)

print("\n  Full Classification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

# Compare pruned vs unpruned
print("\n  Pruned vs Unpruned Comparison:")
print(f"  {'Model':<20} {'Depth':<8} {'Accuracy':<12} {'F1-Score'}")
print("  " + "-" * 50)
print(f"  {'Unpruned Tree':<20} {depth_full:<8} {acc_full:<12.4f} {f1_full:.4f}")
print(f"  {'Pruned Tree':<20} {pruned_tree.get_depth():<8} {accuracy:<12.4f} {f1:.4f}")


# -------------------------------------------------------
# STEP 9: Cross Validation
#
# Cross validation splits data into 5 parts.
# It trains on 4 parts and tests on 1 part, 5 times.
# This gives a more reliable accuracy estimate than
# a single train-test split.
# -------------------------------------------------------
print("\n" + "=" * 50)
print("STEP 9: Cross Validation (5-Fold)")
print("=" * 50)

cv_scores = cross_val_score(pruned_tree, X, y, cv=5, scoring="accuracy")

print(f"\n  CV Scores per fold : {cv_scores.round(4)}")
print(f"  Mean CV Accuracy   : {cv_scores.mean():.4f}")
print(f"  Std Deviation      : {cv_scores.std():.4f}")
print("\n  Low std deviation = model is stable and consistent.")


# -------------------------------------------------------
# STEP 10: Visualize the Decision Tree
#
# This shows the actual questions the model asks
# to classify each flower. Very powerful for explaining
# your model to non-technical people in interviews.
# -------------------------------------------------------
print("\n" + "=" * 50)
print("STEP 10: Visualizing the Decision Tree")
print("=" * 50)

feature_names = X.columns.tolist()
class_names   = pruned_tree.classes_.tolist()

plt.figure(figsize=(20, 10))
plot_tree(
    pruned_tree,
    feature_names=feature_names,
    class_names=class_names,
    filled=True,
    rounded=True,
    fontsize=12
)
plt.title(f"Decision Tree (max_depth={best_depth})", fontsize=16)
plt.tight_layout()
plt.savefig("Task2_L2_decision_tree.png", dpi=150)
plt.close()

print("\n  Tree visualization saved as 'Task2_L2_decision_tree.png'")

# Also print text version of tree
print("\n  Text version of the tree:")
tree_text = export_text(pruned_tree, feature_names=feature_names)
print(tree_text)


# -------------------------------------------------------
# STEP 11: Plot Accuracy vs Tree Depth
#
# This chart makes it visually obvious WHY we pruned
# and which depth is the sweet spot.
# Great to show in your internship report!
# -------------------------------------------------------
print("\n" + "=" * 50)
print("STEP 11: Plotting Accuracy vs Depth")
print("=" * 50)

plt.figure(figsize=(10, 6))
plt.plot(depth_df["Max_Depth"], depth_df["Train_Acc"],
         marker="o", label="Train Accuracy", color="blue")
plt.plot(depth_df["Max_Depth"], depth_df["Test_Acc"],
         marker="s", label="Test Accuracy", color="orange")
plt.axvline(x=best_depth, color="red", linestyle="--",
            label=f"Best Depth = {best_depth}")
plt.xlabel("Max Tree Depth")
plt.ylabel("Accuracy")
plt.title("Accuracy vs Tree Depth (Pruning Effect)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("Task2_L2_depth_vs_accuracy.png", dpi=150)
plt.close()

print("\n  Depth vs Accuracy chart saved as 'Task2_L2_depth_vs_accuracy.png'")


# -------------------------------------------------------
# STEP 12: Save All Results
# -------------------------------------------------------
print("\n" + "=" * 50)
print("STEP 12: Saving Results")
print("=" * 50)

depth_df.to_csv("Task2_L2_depth_comparison.csv", index=False)

predictions_df = pd.DataFrame({
    "Actual"   : y_test.values,
    "Predicted": y_pred
})
predictions_df["Correct"] = predictions_df["Actual"] == predictions_df["Predicted"]
predictions_df.to_csv("Task2_L2_predictions.csv", index=False)

cm_df.to_csv("Task2_L2_confusion_matrix.csv")

metrics_df = pd.DataFrame([{
    "Model"     : "Pruned Decision Tree",
    "Max_Depth" : best_depth,
    "Accuracy"  : round(accuracy, 4),
    "F1_Score"  : round(f1, 4),
    "CV_Mean"   : round(cv_scores.mean(), 4),
    "CV_Std"    : round(cv_scores.std(), 4)
}])
metrics_df.to_csv("Task2_L2_metrics.csv", index=False)

print("\n  Files saved:")
print("  Task2_L2_depth_comparison.csv")
print("  Task2_L2_predictions.csv")
print("  Task2_L2_confusion_matrix.csv")
print("  Task2_L2_metrics.csv")
print("  Task2_L2_decision_tree.png")
print("  Task2_L2_depth_vs_accuracy.png")


# -------------------------------------------------------
# DONE
# -------------------------------------------------------
print("\n" + "=" * 50)
print("Level 2 - Task 2 Complete!")
print("Decision Tree Classifier Built Successfully.")
print(f"Best Depth    : {best_depth}")
print(f"Accuracy      : {accuracy*100:.1f}%")
print(f"F1-Score      : {f1:.4f}")
print(f"CV Accuracy   : {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
print("=" * 50)