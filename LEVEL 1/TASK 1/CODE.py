# ============================================================
#  Task 1: Data Preprocessing for Machine Learning
#  Dataset : House Prediction Data Set
#  Tools   : Python, pandas, scikit-learn
#  Author  : JASHWANTH SAI 
# ============================================================
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
# -------------------------------------------------------
# STEP 1: Load the Dataset
# -------------------------------------------------------
df = pd.read_csv("house_prediction.csv")

print("=" * 50)
print("STEP 1: Dataset Loaded Successfully")
print("=" * 50)
print("\nFirst 5 rows:")
print(df.head())
print("\nShape (rows, columns):", df.shape)
print("\nColumn Names:")
print(df.columns.tolist())
print("\nData Types:")
print(df.dtypes)
print("\nMissing Values (Before Cleaning):")
print(df.isnull().sum())


# -------------------------------------------------------
# STEP 2: Handle Missing Values
#
# Modern pandas (2.0+) broke inplace=True on columns.
# Fix: build a dictionary of fill values first, then
# call df.fillna(dict) once — no warnings, no errors.
#
#   Text columns   -> MODE  (most common word)
#   Number columns -> MEDIAN if skewed, else MEAN
# -------------------------------------------------------
print("\n" + "=" * 50)
print("STEP 2: Handling Missing Values")
print("=" * 50)

fill_values = {}
for col in df.columns:
    if not pd.api.types.is_numeric_dtype(df[col]):
        fill_values[col] = df[col].mode()[0]
        print(f"  {col} -> MODE")
    else:
        if df[col].skew() > 1:
            fill_values[col] = df[col].median()
            print(f"  {col} -> MEDIAN (skewed)")
        else:
            fill_values[col] = df[col].mean()
            print(f"  {col} -> MEAN")

df = df.fillna(fill_values)

print("\nMissing Values After Cleaning (all should be 0):")
print(df.isnull().sum())


# -------------------------------------------------------
# STEP 3: Separate Features (X) and Target (y)
#
# Must happen BEFORE encoding so the price column is safe.
# Auto-detects the column name regardless of casing.
# -------------------------------------------------------
print("\n" + "=" * 50)
print("STEP 3: Separating Features (X) and Target (y)")
print("=" * 50)

col_lower_map = {col.lower(): col for col in df.columns}

if "price" in col_lower_map:
    target_column = col_lower_map["price"]
else:
    target_column = df.columns[-1]
    print(f"  'price' not found - using last column: '{target_column}'")

X = df.drop(columns=[target_column])
y = df[target_column]

print(f"\nTarget column : '{target_column}'")
print(f"X shape       : {X.shape}")
print(f"y shape       : {y.shape}")


# -------------------------------------------------------
# STEP 4: Encode Categorical Variables (One-Hot Encoding)
#
# Converts text columns into 0s and 1s.
# Only runs if text columns actually exist in X.
# -------------------------------------------------------
print("\n" + "=" * 50)
print("STEP 4: One-Hot Encoding")
print("=" * 50)

cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()

if cat_cols:
    print(f"\n  Categorical columns found: {cat_cols}")
    X = pd.get_dummies(X, columns=cat_cols, drop_first=True)
    print("\n  Columns after encoding:")
    print(X.columns.tolist())
else:
    print("\n  No categorical columns found - skipping encoding.")

print(f"\n  Total features: {X.shape[1]}")


# -------------------------------------------------------
# STEP 5: Standardize Numerical Features
#
# pandas 2.0 get_dummies() now creates bool columns
# instead of int — so we convert bool to int first,
# then scale all numeric columns.
# -------------------------------------------------------
print("\n" + "=" * 50)
print("STEP 5: Standardization")
print("=" * 50)

X = X.copy()

# Fix: convert bool columns created by get_dummies to int
bool_cols = X.select_dtypes(include=["bool"]).columns
X[bool_cols] = X[bool_cols].astype(int)

# Scale only real numeric columns
numeric_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()

if numeric_cols:
    scaler = StandardScaler()
    X[numeric_cols] = scaler.fit_transform(X[numeric_cols])
    print(f"\n  Scaled columns: {numeric_cols}")
else:
    print("\n  No numeric columns found to scale.")

print("\n  Standardization complete. All features now have mean=0, std=1")


# -------------------------------------------------------
# STEP 6: Train-Test Split (80% train / 20% test)
# -------------------------------------------------------
print("\n" + "=" * 50)
print("STEP 6: Train-Test Split")
print("=" * 50)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"\nTraining samples : {X_train.shape[0]}")
print(f"Testing  samples : {X_test.shape[0]}")


# -------------------------------------------------------
# STEP 7: Save All Files
# -------------------------------------------------------
print("\n" + "=" * 50)
print("STEP 7: Saving Processed Data")
print("=" * 50)

df.to_csv("house_prediction_cleaned.csv", index=False)
X_train.to_csv("X_train.csv", index=False)
X_test.to_csv("X_test.csv", index=False)
y_train.to_csv("y_train.csv", index=False)
y_test.to_csv("y_test.csv", index=False)

print("\nFiles saved:")
print("  house_prediction_cleaned.csv")
print("  X_train.csv  |  X_test.csv")
print("  y_train.csv  |  y_test.csv")

print("\n" + "=" * 50)
print("Task 1 Complete! Data is ready for Machine Learning.")
print("=" * 50)