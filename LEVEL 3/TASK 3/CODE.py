# ============================================================
#  Level 3 - Task 3: Neural Networks with TensorFlow/Keras
#  Dataset : MNIST Handwritten Digit Classification
#  Tools   : Python, TensorFlow/Keras, pandas, matplotlib
#  Author  : JASHWANTH SAI
# ============================================================

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt
import seaborn as sns

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.callbacks import EarlyStopping

from sklearn.metrics import (
    classification_report,
    confusion_matrix
)

# -------------------------------------------------------
# STEP 1: Load the MNIST Dataset
# -------------------------------------------------------
print("=" * 60)
print("STEP 1: Loading MNIST Dataset")
print("=" * 60)

(X_train, y_train), (X_test, y_test) = keras.datasets.mnist.load_data()

print(f"\nTraining Images : {X_train.shape}")
print(f"Testing Images  : {X_test.shape}")

print(f"\nImage Shape     : {X_train[0].shape}")
print(f"Classes         : {np.unique(y_train)}")

# -------------------------------------------------------
# STEP 2: Visualize Sample Images
# -------------------------------------------------------
print("\n" + "=" * 60)
print("STEP 2: Visualizing Sample Images")
print("=" * 60)

fig, axes = plt.subplots(2, 5, figsize=(12, 6))

for i, ax in enumerate(axes.flat):
    ax.imshow(X_train[i], cmap="gray")
    ax.set_title(f"Label: {y_train[i]}")
    ax.axis("off")

plt.tight_layout()
plt.savefig("sample_images.png")
plt.close()

print("\nSample images saved as 'sample_images.png'")

# -------------------------------------------------------
# STEP 3: Preprocess the Dataset
#
# Flatten:
#   28x28 -> 784
#
# Normalize:
#   0-255 -> 0-1
# -------------------------------------------------------
print("\n" + "=" * 60)
print("STEP 3: Preprocessing Data")
print("=" * 60)

X_train = X_train.reshape(-1, 784).astype("float32") / 255.0
X_test  = X_test.reshape(-1, 784).astype("float32") / 255.0

print(f"\nX_train Shape : {X_train.shape}")
print(f"X_test Shape  : {X_test.shape}")

print("\nNormalization Complete!")
print(f"Pixel Range : {X_train.min()} to {X_train.max()}")

# -------------------------------------------------------
# STEP 4: Build Neural Network Architecture
#
# Architecture:
# 784 -> 256 -> 128 -> 64 -> 10
# -------------------------------------------------------
print("\n" + "=" * 60)
print("STEP 4: Building Neural Network")
print("=" * 60)

model = keras.Sequential([

    layers.Input(shape=(784,)),

    layers.Dense(256, activation="relu"),
    layers.Dropout(0.3),

    layers.Dense(128, activation="relu"),
    layers.Dropout(0.2),

    layers.Dense(64, activation="relu"),

    layers.Dense(10, activation="softmax")

])

model.summary()

# -------------------------------------------------------
# STEP 5: Compile the Model
# -------------------------------------------------------
print("\n" + "=" * 60)
print("STEP 5: Compiling Model")
print("=" * 60)

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

print("\nModel Compiled Successfully!")

# -------------------------------------------------------
# STEP 6: Early Stopping
#
# Stops training if validation loss stops improving
# -------------------------------------------------------
early_stop = EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True
)

# -------------------------------------------------------
# STEP 7: Train the Model
#
# Backpropagation happens internally during fit()
# -------------------------------------------------------
print("\n" + "=" * 60)
print("STEP 7: Training Model")
print("=" * 60)

history = model.fit(
    X_train,
    y_train,
    epochs=20,
    batch_size=128,
    validation_split=0.1,
    callbacks=[early_stop],
    verbose=1
)

# -------------------------------------------------------
# STEP 8: Evaluate the Model
# -------------------------------------------------------
print("\n" + "=" * 60)
print("STEP 8: Evaluating Model")
print("=" * 60)

test_loss, test_accuracy = model.evaluate(
    X_test,
    y_test,
    verbose=0
)

print(f"\nTest Loss     : {test_loss:.4f}")
print(f"Test Accuracy : {test_accuracy:.4f}")

# -------------------------------------------------------
# STEP 9: Predictions
# -------------------------------------------------------
print("\n" + "=" * 60)
print("STEP 9: Predictions")
print("=" * 60)

y_pred_prob = model.predict(X_test, verbose=0)
y_pred = np.argmax(y_pred_prob, axis=1)

# -------------------------------------------------------
# STEP 10: Classification Report
# -------------------------------------------------------
print("\n" + "=" * 60)
print("STEP 10: Classification Report")
print("=" * 60)

print(classification_report(y_test, y_pred))

# -------------------------------------------------------
# STEP 11: Plot Training & Validation Loss
# -------------------------------------------------------
print("\n" + "=" * 60)
print("STEP 11: Plotting Loss Curves")
print("=" * 60)

plt.figure(figsize=(10, 5))

plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training vs Validation Loss")
plt.legend()

plt.tight_layout()
plt.savefig("training_validation_loss.png")
plt.close()

print("\nLoss curve saved as 'training_validation_loss.png'")

# -------------------------------------------------------
# STEP 12: Plot Accuracy Curves
# -------------------------------------------------------
plt.figure(figsize=(10, 5))

plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")

plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Training vs Validation Accuracy")
plt.legend()

plt.tight_layout()
plt.savefig("training_validation_accuracy.png")
plt.close()

print("Accuracy curve saved as 'training_validation_accuracy.png'")

# -------------------------------------------------------
# STEP 13: Confusion Matrix
# -------------------------------------------------------
print("\n" + "=" * 60)
print("STEP 13: Confusion Matrix")
print("=" * 60)

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(10, 8))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")

plt.tight_layout()
plt.savefig("confusion_matrix.png")
plt.close()

print("\nConfusion matrix saved as 'confusion_matrix.png'")

# -------------------------------------------------------
# STEP 14: Save Predictions
# -------------------------------------------------------
print("\n" + "=" * 60)
print("STEP 14: Saving Results")
print("=" * 60)

results_df = pd.DataFrame({
    "Actual_Label": y_test,
    "Predicted_Label": y_pred
})

results_df["Correct"] = (
    results_df["Actual_Label"] ==
    results_df["Predicted_Label"]
)

results_df.to_csv("mnist_predictions.csv", index=False)

print("\nPredictions saved as 'mnist_predictions.csv'")

# -------------------------------------------------------
# STEP 15: Save Model
# -------------------------------------------------------
model.save("mnist_neural_network.keras")

print("\nModel saved as 'mnist_neural_network.keras'")

# -------------------------------------------------------
# DONE
# -------------------------------------------------------
print("\n" + "=" * 60)
print("TASK COMPLETE!")
print("=" * 60)

print(f"\nFinal Test Accuracy : {test_accuracy*100:.2f}%")
print(f"Final Test Loss     : {test_loss:.4f}")

print("\nNeural Network trained successfully!")
print("=" * 60)