"""
================================================================================
Practical 7 — Part A: NN on Image Data (MNIST Handwritten Digits)
Course: CSUC301 – Machine Learning (2025-26 ODD)
Reference: 2025-26-ODD-CE362-ML-PracticalList.pdf (Practical 7, Part A)

Objective:
  Implement and evaluate a feedforward NN classifier on image data (MNIST),
  and record baseline results for comparison with CNN (Practical 8).

Dataset: MNIST Handwritten Digits — keras.datasets.mnist.load_data()
  70,000 samples (60,000 train / 10,000 test), 28x28 grayscale images,
  10 classes (digits 0–9).

Preprocessing:
  - Normalize pixel values to [0, 1] by dividing by 255.0.
  - Flatten each image from 28x28 -> 784-d vector (spatial structure lost).
  - One-hot encode labels.

Architecture (plain NN, same as Part B uses for text):
  Input (784) -> Hidden 1 (32 neurons, ReLU) -> Hidden 2 (16 neurons, ReLU)
  -> Output (10 neurons, Softmax)

Compile: Categorical Cross-Entropy loss, Adam optimizer, Accuracy metric.
Trains for sufficient epochs; plots training & validation loss & accuracy.
Evaluates on test set: accuracy, precision, recall, F1-score.

Key questions (from practical):
  1. Why is flattening required? What information is lost? (spatial structure)
  3. Why Softmax in output? (multi-class probabilities summing to 1)
  4. What is Categorical Cross-Entropy?

Tools: TensorFlow 2.x / Keras, NumPy, Scikit-learn, Matplotlib/Seaborn
================================================================================
"""

import numpy as np
import matplotlib.pyplot as plt
import time

try:
    import seaborn as sns
    HAS_SEABORN = True
except ImportError:
    HAS_SEABORN = False

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.utils import to_categorical

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SAVE_FIGURES = True
FIGURE_DIR = "."
RANDOM_SEED = 42
N_EPOCHS = 15
BATCH_SIZE = 128
tf.random.set_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


def save_fig(name):
    if SAVE_FIGURES:
        import os
        os.makedirs(FIGURE_DIR, exist_ok=True)
        path = os.path.join(FIGURE_DIR, name)
        plt.savefig(path, dpi=150, bbox_inches="tight")
        print(f"[Saved] {path}")


# ===========================================================================
# STEP 1 — Load MNIST dataset
# ===========================================================================
print("=" * 70)
print("Practical 7 — Part A: NN on Image Data (MNIST Handwritten Digits)")
print("=" * 70)

(X_train_raw, y_train_raw), (X_test_raw, y_test_raw) = keras.datasets.mnist.load_data()
print(f"MNIST loaded: train={X_train_raw.shape}, test={X_test_raw.shape}")
print(f"Image size: 28x28 grayscale, 10 classes (digits 0-9)")

# ---------------------------------------------------------------------------
# STEP 2 — Preprocessing: normalize + flatten + one-hot
# ===========================================================================
print("\n" + "-" * 70)
print("STEP 2: Preprocessing — normalize / flatten / one-hot encode")
print("-" * 70)

# Normalize pixel values to [0, 1].
X_train = X_train_raw.astype("float32") / 255.0
X_test = X_test_raw.astype("float32") / 255.0

# Flatten 28x28 -> 784-d vector.
n_pixels = X_train.shape[1] * X_train.shape[2]  # 784
X_train_flat = X_train.reshape(X_train.shape[0], n_pixels)
X_test_flat = X_test.reshape(X_test.shape[0], n_pixels)
print(f"Flattened shape: train={X_train_flat.shape}, test={X_test_flat.shape}")

# One-hot encode labels (10 classes).
y_train_cat = to_categorical(y_train_raw, num_classes=10)
y_test_cat = to_categorical(y_test_raw, num_classes=10)

# Use an 80/20 train/validation split from the 60k training set
# (to mirror the "identical train/test split" note across practicals).
X_train_sub, X_val_sub, y_train_sub, y_val_sub, y_train_raw_sub, y_val_raw_sub = \
    train_test_split(
        X_train_flat, y_train_cat, y_train_raw,
        test_size=0.2, random_state=RANDOM_SEED, stratify=y_train_raw
    )
print(f"Train/Val split: train={X_train_sub.shape[0]}, val={X_val_sub.shape[0]}")

# ---------------------------------------------------------------------------
# STEP 3 — Build plain NN architecture
# ===========================================================================
print("\n" + "-" * 70)
print("STEP 3: Build plain NN architecture")
print("-" * 70)
print("""
Architecture (plain NN on flattened pixels):
  Input Layer  : 784 neurons (28x28 flattened)
  Hidden Layer 1: 32 neurons, ReLU
  Hidden Layer 2: 16 neurons, ReLU
  Output Layer : 10 neurons, Softmax  (one per digit 0-9)

Note: Flattening is required because a plain Dense layer expects a 1-D vector.
Information lost: spatial (2D) structure / local pixel relationships — which
is exactly why CNNs outperform plain NNs on images (see Practical 8).
""")

model = models.Sequential([
    layers.Dense(32, activation="relu", input_shape=(n_pixels,),
                 name="Hidden1_ReLU_32"),
    layers.Dense(16, activation="relu",
                 name="Hidden2_ReLU_16"),
    layers.Dense(10, activation="softmax",
                 name="Output_Softmax_10"),
])

model.summary()

model.compile(
    optimizer=keras.optimizers.Adam(),
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)

# ---------------------------------------------------------------------------
# STEP 4 — Train
# ===========================================================================
print("\n" + "-" * 70)
print("STEP 4: Train the model")
print("-" * 70)

start = time.time()
history = model.fit(
    X_train_sub, y_train_sub,
    epochs=N_EPOCHS,
    batch_size=BATCH_SIZE,
    validation_data=(X_val_sub, y_val_sub),
    verbose=1,
)
train_time = time.time() - start
print(f"\nTraining time: {train_time:.2f} seconds")

# ---------------------------------------------------------------------------
# STEP 5 — Evaluate on test set
# ===========================================================================
print("\n" + "-" * 70)
print("STEP 5: Evaluate on the test set")
print("-" * 70)

test_loss, test_acc = model.evaluate(X_test_flat, y_test_cat, verbose=0)
print(f"Test Loss:  {test_loss:.4f}")
print(f"Test Accuracy: {test_acc:.4f}")

y_prob = model.predict(X_test_flat, verbose=0)
y_pred = np.argmax(y_prob, axis=1)

acc = accuracy_score(y_test_raw, y_pred)
prec = precision_score(y_test_raw, y_pred, average="macro", zero_division=0)
rec = recall_score(y_test_raw, y_pred, average="macro", zero_division=0)
f1 = f1_score(y_test_raw, y_pred, average="macro", zero_division=0)

print(f"\nTest Metrics (macro-averaged):")
print(f"  Accuracy : {acc:.4f}")
print(f"  Precision: {prec:.4f}")
print(f"  Recall   : {rec:.4f}")
print(f"  F1-score : {f1:.4f}")

print("\nClassification Report:")
print(classification_report(y_test_raw, y_pred, zero_division=0))

# Save baseline metrics for Practical 8 comparison.
baseline_metrics = {
    "model": "NN (Practical 7 Part A)",
    "dataset": "MNIST",
    "test_accuracy": acc,
    "test_precision": prec,
    "test_recall": rec,
    "test_f1": f1,
}
import json
with open("practical7_nn_mnist_baseline.json", "w") as f:
    json.dump(baseline_metrics, f, indent=2)
print("\n[Saved] practical7_nn_mnist_baseline.json (baseline for Practical 8 CNN comparison)")

# ---------------------------------------------------------------------------
# STEP 6 — Visualizations: curves + confusion matrix
# ===========================================================================
print("\n" + "-" * 70)
print("STEP 6: Visualizations")
print("-" * 70)

plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history["loss"], label="Train Loss", color="steelblue")
plt.plot(history.history["val_loss"], label="Val Loss", color="crimson")
plt.xlabel("Epoch")
plt.ylabel("Categorical Cross-Entropy Loss")
plt.title("NN on MNIST — Loss per Epoch")
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
plt.plot(history.history["accuracy"], label="Train Acc", color="seagreen")
plt.plot(history.history["val_accuracy"], label="Val Acc", color="darkorange")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("NN on MNIST — Accuracy per Epoch")
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
save_fig("practical7_nn_mnist_curves.png")
plt.show()

cm = confusion_matrix(y_test_raw, y_pred)
plt.figure(figsize=(7, 6))
if HAS_SEABORN:
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
else:
    plt.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.colorbar()
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, cm[i, j], ha="center", va="center")
plt.xlabel("Predicted Digit")
plt.ylabel("Actual Digit")
plt.title("NN on MNIST — Confusion Matrix (Test Set)")
plt.tight_layout()
save_fig("practical7_nn_mnist_confusion_matrix.png")
plt.show()

# Identify most confused digit pairs.
print("\nMost frequently confused digit pairs (off-diagonal of confusion matrix):")
np.fill_diagonal(cm, 0)
confused = np.unravel_index(np.argsort(cm.ravel())[-5:][::-1], cm.shape)
for (r, c) in zip(*confused):
    if cm[r, c] > 0:
        print(f"  True={r} predicted as {c}: {cm[r, c]} times")

print("\n" + "=" * 70)
print("Practical 7 Part A (NN on MNIST) complete. Baseline saved.")
print("=" * 70)
