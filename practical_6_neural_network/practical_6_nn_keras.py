"""
================================================================================
Practical 6 — Feedforward Neural Network with Keras/TensorFlow (Part B)
Course: CSUC301 – Machine Learning (2025-26 ODD)
Reference: 2025-26-ODD-CE362-ML-PracticalList.pdf (Practical 6, Part B)

Objective:
  Implement the IDENTICAL architecture as Part A using the Keras Sequential API,
  on the same dataset and same train/test split. Compare training time, accuracy,
  loss, and ease of implementation with Part A (from scratch).

Architecture (identical to Part A):
  Input -> Hidden 1 (ReLU, 4 neurons) -> Hidden 2 (ReLU, 3 neurons)
  -> Output (Softmax, n_classes)

Compile: Adam optimizer, Categorical Cross-Entropy loss, Accuracy metric.
Tools: TensorFlow 2.x / Keras, NumPy, Scikit-learn, Matplotlib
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

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SAVE_FIGURES = True
FIGURE_DIR = "."
RANDOM_SEED = 42
LEARNING_RATE = 0.01
N_EPOCHS = 200
BATCH_SIZE = 16
HIDDEN1_NEURONS = 4   # ReLU  (matches Part A)
HIDDEN2_NEURONS = 3   # ReLU  (matches Part A)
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
# STEP 1 — Load & prepare dataset (SAME as Part A)
# ===========================================================================
print("=" * 70)
print("Practical 6 — Feedforward NN with Keras/TensorFlow (Part B)")
print("=" * 70)

iris = load_iris()
X = iris.data
y = iris.target
feature_names = iris.feature_names
target_names = iris.target_names

print(f"Dataset: Iris — {X.shape[0]} samples, {X.shape[1]} features, "
      f"{len(target_names)} classes: {list(target_names)}")

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# SAME train/test split as Part A (test_size=0.2, random_state=42, stratify=y).
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
)
print(f"Train samples: {X_train.shape[0]}, Test samples: {X_test.shape[0]}")

n_input = X_train.shape[1]
n_output = len(target_names)

# One-hot encode labels for Categorical Cross-Entropy.
y_train_onehot = keras.utils.to_categorical(y_train, num_classes=n_output)
y_test_onehot = keras.utils.to_categorical(y_test, num_classes=n_output)

# ---------------------------------------------------------------------------
# STEP 2 — Build model with Keras Sequential API (IDENTICAL architecture)
# ===========================================================================
print("\n" + "-" * 70)
print("STEP 2: Build model — Keras Sequential (identical to Part A)")
print("-" * 70)

model = models.Sequential([
    # Input layer is implicit via input_shape in the first Dense layer.
    layers.Dense(HIDDEN1_NEURONS, activation="relu",
                 input_shape=(n_input,),
                 name="Hidden1_ReLU"),
    layers.Dense(HIDDEN2_NEURONS, activation="relu",
                 name="Hidden2_ReLU"),
    layers.Dense(n_output, activation="softmax",
                 name="Output_Softmax"),
])

model.summary()

# Compile: Adam, Categorical Cross-Entropy, Accuracy.
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)

print("\nModel compiled: Adam | Categorical Cross-Entropy | Accuracy")

# ---------------------------------------------------------------------------
# STEP 3 — Train (fit) & record time
# ===========================================================================
print("\n" + "-" * 70)
print("STEP 3: Train the model (model.fit)")
print("-" * 70)

start = time.time()
history = model.fit(
    X_train, y_train_onehot,
    epochs=N_EPOCHS,
    batch_size=BATCH_SIZE,
    validation_data=(X_test, y_test_onehot),
    verbose=0,  # suppress per-epoch output; we plot instead
)
train_time = time.time() - start
print(f"Training time (Keras): {train_time:.4f} seconds")

# Extract history.
train_loss = history.history["loss"]
val_loss = history.history["val_loss"]
train_acc = history.history["accuracy"]
val_acc = history.history["val_accuracy"]

print(f"Final Train Loss: {train_loss[-1]:.4f} | Val Loss: {val_loss[-1]:.4f}")
print(f"Final Train Acc : {train_acc[-1]:.4f} | Val Acc : {val_acc[-1]:.4f}")

# ---------------------------------------------------------------------------
# STEP 4 — Evaluate on test set + predictions
# ===========================================================================
print("\n" + "-" * 70)
print("STEP 4: Evaluate on test set (model.evaluate)")
print("-" * 70)

test_loss, test_acc = model.evaluate(X_test, y_test_onehot, verbose=0)
print(f"Test Loss:  {test_loss:.4f}")
print(f"Test Accuracy: {test_acc:.4f}")

y_prob = model.predict(X_test, verbose=0)
y_pred = np.argmax(y_prob, axis=1)

print("\nClassification Report (Keras):")
print(classification_report(y_test, y_pred, target_names=target_names, zero_division=0))

# ---------------------------------------------------------------------------
# STEP 5 — Visualizations: loss & accuracy curves
# ===========================================================================
print("\n" + "-" * 70)
print("STEP 5: Visualizations — loss & accuracy per epoch")
print("-" * 70)

plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(train_loss, label="Train Loss", color="steelblue")
plt.plot(val_loss, label="Val Loss", color="crimson")
plt.xlabel("Epoch")
plt.ylabel("Categorical Cross-Entropy Loss")
plt.title("Loss per Epoch — Keras")
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
plt.plot(train_acc, label="Train Acc", color="seagreen")
plt.plot(val_acc, label="Val Acc", color="darkorange")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Accuracy per Epoch — Keras")
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
save_fig("practical6_keras_loss_accuracy.png")
plt.show()

# Confusion matrix.
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(5, 4))
if HAS_SEABORN:
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=target_names, yticklabels=target_names)
else:
    plt.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.colorbar()
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, cm[i, j], ha="center", va="center")
    plt.xticks(range(len(target_names)), target_names)
    plt.yticks(range(len(target_names)), target_names)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix — Keras NN (Test Set)")
plt.tight_layout()
save_fig("practical6_keras_confusion_matrix.png")
plt.show()

# ---------------------------------------------------------------------------
# STEP 6 — Comparison: Part A (scratch) vs Part B (Keras)
# ===========================================================================
print("\n" + "=" * 70)
print("STEP 6: Comparison — Part A (NumPy scratch) vs Part B (Keras)")
print("=" * 70)
print("""
Part A — NumPy from scratch:
  + Full control over every weight, bias, activation, gradient.
  + Deep understanding of forward/backpropagation.
  - Much more code (initialization, forward, loss, backward, update).
  - Slower (pure Python loops; no GPU acceleration).
  - Must implement optimizers, regularization, etc. manually.

Part B — Keras/TensorFlow:
  + Very compact code (Sequential + compile + fit).
  + Optimized (GPU/TPU support, efficient backprop in C++).
  + Built-in optimizers (Adam, SGD, RMSprop), losses, metrics, callbacks.
  - Less transparency into internals (abstracted away).
  - Larger dependency (TensorFlow).

Same dataset, same train/test split, same architecture -> results should be
broadly comparable (minor differences due to optimizer/implementation).

Key comparison points for the viva:
  - Training time: Keras is typically faster (vectorized, GPU-capable).
  - Accuracy: similar if hyperparameters (lr, epochs) match.
  - Code complexity: Keras is far simpler/less error-prone.
""")

# Save trained model (optional).
model.save("practical6_keras_iris_model.h5")
print("\n[Saved] practical6_keras_iris_model.h5")

print("\n" + "=" * 70)
print("Practical 6 Part B (Keras) complete.")
print("=" * 70)
