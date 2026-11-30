"""
================================================================================
Practical 8 — CNN for MNIST vs Plain NN (Practical 7 Part A)
Course: CSUC301 – Machine Learning (2025-26 ODD)
Reference: 2025-26-ODD-CE362-ML-PracticalList.pdf (Practical 8)

Objective:
  Design and implement a Convolutional Neural Network (CNN) for MNIST image
  classification and compare its performance with the plain NN implemented in
  Practical 7 Part A (accuracy, training behaviour, parameter efficiency,
  ability to capture spatial features).

Dataset: MNIST (same as Practical 7 Part A) — keras.datasets.mnist.load_data()
  70,000 samples: 60,000 train / 10,000 test. 28x28 grayscale, 10 classes.

CNN Architecture (fixed, for fair comparison):
  Conv Layer 1: 32 filters, 3x3 kernel, ReLU
  MaxPooling 1: 2x2
  Conv Layer 2: 64 filters, 3x3 kernel, ReLU
  MaxPooling 2: 2x2
  Flatten: 5x5x64 = 1600-d vector
  Dense Hidden 1: 32 neurons, ReLU   (same as P7 Part A NN)
  Dense Hidden 2: 16 neurons, ReLU   (same as P7 Part A NN)
  Output Layer: 10 neurons, Softmax
  Compile: Adam, Categorical Cross-Entropy, Accuracy

Preprocessing for CNN:
  - Reshape to (28, 28, 1) — RETAIN spatial structure (do NOT flatten).
  - Normalize pixels to [0, 1] (/255.0).
  - One-hot encode labels.
  - Identical train/test split as Practical 7 for fair comparison.

Comparison recorded: Test Accuracy, Precision, Recall, F1-score, # trainable
parameters, training time per epoch.

Key questions:
  1. Why CNN > plain NN on images? (exploits spatial structure, parameter sharing)
  2. Parameter count comparison (show calculation).
  3. Role of ReLU after Conv (non-linearity; without it network is linear).
  5. Overfitting; Dropout & data augmentation help.

Tools: TensorFlow 2.x / Keras, NumPy, Scikit-learn, Matplotlib/Seaborn
================================================================================
"""

import numpy as np
import matplotlib.pyplot as plt
import time
import json

try:
    import seaborn as sns
    HAS_SEABORN = True
except ImportError:
    HAS_SEABORN = False

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.utils import to_categorical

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
N_EPOCHS = 12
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


def count_params(model):
    """Return total trainable parameters."""
    return int(np.sum([np.prod(v.shape) for v in model.trainable_weights]))


# ===========================================================================
# STEP 1 — Load MNIST dataset
# ===========================================================================
print("=" * 70)
print("Practical 8 — CNN for MNIST vs Plain NN (Practical 7 Part A)")
print("=" * 70)

(X_train_raw, y_train_raw), (X_test_raw, y_test_raw) = keras.datasets.mnist.load_data()
print(f"MNIST loaded: train={X_train_raw.shape}, test={X_test_raw.shape}")

# ---------------------------------------------------------------------------
# STEP 2 — Preprocessing for CNN (retain spatial structure)
# ===========================================================================
print("\n" + "-" * 70)
print("STEP 2: Preprocessing for CNN (retain spatial structure)")
print("-" * 70)
print("""
For CNN, images are kept as (28, 28, 1) — spatial structure is PRESERVED
(unlike the plain NN in Practical 7 which flattened to 784-d).
  - Reshape: (28, 28) -> (28, 28, 1)  [1 channel = grayscale]
  - Normalize: /255.0 -> [0, 1]
  - One-hot encode labels.
""")

X_train = X_train_raw.astype("float32") / 255.0
X_test = X_test_raw.astype("float32") / 255.0

# Reshape to include channel dimension: (n, 28, 28, 1)
X_train_cnn = X_train.reshape(X_train.shape[0], 28, 28, 1)
X_test_cnn = X_test.reshape(X_test.shape[0], 28, 28, 1)
print(f"CNN input shape: train={X_train_cnn.shape}, test={X_test_cnn.shape}")

y_train_cat = to_categorical(y_train_raw, num_classes=10)
y_test_cat = to_categorical(y_test_raw, num_classes=10)

# Validation split from training (80/20) — matches Practical 7 setup.
from sklearn.model_selection import train_test_split
X_tr, X_val, y_tr, y_val, y_tr_raw, y_val_raw = train_test_split(
    X_train_cnn, y_train_cat, y_train_raw,
    test_size=0.2, random_state=RANDOM_SEED, stratify=y_train_raw
)

# ---------------------------------------------------------------------------
# STEP 3 — Build CNN architecture
# ===========================================================================
print("\n" + "-" * 70)
print("STEP 3: Build CNN architecture")
print("-" * 70)
print("""
CNN Architecture (fixed):
  Conv2D(32, 3x3, ReLU)  ->  MaxPooling2D(2x2)
  Conv2D(64, 3x3, ReLU)  ->  MaxPooling2D(2x2)
  Flatten                ->  5x5x64 = 1600-d vector
  Dense(32, ReLU)        ->  (same as P7 Part A NN hidden 1)
  Dense(16, ReLU)        ->  (same as P7 Part A NN hidden 2)
  Dense(10, Softmax)     ->  output

Compile: Adam | Categorical Cross-Entropy | Accuracy
""")

cnn_model = models.Sequential([
    layers.Conv2D(32, (3, 3), activation="relu", input_shape=(28, 28, 1),
                  name="Conv1_32_3x3"),
    layers.MaxPooling2D((2, 2), name="Pool1_2x2"),
    layers.Conv2D(64, (3, 3), activation="relu",
                  name="Conv2_64_3x3"),
    layers.MaxPooling2D((2, 2), name="Pool2_2x2"),
    layers.Flatten(name="Flatten_1600"),          # 5x5x64 = 1600
    layers.Dense(32, activation="relu", name="Hidden1_ReLU_32"),
    layers.Dense(16, activation="relu", name="Hidden2_ReLU_16"),
    layers.Dense(10, activation="softmax", name="Output_Softmax_10"),
])

cnn_model.summary()
cnn_params = count_params(cnn_model)
print(f"\nCNN trainable parameters: {cnn_params:,}")

cnn_model.compile(
    optimizer=keras.optimizers.Adam(),
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)

# ---------------------------------------------------------------------------
# STEP 4 — Train CNN
# ===========================================================================
print("\n" + "-" * 70)
print("STEP 4: Train the CNN")
print("-" * 70)

start = time.time()
history = cnn_model.fit(
    X_tr, y_tr,
    epochs=N_EPOCHS,
    batch_size=BATCH_SIZE,
    validation_data=(X_val, y_val),
    verbose=1,
)
cnn_train_time = time.time() - start
print(f"\nCNN training time: {cnn_train_time:.2f} seconds")

# ---------------------------------------------------------------------------
# STEP 5 — Evaluate CNN on test set
# ===========================================================================
print("\n" + "-" * 70)
print("STEP 5: Evaluate CNN on the test set")
print("-" * 70)

test_loss, test_acc = cnn_model.evaluate(X_test_cnn, y_test_cat, verbose=0)
print(f"CNN Test Loss:  {test_loss:.4f}")
print(f"CNN Test Accuracy: {test_acc:.4f}")

y_prob_cnn = cnn_model.predict(X_test_cnn, verbose=0)
y_pred_cnn = np.argmax(y_prob_cnn, axis=1)

cnn_acc = accuracy_score(y_test_raw, y_pred_cnn)
cnn_prec = precision_score(y_test_raw, y_pred_cnn, average="macro", zero_division=0)
cnn_rec = recall_score(y_test_raw, y_pred_cnn, average="macro", zero_division=0)
cnn_f1 = f1_score(y_test_raw, y_pred_cnn, average="macro", zero_division=0)

print(f"\nCNN Test Metrics (macro-averaged):")
print(f"  Accuracy : {cnn_acc:.4f}")
print(f"  Precision: {cnn_prec:.4f}")
print(f"  Recall   : {cnn_rec:.4f}")
print(f"  F1-score : {cnn_f1:.4f}")

print("\nClassification Report (CNN):")
print(classification_report(y_test_raw, y_pred_cnn, zero_division=0))

# ---------------------------------------------------------------------------
# STEP 6 — Parameter count comparison (CNN vs plain NN)
# ===========================================================================
print("\n" + "-" * 70)
print("STEP 6: Parameter count comparison — CNN vs Plain NN (P7 Part A)")
print("-" * 70)

# Plain NN parameter count (architecture: 784->32->16->10):
#   W1: 784*32 + b1:32  = 25,088 + 32 = 25,120
#   W2: 32*16   + b2:16  = 512 + 16 = 528
#   W3: 16*10   + b3:10  = 160 + 10 = 170
#   Total = 25,818
nn_params = 784 * 32 + 32 + 32 * 16 + 16 + 16 * 10 + 10
print(f"Plain NN (P7 Part A) trainable params: {nn_params:,}")
print(f"CNN trainable params                   : {cnn_params:,}")
print(f"Difference: CNN has {cnn_params - nn_params:+,} more parameters "
      f"({cnn_params/nn_params:.2f}x the plain NN).")

print("""
Parameter-calculation notes:
  - Conv1: 32 filters of (3x3x1) + 32 biases = 32*(9*1 + 1) = 320 params.
  - Conv2: 64 filters of (3x3x32) + 64 biases = 64*(9*32 + 1) = 18,496 params.
  - Dense(1600->32): 1600*32 + 32 = 51,232 params.
  - Dense(32->16): 32*16 + 16 = 528 params.
  - Dense(16->10): 16*10 + 10 = 170 params.
  Parameter sharing in Conv layers (same filter applied across the image)
  keeps conv parameter counts small relative to a fully connected layer over
  the whole image.
""")

# ---------------------------------------------------------------------------
# STEP 7 — Load plain NN baseline (Practical 7 Part A) if available
# ===========================================================================
print("\n" + "-" * 70)
print("STEP 7: CNN vs NN comparison table")
print("-" * 70)

try:
    with open("practical7_nn_mnist_baseline.json", "r") as f:
        nn_baseline = json.load(f)
    nn_acc = nn_baseline["test_accuracy"]
    nn_prec = nn_baseline["test_precision"]
    nn_rec = nn_baseline["test_recall"]
    nn_f1 = nn_baseline["test_f1"]
    print("Loaded plain NN baseline from Practical 7 Part A.")
except FileNotFoundError:
    print("[Warning] practical7_nn_mnist_baseline.json not found. "
          "Run Practical 7 Part A first to get the baseline.")
    nn_acc = nn_prec = nn_rec = nn_f1 = None

comparison = [
    ["NN (Practical 7, Part A)", "MNIST",
     f"{nn_acc:.4f}" if nn_acc is not None else "N/A",
     f"{nn_prec:.4f}" if nn_prec is not None else "N/A",
     f"{nn_rec:.4f}" if nn_rec is not None else "N/A",
     f"{nn_f1:.4f}" if nn_f1 is not None else "N/A",
     f"{nn_params:,}"],
    ["CNN (Practical 8)", "MNIST",
     f"{cnn_acc:.4f}", f"{cnn_prec:.4f}", f"{cnn_rec:.4f}",
     f"{cnn_f1:.4f}", f"{cnn_params:,}"],
]
print(f"\n{'Model':<30} {'Dataset':<10} {'Acc':<8} {'Prec':<8} {'Rec':<8} {'F1':<8} {'#Params':<10}")
print("-" * 82)
for row in comparison:
    print(f"{row[0]:<30} {row[1]:<10} {row[2]:<8} {row[3]:<8} {row[4]:<8} {row[5]:<8} {row[6]:<10}")

# Save comparison table.
import pandas as pd
comp_df = pd.DataFrame(comparison,
                       columns=["Model", "Dataset", "Accuracy", "Precision",
                                "Recall", "F1-Score", "# Params"])
comp_df.to_csv("practical8_cnn_vs_nn_comparison.csv", index=False)
print("\n[Saved] practical8_cnn_vs_nn_comparison.csv")

# ---------------------------------------------------------------------------
# STEP 8 — Visualizations: curves + confusion matrix
# ===========================================================================
print("\n" + "-" * 70)
print("STEP 8: Visualizations")
print("-" * 70)

plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history["loss"], label="Train Loss", color="steelblue")
plt.plot(history.history["val_loss"], label="Val Loss", color="crimson")
plt.xlabel("Epoch")
plt.ylabel("Categorical Cross-Entropy Loss")
plt.title("CNN on MNIST — Loss per Epoch")
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
plt.plot(history.history["accuracy"], label="Train Acc", color="seagreen")
plt.plot(history.history["val_accuracy"], label="Val Acc", color="darkorange")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("CNN on MNIST — Accuracy per Epoch")
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
save_fig("practical8_cnn_curves.png")
plt.show()

cm_cnn = confusion_matrix(y_test_raw, y_pred_cnn)
plt.figure(figsize=(7, 6))
if HAS_SEABORN:
    sns.heatmap(cm_cnn, annot=True, fmt="d", cmap="Greens")
else:
    plt.imshow(cm_cnn, interpolation="nearest", cmap="Greens")
    plt.colorbar()
    for i in range(cm_cnn.shape[0]):
        for j in range(cm_cnn.shape[1]):
            plt.text(j, i, cm_cnn[i, j], ha="center", va="center")
plt.xlabel("Predicted Digit")
plt.ylabel("Actual Digit")
plt.title("CNN on MNIST — Confusion Matrix (Test Set)")
plt.tight_layout()
save_fig("practical8_cnn_confusion_matrix.png")
plt.show()

# ---------------------------------------------------------------------------
# STEP 9 — Visualise Conv Layer 1 feature maps
# ===========================================================================
print("\n" + "-" * 70)
print("STEP 9: Visualise Conv Layer 1 feature maps (supplementary)")
print("-" * 70)
print("""
Feature maps show what spatial patterns each filter detects (edges, curves,
corners). Extract activations of Conv Layer 1 for a sample MNIST digit.
""")

# Create a model that outputs Conv Layer 1 activations.
conv1_output = cnn_model.get_layer("Conv1_32_3x3").output
conv1_model = models.Model(inputs=cnn_model.input, outputs=conv1_output)

# Pick one test digit.
sample_idx = 0
sample_image = X_test_cnn[sample_idx:sample_idx + 1]
activations = conv1_model.predict(sample_image, verbose=0)
print(f"Conv Layer 1 activation shape: {activations.shape}  (1, 26, 26, 32)")

n_filters_to_show = min(16, activations.shape[-1])
plt.figure(figsize=(10, 8))
for i in range(n_filters_to_show):
    plt.subplot(4, 4, i + 1)
    plt.imshow(activations[0, :, :, i], cmap="viridis")
    plt.axis("off")
    plt.title(f"Filter {i}")
plt.suptitle("Conv Layer 1 Feature Maps (16 of 32 filters) — sample digit "
             f"{y_test_raw[sample_idx]}")
plt.tight_layout()
save_fig("practical8_cnn_feature_maps.png")
plt.show()

print("""
Interpretation: Early Conv filters typically detect simple patterns such as
edges (vertical/horizontal) and corners. Deeper layers combine these into
more complex shapes (loops, strokes) characteristic of digits.
""")

print("""
Why CNN outperforms plain NN on MNIST:
  1. Spatial structure: Conv filters exploit local pixel relationships
     (translation invariance) that flattening destroys.
  2. Parameter sharing: the same filter slides across the whole image,
     drastically reducing parameters vs a fully connected layer.
  3. Hierarchical features: early layers = edges; deeper layers = digit parts.
""")

print("\n" + "=" * 70)
print("Practical 8 complete.")
print("=" * 70)
