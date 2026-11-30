"""
================================================================================
Practical 7 — Part B: NN on Text Data (20 Newsgroups Classification)
Course: CSUC301 – Machine Learning (2025-26 ODD)
Reference: 2025-26-ODD-CE362-ML-PracticalList.pdf (Practical 7, Part B)

Objective:
  Implement and evaluate a feedforward NN classifier on text data (20 Newsgroups),
  and record baseline results for comparison with RNN/LSTM (Practical 9).

Dataset: 20 Newsgroups Text Dataset — sklearn.datasets.fetch_20newsgroups()
  18,846 documents across 20 news categories (e.g., sci.med, rec.sport,
  talk.politics.guns).

Preprocessing:
  - TF-IDF Vectorization (max_features=5000, stop_words='english').
  - Normalize feature vectors.
  - One-hot encode labels.

Architecture (plain NN, same hidden sizes as image part for fair comparison):
  Input (5000) -> Hidden 1 (32 neurons, ReLU) -> Hidden 2 (16 neurons, ReLU)
  -> Output (20 neurons, Softmax)

Compile: Categorical Cross-Entropy loss, Adam optimizer, Accuracy metric.
Trains for sufficient epochs; plots training & validation loss & accuracy.
Evaluates on test set: accuracy, precision, recall, F1-score.
Saves results as NN baseline for Practical 9 (RNN/LSTM comparison).

Key questions:
  2. How does input nature affect learning? (text = high-dim sparse TF-IDF)
  3. Why Softmax? (multi-class probabilities)
  4. Categorical Cross-Entropy for 20 classes.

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

from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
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
N_EPOCHS = 10
BATCH_SIZE = 64
MAX_FEATURES = 5000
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
# STEP 1 — Load 20 Newsgroups dataset
# ===========================================================================
print("=" * 70)
print("Practical 7 — Part B: NN on Text Data (20 Newsgroups)")
print("=" * 70)

newsgroups = fetch_20newsgroups(
    subset="all", remove=("headers", "footers", "quotes")
)
X_text = newsgroups.data
y = newsgroups.target
target_names = newsgroups.target_names
n_classes = len(target_names)

print(f"20 Newsgroups loaded: {len(X_text)} documents, {n_classes} categories")
print(f"Example categories: {target_names[:5]} ...")

# ---------------------------------------------------------------------------
# STEP 2 — Preprocessing: TF-IDF vectorization
# ===========================================================================
print("\n" + "-" * 70)
print("STEP 2: Preprocessing — TF-IDF vectorization")
print("-" * 70)
print("""
TF-IDF (Term Frequency – Inverse Document Frequency) converts each document
into a numerical feature vector:
  - Tokenize text into words.
  - TF = how often a word appears in a document.
  - IDF = down-weights words common across many documents.
  - max_features=5000 keeps the top 5000 terms (controls dimensionality).
  - stop_words='english' removes common words (the, is, at, ...).
Output: sparse matrix (n_docs x 5000).
""")

vectorizer = TfidfVectorizer(max_features=MAX_FEATURES,
                             stop_words="english")
X_tfidf = vectorizer.fit_transform(X_text).toarray()  # dense for Keras
print(f"TF-IDF matrix shape: {X_tfidf.shape}")

# Normalize feature vectors (helps NN convergence).
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_tfidf)

# One-hot encode labels (20 classes).
y_cat = to_categorical(y, num_classes=n_classes)

# Train/test split (same split used across NN/RNN/LSTM for fair comparison).
X_train, X_test, y_train, y_test_cat, y_train_raw, y_test_raw = train_test_split(
    X_scaled, y_cat, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
)
print(f"Train samples: {X_train.shape[0]}, Test samples: {X_test.shape[0]}")

# ---------------------------------------------------------------------------
# STEP 3 — Build plain NN architecture
# ===========================================================================
print("\n" + "-" * 70)
print("STEP 3: Build plain NN architecture (same hidden sizes as image part)")
print("-" * 70)
print("""
Architecture:
  Input Layer : 5000 neurons (TF-IDF features)
  Hidden Layer 1: 32 neurons, ReLU
  Hidden Layer 2: 16 neurons, ReLU
  Output Layer  : 20 neurons, Softmax  (one per newsgroup)

Same hidden-layer sizes as the image model -> isolates the effect of input
modality (image pixels vs text TF-IDF) on learning behaviour.
""")

model = models.Sequential([
    layers.Dense(32, activation="relu", input_shape=(MAX_FEATURES,),
                 name="Hidden1_ReLU_32"),
    layers.Dense(16, activation="relu",
                 name="Hidden2_ReLU_16"),
    layers.Dense(n_classes, activation="softmax",
                 name="Output_Softmax_20"),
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
    X_train, y_train,
    epochs=N_EPOCHS,
    batch_size=BATCH_SIZE,
    validation_split=0.2,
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

test_loss, test_acc = model.evaluate(X_test, y_test_cat, verbose=0)
print(f"Test Loss:  {test_loss:.4f}")
print(f"Test Accuracy: {test_acc:.4f}")

y_prob = model.predict(X_test, verbose=0)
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
print(classification_report(y_test_raw, y_pred, target_names=target_names,
                            zero_division=0))

# Save baseline metrics for Practical 9 comparison (NN vs RNN vs LSTM).
baseline_metrics = {
    "model": "NN (Practical 7 Part B)",
    "dataset": "20 Newsgroups",
    "test_accuracy": acc,
    "test_precision": prec,
    "test_recall": rec,
    "test_f1": f1,
}
with open("practical7_nn_text_baseline.json", "w") as f:
    json.dump(baseline_metrics, f, indent=2)
print("\n[Saved] practical7_nn_text_baseline.json (NN baseline for Practical 9)")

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
plt.title("NN on 20 Newsgroups — Loss per Epoch")
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
plt.plot(history.history["accuracy"], label="Train Acc", color="seagreen")
plt.plot(history.history["val_accuracy"], label="Val Acc", color="darkorange")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("NN on 20 Newsgroups — Accuracy per Epoch")
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
save_fig("practical7_nn_text_curves.png")
plt.show()

cm = confusion_matrix(y_test_raw, y_pred)
plt.figure(figsize=(10, 8))
if HAS_SEABORN:
    sns.heatmap(cm, annot=False, fmt="d", cmap="Blues",
                xticklabels=target_names, yticklabels=target_names)
else:
    plt.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.colorbar()
    plt.xticks(range(len(target_names)), target_names, rotation=90)
    plt.yticks(range(len(target_names)), target_names)
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.title("NN on 20 Newsgroups — Confusion Matrix (Test Set, 20 classes)")
plt.tight_layout()
save_fig("practical7_nn_text_confusion_matrix.png")
plt.show()

# Top confused class pairs.
np.fill_diagonal(cm, 0)
confused = np.unravel_index(np.argsort(cm.ravel())[-5:][::-1], cm.shape)
print("\nMost frequently confused class pairs:")
for (r, c) in zip(*confused):
    if cm[r, c] > 0:
        print(f"  True={target_names[r]} predicted as {target_names[c]}: {cm[r, c]}")

print("\n" + "=" * 70)
print("Practical 7 Part B (NN on Text) complete. Baseline saved.")
print("=" * 70)
