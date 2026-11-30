"""
================================================================================
Practical 9 — Part B: LSTM for Text Classification (20 Newsgroups + Word2Vec)
Course: CSUC301 – Machine Learning (2025-26 ODD)
Reference: 2025-26-ODD-CE362-ML-PracticalList.pdf (Practical 9, Part B)

Objective:
  Implement and evaluate a Long Short-Term Memory (LSTM) network for text
  classification on the 20 Newsgroups dataset using Word2Vec embeddings.
  Compare against Simple RNN (Part A) and plain NN baseline (Practical 7 Part B).

Part B — LSTM:
  Architecture: Embedding (Word2Vec, 300-d) -> LSTM (64 units)
                -> Dense H1 (3 neurons, ReLU) -> Dense H2 (4 neurons, ReLU)
                -> Output (20 neurons, Softmax).
  LSTM gates: Forget (f_t), Input (i_t), Cell update (c_t), Output (o_t).
  Cell state c_t = long-term memory; hidden state h_t = short-term memory.
  Additive gradient flow solves vanishing gradient of plain RNN.
  Compile: Adam, Categorical Cross-Entropy.

Uses the SAME dataset, same train/test split, same Word2Vec preprocessing
as Part A for a fair NN vs RNN vs LSTM comparison.

Tools: TensorFlow 2.x / Keras, NumPy, Scikit-learn, Matplotlib/Seaborn, Gensim
================================================================================
"""

import numpy as np
import matplotlib.pyplot as plt
import time
import json
import os

try:
    import seaborn as sns
    HAS_SEABORN = True
except ImportError:
    HAS_SEABORN = False

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.utils import to_categorical

from sklearn.datasets import fetch_20newsgroups
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

try:
    from gensim.models import KeyedVectors
    HAS_GENSIM = True
except ImportError:
    HAS_GENSIM = False


# ---------------------------------------------------------------------------
# Configuration (IDENTICAL to Part A for fair comparison)
# ---------------------------------------------------------------------------
SAVE_FIGURES = True
FIGURE_DIR = "."
RANDOM_SEED = 42
N_EPOCHS = 10
BATCH_SIZE = 64
MAX_SEQ_LEN = 200      # T = 200 tokens
EMBED_DIM = 300        # Word2Vec 300-d
LSTM_UNITS = 64
VOCAB_MAX_SIZE = 20000
tf.random.set_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


def save_fig(name):
    if SAVE_FIGURES:
        os.makedirs(FIGURE_DIR, exist_ok=True)
        path = os.path.join(FIGURE_DIR, name)
        plt.savefig(path, dpi=150, bbox_inches="tight")
        print(f"[Saved] {path}")


# ===========================================================================
# STEP 1 — Load 20 Newsgroups dataset
# ===========================================================================
print("=" * 70)
print("Practical 9 — Part B: LSTM (20 Newsgroups + Word2Vec)")
print("=" * 70)

newsgroups = fetch_20newsgroups(
    subset="all", remove=("headers", "footers", "quotes")
)
X_text = newsgroups.data
y = newsgroups.target
target_names = newsgroups.target_names
n_classes = len(target_names)

print(f"20 Newsgroups loaded: {len(X_text)} documents, {n_classes} categories")
X_text_clean = [doc.lower() for doc in X_text]

# ---------------------------------------------------------------------------
# STEP 2 — Train/test split (SAME split as Part A & NN baseline)
# ===========================================================================
print("\n" + "-" * 70)
print("STEP 2: Train/test split (same split as Part A & NN baseline)")
print("-" * 70)

X_train_text, X_test_text, y_train, y_test = train_test_split(
    X_text_clean, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
)
print(f"Train documents: {len(X_train_text)}, Test documents: {len(X_test_text)}")

# ---------------------------------------------------------------------------
# STEP 3 — Tokenisation & vocabulary (fit on TRAIN only)
# ===========================================================================
print("\n" + "-" * 70)
print("STEP 3: Tokenisation & vocabulary")
print("-" * 70)

tokenizer = keras.preprocessing.text.Tokenizer(
    num_words=VOCAB_MAX_SIZE, oov_token="<OOV>", lower=True
)
tokenizer.fit_on_texts(X_train_text)
word_index = tokenizer.word_index

X_train_seq = tokenizer.texts_to_sequences(X_train_text)
X_test_seq = tokenizer.texts_to_sequences(X_test_text)

X_train_pad = pad_sequences(X_train_seq, maxlen=MAX_SEQ_LEN,
                            padding="post", truncating="post")
X_test_pad = pad_sequences(X_test_seq, maxlen=MAX_SEQ_LEN,
                           padding="post", truncating="post")
print(f"Padded sequence shape: train={X_train_pad.shape}, test={X_test_pad.shape}")

# ---------------------------------------------------------------------------
# STEP 4 — Word2Vec embedding matrix (same as Part A)
# ===========================================================================
print("\n" + "-" * 70)
print("STEP 4: Word2Vec embedding matrix (300-d, pre-trained Google News)")
print("-" * 70)

embedding_matrix = np.zeros((VOCAB_MAX_SIZE, EMBED_DIM))
wv = None

if HAS_GENSIM:
    w2v_candidate_paths = [
        "GoogleNews-vectors-negative300.bin",
        "../GoogleNews-vectors-negative300.bin",
        os.path.expanduser("~/GoogleNews-vectors-negative300.bin"),
    ]
    for path in w2v_candidate_paths:
        if os.path.exists(path):
            print(f"[Loading] pre-trained Word2Vec from: {path}")
            wv = KeyedVectors.load_word2vec_format(path, binary=True)
            break
    if wv is None:
        print("[Info] Pre-trained Word2Vec file not found. Using trainable "
              "Embedding layer instead.")

if wv is not None:
    for word, i in word_index.items():
        if i < VOCAB_MAX_SIZE and word in wv:
            embedding_matrix[i] = wv[word]
    print(f"Embedding matrix filled for "
          f"{np.count_nonzero(np.any(embedding_matrix, axis=1))} words.")
else:
    print("Embedding matrix left random (trainable Embedding).")

# ---------------------------------------------------------------------------
# STEP 5 — Build LSTM model
# ===========================================================================
print("\n" + "-" * 70)
print("STEP 5: Build LSTM model")
print("-" * 70)
print("""
Architecture:
  Embedding (Word2Vec, 300-d, input_length=200)
  -> LSTM (64 units)
  -> Dense H1 (3 neurons, ReLU)
  -> Dense H2 (4 neurons, ReLU)
  -> Output (20 neurons, Softmax)

LSTM gates (per time step t):
  Forget gate:   f_t = sigmoid(W_f * [h_{t-1}, x_t] + b_f)
  Input gate:    i_t = sigmoid(W_i * [h_{t-1}, x_t] + b_i)
  Cell update:   c_tilde = tanh(W_c * [h_{t-1}, x_t] + b_c)
                 c_t = f_t * c_{t-1} + i_t * c_tilde
  Output gate:   o_t = sigmoid(W_o * [h_{t-1}, x_t] + b_o)
                 h_t = o_t * tanh(c_t)

Cell state c_t = long-term memory (additive, avoids vanishing gradient).
Hidden state h_t = short-term memory.
Only final h_T passed to the classifier.
""")

vocab_size = min(VOCAB_MAX_SIZE, len(word_index) + 1)

lstm_model = models.Sequential([
    layers.Embedding(
        input_dim=vocab_size,
        output_dim=EMBED_DIM,
        input_length=MAX_SEQ_LEN,
        weights=[embedding_matrix] if wv is not None else None,
        trainable=(wv is None),
        name="Embedding_Word2Vec_300d",
    ),
    layers.LSTM(LSTM_UNITS, name="LSTM_64"),
    layers.Dense(3, activation="relu", name="Hidden1_ReLU_3"),
    layers.Dense(4, activation="relu", name="Hidden2_ReLU_4"),
    layers.Dense(n_classes, activation="softmax", name="Output_Softmax_20"),
])

lstm_model.summary()

lstm_model.compile(
    optimizer=keras.optimizers.Adam(),
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)

y_train_cat = to_categorical(y_train, num_classes=n_classes)
y_test_cat = to_categorical(y_test, num_classes=n_classes)

# ---------------------------------------------------------------------------
# STEP 6 — Train LSTM
# ===========================================================================
print("\n" + "-" * 70)
print("STEP 6: Train the LSTM")
print("-" * 70)

start = time.time()
history = lstm_model.fit(
    X_train_pad, y_train_cat,
    epochs=N_EPOCHS,
    batch_size=BATCH_SIZE,
    validation_split=0.2,
    verbose=1,
)
lstm_train_time = time.time() - start
print(f"\nLSTM training time: {lstm_train_time:.2f} seconds")

# ---------------------------------------------------------------------------
# STEP 7 — Evaluate LSTM on test set
# ===========================================================================
print("\n" + "-" * 70)
print("STEP 7: Evaluate LSTM on test set")
print("-" * 70)

test_loss, test_acc = lstm_model.evaluate(X_test_pad, y_test_cat, verbose=0)
print(f"LSTM Test Loss:  {test_loss:.4f}")
print(f"LSTM Test Accuracy: {test_acc:.4f}")

y_prob_lstm = lstm_model.predict(X_test_pad, verbose=0)
y_pred_lstm = np.argmax(y_prob_lstm, axis=1)

lstm_acc = accuracy_score(y_test, y_pred_lstm)
lstm_prec = precision_score(y_test, y_pred_lstm, average="macro", zero_division=0)
lstm_rec = recall_score(y_test, y_pred_lstm, average="macro", zero_division=0)
lstm_f1 = f1_score(y_test, y_pred_lstm, average="macro", zero_division=0)

print(f"\nLSTM Test Metrics (macro-averaged):")
print(f"  Accuracy : {lstm_acc:.4f}")
print(f"  Precision: {lstm_prec:.4f}")
print(f"  Recall   : {lstm_rec:.4f}")
print(f"  F1-score : {lstm_f1:.4f}")

print("\nClassification Report (LSTM):")
print(classification_report(y_test, y_pred_lstm, target_names=target_names,
                            zero_division=0))

# Save metrics.
lstm_metrics = {
    "model": "LSTM (Practical 9 Part B)",
    "dataset": "20 Newsgroups",
    "test_accuracy": lstm_acc,
    "test_precision": lstm_prec,
    "test_recall": lstm_rec,
    "test_f1": lstm_f1,
    "train_time": lstm_train_time,
    "num_params": int(np.sum([np.prod(v.shape) for v in lstm_model.trainable_weights])),
}
with open("practical9_lstm_metrics.json", "w") as f:
    json.dump(lstm_metrics, f, indent=2)
print("\n[Saved] practical9_lstm_metrics.json")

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
plt.title("LSTM — Loss per Epoch")
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
plt.plot(history.history["accuracy"], label="Train Acc", color="seagreen")
plt.plot(history.history["val_accuracy"], label="Val Acc", color="darkorange")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("LSTM — Accuracy per Epoch")
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
save_fig("practical9_lstm_curves.png")
plt.show()

cm_lstm = confusion_matrix(y_test, y_pred_lstm)
plt.figure(figsize=(10, 8))
if HAS_SEABORN:
    sns.heatmap(cm_lstm, annot=False, fmt="d", cmap="Greens",
                xticklabels=target_names, yticklabels=target_names)
else:
    plt.imshow(cm_lstm, interpolation="nearest", cmap="Greens")
    plt.colorbar()
    plt.xticks(range(len(target_names)), target_names, rotation=90)
    plt.yticks(range(len(target_names)), target_names)
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.title("LSTM — Confusion Matrix (Test Set, 20 classes)")
plt.tight_layout()
save_fig("practical9_lstm_confusion_matrix.png")
plt.show()

# ---------------------------------------------------------------------------
# STEP 9 — 3-Model Comparison Table (NN vs RNN vs LSTM)
# ===========================================================================
print("\n" + "=" * 70)
print("STEP 9: 3-Model Comparison — NN vs Simple RNN vs LSTM")
print("=" * 70)

# Load NN baseline (Practical 7 Part B) and RNN metrics (Part A).
try:
    with open("practical7_nn_text_baseline.json", "r") as f:
        nn_metrics = json.load(f)
except FileNotFoundError:
    print("[Warning] practical7_nn_text_baseline.json not found. "
          "Run Practical 7 Part B first.")
    nn_metrics = {"model": "NN (P7 Part B)", "test_accuracy": None,
                  "test_precision": None, "test_recall": None, "test_f1": None,
                  "train_time": None, "num_params": None}

try:
    with open("practical9_rnn_metrics.json", "r") as f:
        rnn_metrics = json.load(f)
except FileNotFoundError:
    rnn_metrics = {"model": "Simple RNN (P9 Part A)", "test_accuracy": None,
                   "test_precision": None, "test_recall": None, "test_f1": None,
                   "train_time": None, "num_params": None}

comparison_rows = [
    ["NN (Practical 7, Part B)", "20 Newsgroups",
     f"{nn_metrics['test_accuracy']:.4f}" if nn_metrics["test_accuracy"] is not None else "N/A",
     f"{nn_metrics['test_precision']:.4f}" if nn_metrics["test_precision"] is not None else "N/A",
     f"{nn_metrics['test_recall']:.4f}" if nn_metrics["test_recall"] is not None else "N/A",
     f"{nn_metrics['test_f1']:.4f}" if nn_metrics["test_f1"] is not None else "N/A",
     f"{nn_metrics['num_params']:,}" if nn_metrics["num_params"] is not None else "N/A",
     f"{nn_metrics['train_time']:.2f}s" if nn_metrics["train_time"] is not None else "N/A"],
    ["Simple RNN (Practical 9, Part A)", "20 Newsgroups",
     f"{rnn_metrics['test_accuracy']:.4f}" if rnn_metrics["test_accuracy"] is not None else "N/A",
     f"{rnn_metrics['test_precision']:.4f}" if rnn_metrics["test_precision"] is not None else "N/A",
     f"{rnn_metrics['test_recall']:.4f}" if rnn_metrics["test_recall"] is not None else "N/A",
     f"{rnn_metrics['test_f1']:.4f}" if rnn_metrics["test_f1"] is not None else "N/A",
     f"{rnn_metrics['num_params']:,}" if rnn_metrics["num_params"] is not None else "N/A",
     f"{rnn_metrics['train_time']:.2f}s" if rnn_metrics["train_time"] is not None else "N/A"],
    ["LSTM (Practical 9, Part B)", "20 Newsgroups",
     f"{lstm_acc:.4f}", f"{lstm_prec:.4f}", f"{lstm_rec:.4f}",
     f"{lstm_f1:.4f}", f"{lstm_metrics['num_params']:,}",
     f"{lstm_train_time:.2f}s"],
]

import pandas as pd
comp_df = pd.DataFrame(comparison_rows,
                       columns=["Model", "Dataset", "Accuracy", "Precision",
                                "Recall", "F1-Score", "# Params", "Train Time"])
print(comp_df.to_string(index=False))
comp_df.to_csv("practical9_3model_comparison.csv", index=False)
print("\n[Saved] practical9_3model_comparison.csv")

print("""
Interpretation:
  - LSTM usually outperforms Simple RNN on long text because the cell state
    carries gradients across many time steps (additive path), reducing the
    vanishing-gradient problem.
  - Simple RNN suffers vanishing gradients for long sequences.
  - Plain NN + TF-IDF ignores word order/sequence structure.
  - LSTM has the most parameters (4 gate matrices per unit) -> most capacity,
    but also most prone to overfitting on small data.
""")

# ---------------------------------------------------------------------------
# STEP 10 — Visualizations: combined comparison
# ===========================================================================
print("\n" + "-" * 70)
print("STEP 10: Combined accuracy comparison plot")
print("-" - 70 if False else "-" * 70)

models_names = [comp_df["Model"].iloc[0], comp_df["Model"].iloc[1],
                comp_df["Model"].iloc[2]]
accs = [float(comp_df["Accuracy"].iloc[0]) if comp_df["Accuracy"].iloc[0] != "N/A" else 0,
        float(comp_df["Accuracy"].iloc[1]) if comp_df["Accuracy"].iloc[1] != "N/A" else 0,
        float(comp_df["Accuracy"].iloc[2])]

plt.figure(figsize=(7, 4))
bars = plt.bar(models_names, accs, color=["steelblue", "seagreen", "darkorange"])
plt.ylabel("Test Accuracy")
plt.title("NN vs Simple RNN vs LSTM — Test Accuracy (20 Newsgroups)")
plt.ylim(0, 1)
for bar, acc in zip(bars, accs):
    plt.text(bar.get_x() + bar.get_width() / 2, acc + 0.02, f"{acc:.3f}",
             ha="center", va="bottom")
plt.xticks(rotation=15, ha="right")
plt.grid(True, alpha=0.3, axis="y")
plt.tight_layout()
save_fig("practical9_3model_accuracy_comparison.png")
plt.show()

print("""
Why LSTM outperforms RNN and plain NN on text:
  - Long-range dependencies: LSTM cell state remembers information over
    many time steps; plain RNN forgets (vanishing gradient).
  - Word order: Word2Vec + sequential model preserve sequence; TF-IDF (NN)
    is a bag-of-words and loses order.
  - Gates (f_t, i_t, o_t) regulate what to remember/forget/output.
""")

print("\n" + "=" * 70)
print("Practical 9 Part B (LSTM) complete.")
print("=" * 70)
