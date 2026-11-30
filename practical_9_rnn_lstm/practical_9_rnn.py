"""
================================================================================
Practical 9 — Part A: Simple RNN for Text Classification (20 Newsgroups + Word2Vec)
Course: CSUC301 – Machine Learning (2025-26 ODD)
Reference: 2025-26-ODD-CE362-ML-PracticalList.pdf (Practical 9, Part A)

Objective:
  Implement and evaluate a Simple Recurrent Neural Network (RNN) for text
  classification on the 20 Newsgroups dataset using Word2Vec embeddings.
  Compare against the plain NN baseline from Practical 7 Part B.

Word2Vec Preprocessing Pipeline:
  - Tokenise each document into words; build vocabulary from training corpus.
  - Load pre-trained Google News Word2Vec vectors (300-d).
  - Pad/truncate each document to fixed sequence length T = 200 tokens.
  - Shape per sample: (200, 300).

Part A — Simple RNN:
  Architecture: Embedding (Word2Vec, 300-d) -> SimpleRNN (64 units, tanh)
                -> Dense H1 (3 neurons, ReLU) -> Dense H2 (4 neurons, ReLU)
                -> Output (20 neurons, Softmax).
  Hidden state equation: h_t = tanh(W_x * e_t + W_h * h_{t-1} + b)
  Only the final hidden state h_T is passed to the Dense classifier head.
  Compile: Adam, Categorical Cross-Entropy.
  Limitation: vanishing gradient for long sequences.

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
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

try:
    from gensim.models import KeyedVectors
    HAS_GENSIM = True
except ImportError:
    HAS_GENSIM = False
    print("[Note] gensim not installed; will fall back to a trainable Embedding "
          "layer instead of pre-trained Word2Vec.")


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SAVE_FIGURES = True
FIGURE_DIR = "."
RANDOM_SEED = 42
N_EPOCHS = 10
BATCH_SIZE = 64
MAX_SEQ_LEN = 200      # T = 200 tokens
EMBED_DIM = 300        # Word2Vec 300-d
RNN_UNITS = 64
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
print("Practical 9 — Part A: Simple RNN (20 Newsgroups + Word2Vec)")
print("=" * 70)

newsgroups = fetch_20newsgroups(
    subset="all", remove=("headers", "footers", "quotes")
)
X_text = newsgroups.data
y = newsgroups.target
target_names = newsgroups.target_names
n_classes = len(target_names)

print(f"20 Newsgroups loaded: {len(X_text)} documents, {n_classes} categories")

# Basic text cleaning: lowercase.
X_text_clean = [doc.lower() for doc in X_text]

# ---------------------------------------------------------------------------
# STEP 2 — Train/test split (SAME split as NN baseline for fair comparison)
# ===========================================================================
print("\n" + "-" * 70)
print("STEP 2: Train/test split (same split as NN baseline)")
print("-" * 70)

X_train_text, X_test_text, y_train, y_test = train_test_split(
    X_text_clean, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
)
print(f"Train documents: {len(X_train_text)}, Test documents: {len(X_test_text)}")

# ---------------------------------------------------------------------------
# STEP 3 — Tokenisation & vocabulary
# ===========================================================================
print("\n" + "-" * 70)
print("STEP 3: Tokenisation & vocabulary (from training corpus only)")
print("-" * 70)

tokenizer = keras.preprocessing.text.Tokenizer(
    num_words=VOCAB_MAX_SIZE, oov_token="<OOV>", lower=True
)
tokenizer.fit_on_texts(X_train_text)
word_index = tokenizer.word_index  # word -> integer index
print(f"Vocabulary size: {len(word_index)} (capped at {VOCAB_MAX_SIZE})")

# Convert texts to sequences of integers.
X_train_seq = tokenizer.texts_to_sequences(X_train_text)
X_test_seq = tokenizer.texts_to_sequences(X_test_text)

# Pad/truncate to fixed length T = 200.
X_train_pad = pad_sequences(X_train_seq, maxlen=MAX_SEQ_LEN,
                            padding="post", truncating="post")
X_test_pad = pad_sequences(X_test_seq, maxlen=MAX_SEQ_LEN,
                           padding="post", truncating="post")
print(f"Padded sequence shape: train={X_train_pad.shape}, test={X_test_pad.shape}")

# ---------------------------------------------------------------------------
# STEP 4 — Word2Vec embedding matrix (pre-trained Google News, 300-d)
# ===========================================================================
print("\n" + "-" * 70)
print("STEP 4: Word2Vec embedding matrix")
print("-" * 70)
print("""
Each word -> 300-d dense semantic vector (pre-trained Google News).
Captures semantic similarity, e.g. king - man + woman ≈ queen.
Enables sequential models to exploit word order (unlike TF-IDF).
""")

embedding_matrix = np.zeros((VOCAB_MAX_SIZE, EMBED_DIM))
wv = None  # pre-trained word vectors (if available)

if HAS_GENSIM:
    # Try to load pre-trained Google News Word2Vec.
    # The user must have the file; path is configurable.
    w2v_candidate_paths = [
        "GoogleNews-vectors-negative300.bin",
        "../GoogleNews-vectors-negative300.bin",
        os.path.expanduser("~/GoogleNews-vectors-negative300.bin"),
    ]
    w2v_loaded = False
    for path in w2v_candidate_paths:
        if os.path.exists(path):
            print(f"[Loading] pre-trained Word2Vec from: {path}")
            wv = KeyedVectors.load_word2vec_format(path, binary=True)
            w2v_loaded = True
            break
    if not w2v_loaded:
        print("[Info] Pre-trained Word2Vec file not found. Using randomly "
              "initialized (trainable) Embedding layer instead.")

# Build embedding matrix: row i = vector for word with index i.
if wv is not None:
    for word, i in word_index.items():
        if i < VOCAB_MAX_SIZE and word in wv:
            embedding_matrix[i] = wv[word]
    print(f"Embedding matrix filled for {np.count_nonzero(np.any(embedding_matrix, axis=1))} words.")
else:
    print("Embedding matrix left random (trainable Embedding).")

# ---------------------------------------------------------------------------
# STEP 5 — Build Simple RNN model
# ===========================================================================
print("\n" + "-" * 70)
print("STEP 5: Build Simple RNN model")
print("-" * 70)
print("""
Architecture:
  Embedding (Word2Vec, 300-d, input_length=200)
  -> SimpleRNN (64 units, tanh)          h_t = tanh(W_x e_t + W_h h_{t-1} + b)
  -> Dense H1 (3 neurons, ReLU)
  -> Dense H2 (4 neurons, ReLU)
  -> Output (20 neurons, Softmax)

Only the FINAL hidden state h_T is passed to the classifier (sequence -> fixed vector).
""")

vocab_size = min(VOCAB_MAX_SIZE, len(word_index) + 1)

rnn_model = models.Sequential([
    layers.Embedding(
        input_dim=vocab_size,
        output_dim=EMBED_DIM,
        input_length=MAX_SEQ_LEN,
        weights=[embedding_matrix] if wv is not None else None,
        trainable=(wv is None),   # freeze pre-trained; train if random init
        name="Embedding_Word2Vec_300d",
    ),
    layers.SimpleRNN(RNN_UNITS, activation="tanh", name="SimpleRNN_64_tanh"),
    layers.Dense(3, activation="relu", name="Hidden1_ReLU_3"),
    layers.Dense(4, activation="relu", name="Hidden2_ReLU_4"),
    layers.Dense(n_classes, activation="softmax", name="Output_Softmax_20"),
])

rnn_model.summary()

rnn_model.compile(
    optimizer=keras.optimizers.Adam(),
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)

# One-hot labels.
y_train_cat = to_categorical(y_train, num_classes=n_classes)
y_test_cat = to_categorical(y_test, num_classes=n_classes)

# ---------------------------------------------------------------------------
# STEP 6 — Train Simple RNN
# ===========================================================================
print("\n" + "-" * 70)
print("STEP 6: Train the Simple RNN")
print("-" * 70)

start = time.time()
history = rnn_model.fit(
    X_train_pad, y_train_cat,
    epochs=N_EPOCHS,
    batch_size=BATCH_SIZE,
    validation_split=0.2,
    verbose=1,
)
rnn_train_time = time.time() - start
print(f"\nSimple RNN training time: {rnn_train_time:.2f} seconds")

# ---------------------------------------------------------------------------
# STEP 7 — Evaluate Simple RNN on test set
# ===========================================================================
print("\n" + "-" * 70)
print("STEP 7: Evaluate Simple RNN on test set")
print("-" * 70)

test_loss, test_acc = rnn_model.evaluate(X_test_pad, y_test_cat, verbose=0)
print(f"Simple RNN Test Loss:  {test_loss:.4f}")
print(f"Simple RNN Test Accuracy: {test_acc:.4f}")

y_prob_rnn = rnn_model.predict(X_test_pad, verbose=0)
y_pred_rnn = np.argmax(y_prob_rnn, axis=1)

rnn_acc = accuracy_score(y_test, y_pred_rnn)
rnn_prec = precision_score(y_test, y_pred_rnn, average="macro", zero_division=0)
rnn_rec = recall_score(y_test, y_pred_rnn, average="macro", zero_division=0)
rnn_f1 = f1_score(y_test, y_pred_rnn, average="macro", zero_division=0)

print(f"\nSimple RNN Test Metrics (macro-averaged):")
print(f"  Accuracy : {rnn_acc:.4f}")
print(f"  Precision: {rnn_prec:.4f}")
print(f"  Recall   : {rnn_rec:.4f}")
print(f"  F1-score : {rnn_f1:.4f}")

print("\nClassification Report (Simple RNN):")
print(classification_report(y_test, y_pred_rnn, target_names=target_names,
                            zero_division=0))

# Save metrics for comparison table.
rnn_metrics = {
    "model": "Simple RNN (Practical 9 Part A)",
    "dataset": "20 Newsgroups",
    "test_accuracy": rnn_acc,
    "test_precision": rnn_prec,
    "test_recall": rnn_rec,
    "test_f1": rnn_f1,
    "train_time": rnn_train_time,
    "num_params": int(np.sum([np.prod(v.shape) for v in rnn_model.trainable_weights])),
}
with open("practical9_rnn_metrics.json", "w") as f:
    json.dump(rnn_metrics, f, indent=2)
print("\n[Saved] practical9_rnn_metrics.json")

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
plt.title("Simple RNN — Loss per Epoch")
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
plt.plot(history.history["accuracy"], label="Train Acc", color="seagreen")
plt.plot(history.history["val_accuracy"], label="Val Acc", color="darkorange")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Simple RNN — Accuracy per Epoch")
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
save_fig("practical9_rnn_curves.png")
plt.show()

cm_rnn = confusion_matrix(y_test, y_pred_rnn)
plt.figure(figsize=(10, 8))
if HAS_SEABORN:
    sns.heatmap(cm_rnn, annot=False, fmt="d", cmap="Blues",
                xticklabels=target_names, yticklabels=target_names)
else:
    plt.imshow(cm_rnn, interpolation="nearest", cmap="Blues")
    plt.colorbar()
    plt.xticks(range(len(target_names)), target_names, rotation=90)
    plt.yticks(range(len(target_names)), target_names)
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.title("Simple RNN — Confusion Matrix (Test Set, 20 classes)")
plt.tight_layout()
save_fig("practical9_rnn_confusion_matrix.png")
plt.show()

print("""
Key points about Simple RNN:
  - Hidden state: h_t = tanh(W_x * e_t + W_h * h_{t-1} + b)
  - Only final h_T used for classification (summarizes the whole sequence).
  - Suffers from vanishing gradient on long sequences -> motivation for LSTM.
  - Word2Vec preserves word order/semantics (unlike plain NN + TF-IDF).
""")

print("\n" + "=" * 70)
print("Practical 9 Part A (Simple RNN) complete.")
print("=" * 70)
