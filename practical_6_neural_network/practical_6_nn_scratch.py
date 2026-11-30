"""
================================================================================
Practical 6 — Feedforward Neural Network from Scratch (NumPy only)
Course: CSUC301 – Machine Learning (2025-26 ODD)
Reference: 2025-26-ODD-CE362-ML-PracticalList.pdf (Practical 6, Part A)

Objective:
  Implement a feedforward NN for classification on a numerical dataset from
  scratch using ONLY NumPy (no ML/DL libraries), then understand every component.

Fixed Architecture:
  Input Layer -> Hidden Layer 1 (ReLU, 4 neurons) -> Hidden Layer 2 (ReLU, 3 neurons)
  -> Output Layer (Sigmoid for binary / Softmax for multi-class)

Manually coded:
  - weight & bias initialization
  - forward propagation
  - activation functions (ReLU, Sigmoid, Softmax)
  - loss calculation (Cross-Entropy / MSE)
  - backpropagation (chain rule)
  - gradient descent weight update

Also includes:
  - Architecture diagram (text)
  - Training with loss & accuracy per epoch
  - Manual trace of a single data point (forward pass)

Dataset: Iris (sklearn) — 3-class classification (can swap to any numerical set).

Tools: Python, NumPy, Matplotlib (plots only — no ML/DL libraries for the NN)
================================================================================
"""

import numpy as np
import matplotlib.pyplot as plt

try:
    import seaborn as sns
    HAS_SEABORN = True
except ImportError:
    HAS_SEABORN = False

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SAVE_FIGURES = True
FIGURE_DIR = "."
RANDOM_SEED = 42
LEARNING_RATE = 0.1
N_EPOCHS = 2000
HIDDEN1_NEURONS = 4   # ReLU
HIDDEN2_NEURONS = 3   # ReLU
np.random.seed(RANDOM_SEED)


def save_fig(name):
    if SAVE_FIGURES:
        import os
        os.makedirs(FIGURE_DIR, exist_ok=True)
        path = os.path.join(FIGURE_DIR, name)
        plt.savefig(path, dpi=150, bbox_inches="tight")
        print(f"[Saved] {path}")


# ===========================================================================
# STEP 1 — Load & prepare dataset
# ===========================================================================
print("=" * 70)
print("Practical 6 — Feedforward NN from Scratch (NumPy only)")
print("=" * 70)

iris = load_iris()
X = iris.data
y = iris.target
feature_names = iris.feature_names
target_names = iris.target_names

print(f"Dataset: Iris — {X.shape[0]} samples, {X.shape[1]} features, "
      f"{len(target_names)} classes: {list(target_names)}")

# Standardize features (important for gradient-based NN).
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train/test split (stratified).
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
)
print(f"Train samples: {X_train.shape[0]}, Test samples: {X_test.shape[0]}")

n_input = X_train.shape[1]          # 4 features
n_output = len(target_names)        # 3 classes

# One-hot encode labels for Softmax + Cross-Entropy.
def one_hot_encode(y, n_classes):
    one_hot = np.zeros((y.shape[0], n_classes))
    one_hot[np.arange(y.shape[0]), y] = 1
    return one_hot

y_train_onehot = one_hot_encode(y_train, n_output)
y_test_onehot = one_hot_encode(y_test, n_output)

# ---------------------------------------------------------------------------
# STEP 2 — Architecture diagram (text)
# ===========================================================================
print("\n" + "-" * 70)
print("STEP 2: Network Architecture")
print("-" * 70)
print("""
Fixed Architecture (feedforward, fully connected):

   Input Layer (n=4 features)  -->  Hidden Layer 1 (4 neurons, ReLU)
                                         |
                                      weights W1 (4x4), biases b1 (4)
                                         v
                               Hidden Layer 2 (3 neurons, ReLU)
                                         |
                                      weights W2 (4x3), biases b2 (3)
                                         v
                               Output Layer (3 neurons, Softmax)
                                      weights W3 (3x3), biases b3 (3)
                                         v
                               Predicted class probabilities (3,)

Forward pass:
  Z1 = X.dot(W1) + b1      A1 = ReLU(Z1)
  Z2 = A1.dot(W2) + b2     A2 = ReLU(Z2)
  Z3 = A2.dot(W3) + b3     A3 = Softmax(Z3)  -> probabilities
  Loss = Cross-Entropy(A3, y_onehot)

Backward pass (chain rule):
  dZ3 = A3 - y_onehot
  dW3 = A2.T.dot(dZ3) / n     db3 = sum(dZ3) / n
  dA2 = dZ3.dot(W3.T)         dZ2 = dA2 * ReLU'(Z2)
  dW2 = A1.T.dot(dZ2) / n     db2 = sum(dZ2) / n
  dA1 = dZ2.dot(W2.T)         dZ1 = dA1 * ReLU'(Z1)
  dW1 = X.T.dot(dZ1) / n      db1 = sum(dZ1) / n
  Update: W -= learning_rate * dW; b -= learning_rate * db
""")

# ---------------------------------------------------------------------------
# STEP 3 — Activation functions & derivatives
# ===========================================================================
print("STEP 3: Activation functions & derivatives")


def relu(z):
    """ReLU: max(0, z). Addresses vanishing gradient vs Sigmoid."""
    return np.maximum(0, z)


def relu_derivative(z):
    """Derivative of ReLU: 1 if z > 0 else 0."""
    return (z > 0).astype(float)


def sigmoid(z):
    """Sigmoid: 1 / (1 + exp(-z)). Used for binary output."""
    return 1.0 / (1.0 + np.exp(-z))


def softmax(z):
    """
    Softmax: exp(z_i) / sum(exp(z_j)).
    Numerically stable version (subtract max per row).
    Outputs class probabilities that sum to 1.
    """
    z_shifted = z - np.max(z, axis=1, keepdims=True)
    exp_z = np.exp(z_shifted)
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)


# ---------------------------------------------------------------------------
# STEP 4 — Weight & bias initialization
# ===========================================================================
print("STEP 4: Weight & bias initialization")

def initialize_weights(n_input, n_hidden1, n_hidden2, n_output):
    """
    Initialize weights with small random values (break symmetry) and
    biases to zero. Using He-ish scaling for ReLU layers.
    """
    W1 = np.random.randn(n_input, n_hidden1) * np.sqrt(2.0 / n_input)
    b1 = np.zeros((1, n_hidden1))
    W2 = np.random.randn(n_hidden1, n_hidden2) * np.sqrt(2.0 / n_hidden1)
    b2 = np.zeros((1, n_hidden2))
    W3 = np.random.randn(n_hidden2, n_output) * np.sqrt(1.0 / n_hidden2)
    b3 = np.zeros((1, n_output))
    return {"W1": W1, "b1": b1, "W2": W2, "b2": b2, "W3": W3, "b3": b3}


params = initialize_weights(n_input, HIDDEN1_NEURONS, HIDDEN2_NEURONS, n_output)
for key, val in params.items():
    print(f"  {key} shape: {val.shape}")

# ---------------------------------------------------------------------------
# STEP 5 — Forward propagation
# ===========================================================================
print("STEP 5: Forward propagation")


def forward(X, params):
    """
    Forward propagation through the network.
    Returns output probabilities and a cache of intermediates for backprop.
    """
    Z1 = X.dot(params["W1"]) + params["b1"]
    A1 = relu(Z1)
    Z2 = A1.dot(params["W2"]) + params["b2"]
    A2 = relu(Z2)
    Z3 = A2.dot(params["W3"]) + params["b3"]
    A3 = softmax(Z3)
    cache = {"Z1": Z1, "A1": A1, "Z2": Z2, "A2": A2, "Z3": Z3, "A3": A3}
    return A3, cache


# ---------------------------------------------------------------------------
# STEP 6 — Loss calculation (Cross-Entropy)
# ===========================================================================
print("STEP 6: Loss calculation (Cross-Entropy)")


def cross_entropy_loss(y_true_onehot, y_pred, epsilon=1e-12):
    """
    Cross-Entropy: -sum(y_true * log(y_pred)) / n
    epsilon avoids log(0).
    """
    y_pred_clipped = np.clip(y_pred, epsilon, 1.0 - epsilon)
    n = y_true_onehot.shape[0]
    loss = -np.sum(y_true_onehot * np.log(y_pred_clipped)) / n
    return loss


# ---------------------------------------------------------------------------
# STEP 7 — Backpropagation
# ===========================================================================
print("STEP 7: Backpropagation (chain rule)")


def backward(X, y_true_onehot, cache, params):
    """
    Backpropagation: compute gradients of loss w.r.t. all parameters.
    """
    n = X.shape[0]
    A3 = cache["A3"]
    A2 = cache["A2"]
    A1 = cache["A1"]
    Z2 = cache["Z2"]
    Z1 = cache["Z1"]

    # Output layer error: dL/dZ3 = (A3 - y) / n   (Softmax + CE derivative)
    dZ3 = (A3 - y_true_onehot) / n
    dW3 = A2.T.dot(dZ3)
    db3 = np.sum(dZ3, axis=0, keepdims=True)

    # Hidden layer 2.
    dA2 = dZ3.dot(params["W3"].T)
    dZ2 = dA2 * relu_derivative(Z2)
    dW2 = A1.T.dot(dZ2)
    db2 = np.sum(dZ2, axis=0, keepdims=True)

    # Hidden layer 1.
    dA1 = dZ2.dot(params["W2"].T)
    dZ1 = dA1 * relu_derivative(Z1)
    dW1 = X.T.dot(dZ1)
    db1 = np.sum(dZ1, axis=0, keepdims=True)

    grads = {"dW1": dW1, "db1": db1, "dW2": dW2, "db2": db2,
             "dW3": dW3, "db3": db3}
    return grads


# ---------------------------------------------------------------------------
# STEP 8 — Gradient descent update
# ===========================================================================
print("STEP 8: Gradient descent weight update")


def update_params(params, grads, learning_rate):
    """W = W - lr * dW ; b = b - lr * db"""
    params["W1"] -= learning_rate * grads["dW1"]
    params["b1"] -= learning_rate * grads["db1"]
    params["W2"] -= learning_rate * grads["dW2"]
    params["b2"] -= learning_rate * grads["db2"]
    params["W3"] -= learning_rate * grads["dW3"]
    params["b3"] -= learning_rate * grads["db3"]
    return params


# ---------------------------------------------------------------------------
# STEP 9 — Training loop (loss & accuracy per epoch)
# ===========================================================================
print("STEP 9: Training loop")


def predict(params, X):
    """Predict class labels (argmax of Softmax output)."""
    probs, _ = forward(X, params)
    return np.argmax(probs, axis=1), probs


print(f"\nTraining for {N_EPOCHS} epochs, learning_rate={LEARNING_RATE}...")
train_loss_history = []
train_acc_history = []
test_acc_history = []

for epoch in range(N_EPOCHS):
    # Forward pass on training data.
    train_probs, cache = forward(X_train, params)
    loss = cross_entropy_loss(y_train_onehot, train_probs)
    train_loss_history.append(loss)

    # Training accuracy.
    train_preds, _ = predict(params, X_train)
    train_acc = accuracy_score(y_train, train_preds)
    train_acc_history.append(train_acc)

    # Test accuracy (monitor generalization).
    test_preds, _ = predict(params, X_test)
    test_acc = accuracy_score(y_test, test_preds)
    test_acc_history.append(test_acc)

    # Backward pass + update.
    grads = backward(X_train, y_train_onehot, cache, params)
    params = update_params(params, grads, LEARNING_RATE)

    if epoch % 200 == 0 or epoch == N_EPOCHS - 1:
        print(f"  Epoch {epoch:4d} | Train Loss={loss:.4f} | "
              f"Train Acc={train_acc:.4f} | Test Acc={test_acc:.4f}")

print(f"\nFinal Test Accuracy (from scratch): {test_acc_history[-1]:.4f}")

# ---------------------------------------------------------------------------
# STEP 10 — Manual trace of a single data point (forward pass)
# ===========================================================================
print("\n" + "-" * 70)
print("STEP 10: Manual trace of ONE data point through the network")
print("-" * 70)

# Pick the first test sample.
x_single = X_test[0:1]          # shape (1, n_input)
y_single_true = y_test[0]
print(f"True class: {target_names[y_single_true]} (index {y_single_true})")

# Manual step-by-step forward pass (same math as forward() but shown explicitly).
W1, b1 = params["W1"], params["b1"]
W2, b2 = params["W2"], params["b2"]
W3, b3 = params["W3"], params["b3"]

print("\nStep-by-step forward computation:")
print(f"  Input x: {np.round(x_single, 4)}")

Z1 = x_single.dot(W1) + b1
A1 = relu(Z1)
print(f"  Z1 = x.W1 + b1  = {np.round(Z1, 4)}")
print(f"  A1 = ReLU(Z1)   = {np.round(A1, 4)}")

Z2 = A1.dot(W2) + b2
A2 = relu(Z2)
print(f"  Z2 = A1.W2 + b2 = {np.round(Z2, 4)}")
print(f"  A2 = ReLU(Z2)   = {np.round(A2, 4)}")

Z3 = A2.dot(W3) + b3
A3 = softmax(Z3)
print(f"  Z3 = A2.W3 + b3 = {np.round(Z3, 4)}")
print(f"  A3 = Softmax(Z3)= {np.round(A3, 4)}  (probabilities, sum={A3.sum():.4f})")

pred_single = int(np.argmax(A3))
print(f"\n  Predicted class: {target_names[pred_single]} (index {pred_single})")
print(f"  Correct? {pred_single == y_single_true}")

# ---------------------------------------------------------------------------
# STEP 11 — Visualizations: loss & accuracy curves
# ===========================================================================
print("\n" + "-" * 70)
print("STEP 11: Visualizations — loss & accuracy per epoch")
print("-" * 70)

plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(train_loss_history, color="steelblue")
plt.xlabel("Epoch")
plt.ylabel("Cross-Entropy Loss")
plt.title("Training Loss per Epoch (from scratch)")
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
plt.plot(train_acc_history, label="Train Acc", color="seagreen")
plt.plot(test_acc_history, label="Test Acc", color="crimson")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Accuracy per Epoch (from scratch)")
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
save_fig("practical6_scratch_loss_accuracy.png")
plt.show()

# Confusion matrix on test set.
test_preds_final, _ = predict(params, X_test)
cm = confusion_matrix(y_test, test_preds_final)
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
plt.title("Confusion Matrix — NN from Scratch (Test Set)")
plt.tight_layout()
save_fig("practical6_scratch_confusion_matrix.png")
plt.show()

print("\nClassification Report (from scratch):")
print(classification_report(y_test, test_preds_final,
                            target_names=target_names, zero_division=0))

# ---------------------------------------------------------------------------
# STEP 12 — Configurable hidden layers (supplementary)
# ===========================================================================
print("\n" + "-" * 70)
print("STEP 12: Supplementary — configurable hidden layers")
print("-" * 70)
print("""
The functions above use a fixed architecture (4 -> 3 hidden neurons).
To support a configurable number of hidden layers, pass layer sizes as a list,
e.g. hidden_layers = [8, 6, 4], and loop:
  A = X
  for (W, b) in zip(weights[:-1], biases[:-1]):
      A = relu(A.dot(W) + b)
  logits = A.dot(weights[-1]) + biases[-1]
  output = softmax(logits)
This makes the network depth flexible without rewriting forward/backprop.
""")

print("\n" + "=" * 70)
print("Practical 6 Part A (from scratch) complete.")
print("=" * 70)
