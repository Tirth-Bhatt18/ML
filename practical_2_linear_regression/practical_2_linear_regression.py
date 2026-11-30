"""
================================================================================
Practical 2 — Linear Regression (from scratch + library comparison)
Course: CSUC301 – Machine Learning (2025-26 ODD)
Reference: 2025-26-ODD-CE362-ML-PracticalList.pdf (Practical 2)

Objective:
  Develop a predictive solution that learns the relationship between building
  design characteristics and heating load using fundamental mathematical
  principles, WITHOUT relying on pre-built ML models. Then compare with a
  library-based implementation.

Dataset: UCI Energy Efficiency (768 building instances)
  Features: Relative Compactness, Surface Area, Wall Area, Roof Area,
            Overall Height, Orientation, Glazing Area, Glazing Area Distribution
  Target: Heating Load (Y1).  (Extension: Cooling Load Y2.)

What Part A does (NumPy only, no ML/DL libraries):
  - Mathematical model: y = X * w + b
  - Manual weight & bias initialization
  - Forward propagation: prediction = X * w + b
  - Loss: Mean Squared Error MSE = (1/n) * sum((y_pred - y)^2)
  - Gradient descent: compute dMSE/dw and dMSE/db, update weights
  - Train across iterations; plot loss per iteration (convergence)
  - Investigate effect of feature normalization
  - Extension: predict Cooling Load (Y2)

What Part B does (library):
  - Uses sklearn.linear_model.LinearRegression
  - Compares training time, accuracy (MSE/RMSE/R^2), implementation complexity

Key concepts: Ordinary Least Squares, gradient descent, cost function (MSE),
              feature normalization, underfitting/overfitting.

Tools: Python, NumPy, Pandas, Matplotlib
================================================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import time

try:
    import seaborn as sns
    HAS_SEABORN = True
except ImportError:
    HAS_SEABORN = False

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SAVE_FIGURES = True
FIGURE_DIR = "."
TARGET_COLUMN = "Heating Load"   # Y1; change to "Cooling Load" for Y2 extension
LEARNING_RATE = 0.01
N_ITERATIONS = 1000
RANDOM_SEED = 42


def save_fig(name):
    if SAVE_FIGURES:
        import os
        os.makedirs(FIGURE_DIR, exist_ok=True)
        path = os.path.join(FIGURE_DIR, name)
        plt.savefig(path, dpi=150, bbox_inches="tight")
        print(f"[Saved] {path}")


# ===========================================================================
# STEP 1 — Load / prepare data
# ===========================================================================
print("=" * 70)
print("Practical 2 — Linear Regression (from scratch + library)")
print("=" * 70)

np.random.seed(RANDOM_SEED)

# Try to load the UCI Energy Efficiency dataset if available locally.
candidate_paths = [
    "energy_efficiency.csv",
    "../energy_efficiency.csv",
    "/home/Ssnape69/Desktop/CH/ML/practical/energy_efficiency.csv",
]
df = None
loaded_path = None
for path in candidate_paths:
    try:
        df = pd.read_csv(path)
        loaded_path = path
        print(f"[Loaded] dataset from: {path}")
        break
    except FileNotFoundError:
        continue

if df is None:
    # No local dataset: generate synthetic building data that mirrors the
    # Energy Efficiency problem so the script still runs end-to-end.
    print("[Info] Energy Efficiency dataset not found locally. Generating "
          "synthetic building data that mirrors the problem.")
    n_samples = 768
    np.random.seed(RANDOM_SEED)
    relative_compactness = np.random.uniform(0.6, 0.98, n_samples)
    surface_area = np.random.uniform(500, 900, n_samples)
    wall_area = np.random.uniform  (250, 450, n_samples)
    roof_area = np.random.uniform(180, 420, n_samples)
    overall_height = np.random.choice([7, 3.5], n_samples)
    orientation = np.random.choice([1, 2, 3, 4, 5], n_samples)
    glazing_area = np.random.uniform(0, 0.5, n_samples)
    glazing_area_dist = np.random.choice([0, 1, 2, 3, 4, 5], n_samples)

    # Synthetic target with a linear relationship + noise (heating load proxy).
    heating_load = (
        50 * (1 - relative_compactness)
        + 0.05 * surface_area
        - 0.08 * wall_area
        + 0.03 * roof_area
        + 8 * overall_height
        + 2 * orientation
        + 30 * glazing_area
        + 3 * glazing_area_dist
        + np.random.normal(0, 5, n_samples)
    )

    df = pd.DataFrame({
        "Relative Compactness": relative_compactness,
        "Surface Area": surface_area,
        "Wall Area": wall_area,
        "Roof Area": roof_area,
        "Overall Height": overall_height,
        "Orientation": orientation,
        "Glazing Area": glazing_area,
        "Glazing Area Distribution": glazing_area_dist,
        "Heating Load": heating_load,
        "Cooling Load": heating_load * 0.9 + np.random.normal(0, 3, n_samples),  # Y2 proxy
    })
    loaded_path = "<synthetic>"

print(f"Dataset shape: {df.shape}")
print(f"Columns: {list(df.columns)}")
print(df.head())

# ---------------------------------------------------------------------------
# STEP 2 — Preprocessing (feature normalization investigation)
# ---------------------------------------------------------------------------
print("\n" + "-" * 70)
print("STEP 2: Preprocessing & feature normalization")
print("-" * 70)

# Select feature columns (everything except the two load targets).
feature_cols = [c for c in df.columns if c not in ("Heating Load", "Cooling Load")]
X = df[feature_cols].values.astype(float)
y = df[TARGET_COLUMN].values.astype(float).reshape(-1, 1)

print(f"Target column: {TARGET_COLUMN}")
print(f"Number of features: {len(feature_cols)}")
print(f"Feature columns: {feature_cols}")
print(f"X shape: {X.shape}, y shape: {y.shape}")

# Train/test split (manual, 80/20) — same split for both approaches.
n_samples = X.shape[0]
split_idx = int(0.8 * n_samples)
X_train_raw = X[:split_idx]
X_test_raw = X[split_idx:]
y_train = y[:split_idx]
y_test = y[split_idx:]
print(f"Train samples: {X_train_raw.shape[0]}, Test samples: {X_test_raw.shape[0]}")


def z_score_normalize(train, test):
    """
    Z-score normalization: (x - mean) / std.
    Fit statistics on TRAIN only, then apply to both train and test
    (avoid data leakage).
    """
    mean = train.mean(axis=0)
    std = train.std(axis=0)
    std[std == 0] = 1.0  # avoid divide-by-zero for constant columns
    train_norm = (train - mean) / std
    test_norm = (test - mean) / std
    return train_norm, test_norm, mean, std


# Experiment 1: WITHOUT normalization
X_train_raw_nn = X_train_raw.copy()
X_test_raw_nn = X_test_raw.copy()

# Experiment 2: WITH normalization
X_train_norm, X_test_norm, train_mean, train_std = z_score_normalize(
    X_train_raw, X_test_raw
)
print("Feature means (train):", np.round(train_mean, 3))
print("Feature stds  (train):", np.round(train_std, 3))


# ===========================================================================
# STEP 3 — Part A: Linear Regression from scratch (NumPy only)
# ===========================================================================
print("\n" + "=" * 70)
print("PART A: Linear Regression from scratch (NumPy only)")
print("=" * 70)


def initialize_weights(n_features):
    """Initialize weights and bias to small random values."""
    w = np.random.randn(n_features, 1) * 0.01
    b = np.zeros((1, 1))
    return w, b


def forward_propagation(X, w, b):
    """
    Forward propagation: y_pred = X * w + b
    X: (n_samples, n_features), w: (n_features, 1), b: (1, 1)
    Returns: y_pred: (n_samples, 1)
    """
    return X @ w + b


def compute_mse(y_true, y_pred):
    """
    Mean Squared Error: MSE = (1/n) * sum((y_pred - y)^2)
    """
    n = y_true.shape[0]
    mse = np.mean((y_pred - y_true) ** 2)
    return mse


def compute_gradients(X, y_true, y_pred):
    """
    Gradients of MSE w.r.t. w and b:
      dMSE/dw = (2/n) * X^T * (y_pred - y)
      dMSE/db = (2/n) * sum(y_pred - y)
    """
    n = X.shape[0]
    error = y_pred - y_true
    dw = (2.0 / n) * (X.T @ error)
    db = (2.0 / n) * np.sum(error)
    return dw, db


def gradient_descent_update(w, b, dw, db, lr):
    """Update parameters: w = w - lr * dw; b = b - lr * db"""
    w = w - lr * dw
    b = b - lr * db
    return w, b


def train_from_scratch(X_train, y_train, lr=LEARNING_RATE,
                       n_iterations=N_ITERATIONS, verbose=True):
    """
    Train linear regression using gradient descent from scratch.
    Returns: w, b, loss_history
    """
    n_features = X_train.shape[1]
    w, b = initialize_weights(n_features)
    loss_history = []

    for i in range(n_iterations):
        # Forward pass
        y_pred = forward_propagation(X_train, w, b)
        # Loss
        loss = compute_mse(y_train, y_pred)
        loss_history.append(loss)
        # Backward pass (gradients)
        dw, db = compute_gradients(X_train, y_train, y_pred)
        # Update
        w, b = gradient_descent_update(w, b, dw, db, lr)

        if verbose and (i % 100 == 0 or i == n_iterations - 1):
            print(f"  Iteration {i:4d} | MSE = {loss:.6f}")

    return w, b, loss_history


# --- Run Part A: WITHOUT normalization ---
print("\n--- Training from scratch WITHOUT feature normalization ---")
start = time.time()
w_raw, b_raw, loss_hist_raw = train_from_scratch(
    X_train_raw_nn, y_train, lr=LEARNING_RATE, n_iterations=N_ITERATIONS
)
time_raw = time.time() - start
print(f"Time taken (no normalization): {time_raw:.4f} seconds")

# Predictions on test set (no normalization)
y_pred_test_raw = forward_propagation(X_test_raw_nn, w_raw, b_raw)
mse_test_raw = compute_mse(y_test, y_pred_test_raw)
rmse_test_raw = np.sqrt(mse_test_raw)
r2_raw = 1 - np.sum((y_test - y_pred_test_raw) ** 2) / np.sum(
    (y_test - np.mean(y_test)) ** 2
)
print(f"Test MSE  (no norm): {mse_test_raw:.4f}")
print(f"Test RMSE (no norm): {rmse_test_raw:.4f}")
print(f"Test R^2  (no norm): {r2_raw:.4f}")

# --- Run Part A: WITH normalization ---
print("\n--- Training from scratch WITH feature normalization ---")
start = time.time()
w_norm, b_norm, loss_hist_norm = train_from_scratch(
    X_train_norm, y_train, lr=LEARNING_RATE, n_iterations=N_ITERATIONS
)
time_norm = time.time() - start
print(f"Time taken (with normalization): {time_norm:.4f} seconds")

# Predictions on normalized test set
y_pred_test_norm = forward_propagation(X_test_norm, w_norm, b_norm)
mse_test_norm = compute_mse(y_test, y_pred_test_norm)
rmse_test_norm = np.sqrt(mse_test_norm)
r2_norm = 1 - np.sum((y_test - y_pred_test_norm) ** 2) / np.sum(
    (y_test - np.mean(y_test)) ** 2
)
print(f"Test MSE  (with norm): {mse_test_norm:.4f}")
print(f"Test RMSE (with norm): {rmse_test_norm:.4f}")
print(f"Test R^2  (with norm): {r2_norm:.4f}")

# ---------------------------------------------------------------------------
# STEP 4 — Part B: Library-based Linear Regression (scikit-learn)
# ===========================================================================
print("\n" + "=" * 70)
print("PART B: Linear Regression with library (scikit-learn)")
print("=" * 70)

# Library model on RAW features
start = time.time()
lib_model_raw = LinearRegression()
lib_model_raw.fit(X_train_raw, y_train.ravel())
time_lib_raw = time.time() - start
y_pred_lib_raw = lib_model_raw.predict(X_test_raw).reshape(-1, 1)
mse_lib_raw = mean_squared_error(y_test, y_pred_lib_raw)
r2_lib_raw = r2_score(y_test, y_pred_lib_raw)
print(f"Time taken (library, raw features): {time_lib_raw:.4f} seconds")
print(f"Test MSE  (lib, raw):  {mse_lib_raw:.4f}")
print(f"Test RMSE (lib, raw):  {np.sqrt(mse_lib_raw):.4f}")
print(f"Test R^2  (lib, raw):  {r2_lib_raw:.4f}")
print(f"Coefficients: {np.round(lib_model_raw.coef_, 4)}")
print(f"Intercept:    {np.round(lib_model_raw.intercept_, 4)}")

# Library model on NORMALIZED features
start = time.time()
lib_model_norm = LinearRegression()
lib_model_norm.fit(X_train_norm, y_train.ravel())
time_lib_norm = time.time() - start
y_pred_lib_norm = lib_model_norm.predict(X_test_norm).reshape(-1, 1)
mse_lib_norm = mean_squared_error(y_test, y_pred_lib_norm)
r2_lib_norm = r2_score(y_test, y_pred_lib_norm)
print(f"\nTime taken (library, normalized): {time_lib_norm:.4f} seconds")
print(f"Test MSE  (lib, norm):  {mse_lib_norm:.4f}")
print(f"Test RMSE (lib, norm):  {np.sqrt(mse_lib_norm):.4f}")
print(f"Test R^2  (lib, norm):  {r2_lib_norm:.4f}")
print(f"Coefficients: {np.round(lib_model_norm.coef_, 4)}")
print(f"Intercept:    {np.round(lib_model_norm.intercept_, 4)}")

# ---------------------------------------------------------------------------
# STEP 5 — Comparison: manual vs library
# ===========================================================================
print("\n" + "=" * 70)
print("STEP 5: Manual vs Library — comparison summary")
print("=" * 70)
comparison = pd.DataFrame({
    "Approach": [
        "Manual (no norm)",
        "Manual (with norm)",
        "Library (no norm)",
        "Library (with norm)",
    ],
    "Time (s)": [time_raw, time_norm, time_lib_raw, time_lib_norm],
    "Test MSE": [mse_test_raw, mse_test_norm, mse_lib_raw, mse_lib_norm],
    "Test RMSE": [rmse_test_raw, rmse_test_norm, np.sqrt(mse_lib_raw), np.sqrt(mse_lib_norm)],
    "Test R^2": [r2_raw, r2_norm, r2_lib_raw, r2_lib_norm],
})
print(comparison.to_string(index=False))

print("""
Interpretation:
  - Feature normalization usually speeds up gradient-descent convergence and
    can improve numerical stability.
  - The manual (gradient descent) solution should closely match the library
    (Ordinary Least Squares / normal equation) solution given enough iterations
    and a suitable learning rate.
  - Library implementation is far less code and uses a closed-form solver,
    while the manual version builds intuition about gradients and updates.
""")

# ---------------------------------------------------------------------------
# STEP 6 — Visualizations
# ===========================================================================
print("\n" + "=" * 70)
print("STEP 6: Visualizations")
print("=" * 70)

# Plot 1: Loss convergence (with vs without normalization)
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(loss_hist_raw, label="Without normalization", color="crimson")
plt.plot(loss_hist_norm, label="With normalization", color="seagreen")
plt.xlabel("Iteration")
plt.ylabel("MSE Loss")
plt.title("Loss Convergence — Gradient Descent")
plt.legend()
plt.grid(True, alpha=0.3)

# Plot 2: Predicted vs Actual (library, normalized)
plt.subplot(1, 2, 2)
plt.scatter(y_test, y_pred_lib_norm, alpha=0.6, color="steelblue", label="Predictions")
min_val = min(y_test.min(), y_pred_lib_norm.min())
max_val = max(y_test.max(), y_pred_lib_norm.max())
plt.plot([min_val, max_val], [min_val, max_val], "r--", label="Perfect prediction")
plt.xlabel("Actual Heating Load")
plt.ylabel("Predicted Heating Load")
plt.title("Predicted vs Actual (Library, Normalized)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
save_fig("practical2_convergence_and_predictions.png")
plt.show()

# Plot 3: Feature importance (coefficients from library model, normalized)
plt.figure(figsize=(8, 5))
coefs = lib_model_norm.coef_.ravel()
feat_importance = pd.DataFrame({
    "feature": feature_cols,
    "coefficient": coefs,
}).sort_values("coefficient", key=abs, ascending=False)
if HAS_SEABORN:
    sns.barplot(x="coefficient", y="feature", data=feat_importance, palette="mako")
else:
    plt.barh(feat_importance["feature"], feat_importance["coefficient"], color="steelblue")
    plt.gca().invert_yaxis()
plt.title("Feature Coefficients (Library Model, Normalized Features)")
plt.xlabel("Coefficient value")
plt.tight_layout()
save_fig("practical2_feature_coefficients.png")
plt.show()

# ---------------------------------------------------------------------------
# Extension: Predict Cooling Load (Y2)
# ===========================================================================
print("\n" + "=" * 70)
print("Extension: Predict Cooling Load (Y2) using library model")
print("=" * 70)
y2 = df["Cooling Load"].values.astype(float).reshape(-1, 1)
y2_train = y2[:split_idx]
y2_test = y2[split_idx:]

lib_y2 = LinearRegression()
lib_y2.fit(X_train_norm, y2_train.ravel())
y2_pred = lib_y2.predict(X_test_norm).reshape(-1, 1)
print(f"Cooling Load — Test MSE: {mean_squared_error(y2_test, y2_pred):.4f}")
print(f"Cooling Load — Test R^2 : {r2_score(y2_test, y2_pred):.4f}")

print("\n" + "=" * 70)
print("Practical 2 complete.")
print("=" * 70)
