"""
================================================================================
Practical 3 — Logistic Regression (Diabetes Risk Prediction)
Course: CSUC301 – Machine Learning (2025-26 ODD)
Reference: 2025-26-ODD-CE362-ML-PracticalList.pdf (Practical 3)

Objective:
  Develop a binary classification solution to estimate the likelihood of
  diabetes occurrence from patient health measurements, handling class
  imbalance and providing reliable decision support.

Dataset: Pima Indians Diabetes Database (diabetes.csv)
  Features: Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin,
            BMI, DiabetesPedigreeFunction, Age
  Target: Outcome (0 = non-diabetic, 1 = diabetic)

What the code does:
  - Loads and explores the dataset; checks class balance.
  - Handles invalid/zero entries in medical fields (Glucose=0, BMI=0,
    BloodPressure=0, SkinThickness=0, Insulin=0) via preprocessing.
  - Splits data into stratified train/test sets.
  - Trains Logistic Regression (sklearn).
  - Evaluates: Confusion Matrix, Accuracy, Precision, Recall, F1-score.
  - Investigates impact of classification thresholds on precision/recall.
  - Analyzes incorrectly classified records.
  - Visualizes: confusion matrix heatmap, ROC curve.
  - Discusses false positives vs false negatives in healthcare.

Key concepts: Sigmoid function, log-odds, maximum likelihood, decision
              threshold, confusion matrix, precision-recall trade-off,
              class imbalance, ROC-AUC.

Tools: Python, NumPy, Pandas, Matplotlib, scikit-learn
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

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve
)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SAVE_FIGURES = True
FIGURE_DIR = "."
RANDOM_SEED = 42
TEST_SIZE = 0.2


def save_fig(name):
    if SAVE_FIGURES:
        import os
        os.makedirs(FIGURE_DIR, exist_ok=True)
        path = os.path.join(FIGURE_DIR, name)
        plt.savefig(path, dpi=150, bbox_inches="tight")
        print(f"[Saved] {path}")


# ===========================================================================
# STEP 1 — Load the dataset
# ===========================================================================
print("=" * 70)
print("Practical 3 — Logistic Regression (Diabetes Risk Prediction)")
print("=" * 70)

candidate_paths = [
    "diabetes.csv",
    "../diabetes.csv",
    "/home/Ssnape69/Desktop/CH/ML/practical/diabetes.csv",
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
    raise FileNotFoundError(
        "diabetes.csv not found. Place the Pima Indians Diabetes CSV in the repo "
        "root or update `candidate_paths`."
    )

print(f"Dataset shape: {df.shape}")
print(f"Columns: {list(df.columns)}")
print(df.head())

# Keep an untouched copy for reference.
df_raw = df.copy()

# ---------------------------------------------------------------------------
# STEP 2 — Data exploration & class balance
# ===========================================================================
print("\n" + "-" * 70)
print("STEP 2: Data exploration & class balance")
print("-" * 70)
print(df.describe())

target_col = "Outcome"
print(f"\nClass distribution of '{target_col}':")
print(df[target_col].value_counts())
class_balance = df[target_col].value_counts(normalize=True)
print(f"\nClass proportions:\n{class_balance}")
if abs(class_balance[0] - class_balance[1]) > 0.1:
    print("=> NOTE: classes are imbalanced; accuracy alone can be misleading.")
else:
    print("=> Classes are roughly balanced.")

# Check missing values.
print("\nMissing values per column:")
print(df.isnull().sum())

# ---------------------------------------------------------------------------
# STEP 3 — Preprocessing: handle invalid/zero medical values
# ===========================================================================
print("\n" + "-" * 70)
print("STEP 3: Preprocessing — invalid/zero medical values")
print("-" * 70)

# In the Pima dataset, a value of 0 in these fields is biologically
# implausible and usually indicates missing/invalid data.
invalid_zero_cols = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
for col in invalid_zero_cols:
    if col in df.columns:
        n_zeros = int((df[col] == 0).sum())
        print(f"{col}: {n_zeros} zero values ({n_zeros/len(df):.2%} of rows)")
        # Replace zeros with NaN so they can be imputed.
        df[col] = df[col].replace(0, np.nan)

# Impute missing values with the median (robust to outliers).
for col in invalid_zero_cols:
    if col in df.columns:
        median_val = df[col].median()
        df[col] = df[col].fillna(median_val)
        print(f"  Imputed {col} missing values with median = {median_val:.2f}")

print("\nMissing values after imputation:")
print(df.isnull().sum())

# ---------------------------------------------------------------------------
# STEP 4 — Train/test split (stratified) & scaling
# ===========================================================================
print("\n" + "-" * 70)
print("STEP 4: Train/test split (stratified) & scaling")
print("-" * 70)

X = df.drop(columns=[target_col]).values
y = df[target_col].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y
)
print(f"Train samples: {X_train.shape[0]}, Test samples: {X_test.shape[0]}")
print(f"Train class distribution: {np.bincount(y_train)}")
print(f"Test  class distribution: {np.bincount(y_test)}")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print("Features standardized (Z-score).")

# ---------------------------------------------------------------------------
# STEP 5 — Train Logistic Regression
# ===========================================================================
print("\n" + "-" * 70)
print("STEP 5: Train Logistic Regression")
print("-" * 70)

start = time.time()
model = LogisticRegression(max_iter=1000, random_state=RANDOM_SEED)
model.fit(X_train_scaled, y_train)
train_time = time.time() - start
print(f"Training time: {train_time:.4f} seconds")
print(f"Intercept: {model.intercept_}")
print(f"Coefficients: {np.round(model.coef_[0], 4)}")

# ---------------------------------------------------------------------------
# STEP 6 — Predict & evaluate at default threshold (0.5)
# ===========================================================================
print("\n" + "-" * 70)
print("STEP 6: Evaluation at default threshold (0.5)")
print("-" * 70)

y_pred = model.predict(X_test_scaled)
y_prob = model.predict_proba(X_test_scaled)[:, 1]  # probability of class 1

acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, zero_division=0)
rec = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)
cm = confusion_matrix(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_prob)

print(f"Accuracy : {acc:.4f}")
print(f"Precision: {prec:.4f}")
print(f"Recall   : {rec:.4f}")
print(f"F1-score : {f1:.4f}")
print(f"ROC-AUC  : {roc_auc:.4f}")
print("\nConfusion Matrix (rows=true, cols=pred):")
print(cm)
print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

tn, fp, fn, tp = cm.ravel()
print(f"Derived: TP={tp}, TN={tn}, FP={fp}, FN={fn}")
print(f"Specificity (True Negative Rate): {tn / (tn + fp):.4f}")

# ---------------------------------------------------------------------------
# STEP 7 — Threshold analysis (precision vs recall)
# ===========================================================================
print("\n" + "-" * 70)
print("STEP 7: Impact of classification threshold on precision & recall")
print("-" * 70)

thresholds = np.arange(0.1, 1.0, 0.1)
threshold_results = []
for th in thresholds:
    y_pred_th = (y_prob >= th).astype(int)
    p = precision_score(y_test, y_pred_th, zero_division=0)
    r = recall_score(y_test, y_pred_th, zero_division=0)
    f = f1_score(y_test, y_pred_th, zero_division=0)
    threshold_results.append((th, p, r, f))
    print(f"Threshold {th:.1f}: Precision={p:.3f}, Recall={r:.3f}, F1={f:.3f}")

# Find threshold maximizing F1.
best_th, best_f1 = max(threshold_results, key=lambda x: x[3])[0], max(
    threshold_results, key=lambda x: x[3]
)[3]
print(f"\nBest threshold by F1: {best_th:.1f} (F1={best_f1:.3f})")

# Visualize precision/recall vs threshold.
plt.figure(figsize=(8, 5))
th_vals = [r[0] for r in threshold_results]
p_vals = [r[1] for r in threshold_results]
r_vals = [r[2] for r in threshold_results]
f_vals = [r[3] for r in threshold_results]
plt.plot(th_vals, p_vals, marker="o", label="Precision", color="steelblue")
plt.plot(th_vals, r_vals, marker="o", label="Recall", color="crimson")
plt.plot(th_vals, f_vals, marker="o", label="F1-score", color="seagreen")
plt.axvline(best_th, color="gray", linestyle="--", label=f"Best F1 threshold={best_th:.1f}")
plt.xlabel("Decision Threshold")
plt.ylabel("Score")
plt.title("Precision, Recall & F1 vs Decision Threshold")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
save_fig("practical3_threshold_analysis.png")
plt.show()

# ---------------------------------------------------------------------------
# STEP 8 — ROC curve
# ===========================================================================
print("\n" + "-" * 70)
print("STEP 8: ROC curve")
print("-" * 70)

fpr, tpr, roc_thresholds = roc_curve(y_test, y_prob)
plt.figure(figsize=(6, 6))
plt.plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC curve (AUC = {roc_auc:.3f})")
plt.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--", label="Random (AUC = 0.5)")
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate (Recall)")
plt.title("Receiver Operating Characteristic (ROC) Curve")
plt.legend(loc="lower right")
plt.grid(True, alpha=0.3)
plt.tight_layout()
save_fig("practical3_roc_curve.png")
plt.show()

# ---------------------------------------------------------------------------
# STEP 9 — Confusion matrix heatmap
# ===========================================================================
print("\n" + "-" * 70)
print("STEP 9: Confusion matrix heatmap")
print("-" * 70)

plt.figure(figsize=(5, 4))
if HAS_SEABORN:
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Non-Diabetic", "Diabetic"],
        yticklabels=["Non-Diabetic", "Diabetic"]
    )
else:
    plt.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.colorbar()
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, cm[i, j], ha="center", va="center")
    plt.xticks([0, 1], ["Non-Diabetic", "Diabetic"])
    plt.yticks([0, 1], ["Non-Diabetic", "Diabetic"])
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix — Logistic Regression")
plt.tight_layout()
save_fig("practical3_confusion_matrix.png")
plt.show()

# ---------------------------------------------------------------------------
# STEP 10 — Misclassified records analysis
# ===========================================================================
print("\n" + "-" * 70)
print("STEP 10: Incorrectly classified records")
print("-" * 70)

misclassified_idx = np.where(y_pred != y_test)[0]
print(f"Number of misclassified test records: {len(misclassified_idx)}")

# Build a readable table of misclassified cases (using raw scale for display).
feature_names = df.drop(columns=[target_col]).columns.tolist()
X_test_raw_scale = scaler.inverse_transform(X_test_scaled)
misclassified_df = pd.DataFrame(
    X_test_raw_scale[misclassified_idx], columns=feature_names
)
misclassified_df["Actual"] = y_test[misclassified_idx]
misclassified_df["Predicted"] = y_pred[misclassified_idx]
misclassified_df["Prob_Diabetic"] = np.round(y_prob[misclassified_idx], 3)
print(misclassified_df.round(2).to_string(index=False))

print("""
Interpretation of errors:
  - False Positive (FP): predicted diabetic, actually non-diabetic.
    Consequence: unnecessary anxiety, extra tests, healthcare cost.
  - False Negative (FN): predicted non-diabetic, actually diabetic.
    Consequence: delayed treatment, missed early intervention — clinically serious.
  For a healthcare screening tool, Recall (catching true diabetics) is often
  prioritized over Precision, because the cost of a false negative is higher.
""")

# ---------------------------------------------------------------------------
# STEP 11 — Cross-validation (robust performance estimate)
# ===========================================================================
print("\n" + "-" * 70)
print("STEP 11: Stratified 5-Fold Cross-Validation")
print("-" * 70)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
cv_scores = cross_val_score(
    LogisticRegression(max_iter=1000, random_state=RANDOM_SEED),
    X_train_scaled, y_train, cv=cv, scoring="accuracy"
)
print(f"CV accuracy per fold: {np.round(cv_scores, 4)}")
print(f"Mean CV accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

# Feature importance via coefficient magnitude.
importance = pd.DataFrame({
    "feature": feature_names,
    "coefficient": model.coef_[0],
    "abs_coefficient": np.abs(model.coef_[0]),
}).sort_values("abs_coefficient", ascending=False)
print("\nFeature importance (|coefficient|):")
print(importance.round(4).to_string(index=False))

plt.figure(figsize=(8, 5))
if HAS_SEABORN:
    sns.barplot(x="abs_coefficient", y="feature", data=importance, palette="viridis")
else:
    plt.barh(importance["feature"], importance["abs_coefficient"], color="steelblue")
    plt.gca().invert_yaxis()
plt.title("Feature Importance — |Logistic Regression Coefficient|")
plt.xlabel("|Coefficient|")
plt.tight_layout()
save_fig("practical3_feature_importance.png")
plt.show()

print("\n" + "=" * 70)
print("Practical 3 complete.")
print("=" * 70)
