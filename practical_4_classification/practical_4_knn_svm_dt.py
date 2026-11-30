"""
================================================================================
Practical 4 — Supervised Classification: KNN, SVM, Decision Tree (+ RF self-study)
Course: CSUC301 – Machine Learning (2025-26 ODD)
Reference: 2025-26-ODD-CE362-ML-PracticalList.pdf (Practical 4)

Objective:
  Implement and compare K-Nearest Neighbours (KNN), Support Vector Machine
  (SVM), and Decision Tree (DT) on a numerical dataset using Accuracy,
  Precision, Recall, F1-score, ROC-AUC. Random Forest included as self-study.

Dataset: Breast Cancer Wisconsin (Diagnostic) — sklearn.datasets.load_breast_cancer()
  569 samples, 30 numerical features, 2 classes: Malignant (M) / Benign (B).

Parts:
  Part A — KNN: K = 1,3,5,...,21 via CV; plot accuracy vs K.
  Part B — SVM: kernels rbf/linear/poly; GridSearchCV on C & gamma.
  Part C — DT: criterion gini/entropy; max_depth tuning; plot_tree visualization.
  Self-Study — Random Forest: n_estimators tuning; feature importance.

Evaluation: Confusion Matrix, Accuracy, Precision, Recall, F1, ROC-AUC,
            k-Fold Stratified Cross-Validation.

Preprocessing: StandardScaler (mandatory for KNN & SVM); same train/test split
               (test_size=0.2, random_state=42) for all algorithms.

Tools: Python, NumPy, Pandas, Matplotlib/Seaborn, scikit-learn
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

from sklearn.datasets import load_breast_cancer, load_iris
from sklearn.model_selection import (
    train_test_split, StratifiedKFold, cross_val_score, GridSearchCV
)
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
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


def evaluate_model(y_true, y_pred, y_prob=None, model_name="Model"):
    """Print standard classification metrics for a model."""
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    cm = confusion_matrix(y_true, y_pred)
    auc = roc_auc_score(y_true, y_prob) if y_prob is not None else None

    print(f"\n--- {model_name} ---")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1-score : {f1:.4f}")
    if auc is not None:
        print(f"ROC-AUC  : {auc:.4f}")
    print("Confusion Matrix (rows=true, cols=pred):")
    print(cm)
    print("Classification Report:")
    print(classification_report(y_true, y_pred, zero_division=0))
    return {
        "model": model_name,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "auc": auc,
        "confusion_matrix": cm,
    }


def plot_confusion_matrix(cm, class_names, title, fname):
    plt.figure(figsize=(5, 4))
    if HAS_SEABORN:
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=class_names, yticklabels=class_names)
    else:
        plt.imshow(cm, interpolation="nearest", cmap="Blues")
        plt.colorbar()
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                plt.text(j, i, cm[i, j], ha="center", va="center")
        plt.xticks(range(len(class_names)), class_names)
        plt.yticks(range(len(class_names)), class_names)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(title)
    plt.tight_layout()
    save_fig(fname)
    plt.show()


# ===========================================================================
# STEP 1 — Load dataset
# ===========================================================================
print("=" * 70)
print("Practical 4 — KNN, SVM, Decision Tree (+ Random Forest self-study)")
print("=" * 70)

data = load_breast_cancer()
X = data.data
y = data.target
feature_names = data.feature_names
target_names = data.target_names  # ['malignant', 'benign']

print(f"Dataset: Breast Cancer Wisconsin (Diagnostic)")
print(f"Samples: {X.shape[0]}, Features: {X.shape[1]}")
print(f"Classes: {dict(zip(range(len(target_names)), target_names))}")
print(f"Class distribution: {np.bincount(y)} "
      f"({target_names[0]}={int((y==0).sum())}, {target_names[1]}={int((y==1).sum())})")

# ---------------------------------------------------------------------------
# STEP 2 — Preprocessing: StandardScaler + train/test split
# ===========================================================================
print("\n" + "-" * 70)
print("STEP 2: Preprocessing — StandardScaler + train/test split")
print("-" * 70)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y
)
print(f"Train samples: {X_train.shape[0]}, Test samples: {X_test.shape[0]}")
print("StandardScaler applied (Z-score). Same split used for all algorithms.")

# Store results for the final comparison table.
results = []

# ===========================================================================
# PART A — KNN
# ===========================================================================
print("\n" + "=" * 70)
print("PART A — K-Nearest Neighbours (KNN)")
print("=" * 70)

# Tune K using cross-validation: K = 1, 3, 5, ..., 21
k_values = list(range(1, 22, 2))
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
k_cv_scores = []

for k in k_values:
    knn = KNeighborsClassifier(n_neighbors=k)
    scores = cross_val_score(knn, X_train, y_train, cv=cv, scoring="accuracy")
    k_cv_scores.append(scores.mean())

best_k = k_values[int(np.argmax(k_cv_scores))]
print(f"\nCross-validated accuracy vs K:")
for k, score in zip(k_values, k_cv_scores):
    print(f"  K={k:2d}: {score:.4f}")
print(f"\nBest K (by CV accuracy): {best_k}")

# Plot accuracy vs K
plt.figure(figsize=(7, 4))
plt.plot(k_values, k_cv_scores, marker="o", color="steelblue")
plt.axvline(best_k, color="crimson", linestyle="--",
            label=f"Best K = {best_k}")
plt.xlabel("K (number of neighbours)")
plt.ylabel("Cross-validated Accuracy")
plt.title("KNN — Accuracy vs K (5-Fold CV)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
save_fig("practical4_knn_accuracy_vs_k.png")
plt.show()

# Train final KNN with best K and evaluate on test set.
knn_final = KNeighborsClassifier(n_neighbors=best_k)
knn_final.fit(X_train, y_train)
y_pred_knn = knn_final.predict(X_test)
y_prob_knn = knn_final.predict_proba(X_test)[:, 1]
res_knn = evaluate_model(y_test, y_pred_knn, y_prob_knn, "KNN")
results.append(res_knn)
plot_confusion_matrix(
    res_knn["confusion_matrix"], target_names,
    "KNN Confusion Matrix", "practical4_knn_confusion_matrix.png"
)

# ROC curve for KNN.
fpr_knn, tpr_knn, _ = roc_curve(y_test, y_prob_knn)
plt.figure(figsize=(5, 5))
plt.plot(fpr_knn, tpr_knn, label=f"KNN (AUC = {res_knn['auc']:.3f})", color="steelblue")
plt.plot([0, 1], [0, 1], "k--", label="Random")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("KNN — ROC Curve")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
save_fig("practical4_knn_roc.png")
plt.show()

# ===========================================================================
# PART B — SVM
# ===========================================================================
print("\n" + "=" * 70)
print("PART B — Support Vector Machine (SVM)")
print("=" * 70)

# Test multiple kernels.
kernels = ["rbf", "linear", "poly"]
svm_results = {}
for kernel in kernels:
    print(f"\n--- SVM with kernel='{kernel}' ---")
    svm = SVC(kernel=kernel, random_state=RANDOM_SEED, probability=True)
    svm.fit(X_train, y_train)
    y_pred = svm.predict(X_test)
    y_prob = svm.predict_proba(X_test)[:, 1]
    res = evaluate_model(y_test, y_pred, y_prob, f"SVM (kernel={kernel})")
    svm_results[kernel] = res
    plot_confusion_matrix(
        res["confusion_matrix"], target_names,
        f"SVM Confusion Matrix (kernel={kernel})",
        f"practical4_svm_{kernel}_confusion_matrix.png"
    )

# GridSearchCV to tune C and gamma (RBF kernel).
print("\n--- GridSearchCV tuning (C, gamma) for RBF kernel ---")
param_grid = {
    "C": [0.1, 1, 10, 100],
    "gamma": [0.001, 0.01, 0.1, 1],
    "kernel": ["rbf", "linear"],
}
grid_svm = GridSearchCV(
    SVC(random_state=RANDOM_SEED, probability=True),
    param_grid, cv=5, scoring="accuracy", n_jobs=-1
)
grid_svm.fit(X_train, y_train)
print(f"Best parameters: {grid_svm.best_params_}")
print(f"Best CV accuracy: {grid_svm.best_score_:.4f}")

# Evaluate the best SVM on the test set.
best_svm = grid_svm.best_estimator_
y_pred_svm = best_svm.predict(X_test)
y_prob_svm = best_svm.predict_proba(X_test)[:, 1]
res_svm = evaluate_model(y_test, y_pred_svm, y_prob_svm, "SVM (best, GridSearchCV)")
results.append(res_svm)
plot_confusion_matrix(
    res_svm["confusion_matrix"], target_names,
    "SVM (best) Confusion Matrix", "practical4_svm_best_confusion_matrix.png"
)

fpr_svm, tpr_svm, _ = roc_curve(y_test, y_prob_svm)
plt.figure(figsize=(5, 5))
plt.plot(fpr_svm, tpr_svm, label=f"SVM best (AUC = {res_svm['auc']:.3f})", color="darkviolet")
plt.plot([0, 1], [0, 1], "k--", label="Random")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("SVM (best) — ROC Curve")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
save_fig("practical4_svm_best_roc.png")
plt.show()

# ===========================================================================
# PART C — Decision Tree
# ===========================================================================
print("\n" + "=" * 70)
print("PART C — Decision Tree (DT)")
print("=" * 70)

# Tune max_depth.
depth_values = [2, 4, 6, 8, None]
dt_cv_scores = []
for depth in depth_values:
    dt = DecisionTreeClassifier(criterion="gini", max_depth=depth,
                                random_state=RANDOM_SEED)
    scores = cross_val_score(dt, X_train, y_train, cv=cv, scoring="accuracy")
    dt_cv_scores.append(scores.mean())
    print(f"  max_depth={depth}: CV accuracy = {scores.mean():.4f}")

best_depth = depth_values[int(np.argmax(dt_cv_scores))]
print(f"\nBest max_depth (by CV accuracy): {best_depth}")

# Plot accuracy vs max_depth.
plt.figure(figsize=(7, 4))
depth_labels = [str(d) for d in depth_values]
plt.plot(depth_labels, dt_cv_scores, marker="o", color="forestgreen")
plt.axvline(str(best_depth), color="crimson", linestyle="--",
            label=f"Best depth = {best_depth}")
plt.xlabel("max_depth")
plt.ylabel("Cross-validated Accuracy")
plt.title("Decision Tree — Accuracy vs max_depth (5-Fold CV)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
save_fig("practical4_dt_accuracy_vs_depth.png")
plt.show()

# Train final DT with best depth, criterion gini.
dt_final = DecisionTreeClassifier(
    criterion="gini", max_depth=best_depth, random_state=RANDOM_SEED
)
dt_final.fit(X_train, y_train)
y_pred_dt = dt_final.predict(X_test)
y_prob_dt = dt_final.predict_proba(X_test)[:, 1]
res_dt = evaluate_model(y_test, y_pred_dt, y_prob_dt, "Decision Tree")
results.append(res_dt)
plot_confusion_matrix(
    res_dt["confusion_matrix"], target_names,
    "Decision Tree Confusion Matrix", "practical4_dt_confusion_matrix.png"
)

# Feature importance from Decision Tree.
dt_importance = pd.DataFrame({
    "feature": feature_names,
    "importance": dt_final.feature_importances_,
}).sort_values("importance", ascending=False)
print("\nDecision Tree — Top 10 features by importance:")
print(dt_importance.head(10).round(4).to_string(index=False))

# Visualize the decision tree (limited depth for readability).
plt.figure(figsize=(18, 10))
plot_tree(
    dt_final,
    feature_names=feature_names,
    class_names=target_names,
    filled=True,
    max_depth=3,
    fontsize=8,
)
plt.title("Decision Tree Visualization (max_depth=3 shown)")
plt.tight_layout()
save_fig("practical4_dt_plot_tree.png")
plt.show()

# ROC curve for DT.
fpr_dt, tpr_dt, _ = roc_curve(y_test, y_prob_dt)
plt.figure(figsize=(5, 5))
plt.plot(fpr_dt, tpr_dt, label=f"DT (AUC = {res_dt['auc']:.3f})", color="forestgreen")
plt.plot([0, 1], [0, 1], "k--", label="Random")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Decision Tree — ROC Curve")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
save_fig("practical4_dt_roc.png")
plt.show()

# ===========================================================================
# Self-Study — Random Forest
# ===========================================================================
print("\n" + "=" * 70)
print("SELF-STUDY — Random Forest (RF)")
print("=" * 70)

n_estimators_values = [10, 50, 100, 200]
rf_cv_scores = []
for n in n_estimators_values:
    rf = RandomForestClassifier(n_estimators=n, random_state=RANDOM_SEED, n_jobs=-1)
    scores = cross_val_score(rf, X_train, y_train, cv=cv, scoring="accuracy")
    rf_cv_scores.append(scores.mean())
    print(f"  n_estimators={n}: CV accuracy = {scores.mean():.4f}")

best_n = n_estimators_values[int(np.argmax(rf_cv_scores))]
print(f"\nBest n_estimators: {best_n}")

plt.figure(figsize=(7, 4))
plt.plot(n_estimators_values, rf_cv_scores, marker="o", color="purple")
plt.axvline(best_n, color="crimson", linestyle="--",
            label=f"Best n_estimators = {best_n}")
plt.xlabel("n_estimators (number of trees)")
plt.ylabel("Cross-validated Accuracy")
plt.title("Random Forest — Accuracy vs n_estimators (5-Fold CV)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
save_fig("practical4_rf_accuracy_vs_estimators.png")
plt.show()

# Final Random Forest.
rf_final = RandomForestClassifier(
    n_estimators=best_n, random_state=RANDOM_SEED, n_jobs=-1
)
rf_final.fit(X_train, y_train)
y_pred_rf = rf_final.predict(X_test)
y_prob_rf = rf_final.predict_proba(X_test)[:, 1]
res_rf = evaluate_model(y_test, y_pred_rf, y_prob_rf, "Random Forest")
results.append(res_rf)
plot_confusion_matrix(
    res_rf["confusion_matrix"], target_names,
    "Random Forest Confusion Matrix", "practical4_rf_confusion_matrix.png"
)

# Feature importance (Random Forest).
rf_importance = pd.DataFrame({
    "feature": feature_names,
    "importance": rf_final.feature_importances_,
}).sort_values("importance", ascending=False)
print("\nRandom Forest — Top 10 features by importance:")
print(rf_importance.head(10).round(4).to_string(index=False))

plt.figure(figsize=(8, 6))
if HAS_SEABORN:
    sns.barplot(x="importance", y="feature", data=rf_importance.head(10),
                palette="viridis")
else:
    plt.barh(rf_importance.head(10)["feature"], rf_importance.head(10)["importance"],
             color="purple")
    plt.gca().invert_yaxis()
plt.title("Random Forest — Top 10 Feature Importances")
plt.xlabel("Gini Importance")
plt.tight_layout()
save_fig("practical4_rf_feature_importance.png")
plt.show()

# ===========================================================================
# FINAL COMPARISON TABLE
# ===========================================================================
print("\n" + "=" * 70)
print("FINAL COMPARISON TABLE")
print("=" * 70)

comparison_rows = []
for res in results:
    comparison_rows.append({
        "Model": res["model"],
        "Accuracy": f"{res['accuracy']:.4f}",
        "Precision": f"{res['precision']:.4f}",
        "Recall": f"{res['recall']:.4f}",
        "F1-Score": f"{res['f1']:.4f}",
        "AUC-ROC": f"{res['auc']:.4f}" if res["auc"] is not None else "N/A",
    })
comparison_df = pd.DataFrame(comparison_rows)
print(comparison_df.to_string(index=False))

# Save comparison table to CSV for the report.
comparison_df.to_csv("practical4_comparison_table.csv", index=False)
print("\n[Saved] practical4_comparison_table.csv")

# Combined ROC curve for all models.
plt.figure(figsize=(7, 6))
for res in results:
    # Re-compute ROC per model using stored probabilities is complex; here we
    # plot the ones we have (KNN, SVM best, DT, RF).
    pass
# Re-plot clean combined ROC.
plt.figure(figsize=(7, 6))
models_roc = [
    ("KNN", y_prob_knn),
    ("SVM (best)", y_prob_svm),
    ("Decision Tree", y_prob_dt),
    ("Random Forest", y_prob_rf),
]
colors = ["steelblue", "darkviolet", "forestgreen", "purple"]
for (name, prob), color in zip(models_roc, colors):
    fpr, tpr, _ = roc_curve(y_test, prob)
    auc_val = roc_auc_score(y_test, prob)
    plt.plot(fpr, tpr, label=f"{name} (AUC = {auc_val:.3f})", color=color)
plt.plot([0, 1], [0, 1], "k--", label="Random (AUC = 0.5)")
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves — KNN vs SVM vs DT vs RF")
plt.legend(loc="lower right")
plt.grid(True, alpha=0.3)
plt.tight_layout()
save_fig("practical4_combined_roc.png")
plt.show()

print("""
Interpretation:
  - KNN is a lazy learner: no training, but expensive at inference and
    sensitive to feature scaling (hence StandardScaler).
  - SVM finds a maximum-margin hyperplane; kernel trick handles non-linear
    boundaries; GridSearchCV finds optimal C & gamma.
  - Decision Tree is interpretable (plot_tree) but prone to overfitting;
    max_depth controls it.
  - Random Forest reduces variance via bagging + random feature selection;
    usually the most accurate of the four.
""")

print("\n" + "=" * 70)
print("Practical 4 complete.")
print("=" * 70)
