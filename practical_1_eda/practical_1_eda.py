"""
================================================================================
Practical 1 — Exploratory Data Analysis (EDA) on Telco Customer Churn
Course: CSUC301 – Machine Learning (2025-26 ODD)
Reference: 2025-26-ODD-CE362-ML-PracticalList.pdf (Practical 1)

Objective:
  Perform a comprehensive exploratory investigation of a telecom customer
  dataset to understand customer behavior patterns and identify factors
  contributing to customer churn, BEFORE building any predictive model.

Dataset:
  IBM Telco Customer Churn Dataset (dataset.csv)
  - Contains demographic information, service details, billing information,
    and churn status of telecom customers.
  - Mix of numerical and categorical attributes.

Key questions addressed (from the practical list):
  1. How many observations and attributes are available?
  2. Categorize attributes into data types.
  3. Are there missing, inconsistent, or invalid entries?
  4. Which attributes require preprocessing?
  5. Distribution of customers across demographic groups?
  6. Which segments exhibit higher attrition rates?
  7. Which services associate with retention / dissatisfaction?
  8. Do customers using multiple services behave differently?
  9. Do new vs long-term customers differ in churn tendency?
  10. Is the dataset balanced? Implications of imbalance?
  11. Top-5 business observations to reduce churn.

Tools: Python, NumPy, Pandas, Matplotlib
================================================================================
"""

# ---------------------------------------------------------------------------
# Imports
# ---------------------------------------------------------------------------
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Try seaborn for nicer plots; fall back gracefully if not installed.
try:
    import seaborn as sns
    HAS_SEABORN = True
except ImportError:
    HAS_SEABORN = False
    print("[Note] seaborn not installed; using matplotlib only for plots.")

# ---------------------------------------------------------------------------
# Configuration: set to True to save figures instead of (or in addition to) showing
# ---------------------------------------------------------------------------
SAVE_FIGURES = True
FIGURE_DIR = "."  # change to a subfolder if desired


def save_fig(name):
    """Save the current figure to disk if SAVE_FIGURES is True."""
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
print("STEP 1: Load the dataset")
print("=" * 70)

# Attempt to load from a few possible locations so the script is robust.
candidate_paths = [
    "dataset.csv",                                    # repo root
    "../dataset.csv",                                 # one level up
    "/home/Ssnape69/Desktop/CH/ML/practical/dataset.csv",  # original practicals folder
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
    except Exception as exc:  # pragma: no cover - defensive
        print(f"[Warning] could not read {path}: {exc}")

if df is None:
    raise FileNotFoundError(
        "dataset.csv not found. Place the Telco Customer Churn CSV in the repo "
        "root or update `candidate_paths` in this script."
    )

# Make a working copy so we never mutate the original loaded frame.
df_raw = df.copy()
df = df_raw.copy()

# ---------------------------------------------------------------------------
# Q1 & Q2 — Shape and data types
# ---------------------------------------------------------------------------
print("\n" + "-" * 70)
print("Q1: How many observations and attributes are available?")
print("-" * 70)
n_rows, n_cols = df.shape
print(f"Number of observations (rows): {n_rows}")
print(f"Number of attributes (columns): {n_cols}")
print(f"Total cells: {n_rows * n_cols}")

print("\n" + "-" * 70)
print("Q2: Categorize attributes into data types.")
print("-" * 70)
print(df.dtypes)
numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
categorical_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()
print(f"\nNumerical attributes ({len(numerical_cols)}): {numerical_cols}")
print(f"Categorical attributes ({len(categorical_cols)}): {categorical_cols}")

# ---------------------------------------------------------------------------
# Q3 — Missing / inconsistent / invalid entries
# ---------------------------------------------------------------------------
print("\n" + "-" * 70)
print("Q3: Missing, inconsistent, or invalid entries.")
print("-" * 70)
print("Missing values per column:")
print(df.isnull().sum())
total_missing = int(df.isnull().sum().sum())
print(f"Total missing values in dataset: {total_missing}")

# Check for duplicated rows
n_duplicates = int(df.duplicated().sum())
print(f"Number of duplicate rows: {n_duplicates}")

# 'customerID' should uniquely identify customers; verify uniqueness.
if "customerID" in df.columns:
    n_unique_ids = df["customerID"].nunique()
    print(f"\nUnique customerID values: {n_unique_ids} out of {n_rows} rows")
    if n_unique_ids == n_rows:
        print("=> customerID is unique: suitable as a primary key / row identifier.")
    else:
        print("=> customerID is NOT unique: investigate duplicates.")

# ---------------------------------------------------------------------------
# Q4 — Attributes requiring preprocessing
# ---------------------------------------------------------------------------
print("\n" + "-" * 70)
print("Q4: Attributes requiring preprocessing before analysis.")
print("-" * 70)
print("Categorical columns that may need encoding before modeling:")
print(categorical_cols)
print("\n'TotalCharges' may be stored as object/string with spaces -> needs numeric conversion.")
if "TotalCharges" in df.columns:
    print(f"  TotalCharges dtype before cleanup: {df['TotalCharges'].dtype}")
    # Convert to numeric, coercing errors (e.g., blank strings) to NaN.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    print(f"  TotalCharges dtype after cleanup: {df['TotalCharges'].dtype}")
    print(f"  Missing TotalCharges after coercion: {int(df['TotalCharges'].isnull().sum())}")

# ---------------------------------------------------------------------------
# Q5 — Distribution across demographic groups
# ---------------------------------------------------------------------------
print("\n" + "-" * 70)
print("Q5: Distribution of customers across demographic groups.")
print("-" * 70)

for col in ["gender", "SeniorCitizen", "Partner", "Dependents"]:
    if col in df.columns:
        print(f"\nDistribution of {col}:")
        print(df[col].value_counts(dropna=False))

# Visualize demographic distributions (count plots).
n_plots = len([c for c in ["gender", "SeniorCitizen", "Partner", "Dependents"] if c in df.columns])
if n_plots > 0:
    plt.figure(figsize=(4 * n_plots, 4))
    i = 1
    for col in ["gender", "SeniorCitizen", "Partner", "Dependents"]:
        if col not in df.columns:
            continue
        plt.subplot(1, n_plots, i)
        if HAS_SEABORN:
            sns.countplot(x=col, data=df, order=df[col].value_counts().index)
        else:
            df[col].value_counts().plot(kind="bar")
        plt.title(f"{col} distribution")
        plt.xlabel(col)
        plt.ylabel("Count")
        plt.xticks(rotation=0)
        i += 1
    plt.tight_layout()
    save_fig("practical1_demographics.png")
    plt.show()

# ---------------------------------------------------------------------------
# Q6 — Churn rate by demographic group
# ---------------------------------------------------------------------------
print("\n" + "-" * 70)
print("Q6: Customer groups with relatively higher attrition rates.")
print("-" * 70)
target_col = "Churn" if "Churn" in df.columns else None
if target_col:
    # Map churn to binary for rate computation.
    churn_map = {"Yes": 1, "No": 0}
    df["Churn_binary"] = df[target_col].map(churn_map)

    for col in ["gender", "SeniorCitizen", "Partner", "Dependents", "Contract"]:
        if col in df.columns:
            rates = df.groupby(col)["Churn_binary"].mean().sort_values(ascending=False)
            print(f"\nChurn rate by {col}:")
            print(rates)

    # Visualize churn rate by contract type (strong business driver).
    if "Contract" in df.columns:
        plt.figure(figsize=(6, 4))
        contract_churn = df.groupby("Contract")["Churn_binary"].mean().sort_values(ascending=False)
        if HAS_SEABORN:
            sns.barplot(x=contract_churn.index, y=contract_churn.values,
                        hue=contract_churn.index, palette="viridis", legend=False)
        else:
            plt.bar(contract_churn.index, contract_churn.values, color="steelblue")
        plt.title("Churn Rate by Contract Type")
        plt.xlabel("Contract")
        plt.ylabel("Churn Rate")
        plt.ylim(0, 1)
        for i, v in enumerate(contract_churn.values):
            plt.text(i, v + 0.02, f"{v:.2%}", ha="center")
        plt.tight_layout()
        save_fig("practical1_churn_by_contract.png")
        plt.show()

# ---------------------------------------------------------------------------
# Q7 — Services associated with retention / dissatisfaction
# ---------------------------------------------------------------------------
print("\n" + "-" * 70)
print("Q7: Services associated with retention / dissatisfaction.")
print("-" * 70)
service_cols = [
    "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies",
]
if target_col:
    for col in service_cols:
        if col in df.columns:
            # Churn rate within each service category.
            rates = df.groupby(col)["Churn_binary"].mean().sort_values(ascending=False)
            print(f"\nChurn rate by {col}:")
            print(rates)

    # Visualize churn rate by key services side by side.
    key_services = [c for c in ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
                                "TechSupport", "StreamingTV", "StreamingMovies"] if c in df.columns]
    if key_services:
        n = len(key_services)
        plt.figure(figsize=(4 * n, 4))
        for i, col in enumerate(key_services, start=1):
            rates = df.groupby(col)["Churn_binary"].mean().sort_values(ascending=False)
            plt.subplot(1, n, i)
            if HAS_SEABORN:
                sns.barplot(x=rates.index.astype(str), y=rates.values,
            hue=rates.index.astype(str), palette="rocket", legend=False)
            else:
                plt.bar(rates.index.astype(str), rates.values, color="tomato")
            plt.title(f"Churn by {col}")
            plt.xlabel(col)
            plt.ylabel("Churn Rate")
            plt.ylim(0, 1)
            plt.xticks(rotation=0)
        plt.tight_layout()
        save_fig("practical1_churn_by_services.png")
        plt.show()

# ---------------------------------------------------------------------------
# Q8 — Multiple services vs fewer services
# ---------------------------------------------------------------------------
print("\n" + "-" * 70)
print("Q8: Customers using multiple services vs fewer services.")
print("-" * 70)
if target_col:
    # Count how many "Yes" services each customer subscribes to (among the service cols).
    available_service_cols = [c for c in service_cols if c in df.columns]
    if available_service_cols:
        service_flags = df[available_service_cols].apply(lambda col: col.map({"Yes": 1, "No": 0, "No internet service": 0, "No phone service": 0}))
        df["num_services"] = service_flags.sum(axis=1)
        # Bin the number of services into groups.
        df["services_group"] = pd.cut(
            df["num_services"],
            bins=[-1, 0, 3, 6, 9],
            labels=["0 services", "1-3 services", "4-6 services", "7+ services"],
        )
        rates = df.groupby("services_group", observed=True)["Churn_binary"].mean()
        print("Churn rate by number of services subscribed:")
        print(rates)

        plt.figure(figsize=(6, 4))
        if HAS_SEABORN:
            sns.barplot(x=rates.index.astype(str), y=rates.values,
            hue=rates.index.astype(str), palette="coolwarm", legend=False)
        else:
            plt.bar(rates.index.astype(str), rates.values, color="seagreen")
        plt.title("Churn Rate vs Number of Subscribed Services")
        plt.xlabel("Services Group")
        plt.ylabel("Churn Rate")
        plt.ylim(0, 1)
        plt.tight_layout()
        save_fig("practical1_services_vs_churn.png")
        plt.show()

# ---------------------------------------------------------------------------
# Q9 — New vs long-term customers (tenure)
# ---------------------------------------------------------------------------
print("\n" + "-" * 70)
print("Q9: Newly acquired vs long-term customers — churn tendency.")
print("-" * 70)
if target_col and "tenure" in df.columns:
    # Bin tenure into new (<=12 months), mid (13-36), long-term (>36).
    df["tenure_group"] = pd.cut(
        df["tenure"],
        bins=[-1, 12, 36, df["tenure"].max()],
        labels=["New (<=12 mo)", "Mid (13-36 mo)", "Long-term (>36 mo)"],
    )
    rates = df.groupby("tenure_group", observed=True)["Churn_binary"].mean()
    print("Churn rate by tenure group:")
    print(rates)

    plt.figure(figsize=(6, 4))
    if HAS_SEABORN:
        sns.barplot(x=rates.index.astype(str), y=rates.values,
            hue=rates.index.astype(str), palette="mako", legend=False)
    else:
        plt.bar(rates.index.astype(str), rates.values, color="royalblue")
    plt.title("Churn Rate by Customer Tenure Group")
    plt.xlabel("Tenure Group")
    plt.ylabel("Churn Rate")
    plt.ylim(0, 1)
    plt.tight_layout()
    save_fig("practical1_tenure_vs_churn.png")
    plt.show()

# ---------------------------------------------------------------------------
# Q10 — Class balance (churn vs non-churn)
# ---------------------------------------------------------------------------
print("\n" + "-" * 70)
print("Q10: Is the dataset balanced? Implications of imbalance.")
print("-" * 70)
if target_col:
    counts = df[target_col].value_counts()
    print(counts)
    churn_rate = df["Churn_binary"].mean()
    print(f"\nOverall churn rate: {churn_rate:.2%}")
    if 0.3 < churn_rate < 0.7:
        print("=> Dataset is roughly balanced.")
    else:
        print("=> Dataset is imbalanced. Implication: accuracy can be misleading;"
              " use Precision, Recall, F1-score, and ROC-AUC instead.")
    plt.figure(figsize=(5, 4))
    if HAS_SEABORN:
        sns.countplot(x=target_col, data=df, order=df[target_col].value_counts().index, palette="Set2")
    else:
        df[target_col].value_counts().plot(kind="bar", color=["mediumseagreen", "indianred"])
    plt.title("Churn Class Distribution")
    plt.xlabel("Churn")
    plt.ylabel("Count")
    plt.tight_layout()
    save_fig("practical1_class_balance.png")
    plt.show()

# ---------------------------------------------------------------------------
# Q11 — Top-5 business observations
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("Q11: Top-5 business observations management should prioritize.")
print("=" * 70)
observations = []
if target_col:
    # Observation 1: overall churn rate.
    observations.append(
        f"1. Overall churn rate is {df['Churn_binary'].mean():.2%} — "
        f"{int(df['Churn_binary'].sum())} of {n_rows} customers churned."
    )
    # Observation 2: highest-churn contract type.
    if "Contract" in df.columns:
        worst_contract = df.groupby("Contract")["Churn_binary"].mean().idxmax()
        worst_rate = df.groupby("Contract")["Churn_binary"].mean().max()
        observations.append(
            f"2. Customers on '{worst_contract}' contracts show the highest churn "
            f"rate ({worst_rate:.2%}). Retention efforts should target this segment."
        )
    # Observation 3: tenure.
    if "tenure" in df.columns:
        new_rate = df[df["tenure"] <= 12]["Churn_binary"].mean()
        long_rate = df[df["tenure"] > 36]["Churn_binary"].mean()
        observations.append(
            f"3. New customers (<=12 months) churn at {new_rate:.2%} vs "
            f"long-term (>36 months) at {long_rate:.2%}. Focus on early-lifecycle retention."
        )
    # Observation 4: senior citizens.
    if "SeniorCitizen" in df.columns:
        senior_rate = df[df["SeniorCitizen"] == 1]["Churn_binary"].mean()
        non_senior_rate = df[df["SeniorCitizen"] == 0]["Churn_binary"].mean()
        observations.append(
            f"4. Senior citizens churn at {senior_rate:.2%} vs non-seniors at "
            f"{non_senior_rate:.2%}. Tailored support may help."
        )
    # Observation 5: key services.
    if "TechSupport" in df.columns:
        ts_rate = df[df["TechSupport"] == "No"]["Churn_binary"].mean()
        observations.append(
            f"5. Customers without TechSupport churn at {ts_rate:.2%}; "
            f"proactive support could reduce attrition."
        )
for obs in observations:
    print(obs)

# ---------------------------------------------------------------------------
# Supplementary: correlation heatmap (numerical vs churn)
# ---------------------------------------------------------------------------
print("\n" + "-" * 70)
print("Supplementary: correlation of numerical features with churn.")
print("-" * 70)
if target_col:
    corr_cols = numerical_cols + ["Churn_binary"]
    corr = df[corr_cols].corr(numeric_only=True)["Churn_binary"].sort_values(ascending=False)
    print(corr)
    plt.figure(figsize=(6, 4))
    if HAS_SEABORN:
        sns.barplot(x=corr.index.astype(str), y=corr.values,
            hue=corr.index.astype(str), palette="crest", legend=False)
    else:
        plt.bar(corr.index.astype(str), corr.values, color="darkslateblue")
    plt.title("Correlation of Numerical Features with Churn")
    plt.xlabel("Feature")
    plt.ylabel("Correlation with Churn")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    save_fig("practical1_correlation_with_churn.png")
    plt.show()

print("\n" + "=" * 70)
print("Practical 1 EDA complete.")
print("=" * 70)
