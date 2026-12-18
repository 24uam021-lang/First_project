# %% [markdown]
# # Airline Passenger Satisfaction — End-to-End ML Pipeline
# Organized in Jupyter-notebook-style cells (`# %%`) covering Steps 1 through 11.

# %%
# ==============================================================================
# Step 1: Import Libraries & Set Reproducibility Seed
# ==============================================================================
import os
from pathlib import Path
import glob
import joblib

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Use non-interactive backend so plots save cleanly to PNG
import matplotlib.pyplot as plt
import seaborn as sns

import json
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    roc_curve,
)

# Fix random seed so splits, initializations, and model results are reproducible
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# Resolve project root directory (parent of notebooks/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def detect_dataset_csv(project_root: Path) -> Path:
    """Locate the dataset CSV in data/ first, then fall back to project root."""
    default_path = project_root / "data" / "airline_passenger_satisfaction.csv"
    if default_path.exists():
        return default_path

    candidates = sorted(
        list((project_root / "data").glob("*.csv"))
        + list(project_root.glob("*.csv"))
    )
    if not candidates:
        raise FileNotFoundError(
            f"No CSV file found in {project_root / 'data'} or {project_root}"
        )
    return candidates[0]


# ==============================================================================
# Step 2: Load Dataset
# ==============================================================================
def load_dataset(csv_path: Path) -> pd.DataFrame:
    """Load the CSV dataset and print its shape, dtypes, and first 5 rows."""
    df = pd.read_csv(csv_path)
    print("\n--- Step 2: Load Dataset ---")
    print(f"Loaded file: {csv_path}")
    print(f"Dataset shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
    print("\nColumn dtypes:")
    print(df.dtypes)
    print("\nFirst 5 rows (head):")
    with pd.option_context("display.max_columns", None, "display.width", 1000):
        print(df.head())
    return df


# ==============================================================================
# Step 3: Initial Data Exploration
# ==============================================================================
def explore_data(df: pd.DataFrame) -> None:
    """Print schema info, summary statistics, target balance, and categorical values."""
    print("\n--- Step 3: Initial Data Exploration ---")
    print("\nDataFrame .info():")
    df.info()

    print("\nSummary statistics (.describe()):")
    with pd.option_context("display.max_columns", None, "display.width", 1000):
        print(df.describe().round(2))

    print("\nTarget column ('Satisfaction') value counts:")
    counts = df["Satisfaction"].value_counts()
    pcts = df["Satisfaction"].value_counts(normalize=True) * 100
    balance_df = pd.DataFrame({"Count": counts, "Percentage (%)": pcts.round(2)})
    print(balance_df)

    print("\nMissing values per column:")
    missing = df.isnull().sum()
    print(missing[missing > 0] if (missing > 0).any() else "No missing values.")

    print(f"\nDuplicate rows (exact): {df.duplicated().sum()}")
    print(f"Duplicate rows (excluding ID): {df.drop(columns=['ID']).duplicated().sum()}")

    print("\nUnique values of every categorical column:")
    cat_cols = df.select_dtypes(include="object").columns.tolist()
    for col in cat_cols:
        vc = df[col].value_counts().to_dict()
        print(f"  - {col} ({df[col].nunique()} unique): {vc}")

    print("\nZero counts ('Not Applicable') in the 14 service-rating columns:")
    rating_cols = get_service_rating_columns(df)
    for col in rating_cols:
        zero_cnt = int((df[col] == 0).sum())
        if zero_cnt > 0:
            print(f"  - {col}: {zero_cnt:,} zeros ({zero_cnt / len(df) * 100:.2f}%)")


def get_service_rating_columns(df: pd.DataFrame) -> list[str]:
    """Return the 14 passenger survey rating columns (scale 0-5)."""
    return [
        "Departure and Arrival Time Convenience",
        "Ease of Online Booking",
        "Check-in Service",
        "Online Boarding",
        "Gate Location",
        "On-board Service",
        "Seat Comfort",
        "Leg Room Service",
        "Cleanliness",
        "Food and Drink",
        "In-flight Service",
        "In-flight Wifi Service",
        "In-flight Entertainment",
        "Baggage Handling",
    ]


# ==============================================================================
# Step 4: Data Cleaning
# ==============================================================================
def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the dataset:
      1. Drop 'ID' (pure row identifier with no predictive signal).
      2. Drop exact duplicate rows (checked after removing ID).
      3. Impute missing 'Arrival Delay' values with the median (0.0).
         Justification: Arrival Delay is strongly right-skewed (skew ~6.67,
         mean ~15.1 min vs median 0.0 min, max 1,584 min), so the median is
         robust against extreme delay outliers and matches the mode of on-time flights.
      4. Preserve zeros in the 0-5 service-rating columns as-is.
         Justification: In this survey, 0 denotes 'Not Applicable' rather than
         corrupted data (for example, In-flight Wifi Service == 0 occurs in 3.02%
         of rows and corresponds to a 99.7% satisfaction rate). Replacing 0 with
         a mean/median would erase this genuine signal; we preserve 0 and add
         explicit 'not_applicable' indicator flags during feature engineering so
         both linear and tree-based models handle 0 cleanly.
    """
    print("\n--- Step 4: Data Cleaning ---")
    cleaned = df.copy()

    # 1. Drop identifier column
    if "ID" in cleaned.columns:
        cleaned = cleaned.drop(columns=["ID"])
        print("Dropped pure identifier column: 'ID'")

    # 2. Drop duplicate rows if any exist
    before_dups = len(cleaned)
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    dropped_dups = before_dups - len(cleaned)
    print(f"Duplicates removed: {dropped_dups}")

    # 3. Median imputation for Arrival Delay
    missing_arrival = int(cleaned["Arrival Delay"].isnull().sum())
    arrival_median = float(cleaned["Arrival Delay"].median())
    cleaned["Arrival Delay"] = cleaned["Arrival Delay"].fillna(arrival_median)
    print(
        f"Imputed {missing_arrival} missing 'Arrival Delay' values with median = {arrival_median:.1f}"
    )

    # 4. Verify zero remaining missing values
    remaining_nulls = int(cleaned.isnull().sum().sum())
    print(f"Remaining missing values across dataset: {remaining_nulls}")
    print(f"Cleaned dataset shape: {cleaned.shape[0]:,} rows x {cleaned.shape[1]} columns")
    return cleaned


# ==============================================================================
# Step 5: Exploratory Data Analysis (EDA)
# ==============================================================================
def run_eda(df: pd.DataFrame, charts_dir: Path) -> None:
    """Generate all required EDA visualizations and save them as PNGs in eda_charts/."""
    print("\n--- Step 5: Exploratory Data Analysis (EDA) ---")
    charts_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="Set2")

    eda_df = df.copy()
    eda_df["Satisfaction_Binary"] = (eda_df["Satisfaction"] == "Satisfied").astype(int)

    # 1. Count plot of target variable
    fig, ax = plt.subplots(figsize=(7, 5))
    order = ["Neutral or Dissatisfied", "Satisfied"]
    palette = {"Neutral or Dissatisfied": "#e07a5f", "Satisfied": "#2a9d8f"}
    sns.countplot(data=eda_df, x="Satisfaction", order=order, hue="Satisfaction", palette=palette, legend=False, ax=ax)
    total = len(eda_df)
    for p in ax.patches:
        count = int(p.get_height())
        ax.annotate(
            f"{count:,}\n({count / total * 100:.1f}%)",
            (p.get_x() + p.get_width() / 2.0, count),
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    ax.set_title("Passenger Satisfaction Distribution", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Satisfaction Status")
    ax.set_ylabel("Number of Passengers")
    ax.set_ylim(0, eda_df["Satisfaction"].value_counts().max() * 1.15)
    plt.tight_layout()
    p1 = charts_dir / "01_target_distribution.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)

    # 2. Satisfaction rate by Class, Type of Travel, Customer Type, and Gender
    cat_features = ["Class", "Type of Travel", "Customer Type", "Gender"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    for ax, col in zip(axes.flat, cat_features):
        rates = (
            eda_df.groupby(col)["Satisfaction_Binary"]
            .agg(["mean", "count"])
            .reset_index()
            .sort_values("mean", ascending=False)
        )
        rates["pct"] = rates["mean"] * 100
        sns.barplot(data=rates, x=col, y="pct", hue=col, palette="viridis", legend=False, ax=ax)
        for p, (_, row) in zip(ax.patches, rates.iterrows()):
            ax.annotate(
                f"{row['pct']:.1f}%\n(n={int(row['count']):,})",
                (p.get_x() + p.get_width() / 2.0, p.get_height()),
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )
        ax.set_title(f"Satisfaction Rate by {col}", fontsize=12, fontweight="bold")
        ax.set_ylabel("Satisfied (%)")
        ax.set_ylim(0, 105)
    plt.suptitle("Passenger Satisfaction Rate Across Categorical Segments", fontsize=15, fontweight="bold", y=1.01)
    plt.tight_layout()
    p2 = charts_dir / "02_satisfaction_by_categoricals.png"
    fig.savefig(p2, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 3. Distribution plots for Age and Flight Distance vs Satisfaction
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.histplot(
        data=eda_df, x="Age", hue="Satisfaction", bins=35, kde=True,
        palette=palette, element="step", stat="density", common_norm=False, ax=axes[0]
    )
    axes[0].set_title("Age Distribution by Satisfaction", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Age (Years)")

    sns.histplot(
        data=eda_df, x="Flight Distance", hue="Satisfaction", bins=40, kde=True,
        palette=palette, element="step", stat="density", common_norm=False, ax=axes[1]
    )
    axes[1].set_title("Flight Distance Distribution by Satisfaction", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Flight Distance (Miles)")
    plt.tight_layout()
    p3 = charts_dir / "03_age_distance_distributions.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)

    # 4. Correlation heatmap of all numeric features (including binary target)
    numeric_cols = eda_df.select_dtypes(include=[np.number]).columns.tolist()
    corr = eda_df[numeric_cols].corr()
    fig, ax = plt.subplots(figsize=(16, 13))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        linewidths=0.4,
        annot_kws={"size": 8},
        ax=ax,
    )
    ax.set_title("Correlation Heatmap of Numeric Features & Satisfaction", fontsize=15, fontweight="bold", pad=12)
    plt.tight_layout()
    p4 = charts_dir / "04_correlation_heatmap.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)

    # 5. Bar plots showing average satisfaction vs each of the 0-5 service-rating columns
    rating_cols = get_service_rating_columns(eda_df)
    fig, axes = plt.subplots(4, 4, figsize=(18, 16))
    for idx, col in enumerate(rating_cols):
        ax = axes.flat[idx]
        grouped = eda_df.groupby(col)["Satisfaction_Binary"].mean().reset_index()
        grouped["pct"] = grouped["Satisfaction_Binary"] * 100
        sns.barplot(data=grouped, x=col, y="pct", hue=col, palette="crest", legend=False, ax=ax)
        ax.set_title(col, fontsize=10, fontweight="bold")
        ax.set_xlabel("Rating (0 = N/A, 1–5)")
        ax.set_ylabel("Satisfied (%)")
        ax.set_ylim(0, 110)
    # Hide unused subplots in 4x4 grid (14 ratings -> 2 empty cells)
    for idx in range(len(rating_cols), len(axes.flat)):
        axes.flat[idx].axis("off")
    plt.suptitle("Average Satisfaction Rate (%) by Service Rating (0–5)", fontsize=16, fontweight="bold", y=1.005)
    plt.tight_layout()
    p5 = charts_dir / "05_satisfaction_by_service_ratings.png"
    fig.savefig(p5, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print("Saved EDA charts:")
    for p in [p1, p2, p3, p4, p5]:
        print(f"  - {p}")


# ==============================================================================
# Step 6: Feature Engineering & Encoding
# ==============================================================================
CATEGORICAL_COLS = ["Gender", "Customer Type", "Type of Travel", "Class"]
NA_RATING_INDICATOR_COLS = [
    "In-flight Wifi Service",
    "Online Boarding",
    "Ease of Online Booking",
    "Departure and Arrival Time Convenience",
    "Leg Room Service",
    "Food and Drink",
]
TARGET_MAPPING = {"Neutral or Dissatisfied": 0, "Satisfied": 1}


def build_feature_matrix(
    df: pd.DataFrame,
    ohe: OneHotEncoder,
    expected_columns: list[str] | None = None,
) -> pd.DataFrame:
    """
    Transform cleaned feature DataFrame into the exact model input matrix.
    Shared by both training and FastAPI inference so preprocessing never drifts.
    """
    work = df.copy()

    # Add explicit binary flags for 0 ('Not Applicable') in rating columns
    # where 0 appears meaningfully, separating N/A from the 1-5 ordinal scale.
    for col in NA_RATING_INDICATOR_COLS:
        flag_name = f"{col} (Not Applicable)"
        work[flag_name] = (work[col] == 0).astype(int)

    # One-hot encode categorical columns using the fitted encoder
    encoded_arr = ohe.transform(work[CATEGORICAL_COLS])
    encoded_cols = ohe.get_feature_names_out(CATEGORICAL_COLS).tolist()
    encoded_df = pd.DataFrame(encoded_arr, columns=encoded_cols, index=work.index)

    numeric_df = work.drop(columns=CATEGORICAL_COLS)
    X = pd.concat([numeric_df, encoded_df], axis=1)

    if expected_columns is not None:
        X = X.reindex(columns=expected_columns, fill_value=0)
    return X


def encode_features_and_target(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series, dict]:
    """
    Encode target ('Satisfied'=1, 'Neutral or Dissatisfied'=0) and categorical
    features via OneHotEncoder(drop='if_binary').
    Justification: Gender, Customer Type, Type of Travel, and Class are nominal
    or non-uniformly spaced categories; one-hot encoding prevents linear models
    like Logistic Regression from assuming arbitrary ordinal distances while
    avoiding collinearity on binary features via drop='if_binary'.
    """
    print("\n--- Step 6: Feature Engineering & Encoding ---")
    y = df["Satisfaction"].map(TARGET_MAPPING).astype(int)

    # Fit LabelEncoder on target as well for reference/inverse mapping
    target_le = LabelEncoder()
    target_le.fit(["Neutral or Dissatisfied", "Satisfied"])

    X_raw = df.drop(columns=["Satisfaction"])

    ohe = OneHotEncoder(
        drop="if_binary",
        sparse_output=False,
        handle_unknown="ignore",
    )
    ohe.fit(X_raw[CATEGORICAL_COLS])

    X = build_feature_matrix(X_raw, ohe)
    feature_columns = X.columns.tolist()

    encoders_bundle = {
        "ohe": ohe,
        "categorical_cols": CATEGORICAL_COLS,
        "na_indicator_cols": NA_RATING_INDICATOR_COLS,
        "target_mapping": TARGET_MAPPING,
        "target_label_encoder": target_le,
        "arrival_delay_median": float(df["Arrival Delay"].median()),
    }

    print(f"Encoded feature matrix shape: {X.shape}")
    print(f"Total model features: {len(feature_columns)}")
    print(f"One-hot encoded columns: {ohe.get_feature_names_out(CATEGORICAL_COLS).tolist()}")
    print(f"Added N/A indicator flags: {[f'{c} (Not Applicable)' for c in NA_RATING_INDICATOR_COLS]}")
    return X, y, encoders_bundle


# ==============================================================================
# Step 7: Train-Test Split (80/20 Stratified)
# ==============================================================================
def split_data(
    X: pd.DataFrame, y: pd.Series
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Perform an 80/20 stratified train-test split preserving target proportions."""
    print("\n--- Step 7: Train-Test Split (80/20 Stratified) ---")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )
    print(f"X_train: {X_train.shape}, y_train satisfied rate: {y_train.mean() * 100:.2f}%")
    print(f"X_test:  {X_test.shape}, y_test satisfied rate:  {y_test.mean() * 100:.2f}%")
    return X_train, X_test, y_train, y_test


# ==============================================================================
# Step 8: Feature Scaling (StandardScaler fitted ONLY on training data)
# ==============================================================================
def scale_features(
    X_train: pd.DataFrame, X_test: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray, StandardScaler]:
    """Fit StandardScaler strictly on X_train to prevent data leakage."""
    print("\n--- Step 8: Feature Scaling ---")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    print("StandardScaler fitted on X_train and applied to X_train & X_test.")
    return X_train_scaled, X_test_scaled, scaler


# ==============================================================================
# Step 9: Model Building (with Anti-Overfitting Tuning)
# ==============================================================================
def train_models(
    X_train_scaled: np.ndarray, y_train: pd.Series
) -> dict[str, object]:
    """
    Train all four classifiers on the scaled training set with regularized
    hyperparameters (including small CV grid search for Decision Tree) to
    prevent both overfitting and underfitting.
    """
    print("\n--- Step 9: Model Building ---")
    models = {}

    # 1. Logistic Regression (L2-regularized linear baseline)
    print("Training Logistic Regression...")
    lr = LogisticRegression(C=1.0, max_iter=1000, random_state=RANDOM_STATE)
    lr.fit(X_train_scaled, y_train)
    models["Logistic Regression"] = lr

    # 2. Decision Tree Classifier (small GridSearchCV to cap depth & prevent memorization)
    print("Tuning & training Decision Tree Classifier (3-fold CV)...")
    dt_grid = GridSearchCV(
        DecisionTreeClassifier(random_state=RANDOM_STATE),
        param_grid={
            "max_depth": [8, 11, 14],
            "min_samples_leaf": [15, 30],
        },
        cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE),
        scoring="accuracy",
        n_jobs=-1,
    )
    dt_grid.fit(X_train_scaled, y_train)
    print(f"  Best Decision Tree params: {dt_grid.best_params_} (CV acc: {dt_grid.best_score_:.4f})")
    models["Decision Tree"] = dt_grid.best_estimator_

    # 3. Random Forest Classifier (depth & leaf constraints prevent 100% train memorization)
    print("Training Random Forest Classifier...")
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=16,
        min_samples_leaf=5,
        max_features="sqrt",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    rf.fit(X_train_scaled, y_train)
    models["Random Forest"] = rf

    # 4. XGBoost Classifier (regularized gradient-boosted trees)
    print("Training XGBoost Classifier...")
    xgb = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.08,
        subsample=0.85,
        colsample_bytree=0.85,
        min_child_weight=5,
        reg_lambda=2.0,
        eval_metric="logloss",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    xgb.fit(X_train_scaled, y_train)
    models["XGBoost"] = xgb

    print("All 4 models trained successfully.")
    return models


# ==============================================================================
# Step 10: Model Evaluation & Comparison
# ==============================================================================
def evaluate_models(
    models: dict[str, object],
    X_train_scaled: np.ndarray,
    y_train: pd.Series,
    X_test_scaled: np.ndarray,
    y_test: pd.Series,
    charts_dir: Path,
) -> tuple[pd.DataFrame, str]:
    """
    Evaluate all models on train and test sets, check for overfitting/underfitting,
    plot comparison charts, and declare the winning model by test accuracy.
    """
    print("\n--- Step 10: Model Evaluation & Comparison ---")
    records = []
    roc_data = {}
    cms = {}

    for name, model in models.items():
        y_train_pred = model.predict(X_train_scaled)
        y_test_pred = model.predict(X_test_scaled)
        y_test_prob = model.predict_proba(X_test_scaled)[:, 1]

        train_acc = accuracy_score(y_train, y_train_pred)
        test_acc = accuracy_score(y_test, y_test_pred)
        prec = precision_score(y_test, y_test_pred)
        rec = recall_score(y_test, y_test_pred)
        f1 = f1_score(y_test, y_test_pred)
        auc = roc_auc_score(y_test, y_test_prob)
        cm = confusion_matrix(y_test, y_test_pred)

        records.append(
            {
                "Model": name,
                "Train Accuracy": round(train_acc, 4),
                "Test Accuracy": round(test_acc, 4),
                "Overfit Gap": round(train_acc - test_acc, 4),
                "Precision": round(prec, 4),
                "Recall": round(rec, 4),
                "F1 Score": round(f1, 4),
                "ROC-AUC": round(auc, 4),
            }
        )
        cms[name] = cm
        fpr, tpr, _ = roc_curve(y_test, y_test_prob)
        roc_data[name] = (fpr, tpr, auc)

        print(f"\n=== {name} ===")
        print(f"Train Acc: {train_acc:.4f} | Test Acc: {test_acc:.4f} | Gap: {train_acc - test_acc:+.4f}")
        print("Confusion Matrix:")
        print(cm)
        print("Classification Report:")
        print(classification_report(y_test, y_test_pred, target_names=["Neutral/Dissatisfied", "Satisfied"]))

    comparison_df = pd.DataFrame(records).sort_values("Test Accuracy", ascending=False).reset_index(drop=True)
    print("\n--- Model Comparison Summary ---")
    with pd.option_context("display.max_columns", None, "display.width", 1000):
        print(comparison_df.to_string(index=False))

    winner_name = str(comparison_df.iloc[0]["Model"])
    winner_acc = float(comparison_df.iloc[0]["Test Accuracy"])
    print(f"\nWINNER: {winner_name} with the HIGHEST Test Accuracy = {winner_acc:.4f} ({winner_acc * 100:.2f}%)")

    # Grouped bar chart of Test Accuracy, F1 Score, and ROC-AUC
    melted = comparison_df.melt(
        id_vars="Model",
        value_vars=["Test Accuracy", "F1 Score", "ROC-AUC"],
        var_name="Metric",
        value_name="Score",
    )
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(data=melted, x="Model", y="Score", hue="Metric", palette="Set2", ax=ax)
    for p in ax.patches:
        h = p.get_height()
        if h > 0:
            ax.annotate(
                f"{h:.3f}",
                (p.get_x() + p.get_width() / 2.0, h),
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
            )
    ax.set_title("Model Performance Comparison (Test Set)", fontsize=14, fontweight="bold", pad=12)
    ax.set_ylabel("Score")
    ax.set_ylim(0.75, 1.03)
    ax.legend(title="Metric", loc="lower right")
    plt.tight_layout()
    p_comp = charts_dir / "06_model_comparison.png"
    fig.savefig(p_comp, dpi=150)
    plt.close(fig)

    # ROC curves + Confusion Matrices
    fig = plt.figure(figsize=(15, 10))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.3, 1, 1])
    ax_roc = fig.add_subplot(gs[:, 0])
    for name, (fpr, tpr, auc) in roc_data.items():
        ax_roc.plot(fpr, tpr, linewidth=2, label=f"{name} (AUC = {auc:.4f})")
    ax_roc.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax_roc.set_title("ROC Curves Comparison", fontsize=13, fontweight="bold")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.legend(loc="lower right")

    cm_positions = [(0, 1), (0, 2), (1, 1), (1, 2)]
    for (r, c), name in zip(cm_positions, comparison_df["Model"]):
        ax_cm = fig.add_subplot(gs[r, c])
        sns.heatmap(
            cms[name],
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=["Neutral/Dissat.", "Satisfied"],
            yticklabels=["Neutral/Dissat.", "Satisfied"],
            ax=ax_cm,
        )
        ax_cm.set_title(f"{name}\nConfusion Matrix", fontsize=11, fontweight="bold")
        ax_cm.set_xlabel("Predicted")
        ax_cm.set_ylabel("Actual")

    plt.tight_layout()
    p_roc = charts_dir / "07_roc_and_confusion_matrices.png"
    fig.savefig(p_roc, dpi=150)
    plt.close(fig)

    print(f"Saved evaluation charts:\n  - {p_comp}\n  - {p_roc}")
    return comparison_df, winner_name


# ==============================================================================
# Step 11: Feature Importance & Artifact Persistence
# ==============================================================================
def extract_feature_importance_and_save(
    models: dict[str, object],
    winner_name: str,
    feature_columns: list[str],
    scaler: StandardScaler,
    encoders_bundle: dict,
    comparison_df: pd.DataFrame,
    charts_dir: Path,
    models_dir: Path,
) -> None:
    """
    Extract & plot top features for the winning model and Random Forest,
    summarize key satisfaction drivers, and persist all inference artifacts.
    """
    print("\n--- Step 11: Feature Importance & Persistence ---")
    models_dir.mkdir(parents=True, exist_ok=True)
    winner_model = models[winner_name]
    rf_model = models["Random Forest"]

    def get_importances(model) -> pd.Series:
        if hasattr(model, "feature_importances_"):
            vals = model.feature_importances_
        else:
            vals = np.abs(model.coef_[0])
        return pd.Series(vals, index=feature_columns).sort_values(ascending=False)

    winner_imp = get_importances(winner_model)
    rf_imp = get_importances(rf_model)

    print(f"\nTop 10 Features — {winner_name} (Winner):")
    print(winner_imp.head(10).round(4))
    print("\nTop 10 Features — Random Forest (Comparison):")
    print(rf_imp.head(10).round(4))

    # Plot side-by-side Top 15 features
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    top_w = winner_imp.head(15).sort_values(ascending=True)
    top_w.plot(kind="barh", color="#2a9d8f", ax=axes[0])
    axes[0].set_title(f"Top 15 Features — {winner_name} (Winner)", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Importance Score")

    top_rf = rf_imp.head(15).sort_values(ascending=True)
    top_rf.plot(kind="barh", color="#264653", ax=axes[1])
    axes[1].set_title("Top 15 Features — Random Forest (Comparison)", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("Importance Score")

    plt.tight_layout()
    p_fi = charts_dir / "08_feature_importance.png"
    fig.savefig(p_fi, dpi=150)
    plt.close(fig)
    print(f"Saved feature importance chart: {p_fi}")

    # Persist artifacts with joblib
    joblib.dump(winner_model, models_dir / "best_model.joblib")
    joblib.dump(scaler, models_dir / "scaler.joblib")
    joblib.dump(encoders_bundle, models_dir / "encoders.joblib")
    joblib.dump(feature_columns, models_dir / "feature_columns.joblib")

    metadata = {
        "best_model_name": winner_name,
        "random_state": RANDOM_STATE,
        "feature_count": len(feature_columns),
        "feature_columns": feature_columns,
        "top_10_features_winner": {
            k: round(float(v), 5) for k, v in winner_imp.head(10).items()
        },
        "top_10_features_random_forest": {
            k: round(float(v), 5) for k, v in rf_imp.head(10).items()
        },
        "model_comparison": comparison_df.to_dict(orient="records"),
    }
    with open(models_dir / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("\nSaved model artifacts to models/:")
    for fname in [
        "best_model.joblib",
        "scaler.joblib",
        "encoders.joblib",
        "feature_columns.joblib",
        "model_metadata.json",
    ]:
        print(f"  - {models_dir / fname}")


if __name__ == "__main__":
    print("Step 1 succeeded: All libraries imported.")
    print(f"RANDOM_STATE = {RANDOM_STATE}")
    print(
        f"Versions -> pandas: {pd.__version__}, numpy: {np.__version__}, "
        f"seaborn: {sns.__version__}, joblib: {joblib.__version__}"
    )
    detected_csv = detect_dataset_csv(PROJECT_ROOT)
    print(f"Detected dataset CSV: {detected_csv}")

    df_raw = load_dataset(detected_csv)
    explore_data(df_raw)
    df_clean = clean_data(df_raw)
    run_eda(df_clean, PROJECT_ROOT / "eda_charts")

    X, y, encoders_bundle = encode_features_and_target(df_clean)
    X_train, X_test, y_train, y_test = split_data(X, y)
    X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)
    models = train_models(X_train_scaled, y_train)
    comparison_df, winner_name = evaluate_models(
        models,
        X_train_scaled,
        y_train,
        X_test_scaled,
        y_test,
        PROJECT_ROOT / "eda_charts",
    )
    extract_feature_importance_and_save(
        models,
        winner_name,
        X.columns.tolist(),
        scaler,
        encoders_bundle,
        comparison_df,
        PROJECT_ROOT / "eda_charts",
        PROJECT_ROOT / "models",
    )
    print("\nAll ML pipeline steps (1–11) succeeded!")
