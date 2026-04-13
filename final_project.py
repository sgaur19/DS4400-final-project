"""
DS 4400: Machine Learning and Data Mining I — Spring 2026
Project: Interpretable Credit Risk Modeling
Author: Shreya Gaur

Full pipeline:
  1. Data loading & cleaning
  2. Exploratory Data Analysis (EDA)
  3. Preprocessing & feature engineering
  4. Model training (Logistic Regression, Decision Tree, Random Forest, XGBoost)
  5. Evaluation (metrics, ROC curves, confusion matrices, feature importance)

Dataset: Lending Club Loan Data
  https://www.kaggle.com/datasets/adarshsng/lending-club-loan-data-csv
  Download the CSV and set DATA_PATH below.
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    roc_curve, precision_recall_curve, f1_score, ConfusionMatrixDisplay
)
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    print("XGBoost not installed. Run: pip install xgboost")
    XGBOOST_AVAILABLE = False

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({"figure.dpi": 120, "font.size": 11})

# CONFIGURATION — update DATA_PATH before running
DATA_PATH = "loan.csv"          # path to the downloaded Lending Club CSV
OUTPUT_DIR = "output_figures"   # folder where all plots will be saved
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5
SAMPLE_SIZE = 200_000           # set to None to use the full dataset (slow)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# SECTION 1 — DATA LOADING & CLEANING


def load_and_clean(path: str, sample_size: int | None = None) -> pd.DataFrame:
    """Load the Lending Club CSV, filter to relevant rows/columns, and clean."""
    print("SECTION 1: Loading & Cleaning Data")

    df = pd.read_csv(path, low_memory=False)
    print(f"  Raw shape: {df.shape}")

    # Keep only the two target classes
    df = df[df["loan_status"].isin(["Fully Paid", "Charged Off"])].copy()

    # Drop leakage features
    leakage_cols = [
        "out_prncp", "out_prncp_inv", "total_pymnt", "total_pymnt_inv",
        "total_rec_prncp", "total_rec_int", "total_rec_late_fee",
        "recoveries", "collection_recovery_fee", "last_pymnt_d",
        "last_pymnt_amnt", "next_pymnt_d", "last_credit_pull_d",
        "debt_settlement_flag",
    ]
    df.drop(columns=[c for c in leakage_cols if c in df.columns], inplace=True)

    # Drop mostly-empty or identifier columns
    threshold = 0.5  # drop columns with >50% missing
    df.dropna(thresh=int(threshold * len(df)), axis=1, inplace=True)
    id_cols = ["id", "member_id", "url", "desc", "title", "zip_code"]
    df.drop(columns=[c for c in id_cols if c in df.columns], inplace=True)

    # Target encoding
    df["default"] = (df["loan_status"] == "Charged Off").astype(int)
    df.drop(columns=["loan_status"], inplace=True)

    # Clean specific columns
    if "emp_length" in df.columns:
        df["emp_length"] = (
            df["emp_length"]
            .str.extract(r"(\d+)")[0]
            .fillna(0)
            .astype(float)
        )
    if "term" in df.columns:
        df["term"] = df["term"].str.extract(r"(\d+)")[0].astype(float)
    if "int_rate" in df.columns:
        df["int_rate"] = df["int_rate"].astype(str).str.replace("%", "").astype(float)
    if "revol_util" in df.columns:
        df["revol_util"] = df["revol_util"].astype(str).str.replace("%", "").astype(float)

    if sample_size and len(df) > sample_size:
        df_majority = df[df["default"] == 0]
        df_minority = df[df["default"] == 1]
        n_minority = int(sample_size * len(df_minority) / len(df))
        n_majority = sample_size - n_minority
        df = pd.concat([
            df_majority.sample(n=n_majority, random_state=RANDOM_STATE),
            df_minority.sample(n=n_minority, random_state=RANDOM_STATE)
        ]).reset_index(drop=True)
        print(f"  Sampled to {sample_size:,} rows (stratified)")

    print(f"  Clean shape: {df.shape}")
    print(f"  Default rate: {df['default'].mean():.2%}")
    return df


# SECTION 2 — EXPLORATORY DATA ANALYSIS

def run_eda(df: pd.DataFrame):
    print("SECTION 2: Exploratory Data Analysis")

    # 2a. Class distribution
    fig, ax = plt.subplots(figsize=(5, 4))
    counts = df["default"].value_counts()
    bars = ax.bar(["Fully Paid", "Charged Off"], counts.values,
                  color=["#2196F3", "#F44336"], edgecolor="white", width=0.5)
    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + counts.max() * 0.01,
                f"{val:,}\n({val/len(df):.1%})", ha="center", va="bottom", fontsize=10)
    ax.set_title("Class Distribution: Loan Status", fontweight="bold")
    ax.set_ylabel("Number of Loans")
    ax.set_ylim(0, counts.max() * 1.2)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/01_class_distribution.png")
    plt.close()
    print("  [Saved] 01_class_distribution.png")

    # 2b. Key feature distributions
    num_features = ["loan_amnt", "int_rate", "annual_inc", "dti", "fico_range_low"]
    available = [f for f in num_features if f in df.columns]

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.flatten()
    for i, feat in enumerate(available[:6]):
        ax = axes[i]
        for label, color in [(0, "#2196F3"), (1, "#F44336")]:
            subset = df[df["default"] == label][feat].dropna()
            subset = subset[subset < subset.quantile(0.99)]  # clip outliers
            ax.hist(subset, bins=40, alpha=0.6, color=color, density=True,
                    label="Fully Paid" if label == 0 else "Charged Off")
        ax.set_title(feat.replace("_", " ").title(), fontweight="bold")
        ax.legend(fontsize=8)
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)
    fig.suptitle("Feature Distributions by Loan Status", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/02_feature_distributions.png")
    plt.close()
    print("  [Saved] 02_feature_distributions.png")

    # 2c. Loan grade vs default rate
    if "grade" in df.columns:
        grade_default = df.groupby("grade")["default"].mean().reset_index()
        grade_default.columns = ["grade", "default_rate"]
        grade_default = grade_default.sort_values("grade")

        fig, ax = plt.subplots(figsize=(7, 4))
        bars = ax.bar(grade_default["grade"], grade_default["default_rate"],
                      color=sns.color_palette("RdYlGn_r", len(grade_default)), edgecolor="white")
        for bar, val in zip(bars, grade_default["default_rate"]):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.003,
                    f"{val:.1%}", ha="center", va="bottom", fontsize=9)
        ax.set_title("Default Rate by Loan Grade", fontweight="bold")
        ax.set_xlabel("Loan Grade")
        ax.set_ylabel("Default Rate")
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
        plt.tight_layout()
        plt.savefig(f"{OUTPUT_DIR}/03_grade_default_rate.png")
        plt.close()
        print("  [Saved] 03_grade_default_rate.png")

    # 2d. Correlation heatmap
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if "default" in num_cols:
        # Put default first for easy reading
        num_cols = ["default"] + [c for c in num_cols if c != "default"]
    corr_cols = num_cols[:20]  # cap at 20 for readability

    corr = df[corr_cols].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(corr, mask=mask, cmap="coolwarm", center=0, annot=True,
                fmt=".2f", linewidths=0.5, ax=ax, annot_kws={"size": 7})
    ax.set_title("Correlation Matrix (Numerical Features)", fontweight="bold", fontsize=13)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/04_correlation_heatmap.png")
    plt.close()
    print("  [Saved] 04_correlation_heatmap.png")

    # 2e. Missing value summary
    missing = df.isnull().mean().sort_values(ascending=False)
    missing = missing[missing > 0].head(20)
    if not missing.empty:
        fig, ax = plt.subplots(figsize=(8, max(4, len(missing) * 0.35)))
        missing.plot(kind="barh", ax=ax, color="#FF7043")
        ax.set_title("Top Features with Missing Values", fontweight="bold")
        ax.set_xlabel("Missing Rate")
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))
        plt.tight_layout()
        plt.savefig(f"{OUTPUT_DIR}/05_missing_values.png")
        plt.close()
        print("  [Saved] 05_missing_values.png")

    print(f"\n  Dataset summary:")
    print(f"    Rows: {len(df):,}  |  Columns: {df.shape[1]}")
    print(f"    Numerical: {df.select_dtypes(include=np.number).shape[1]}  |  "
          f"Categorical: {df.select_dtypes(include='object').shape[1]}")
    print(f"    Default rate: {df['default'].mean():.2%}")

# SECTION 3 — PREPROCESSING

def build_preprocessor(df: pd.DataFrame, target: str = "default"):
    """Return (X, y, preprocessor, num_features, cat_features)."""
    X = df.drop(columns=[target])
    y = df[target]

    # Keep top categorical columns (limit cardinality)
    cat_cols = X.select_dtypes(include="object").columns.tolist()
    cat_cols = [c for c in cat_cols if X[c].nunique() <= 30]
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()

    X = X[num_cols + cat_cols]

    # Feature engineering
    if "loan_amnt" in X.columns and "annual_inc" in X.columns:
        X["loan_to_income"] = X["loan_amnt"] / (X["annual_inc"].replace(0, np.nan) + 1)
    if "dti" in X.columns and "revol_util" in X.columns:
        X["dti_revol"] = X["dti"] + X["revol_util"].fillna(0)

    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X.select_dtypes(include="object").columns.tolist()

    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    preprocessor = ColumnTransformer([
        ("num", num_pipeline, num_cols),
        ("cat", cat_pipeline, cat_cols),
    ])

    return X, y, preprocessor, num_cols, cat_cols


# SECTION 4 — MODEL TRAINING & CROSS-VALIDATION

def train_models(X_train, y_train, preprocessor):
    """Fit all four models and return a dict of fitted pipelines."""
    print("SECTION 4: Training Models")

    models = {
        "Logistic Regression": Pipeline([
            ("prep", preprocessor),
            ("clf", LogisticRegression(
                class_weight="balanced", max_iter=1000,
                solver="lbfgs", C=0.1, random_state=RANDOM_STATE
            ))
        ]),
        "Decision Tree": Pipeline([
            ("prep", preprocessor),
            ("clf", DecisionTreeClassifier(
                class_weight="balanced", max_depth=8,
                min_samples_leaf=50, random_state=RANDOM_STATE
            ))
        ]),
        "Random Forest": Pipeline([
            ("prep", preprocessor),
            ("clf", RandomForestClassifier(
                n_estimators=200, class_weight="balanced",
                max_depth=12, min_samples_leaf=20,
                n_jobs=-1, random_state=RANDOM_STATE
            ))
        ]),
    }

    if XGBOOST_AVAILABLE:
        scale_pos = (y_train == 0).sum() / (y_train == 1).sum()
        models["XGBoost"] = Pipeline([
            ("prep", preprocessor),
            ("clf", XGBClassifier(
                n_estimators=300, max_depth=6, learning_rate=0.05,
                scale_pos_weight=scale_pos, subsample=0.8,
                colsample_bytree=0.8, use_label_encoder=False,
                eval_metric="logloss", n_jobs=-1,
                random_state=RANDOM_STATE, verbosity=0
            ))
        ])

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    cv_results = {}

    for name, pipeline in models.items():
        print(f"\n  Training: {name}")
        scores = cross_validate(
            pipeline, X_train, y_train, cv=cv,
            scoring=["roc_auc", "f1", "precision", "recall"],
            return_train_score=False, n_jobs=-1
        )
        cv_results[name] = scores
        print(f"    CV ROC-AUC : {scores['test_roc_auc'].mean():.4f} ± {scores['test_roc_auc'].std():.4f}")
        print(f"    CV F1      : {scores['test_f1'].mean():.4f} ± {scores['test_f1'].std():.4f}")
        pipeline.fit(X_train, y_train)
        print(f"    Fitting complete.")

    return models, cv_results


# SECTION 5 — EVALUATION

def evaluate_models(models, cv_results, X_test, y_test):
    print("SECTION 5: Evaluation")

    # 5a. Summary metrics table
    rows = []
    for name, pipeline in models.items():
        y_pred = pipeline.predict(X_test)
        y_prob = pipeline.predict_proba(X_test)[:, 1]
        report = classification_report(y_test, y_pred, output_dict=True)
        rows.append({
            "Model": name,
            "ROC-AUC": roc_auc_score(y_test, y_prob),
            "F1 (default)": report["1"]["f1-score"],
            "Precision (default)": report["1"]["precision"],
            "Recall (default)": report["1"]["recall"],
            "F1 (macro)": report["macro avg"]["f1-score"],
            "CV AUC (mean)": cv_results[name]["test_roc_auc"].mean(),
            "CV AUC (std)": cv_results[name]["test_roc_auc"].std(),
        })

    results_df = pd.DataFrame(rows).set_index("Model")
    print("\n  Test Set Performance:")
    print(results_df.to_string())
    results_df.to_csv(f"{OUTPUT_DIR}/model_comparison.csv")
    print(f"\n  [Saved] model_comparison.csv")

    # 5b. ROC curves
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = ["#1565C0", "#2E7D32", "#E65100", "#6A1B9A"]
    for (name, pipeline), color in zip(models.items(), colors):
        y_prob = pipeline.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc = roc_auc_score(y_test, y_prob)
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})", color=color, lw=2)
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random baseline")
    ax.fill_between([0, 1], [0, 1], alpha=0.05, color="gray")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves — All Models", fontweight="bold")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/06_roc_curves.png")
    plt.close()
    print("  [Saved] 06_roc_curves.png")

    # 5c. Confusion matrices
    n_models = len(models)
    fig, axes = plt.subplots(1, n_models, figsize=(5 * n_models, 4))
    if n_models == 1:
        axes = [axes]
    for ax, (name, pipeline) in zip(axes, models.items()):
        y_pred = pipeline.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        disp = ConfusionMatrixDisplay(cm, display_labels=["Fully Paid", "Charged Off"])
        disp.plot(ax=ax, colorbar=False, cmap="Blues")
        ax.set_title(name, fontweight="bold", fontsize=10)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    fig.suptitle("Confusion Matrices", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/07_confusion_matrices.png")
    plt.close()
    print("  [Saved] 07_confusion_matrices.png")

    # 5d. Cross-validation comparison
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, metric, label in zip(
        axes,
        ["test_roc_auc", "test_f1"],
        ["ROC-AUC", "F1 Score"]
    ):
        means = [cv_results[n][metric].mean() for n in models]
        stds = [cv_results[n][metric].std() for n in models]
        bars = ax.bar(list(models.keys()), means, yerr=stds, capsize=5,
                      color=colors[:len(models)], edgecolor="white", alpha=0.85)
        for bar, val in zip(bars, means):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=9)
        ax.set_title(f"Cross-Validation {label} ({CV_FOLDS}-Fold)", fontweight="bold")
        ax.set_ylabel(label)
        ax.set_ylim(0, min(1.0, max(means) * 1.2))
        ax.tick_params(axis="x", rotation=15)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/08_cv_comparison.png")
    plt.close()
    print("  [Saved] 08_cv_comparison.png")

    # 5e. Precision-Recall curves
    fig, ax = plt.subplots(figsize=(8, 6))
    for (name, pipeline), color in zip(models.items(), colors):
        y_prob = pipeline.predict_proba(X_test)[:, 1]
        precision, recall, _ = precision_recall_curve(y_test, y_prob)
        ax.plot(recall, precision, label=name, color=color, lw=2)
    ax.axhline(y_test.mean(), color="gray", linestyle="--", label=f"Baseline ({y_test.mean():.2f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curves", fontweight="bold")
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/09_precision_recall_curves.png")
    plt.close()
    print("  [Saved] 09_precision_recall_curves.png")

    return results_df



# SECTION 6 — FEATURE IMPORTANCE
def plot_feature_importance(models, num_cols, cat_cols, preprocessor):
    print("SECTION 6: Feature Importance")

    # Get feature names after one-hot encoding
    try:
        ohe = preprocessor.named_transformers_["cat"].named_steps["encoder"]
        cat_feature_names = ohe.get_feature_names_out(cat_cols).tolist()
    except Exception:
        cat_feature_names = []
    all_feature_names = num_cols + cat_feature_names

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    tree_models = {k: v for k, v in models.items()
                   if k in ("Random Forest", "XGBoost", "Decision Tree")}

    plotted = 0
    for ax, (name, pipeline) in zip(axes, list(tree_models.items())[:2]):
        clf = pipeline.named_steps["clf"]
        if hasattr(clf, "feature_importances_"):
            importances = clf.feature_importances_
            n = min(len(importances), len(all_feature_names))
            feat_imp = pd.Series(importances[:n], index=all_feature_names[:n])
            top20 = feat_imp.nlargest(20).sort_values()
            top20.plot(kind="barh", ax=ax, color="#1565C0", alpha=0.8)
            ax.set_title(f"Top 20 Features — {name}", fontweight="bold")
            ax.set_xlabel("Importance Score")
            plotted += 1

    if plotted == 0:
        print("  No tree-based models available for feature importance.")
        return

    # Logistic Regression coefficients
    if "Logistic Regression" in models:
        ax = axes[1] if plotted == 1 else axes[0]
        clf = models["Logistic Regression"].named_steps["clf"]
        coefs = clf.coef_[0]
        n = min(len(coefs), len(all_feature_names))
        coef_series = pd.Series(coefs[:n], index=all_feature_names[:n])
        top_pos = coef_series.nlargest(10)
        top_neg = coef_series.nsmallest(10)
        top_coefs = pd.concat([top_neg, top_pos]).sort_values()
        colors_coef = ["#C62828" if v < 0 else "#1565C0" for v in top_coefs]
        top_coefs.plot(kind="barh", ax=axes[1] if plotted < 2 else axes[0],
                       color=colors_coef, alpha=0.8)
        axes[1 if plotted < 2 else 0].set_title(
            "Logistic Regression Coefficients (Top ±10)", fontweight="bold")
        axes[1 if plotted < 2 else 0].set_xlabel("Coefficient Value")
        axes[1 if plotted < 2 else 0].axvline(0, color="black", lw=0.8)

    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/10_feature_importance.png")
    plt.close()
    print("  [Saved] 10_feature_importance.png")


# MAIN

def main():
    # 1. Load
    df = load_and_clean(DATA_PATH, sample_size=SAMPLE_SIZE)

    # 2. EDA
    run_eda(df)

    # 3. Preprocessing
    print("SECTION 3: Preprocessing & Feature Engineering")
    X, y, preprocessor, num_cols, cat_cols = build_preprocessor(df)
    print(f"  Numerical features : {len(num_cols)}")
    print(f"  Categorical features: {len(cat_cols)}")
    print(f"  Total features: {len(num_cols) + len(cat_cols)}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    print(f"  Train size: {len(X_train):,}  |  Test size: {len(X_test):,}")
    print(f"  Train default rate: {y_train.mean():.2%}  |  Test default rate: {y_test.mean():.2%}")

    # 4. Train
    models, cv_results = train_models(X_train, y_train, preprocessor)

    # 5. Evaluate
    results_df = evaluate_models(models, cv_results, X_test, y_test)

    # 6. Feature importance
    # Use the already-fitted preprocessor from any model
    fitted_prep = list(models.values())[0].named_steps["prep"]
    plot_feature_importance(models, num_cols, cat_cols, fitted_prep)

    print("DONE — all figures saved to:", OUTPUT_DIR)
    print("\nFinal leaderboard:")
    print(results_df[["ROC-AUC", "F1 (default)", "F1 (macro)"]].to_string())


if __name__ == "__main__":
    main()
