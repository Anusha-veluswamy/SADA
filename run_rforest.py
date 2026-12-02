
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
import warnings
warnings.filterwarnings('ignore')

CSV_PATH = "output/spectral_metrics.csv"
FEATURES = ["fiedler_eigenvalue", "eigengap", "fiedler_drift", "laplacian_change_norm", "fiedler_sign_flips", "zero_eigenvalue_multiplicity"]
TARGET = "attack_type"
BINARY_TARGET = "is_attack"
TEST_SIZE = 0.2
RANDOM_STATE = 42
N_ESTIMATORS = 100
MAX_DEPTH = 4

def load_data(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    missing_columns = [column for column in [*FEATURES, TARGET] if column not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns in {csv_path}: {', '.join(missing_columns)}")

    df[BINARY_TARGET] = df[TARGET].map(_is_attack_label)
    print(f"Loaded {len(df)} rows from {csv_path}")
    print(f"Label distribution:\n{df[TARGET].value_counts().to_string()}\n")
    print(f"Binary distribution:\n{df[BINARY_TARGET].value_counts().rename(index={0: 'Normal', 1: 'Attack'}).to_string()}\n")
    return df

def split_data(df: pd.DataFrame):
    X = df[FEATURES]
    y = df[BINARY_TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=df[TARGET],
    )

    print(f"Train set: {len(X_train)} windows "
            f"({(y_train==0).sum()} normal, {(y_train==1).sum()} attack)")
    print(f"Test set: {len(X_test)} windows "
            f"({(y_test == 0).sum()} normal, {(y_test == 1).sum()} attack)\n")
    return X_train, X_test, y_train, y_test

def train_random_forest(X_train, y_train) -> RandomForestClassifier:
    rf = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        max_depth=MAX_DEPTH,
        random_state=RANDOM_STATE,
        class_weight="balanced"
    )
    rf.fit(X_train, y_train)
    return rf

def evaluate(rf: RandomForestClassifier, X_test, y_test):
    y_pred = rf.predict(X_test)
    attack_class_index = list(rf.classes_).index(1)
    y_prob = rf.predict_proba(X_test)[:, attack_class_index]
    print("=" * 55)
    print(
        "Classification report:\n"
        f"{classification_report(y_test, y_pred, labels=[0, 1], target_names=['Normal', 'Attack'])}\n"
    )

    auc = roc_auc_score(y_test, y_prob)
    print(f"ROC-AUC: {auc:.4f}\n")

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    print(f"Confusion Matrix:\n{cm}")
    print("                   Predicted Normal       Predicted Attack")
    print(f"Actual Normal     {cm[0,0]:>14}           {cm[0,1]:>16}")
    print(f"Actual Attack     {cm[1,0]:>14}           {cm[1,1]:>16}\n")

    return y_pred, y_prob, auc

def feature_importance_report(rf: RandomForestClassifier):
    """Print and plot feature importances."""
    importances = rf.feature_importances_
    ranked = sorted(zip(FEATURES, importances), key=lambda x: -x[1])
    print("=" * 55)
    print("FEATURE IMPORTANCE")
    print("=" * 55)
    for name, imp in ranked:
        bar = "#" * int(imp * 50)
        print(f" {name:<18} {imp:.4f} {bar}")
        print()
    # Save a bar chart
    names = [n for n, _ in ranked]
    vals = [v for _, v in ranked]
    plt.figure(figsize=(6, 3.5))
    plt.barh(names[::-1], vals[::-1], color="black")
    plt.xlabel("Feature Importance")
    plt.title("Random Forest Feature Importance")
    plt.tight_layout()
    plt.savefig("feature_importance.png", dpi=150)
    plt.close()
    print("Saved feature_importance.png\n")
    return ranked


def cross_validate(rf_template: RandomForestClassifier, df: pd.DataFrame):
    """5-fold stratified cross-validation for a robust performance estimate."""
    X = df[FEATURES]
    y = df[BINARY_TARGET]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_val_score(rf_template, X, y, cv=cv, scoring="f1")
    print("=" * 55)
    print("5-FOLD STRATIFIED CROSS-VALIDATION")
    print("=" * 55)
    print(f"Fold F1 scores: {np.round(scores, 4).tolist()}")
    print(f"Mean F1: {scores.mean():.4f} (+/- {scores.std():.4f})\n")
    return scores

def save_predictions(df: pd.DataFrame, X_test, y_test, y_pred, y_prob):
    """Save test-set predictions with window metadata for downstream use
    (e.g. feeding into Stage VI localization/ranking or the LLM report)."""
    test_idx = X_test.index
    out = pd.DataFrame(index=test_idx)
    out["window"] = test_idx + 1
    out["phase"] = out["window"].map(_phase_for_window)
    out["attack_type"] = df.loc[test_idx, TARGET]
    out["true_label"] = y_test.values
    out["predicted_label"] = y_pred
    out["attack_probability"] = np.round(y_prob, 4)
    out = out.sort_values("window").reset_index(drop=True)
    out.to_csv("rf_predictions.csv", index=False)
    print(f"Saved rf_predictions.csv ({len(out)} rows)\n")
    return out


def _is_attack_label(label: str) -> int:
    return int(str(label).strip().casefold() != "normal")


def _phase_for_window(window_number: int) -> str:
    if 1 <= window_number <= 150:
        return "baseline"
    if 151 <= window_number <= 250:
        return "pre_attack"
    if 251 <= window_number <= 350:
        return "attack"
    if 351 <= window_number <= 500:
        return "recovery"
    return "unknown"


def main():
    df = load_data(CSV_PATH)
    X_train, X_test, y_train, y_test = split_data(df)
    rf = train_random_forest(X_train, y_train)
    y_pred, y_prob, auc = evaluate(rf, X_test, y_test)
    feature_importance_report(rf)
    # Cross-validation uses a fresh untrained model with the same settings
    rf_cv_template = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        max_depth=MAX_DEPTH,
        random_state=RANDOM_STATE,
        class_weight="balanced",
    )
    cross_validate(rf_cv_template, df)
    save_predictions(df, X_test, y_test, y_pred, y_prob)
    print("Done.")


if __name__ == "__main__":
    main()
