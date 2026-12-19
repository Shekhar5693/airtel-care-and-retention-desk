import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, recall_score
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import time
from sklearn.model_selection import cross_val_predict
from sklearn.base import clone
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from imblearn.over_sampling import SMOTE

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)


ROOT = Path(__file__).resolve().parent
FEATURES_PATH = ROOT / "outputs" / "subscriber_features.csv"
OUTPUT_DIR = ROOT / "outputs"

NUMERIC_FEATURES = [
    "tenure_months",
    "monthly_charges_inr",
    "support_calls_30d",
    "autopay",
    "tickets_90d",
    "avg_resolution_hours",
    "high_priority_tickets",
    "usage_change_pct",
    "usage_3m_avg_gb",
]

CATEGORICAL_FEATURES = ["line", "contract"]
TARGET = "churned"


def load_data():
    df = pd.read_csv(FEATURES_PATH)

    # Empty ticket counts mean that the subscriber had no tickets.
    df["tickets_90d"] = df["tickets_90d"].fillna(0)
    df["high_priority_tickets"] = df["high_priority_tickets"].fillna(0)

    candidates = NUMERIC_FEATURES + CATEGORICAL_FEATURES

    X = pd.get_dummies(
        df[candidates],
        columns=CATEGORICAL_FEATURES,
        drop_first=True,
    ).astype(float)

    y = df[TARGET].astype(int)

    return df, X, y


def split_and_baseline(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    # Lazy baseline: predict no churn for every subscriber.
    lazy_predictions = [0] * len(y_test)

    results = {
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "train_churners": int(y_train.sum()),
        "test_churners": int(y_test.sum()),
        "lazy_accuracy": round(
            accuracy_score(y_test, lazy_predictions), 4
        ),
        "lazy_recall": round(
            recall_score(y_test, lazy_predictions, zero_division=0), 4
        ),
    }

    return results

def leakage_scan(df):
    leakage_features = NUMERIC_FEATURES + [
        "retention_offer_declined",
        "cancellation_reason",
    ]

    results = []

    for feature in leakage_features:
        values = df[feature]

        if feature == "cancellation_reason":
            values = values.notna().astype(int)
        elif feature == "avg_resolution_hours":
            values = values.fillna(values.median())

        auc = roc_auc_score(df[TARGET], values)
        direction_free_auc = max(auc, 1 - auc)

        results.append({
            "feature": feature,
            "single_feature_auc": round(direction_free_auc, 3),
            "flagged": bool(direction_free_auc >= 0.90),
        })

    result_df = pd.DataFrame(results)
    result_df.to_csv(
        OUTPUT_DIR / "leakage_scan.csv",
        index=False,
    )

    return result_df

def leakage_model_comparison(df, X, y):
    X_clean_train, X_clean_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    leak_df = df[["retention_offer_declined", "cancellation_reason"]].copy()

    leak_df["retention_offer_declined"] = (
        leak_df["retention_offer_declined"].fillna(0)
    )
    leak_df["cancellation_reason"] = (
        leak_df["cancellation_reason"].notna().astype(int)
    )

    X_with_leaks = pd.concat([X, leak_df], axis=1)

    X_leak_train, X_leak_test, _, _ = train_test_split(
        X_with_leaks,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    results = []

    for variant, train_data, test_data in [
        ("clean", X_clean_train, X_clean_test),
        ("with_leaks", X_leak_train, X_leak_test),
    ]:
        model = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(max_iter=1000, random_state=42),
        )

        model.fit(train_data, y_train)

        probabilities = model.predict_proba(test_data)[:, 1]
        auc = roc_auc_score(y_test, probabilities)

        coefficients = model.named_steps["logisticregression"].coef_[0]
        absolute_coefficients = np.abs(coefficients)

        largest = float(absolute_coefficients.max())
        median_other = float(
            np.median(
                np.delete(
                    absolute_coefficients,
                    absolute_coefficients.argmax(),
                )
            )
        )

        results.append({
            "variant": variant,
            "test_auc": round(float(auc), 3),
            "largest_abs_coefficient": round(largest, 4),
            "median_abs_other_coefficients": round(median_other, 4),
        })

    result_df = pd.DataFrame(results)
    result_df.to_csv(
        OUTPUT_DIR / "leakage_model_comparison.csv",
        index=False,
    )

    return result_df

def compare_models(X, y):
    X_train, _, y_train, _ = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42,
    )

    models = {
        "lr": LogisticRegression(max_iter=1000, random_state=42),

        "knn_k3": KNeighborsClassifier(n_neighbors=3),
        "knn_k5": KNeighborsClassifier(n_neighbors=5),
        "knn_k7": KNeighborsClassifier(n_neighbors=7),
        "knn_k9": KNeighborsClassifier(n_neighbors=9),
        "knn_k11": KNeighborsClassifier(n_neighbors=11),
        "knn_k7_manhattan": KNeighborsClassifier(
            n_neighbors=7,
            p=1,
        ),

        "dt_entropy": DecisionTreeClassifier(
            criterion="entropy",
            random_state=42,
        ),
        "dt_gini": DecisionTreeClassifier(
            criterion="gini",
            random_state=42,
        ),
        "dt_entropy_d4": DecisionTreeClassifier(
            criterion="entropy",
            max_depth=4,
            random_state=42,
        ),

        "rf_10": RandomForestClassifier(
            n_estimators=10,
            random_state=42,
        ),
        "rf_20": RandomForestClassifier(
            n_estimators=20,
            random_state=42,
        ),
        "rf_50": RandomForestClassifier(
            n_estimators=50,
            random_state=42,
        ),
        "rf_100": RandomForestClassifier(
            n_estimators=100,
            random_state=42,
        ),

        "gb_lr0.1": GradientBoostingClassifier(
            learning_rate=0.1,
            max_depth=3,
            n_estimators=100,
            random_state=42,
        ),
        "gb_lr0.5": GradientBoostingClassifier(
            learning_rate=0.5,
            max_depth=3,
            n_estimators=100,
            random_state=42,
        ),
    }

    scoring = {
        "f1": "f1",
        "auc": "roc_auc",
        "accuracy": "accuracy",
    }

    results = []

    for name, model in models.items():
        pipeline = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            clone(model),
        )

        start = time.perf_counter()

        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            return_train_score=True,
            n_jobs=-1,
        )

        fit_seconds = time.perf_counter() - start

        auc_mean = scores["test_auc"].mean()
        auc_std = scores["test_auc"].std(ddof=1)

        results.append({
            "model": name,
            "cv_f1_mean": scores["test_f1"].mean(),
            "cv_f1_std": scores["test_f1"].std(ddof=1),
            "cv_auc_mean": auc_mean,
            "cv_auc_std": auc_std,
            "cv_auc_low": auc_mean - 2 * auc_std,
            "cv_auc_high": auc_mean + 2 * auc_std,
            "cv_accuracy_mean": scores["test_accuracy"].mean(),
            "train_accuracy_mean": scores["train_accuracy"].mean(),
            "fit_seconds_mean": scores["fit_time"].mean(),
        })

        print(
            f"{name}: "
            f"F1={scores['test_f1'].mean():.3f}, "
            f"AUC={auc_mean:.3f}"
        )

    result_df = pd.DataFrame(results)

    result_df.to_csv(
        OUTPUT_DIR / "model_comparison.csv",
        index=False,
    )

    return result_df

def imbalance_comparison(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    # Fit preprocessing only on training data.
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()

    X_train_imputed = imputer.fit_transform(X_train)
    X_test_imputed = imputer.transform(X_test)

    X_train_scaled = scaler.fit_transform(X_train_imputed)
    X_test_scaled = scaler.transform(X_test_imputed)

    strategies = {
        "none": LogisticRegression(
            max_iter=1000,
            random_state=42,
        ),
        "class_weight_balanced": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42,
        ),
    }

    results = []

    for name, model in strategies.items():
        model.fit(X_train_scaled, y_train)

        predictions = model.predict(X_test_scaled)
        probabilities = model.predict_proba(X_test_scaled)[:, 1]

        results.append({
            "strategy": name,
            "accuracy": accuracy_score(y_test, predictions),
            "precision": precision_score(y_test, predictions),
            "recall": recall_score(y_test, predictions),
            "f1": f1_score(y_test, predictions),
            "roc_auc": roc_auc_score(y_test, probabilities),
        })

    # SMOTE is applied only to the scaled training data.
    smote = SMOTE(random_state=42)

    X_smote, y_smote = smote.fit_resample(
        X_train_scaled,
        y_train,
    )

    smote_model = LogisticRegression(
        max_iter=1000,
        random_state=42,
    )

    smote_model.fit(X_smote, y_smote)

    smote_predictions = smote_model.predict(X_test_scaled)
    smote_probabilities = smote_model.predict_proba(X_test_scaled)[:, 1]

    results.append({
        "strategy": "smote",
        "accuracy": accuracy_score(y_test, smote_predictions),
        "precision": precision_score(y_test, smote_predictions),
        "recall": recall_score(y_test, smote_predictions),
        "f1": f1_score(y_test, smote_predictions),
        "roc_auc": roc_auc_score(y_test, smote_probabilities),
    })

    result_df = pd.DataFrame(results)

    result_df.to_csv(
        OUTPUT_DIR / "imbalance_comparison.csv",
        index=False,
    )

    smote_counts = {
        "smote_train_rows": int(len(y_smote)),
        "smote_train_churners": int(y_smote.sum()),
    }

    return result_df, smote_counts

def outreach_threshold_analysis(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(max_iter=1000, random_state=42),
    )

    model.fit(X_train, y_train)
    probabilities = model.predict_proba(X_test)[:, 1]

    results = []
    thresholds = np.round(np.arange(0.10, 0.701, 0.05), 2)

    for threshold in thresholds:
        predictions = (probabilities >= threshold).astype(int)

        tp = int(((predictions == 1) & (y_test.to_numpy() == 1)).sum())
        fp = int(((predictions == 1) & (y_test.to_numpy() == 0)).sum())
        fn = int(((predictions == 0) & (y_test.to_numpy() == 1)).sum())

        contacted = tp + fp

        net_value = tp * 0.35 * 4800 - contacted * 500

        results.append({
            "threshold": float(threshold),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": precision_score(
                y_test, predictions, zero_division=0
            ),
            "recall": recall_score(
                y_test, predictions, zero_division=0
            ),
            "f1": f1_score(
                y_test, predictions, zero_division=0
            ),
            "net_value_inr": net_value,
        })

    result_df = pd.DataFrame(results)

    result_df.to_csv(
        OUTPUT_DIR / "threshold_table.csv",
        index=False,
    )

    best_net_row = result_df.loc[
        result_df["net_value_inr"].idxmax()
    ]

    # Thresholds are ascending, so idxmax selects the lower
    # threshold if multiple thresholds have the same maximum F1.
    best_f1_row = result_df.loc[
        result_df["f1"].idxmax()
    ]

    summary = {
        "threshold": float(best_net_row["threshold"]),
        "net_value_inr": float(best_net_row["net_value_inr"]),
        "f1_optimal_threshold": float(best_f1_row["threshold"]),
        "net_value_at_f1_optimal_inr": float(
            best_f1_row["net_value_inr"]
        ),
    }

    (OUTPUT_DIR / "chosen_threshold.json").write_text(
        json.dumps(summary, indent=4),
        encoding="utf-8",
    )

    return result_df, summary

def coefficient_analysis(X, y):
    X_train, _, y_train, _ = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(max_iter=1000, random_state=42),
    )

    model.fit(X_train, y_train)

    coefficients = model.named_steps["logisticregression"].coef_[0]

    result_df = pd.DataFrame({
        "feature": X.columns,
        "coefficient": coefficients,
    })

    result_df["abs_coefficient"] = result_df["coefficient"].abs()

    result_df = (
        result_df.sort_values("abs_coefficient", ascending=False)
        .drop(columns=["abs_coefficient"])
        .reset_index(drop=True)
    )

    result_df.to_csv(
        OUTPUT_DIR / "lr_coefficients.csv",
        index=False,
    )

    return result_df

def churn_risk_scoring(X, y, threshold=0.30):
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42,
    )

    model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(max_iter=1000, random_state=42),
    )

    probabilities = cross_val_predict(
        model,
        X,
        y,
        cv=cv,
        method="predict_proba",
        n_jobs=-1,
    )[:, 1]

    risk_bands = np.where(
        probabilities >= threshold,
        "High",
        np.where(
            probabilities >= threshold * 0.5,
            "Medium",
            "Low",
        ),
    )

    result_df = pd.DataFrame({
        "subscriber_id": pd.read_csv(FEATURES_PATH)["subscriber_id"],
        "churn_probability": np.round(probabilities, 4),
        "risk_band": risk_bands,
    })

    result_df.to_csv(
        OUTPUT_DIR / "churn_scores.csv",
        index=False,
    )

    # Use actual labels internally for the band-level statistics.
    band_data = pd.DataFrame({
        "risk_band": risk_bands,
        "actual_churn": y.to_numpy(),
    })

    band_summary = (
        band_data.groupby("risk_band")
        .agg(
            subscribers=("actual_churn", "size"),
            churn_rate=("actual_churn", "mean"),
        )
        .reindex(["High", "Medium", "Low"])
        .reset_index()
    )

    summary = {
        "oof_roc_auc": float(roc_auc_score(y, probabilities)),
        "threshold": float(threshold),
        "rows_per_band": {
            row["risk_band"]: int(row["subscribers"])
            for _, row in band_summary.iterrows()
        },
        "churn_rate_per_band": {
            row["risk_band"]: float(row["churn_rate"])
            for _, row in band_summary.iterrows()
        },
    }

    (OUTPUT_DIR / "churn_scores_summary.json").write_text(
        json.dumps(summary, indent=4),
        encoding="utf-8",
    )

    return result_df, summary, band_summary



def main():
    OUTPUT_DIR.mkdir(exist_ok=True)

    df, X, y = load_data()

    baseline = split_and_baseline(X, y)

    (OUTPUT_DIR / "split_and_baseline.json").write_text(
        json.dumps(baseline, indent=4),
        encoding="utf-8",
    )

    print("Split and baseline results:")
    print(json.dumps(baseline, indent=4))

    print("\nLeakage scan:")
    print(leakage_scan(df).to_string(index=False))

    print("\nLeakage model comparison:")
    print(leakage_model_comparison(df, X, y).to_string(index=False))

    print("\nModel comparison:")
    print(compare_models(X, y).to_string(index=False))

    print("\nImbalance comparison:")

    imbalance_results, smote_counts = imbalance_comparison(X, y)

    print(imbalance_results.to_string(index=False))

    baseline.update(smote_counts)

    (OUTPUT_DIR / "split_and_baseline.json").write_text(
        json.dumps(baseline, indent=4),
        encoding="utf-8",
    )

    print("\nUpdated split and baseline results:")
    print(json.dumps(baseline, indent=4))

    print("\nOutreach threshold analysis:")

    threshold_results, threshold_summary = (
        outreach_threshold_analysis(X, y)
    )

    print(threshold_results.to_string(index=False))

    print("\nThreshold summary:")
    print(json.dumps(threshold_summary, indent=4))

    print("\nLogistic regression coefficients:")
    coefficient_results = coefficient_analysis(X, y)
    print(coefficient_results.to_string(index=False))

    print("\nOut-of-fold churn risk scoring:")

    print("\nOut-of-fold churn risk scoring:")

    selected_threshold = threshold_summary["threshold"]

    scores, score_summary, band_summary = churn_risk_scoring(
        X,
        y,
        threshold=selected_threshold,
    )

    print(json.dumps(score_summary, indent=4))
    print("\nRisk band summary:")
    print(band_summary.to_string(index=False))

if __name__ == "__main__":
    main()