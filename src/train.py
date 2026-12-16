# Trains and compares a few models on the Kepler KOI dataset, saves the best one,
# exports evaluation plots, and scores all unconfirmed CANDIDATE KOIs.

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")  # headless backend so plotting works fine from the CLI
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from data import DEFAULT_DATA_PATH, load_kepler_dataset
from features import AstrophysicalFeatureEngineer, get_base_features

ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "artifacts"


def build_candidate_models(include_fpflags: bool, random_state: int) -> dict[str, Pipeline]:
    # Keep preprocessing inside each pipeline so CV folds never leak stats
    return {
        "logistic_regression": Pipeline(
            steps=[
                ("engineer", AstrophysicalFeatureEngineer(include_fpflags=include_fpflags)),
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=2000,
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            steps=[
                ("engineer", AstrophysicalFeatureEngineer(include_fpflags=include_fpflags)),
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=400,
                        min_samples_leaf=2,
                        class_weight="balanced_subsample",
                        n_jobs=-1,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "hist_gradient_boosting": Pipeline(
            steps=[
                ("engineer", AstrophysicalFeatureEngineer(include_fpflags=include_fpflags)),
                (
                    "clf",
                    HistGradientBoostingClassifier(
                        learning_rate=0.05,
                        max_iter=400,
                        max_leaf_nodes=31,
                        min_samples_leaf=20,
                        l2_regularization=1.0,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "xgboost": Pipeline(
            steps=[
                ("engineer", AstrophysicalFeatureEngineer(include_fpflags=include_fpflags)),
                (
                    "clf",
                    XGBClassifier(
                        n_estimators=400,
                        learning_rate=0.05,
                        max_depth=6,
                        subsample=0.85,
                        colsample_bytree=0.85,
                        reg_lambda=1.0,
                        eval_metric="logloss",
                        n_jobs=-1,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
    }


def extract_feature_importances(
    pipeline: Pipeline,
    X_eval: pd.DataFrame | None = None,
    y_eval: np.ndarray | None = None,
    random_state: int = 42,
) -> pd.DataFrame | None:
    feature_names = list(pipeline.named_steps["engineer"].get_feature_names_out())
    clf = pipeline.named_steps["clf"]

    if hasattr(clf, "feature_importances_"):
        scores = clf.feature_importances_
        names = feature_names
    elif hasattr(clf, "coef_"):
        scores = np.abs(clf.coef_).ravel()
        names = feature_names
    elif X_eval is not None and y_eval is not None:
        # HistGradientBoosting doesn't expose feature_importances_, so fall back to permutation
        perm = permutation_importance(
            pipeline,
            X_eval,
            y_eval,
            scoring="roc_auc",
            n_repeats=10,
            random_state=random_state,
            n_jobs=-1,
        )
        scores = perm.importances_mean
        names = list(X_eval.columns)
    else:
        return None

    return (
        pd.DataFrame({"feature": names, "importance": scores})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )


def save_plots(
    y_test: np.ndarray,
    y_prob: np.ndarray,
    y_pred: np.ndarray,
    best_name: str,
    fi_df: pd.DataFrame | None,
    out_dir: Path,
) -> None:
    # ROC curve
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc = roc_auc_score(y_test, y_prob)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, lw=2, label=f"{best_name} (AUC = {auc:.4f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", lw=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Kepler Exoplanet Classifier - ROC Curve")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "roc_curve.png", dpi=150)
    plt.close(fig)

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["FALSE POSITIVE", "CONFIRMED"],
    )
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Confusion Matrix ({best_name})")
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    # Feature importance bar chart
    if fi_df is not None and not fi_df.empty:
        top_fi = fi_df.head(15).iloc[::-1]
        fig, ax = plt.subplots(figsize=(7, 5.5))
        ax.barh(top_fi["feature"], top_fi["importance"], color="#2563eb")
        ax.set_xlabel("Importance")
        ax.set_title(f"Top 15 Features ({best_name})")
        ax.grid(axis="x", alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_dir / "feature_importances.png", dpi=150)
        plt.close(fig)


def run_training(
    data_path: Path = DEFAULT_DATA_PATH,
    artifacts_dir: Path = ARTIFACTS_DIR,
    refresh_data: bool = False,
    include_fpflags: bool = False,
    test_size: float = 0.2,
    cv_folds: int = 5,
    random_state: int = 42,
) -> dict:
    artifacts_dir = Path(artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    df = load_kepler_dataset(path=data_path, refresh=refresh_data)
    base_features = get_base_features(include_fpflags=include_fpflags)

    # Train only on settled labels; we'll score the unconfirmed CANDIDATE rows at the end
    labeled = df[df["koi_disposition"].isin(["CONFIRMED", "FALSE POSITIVE"])].copy()
    candidates = df[df["koi_disposition"] == "CANDIDATE"].copy()

    X = labeled[base_features]
    y = (labeled["koi_disposition"] == "CONFIRMED").astype(int).to_numpy()
    groups = labeled["kepid"].to_numpy()

    # Group splits by star ID (kepid) so planets around the same star don't end up
    # in both train and test.
    holdout_splits = max(2, int(round(1.0 / test_size)))
    outer_splitter = StratifiedGroupKFold(
        n_splits=holdout_splits, shuffle=True, random_state=random_state
    )
    train_idx, test_idx = next(outer_splitter.split(X, y, groups))

    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    groups_train, groups_test = groups[train_idx], groups[test_idx]
    assert set(groups_train).isdisjoint(set(groups_test)), "Star leakage detected!"

    models = build_candidate_models(
        include_fpflags=include_fpflags,
        random_state=random_state,
    )
    cv = StratifiedGroupKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)

    cv_summary: dict[str, dict[str, float]] = {}
    print(
        f"Training on {len(X_train)} KOIs ({len(set(groups_train))} stars), "
        f"testing on {len(X_test)} KOIs ({len(set(groups_test))} stars) "
        f"[star-grouped split, features={len(base_features)}, include_fpflags={include_fpflags}]"
    )
    print("-" * 72)

    for name, pipe in models.items():
        scores = cross_validate(
            pipe,
            X_train,
            y_train,
            groups=groups_train,
            cv=cv,
            scoring=["roc_auc", "average_precision", "f1", "accuracy"],
            n_jobs=1,
        )
        cv_summary[name] = {
            "cv_roc_auc_mean": float(np.mean(scores["test_roc_auc"])),
            "cv_roc_auc_std": float(np.std(scores["test_roc_auc"])),
            "cv_pr_auc_mean": float(np.mean(scores["test_average_precision"])),
            "cv_f1_mean": float(np.mean(scores["test_f1"])),
            "cv_accuracy_mean": float(np.mean(scores["test_accuracy"])),
        }
        s = cv_summary[name]
        print(
            f"{name:24s} | ROC-AUC: {s['cv_roc_auc_mean']:.4f} +/- {s['cv_roc_auc_std']:.4f} "
            f"| PR-AUC: {s['cv_pr_auc_mean']:.4f} | F1: {s['cv_f1_mean']:.4f}"
        )

    # Pick the winner by CV ROC-AUC and refit on the full training split
    best_name = max(cv_summary, key=lambda k: cv_summary[k]["cv_roc_auc_mean"])
    best_model = models[best_name]
    best_model.fit(X_train, y_train)

    y_prob = best_model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)

    test_metrics = {
        "best_model": best_name,
        "split_strategy": "StratifiedGroupKFold(group=kepid)",
        "include_fpflags": include_fpflags,
        "n_total_rows": int(len(df)),
        "n_labeled_rows": int(len(labeled)),
        "n_train": int(len(X_train)),
        "n_train_stars": int(len(set(groups_train))),
        "n_test": int(len(X_test)),
        "n_test_stars": int(len(set(groups_test))),
        "n_candidates": int(len(candidates)),
        "test_roc_auc": float(roc_auc_score(y_test, y_prob)),
        "test_pr_auc": float(average_precision_score(y_test, y_prob)),
        "test_accuracy": float(accuracy_score(y_test, y_pred)),
        "test_precision": float(precision_score(y_test, y_pred)),
        "test_recall": float(recall_score(y_test, y_pred)),
        "test_f1": float(f1_score(y_test, y_pred)),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "cv_results": cv_summary,
    }

    print("-" * 72)
    print(f"Best model: {best_name}")
    print(
        f"Test ROC-AUC: {test_metrics['test_roc_auc']:.4f} | "
        f"PR-AUC: {test_metrics['test_pr_auc']:.4f} | "
        f"F1: {test_metrics['test_f1']:.4f} | "
        f"Accuracy: {test_metrics['test_accuracy']:.4f}"
    )
    print("\nClassification Report (Test Set):")
    print(
        classification_report(
            y_test,
            y_pred,
            target_names=["FALSE POSITIVE", "CONFIRMED"],
            digits=4,
        )
    )

    # Bundle the fitted pipeline with its expected feature list and threshold
    model_path = artifacts_dir / "kepler_exoplanet_model.joblib"
    joblib.dump(
        {
            "model": best_model,
            "model_name": best_name,
            "base_features": base_features,
            "include_fpflags": include_fpflags,
            "threshold": 0.5,
        },
        model_path,
    )

    metrics_path = artifacts_dir / "metrics.json"
    metrics_path.write_text(json.dumps(test_metrics, indent=2), encoding="utf-8")

    fi_df = extract_feature_importances(
        best_model, X_eval=X_test, y_eval=y_test, random_state=random_state
    )
    if fi_df is not None:
        fi_df.to_csv(artifacts_dir / "feature_importances.csv", index=False)

    save_plots(y_test, y_prob, y_pred, best_name, fi_df, artifacts_dir)

    # Rank unconfirmed KOI candidates by predicted probability of being a real planet
    if not candidates.empty:
        cand_probs = best_model.predict_proba(candidates[base_features])[:, 1]
        scored = candidates[
            [
                "kepid",
                "kepoi_name",
                "koi_period",
                "koi_prad",
                "koi_teq",
                "koi_model_snr",
                "koi_steff",
            ]
        ].copy()
        scored["exoplanet_prob"] = cand_probs
        scored["predicted_label"] = np.where(cand_probs >= 0.5, "CONFIRMED", "FALSE POSITIVE")
        scored = scored.sort_values("exoplanet_prob", ascending=False).reset_index(drop=True)
        scored.to_csv(artifacts_dir / "candidate_predictions.csv", index=False)

    return test_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Kepler Exoplanet ML pipeline.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--artifacts", type=Path, default=ARTIFACTS_DIR)
    parser.add_argument("--refresh-data", action="store_true", help="Re-download NASA KOI CSV.")
    parser.add_argument(
        "--include-fpflags",
        action="store_true",
        help="Include NASA false-positive vetting flags as features.",
    )
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_training(
        data_path=args.data,
        artifacts_dir=args.artifacts,
        refresh_data=args.refresh_data,
        include_fpflags=args.include_fpflags,
        test_size=args.test_size,
        cv_folds=args.cv_folds,
        random_state=args.seed,
    )


if __name__ == "__main__":
    main()
