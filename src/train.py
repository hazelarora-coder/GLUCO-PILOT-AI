"""Compare several classifiers with cross-validation, tune the best, and save it."""
import json

import joblib
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from config import FEATURES, METRICS_PATH, MODEL_PATH, RANDOM_STATE, TARGET, TEST_SIZE
from data import load
from evaluate import evaluate

CANDIDATES = {
    "logistic_regression": (
        LogisticRegression(max_iter=1000),
        {"clf__C": [0.01, 0.1, 1, 10]},
    ),
    "random_forest": (
        RandomForestClassifier(random_state=RANDOM_STATE),
        {"clf__n_estimators": [200, 400], "clf__max_depth": [4, 6, None], "clf__min_samples_leaf": [1, 3]},
    ),
    "gradient_boosting": (
        GradientBoostingClassifier(random_state=RANDOM_STATE),
        {"clf__n_estimators": [100, 200], "clf__learning_rate": [0.05, 0.1], "clf__max_depth": [2, 3]},
    ),
    "svm": (
        SVC(probability=True, random_state=RANDOM_STATE),
        {"clf__C": [0.1, 1, 10], "clf__gamma": ["scale", 0.01, 0.1]},
    ),
}


def build_pipeline(estimator) -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", estimator),
        ]
    )


def main() -> None:
    df = load()
    X, y = df[FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    print("Baseline 5-fold ROC-AUC on the training set:")
    scores = {}
    for name, (est, _) in CANDIDATES.items():
        auc = cross_val_score(build_pipeline(est), X_train, y_train, cv=cv, scoring="roc_auc")
        scores[name] = auc.mean()
        print(f"  {name:<20} {auc.mean():.4f} ± {auc.std():.4f}")

    best_name = max(scores, key=scores.get)
    est, grid = CANDIDATES[best_name]
    print(f"\nTuning {best_name} ...")
    search = GridSearchCV(build_pipeline(est), grid, cv=cv, scoring="roc_auc", n_jobs=-1)
    search.fit(X_train, y_train)
    print(f"  best params: {search.best_params_}")
    print(f"  best CV ROC-AUC: {search.best_score_:.4f}")

    model = search.best_estimator_
    test_metrics = evaluate(model, X_test, y_test)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": FEATURES, "name": best_name}, MODEL_PATH)
    METRICS_PATH.write_text(
        json.dumps(
            {
                "model": best_name,
                "best_params": search.best_params_,
                "cv_roc_auc_baselines": scores,
                "cv_roc_auc_tuned": search.best_score_,
                "test": test_metrics,
            },
            indent=2,
            default=str,
        )
    )
    print(f"\nSaved model to {MODEL_PATH}")
    print(f"Saved metrics to {METRICS_PATH}")


if __name__ == "__main__":
    main()
