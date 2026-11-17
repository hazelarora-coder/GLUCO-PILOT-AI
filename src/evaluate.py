"""Test-set metrics and diagnostic plots."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from config import FIGURES_DIR, RANDOM_STATE


def evaluate(model, X_test, y_test) -> dict:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred),
        "recall": recall_score(y_test, pred),
        "f1": f1_score(y_test, pred),
        "roc_auc": roc_auc_score(y_test, proba),
    }
    print("\nTest-set results:")
    for k, v in metrics.items():
        print(f"  {k:<10} {v:.4f}")
    print()
    print(classification_report(y_test, pred, target_names=["No diabetes", "Diabetes"]))

    ConfusionMatrixDisplay.from_predictions(
        y_test, pred, display_labels=["No diabetes", "Diabetes"], cmap="Blues"
    )
    plt.title("Confusion matrix (test set)")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "confusion_matrix.png", dpi=120)
    plt.close()

    RocCurveDisplay.from_predictions(y_test, proba)
    plt.plot([0, 1], [0, 1], "k--", alpha=0.5)
    plt.title("ROC curve (test set)")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "roc_curve.png", dpi=120)
    plt.close()

    imp = permutation_importance(
        model, X_test, y_test, scoring="roc_auc", n_repeats=20, random_state=RANDOM_STATE
    )
    order = imp.importances_mean.argsort()
    plt.figure(figsize=(8, 5))
    plt.barh(X_test.columns[order], imp.importances_mean[order], xerr=imp.importances_std[order])
    plt.xlabel("Drop in ROC-AUC when shuffled")
    plt.title("Permutation feature importance")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "feature_importance.png", dpi=120)
    plt.close()

    return metrics
