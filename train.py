"""Compare classifiers with cross-validation, then score the winner once on held-out data."""
import json
from pathlib import Path

import joblib
from sklearn.datasets import load_digits
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

SEED = 42
ROOT = Path(__file__).parent
MODEL_PATH = ROOT / "model.joblib"
METRICS_PATH = ROOT / "metrics.json"


def candidates():
    return {
        "baseline": DummyClassifier(strategy="most_frequent"),
        "logistic_regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "random_forest": RandomForestClassifier(n_estimators=300, random_state=SEED),
        "svm_rbf": make_pipeline(StandardScaler(), SVC(C=10, gamma="scale")),
    }


def train():
    images, labels = load_digits(return_X_y=True)
    x_train, x_test, y_train, y_test = train_test_split(
        images, labels, test_size=0.2, stratify=labels, random_state=SEED
    )

    # Choose the model on training data only, so the test score stays unbiased.
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    models = candidates()
    cv = {}
    for name, model in models.items():
        scores = cross_val_score(model, x_train, y_train, cv=folds)
        cv[name] = {"mean": round(float(scores.mean()), 4), "std": round(float(scores.std()), 4)}
    best = max(cv, key=lambda name: cv[name]["mean"])

    model = models[best].fit(x_train, y_train)
    predicted = model.predict(x_test)
    metrics = {
        "train_size": len(x_train),
        "test_size": len(x_test),
        "cv_accuracy": cv,
        "selected": best,
        "test_accuracy": round(float(accuracy_score(y_test, predicted)), 4),
        "test_macro_f1": round(float(f1_score(y_test, predicted, average="macro")), 4),
        "test_errors": int((predicted != y_test).sum()),
        "confusion_matrix": confusion_matrix(y_test, predicted).tolist(),
    }
    return model, metrics


if __name__ == "__main__":
    trained, report = train()
    joblib.dump(trained, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "confusion_matrix"}, indent=2))
