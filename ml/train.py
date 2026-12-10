"""Train the project's regression model.

Usage:  python ml/train.py

The script builds a synthetic domain dataset from the specification below,
fits a scikit-learn polynomial ridge model and stores:

  ml/model.pkl      trained model + feature order
  ml/metrics.json   quality metrics and feature influence
"""
from __future__ import annotations

import json
import math
import pickle
import random
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

SPEC = {   'target': 'Predicted Expense',
    'formula': '0.78*predicted_revenue',
    'noise': 5000,
    'min': 0,
    'max': None,
    'features': [   {   'name': 'predicted_revenue',
                        'label': 'Predicted Revenue',
                        'type': 'money',
                        'min': 1000,
                        'max': 300000}]}

OUT = Path(__file__).resolve().parent
SAMPLES = 500
TRAIN_RATIO = 0.8
SEED = 42


def sample_value(rng: random.Random, feature: dict) -> float:
    if feature["type"] == "bool":
        return float(rng.randint(0, 1))
    return rng.uniform(feature["min"], feature["max"])


def build_dataset(spec: dict, seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    rng = random.Random(seed)
    rows, targets = [], []
    for _ in range(SAMPLES):
        row = [sample_value(rng, f) for f in spec["features"]]
        env = {f["name"]: row[i] for i, f in enumerate(spec["features"])}
        env["math"] = math
        value = eval(spec["formula"], {"__builtins__": {}}, env)  # noqa: S307 - trusted local formula
        value += rng.gauss(0, spec.get("noise", 1.0))
        if spec.get("min") is not None:
            value = max(value, spec["min"])
        if spec.get("max") is not None:
            value = min(value, spec["max"])
        rows.append(row)
        targets.append(value)
    return np.array(rows, dtype=float), np.array(targets, dtype=float)


def feature_influence(model: Pipeline, names: list[str]) -> list[dict]:
    coefficients = np.abs(model.named_steps["ridge"].coef_)
    terms = model.named_steps["poly"].get_feature_names_out(names)
    scores = {name: 0.0 for name in names}
    for term, coef in zip(terms, coefficients):
        for name in names:
            if name in term:
                scores[name] += float(coef)
    total = sum(scores.values()) or 1.0
    ordered = sorted(
        ({"name": name, "label": name, "importance": round(score / total, 4)} for name, score in scores.items()),
        key=lambda item: item["importance"],
        reverse=True,
    )
    labels = {f["name"]: f["label"] for f in SPEC["features"]}
    for item in ordered:
        item["label"] = labels.get(item["name"], item["name"])
    return ordered


def main() -> None:
    X, y = build_dataset(SPEC)
    split = int(len(X) * TRAIN_RATIO)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    model = Pipeline(
        [
            ("poly", PolynomialFeatures(degree=2, include_bias=False)),
            ("scale", StandardScaler()),
            ("ridge", Ridge(alpha=1.0)),
        ]
    )
    model.fit(X_train, y_train)
    predicted = model.predict(X_test)

    features = [
        {
            "name": f["name"],
            "label": f["label"],
            "type": f["type"],
            "min": f["min"],
            "max": f["max"],
        }
        for f in SPEC["features"]
    ]
    metrics = {
        "task": "regression",
        "target": SPEC["target"],
        "model": "Polynomial Ridge Regression (degree 2)",
        "n_samples": SAMPLES,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "r2": round(float(r2_score(y_test, predicted)), 4),
        "mae": round(float(mean_absolute_error(y_test, predicted)), 2),
        "rmse": round(float(mean_squared_error(y_test, predicted) ** 0.5), 2),
        "features": features,
        "importances": feature_influence(model, [f["name"] for f in SPEC["features"]]),
        "dataset": "synthetic domain data generated from the specification",
    }

    with (OUT / "model.pkl").open("wb") as handle:
        pickle.dump(
            {
                "model": model,
                "features": [f["name"] for f in SPEC["features"]],
                "model_name": metrics["model"],
            },
            handle,
        )
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"Target      : {metrics['target']}")
    print(f"R2 (holdout): {metrics['r2']}")
    print(f"MAE         : {metrics['mae']}")
    print(f"Saved       : {OUT / 'model.pkl'}")


if __name__ == "__main__":
    main()
