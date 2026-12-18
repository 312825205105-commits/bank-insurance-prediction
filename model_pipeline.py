"""Model training and evaluation for the insurance purchase dashboard."""

from __future__ import annotations

from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

FEATURES = ["Age", "EstimatedSalary"]
TARGET = "Purchased"


def load_dataset(path: str) -> pd.DataFrame:
    """Load and validate the columns required by the app."""
    data = pd.read_csv(path)
    required = FEATURES + [TARGET]
    missing = [column for column in required if column not in data.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {', '.join(missing)}")
    data = data[required].copy()
    if data.isnull().any().any():
        raise ValueError("Dataset contains missing values in required columns.")
    return data


def _model_searches() -> dict[str, tuple[Pipeline, dict[str, list[Any]]]]:
    """Return each classifier with leakage-safe preprocessing and search space."""
    sklearn_version = tuple(int(part) for part in sklearn.__version__.split(".")[:2])
    if sklearn_version >= (1, 10):
        logistic_parameters = {"classifier__alpha": [10, 1, 0.1]}
    else:
        logistic_parameters = {"classifier__C": [0.1, 1, 10]}

    if sklearn_version >= (1, 9):
        svm_classifier = CalibratedClassifierCV(
            estimator=SVC(random_state=42),
            method="sigmoid",
            cv=3,
            ensemble=False,
        )
        svm_parameters = {
            "classifier__estimator__C": [0.5, 1, 5],
            "classifier__estimator__kernel": ["linear", "rbf"],
        }
    else:
        svm_classifier = SVC(probability=True, random_state=42)
        svm_parameters = {
            "classifier__C": [0.5, 1, 5],
            "classifier__kernel": ["linear", "rbf"],
        }

    return {
        "Logistic Regression": (
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("classifier", LogisticRegression(max_iter=2000, random_state=42)),
                ]
            ),
            logistic_parameters,
        ),
        "K-Nearest Neighbors": (
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("classifier", KNeighborsClassifier()),
                ]
            ),
            {
                "classifier__n_neighbors": [3, 5, 7, 9],
                "classifier__weights": ["uniform", "distance"],
            },
        ),
        "Support Vector Machine": (
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("classifier", svm_classifier),
                ]
            ),
            svm_parameters,
        ),
        "Decision Tree": (
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("classifier", DecisionTreeClassifier(random_state=42)),
                ]
            ),
            {
                "classifier__max_depth": [2, 3, 5, None],
                "classifier__min_samples_leaf": [1, 3, 5],
            },
        ),
        "Random Forest": (
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("classifier", RandomForestClassifier(random_state=42)),
                ]
            ),
            {
                "classifier__n_estimators": [100, 200],
                "classifier__max_depth": [3, 5, None],
                "classifier__min_samples_leaf": [1, 3],
            },
        ),
    }


def train_and_evaluate(data: pd.DataFrame) -> dict[str, Any]:
    """Split, tune, and evaluate all classifiers, then select a balanced winner."""
    X = data[FEATURES]
    y = data[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y,
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    models: dict[str, Pipeline] = {}
    rows: list[dict[str, Any]] = []

    for name, (pipeline, parameters) in _model_searches().items():
        search = GridSearchCV(
            pipeline,
            parameters,
            cv=cv,
            scoring="accuracy",
            n_jobs=-1,
            refit=True,
        )
        started = perf_counter()
        search.fit(X_train, y_train)
        training_time = perf_counter() - started
        model = search.best_estimator_
        train_predictions = model.predict(X_train)
        test_predictions = model.predict(X_test)
        probabilities = model.predict_proba(X_test)[:, 1]
        train_accuracy = accuracy_score(y_train, train_predictions)
        test_accuracy = accuracy_score(y_test, test_predictions)

        models[name] = model
        rows.append(
            {
                "Model": name,
                "Training Accuracy": train_accuracy,
                "Testing Accuracy": test_accuracy,
                "Cross-Validation Accuracy": search.best_score_,
                "Precision": precision_score(y_test, test_predictions, zero_division=0),
                "Recall": recall_score(y_test, test_predictions, zero_division=0),
                "F1-Score": f1_score(y_test, test_predictions, zero_division=0),
                "ROC-AUC": roc_auc_score(y_test, probabilities),
                "Training Time (s)": training_time,
                "Accuracy Gap": abs(train_accuracy - test_accuracy),
                "Confusion Matrix": confusion_matrix(y_test, test_predictions).tolist(),
                "Best Parameters": search.best_params_,
            }
        )

    metrics = pd.DataFrame(rows)
    # Reward held-out performance and cross-validation while penalizing overfit.
    metrics["Selection Score"] = (
        0.35 * metrics["Testing Accuracy"]
        + 0.30 * metrics["F1-Score"]
        + 0.20 * metrics["Cross-Validation Accuracy"]
        + 0.15 * (1 - metrics["Accuracy Gap"].clip(upper=1))
    )
    optimal_model_name = metrics.loc[metrics["Selection Score"].idxmax(), "Model"]

    return {
        "models": models,
        "metrics": metrics,
        "optimal_model_name": optimal_model_name,
        "optimal_model": models[optimal_model_name],
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
    }
