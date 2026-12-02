
"""
Actividad 3.1 - Ecosistema MLOps
Pruebas automatizadas del módulo de evaluación.

Responsabilidades:
- Validar el cálculo de métricas.
- Comprobar la matriz de confusión.
- Validar el reporte de clasificación.
- Verificar los rangos de las métricas.
- Comprobar la persistencia de resultados.
"""

import json

import numpy as np
import pandas as pd
import pytest

from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from training.evaluate import (
    evaluate_model,
    save_evaluation
)


# ============================================================
# 1. CONFIGURACIÓN DE PRUEBAS
# ============================================================

@pytest.fixture
def evaluation_data():
    """Prepara datos de prueba reproducibles."""

    iris = load_iris(as_frame=True)

    X = iris.data
    y = iris.target

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    model.fit(X_train, y_train)

    return model, X_test, y_test


# ============================================================
# 2. PRUEBAS DE MÉTRICAS
# ============================================================

def test_evaluation_returns_all_metrics(evaluation_data):
    """Comprueba que se calculen las cuatro métricas."""

    model, X_test, y_test = evaluation_data

    results = evaluate_model(model, X_test, y_test)

    metrics = results["metrics"]

    expected_metrics = {
        "accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro"
    }

    assert set(metrics.keys()) == expected_metrics


def test_metrics_are_within_valid_range(evaluation_data):
    """Comprueba que las métricas estén entre 0 y 1."""

    model, X_test, y_test = evaluation_data

    results = evaluate_model(model, X_test, y_test)

    for metric, value in results["metrics"].items():

        assert isinstance(value, float), metric
        assert 0.0 <= value <= 1.0, metric


# ============================================================
# 3. PRUEBAS DE MATRIZ DE CONFUSIÓN
# ============================================================

def test_confusion_matrix_dimensions(evaluation_data):
    """Comprueba las dimensiones de la matriz."""

    model, X_test, y_test = evaluation_data

    results = evaluate_model(model, X_test, y_test)

    matrix = np.array(
        results["confusion_matrix"]
    )

    assert matrix.shape == (3, 3)


def test_confusion_matrix_has_valid_counts(evaluation_data):
    """Comprueba que la matriz tenga conteos válidos."""

    model, X_test, y_test = evaluation_data

    results = evaluate_model(model, X_test, y_test)

    matrix = np.array(
        results["confusion_matrix"]
    )

    assert np.all(matrix >= 0)
    assert np.issubdtype(matrix.dtype, np.integer)
    assert matrix.sum() == len(y_test)


# ============================================================
# 4. PRUEBAS DEL REPORTE DE CLASIFICACIÓN
# ============================================================

def test_classification_report_contains_all_classes(
    evaluation_data
):
    """Comprueba que estén presentes las tres clases."""

    model, X_test, y_test = evaluation_data

    results = evaluate_model(model, X_test, y_test)

    report = results["classification_report"]

    expected_classes = {
        "setosa",
        "versicolor",
        "virginica"
    }

    assert expected_classes.issubset(report.keys())


# ============================================================
# 5. PRUEBAS DE PERSISTENCIA
# ============================================================

def test_save_evaluation_creates_artifacts(
    evaluation_data,
    tmp_path,
    monkeypatch
):
    """Comprueba que los tres archivos JSON se generen."""

    import training.evaluate as evaluation_module

    model, X_test, y_test = evaluation_data

    results = evaluate_model(model, X_test, y_test)

    monkeypatch.setattr(
        evaluation_module,
        "ARTIFACTS_DIR",
        tmp_path
    )

    monkeypatch.setattr(
        evaluation_module,
        "METRICS_PATH",
        tmp_path / "evaluation_metrics.json"
    )

    monkeypatch.setattr(
        evaluation_module,
        "CONFUSION_PATH",
        tmp_path / "evaluation_confusion_matrix.json"
    )

    monkeypatch.setattr(
        evaluation_module,
        "REPORT_PATH",
        tmp_path / "evaluation_classification_report.json"
    )

    save_evaluation(results)

    assert evaluation_module.METRICS_PATH.exists()
    assert evaluation_module.CONFUSION_PATH.exists()
    assert evaluation_module.REPORT_PATH.exists()

    # Comprobar que los archivos contienen JSON válido.

    with evaluation_module.METRICS_PATH.open(
        encoding="utf-8"
    ) as file:

        metrics = json.load(file)

    assert "accuracy" in metrics

    with evaluation_module.CONFUSION_PATH.open(
        encoding="utf-8"
    ) as file:

        matrix = json.load(file)

    assert len(matrix) == 3

    with evaluation_module.REPORT_PATH.open(
        encoding="utf-8"
    ) as file:

        report = json.load(file)

    assert "setosa" in report
python -m pytest tests/test_evaluation.py -v