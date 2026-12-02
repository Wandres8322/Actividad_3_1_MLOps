
"""
Actividad 3.1 - Ecosistema MLOps
Pruebas de persistencia e inferencia del modelo.
"""

from pathlib import Path

import joblib
import numpy as np
from sklearn.datasets import load_iris


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "iris_model.joblib"


def test_model_exists():
    """Comprueba que el modelo esté almacenado."""
    assert MODEL_PATH.exists()


def test_model_can_be_loaded():
    """Comprueba que el modelo pueda cargarse."""
    model = joblib.load(MODEL_PATH)
    assert model is not None


def test_model_prediction():
    """Comprueba que el modelo genere predicciones válidas."""

    model = joblib.load(MODEL_PATH)

    iris = load_iris(as_frame=True)
    sample = iris.data.iloc[:5]

    predictions = model.predict(sample)

    assert len(predictions) == 5
    assert set(predictions).issubset({0, 1, 2})


def test_model_prediction_probability():
    """Comprueba las probabilidades de clasificación."""

    model = joblib.load(MODEL_PATH)

    iris = load_iris(as_frame=True)
    sample = iris.data.iloc[:5]

    probabilities = model.predict_proba(sample)

    assert probabilities.shape == (5, 3)
    assert np.allclose(probabilities.sum(axis=1), 1.0)
    assert np.all(probabilities >= 0)
    assert np.all(probabilities <= 1)
