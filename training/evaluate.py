
"""
Actividad 3.1 - Ecosistema MLOps
Módulo: Evaluación independiente del modelo.

Dataset: Iris

Responsabilidades:
- Cargar el modelo previamente entrenado.
- Cargar los datos validados.
- Reproducir la partición entrenamiento/prueba.
- Evaluar el modelo.
- Calcular métricas de clasificación.
- Generar matriz de confusión.
- Guardar resultados y evidencias.
- Registrar la evaluación en MLflow.

Importante:
Este módulo NO entrena el modelo.
"""

from pathlib import Path
import json
import logging

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


# ============================================================
# 1. CONFIGURACIÓN GENERAL
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_ROOT / "data" / "processed" / "iris_validated.csv"
)

MODEL_PATH = (
    PROJECT_ROOT / "models" / "iris_model.joblib"
)

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

METRICS_PATH = ARTIFACTS_DIR / "evaluation_metrics.json"

CONFUSION_PATH = ARTIFACTS_DIR / "evaluation_confusion_matrix.json"

REPORT_PATH = ARTIFACTS_DIR / "evaluation_classification_report.json"

FEATURE_COLUMNS = [
    "sepal length (cm)",
    "sepal width (cm)",
    "petal length (cm)",
    "petal width (cm)"
]

TARGET_COLUMN = "target"

TEST_SIZE = 0.20
RANDOM_STATE = 42

EXPERIMENT_NAME = "Actividad_3_1_Iris_Classification"


# ============================================================
# 2. CONFIGURACIÓN DE LOGGING
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger(__name__)


# ============================================================
# 3. CARGA DE DATOS
# ============================================================

def load_data() -> pd.DataFrame:
    """Carga el dataset previamente validado."""

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"No se encontró el dataset: {DATA_PATH}"
        )

    dataframe = pd.read_csv(DATA_PATH)

    if dataframe.empty:
        raise ValueError("El dataset está vacío.")

    required_columns = FEATURE_COLUMNS + [TARGET_COLUMN]

    if list(dataframe.columns) != required_columns:
        raise ValueError(
            "La estructura del dataset no coincide con la esperada."
        )

    if dataframe.isnull().sum().sum() > 0:
        raise ValueError(
            "El dataset contiene valores nulos."
        )

    logger.info("Dataset validado cargado correctamente.")
    logger.info("Registros disponibles: %s", len(dataframe))

    return dataframe


# ============================================================
# 4. CARGA DEL MODELO
# ============================================================

def load_model():
    """Carga el modelo previamente entrenado."""

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"No se encontró el modelo: {MODEL_PATH}"
        )

    model = joblib.load(MODEL_PATH)

    logger.info("Modelo cargado correctamente.")

    return model


# ============================================================
# 5. PREPARACIÓN DEL CONJUNTO DE PRUEBA
# ============================================================

def prepare_test_data(dataframe: pd.DataFrame):
    """
    Reproduce la partición utilizada durante el entrenamiento.

    Debe mantenerse el mismo random_state, test_size
    y stratify utilizados en train.py.
    """

    X = dataframe[FEATURE_COLUMNS]
    y = dataframe[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    logger.info("Separación de datos finalizada.")
    logger.info("Registros de prueba: %s", len(X_test))

    return X_test, y_test


# ============================================================
# 6. EVALUACIÓN DEL MODELO
# ============================================================

def evaluate_model(model, X_test, y_test) -> dict:
    """Calcula las métricas de clasificación."""

    predictions = model.predict(X_test)

    metrics = {
        "accuracy": float(
            accuracy_score(y_test, predictions)
        ),
        "precision_macro": float(
            precision_score(
                y_test,
                predictions,
                average="macro",
                zero_division=0
            )
        ),
        "recall_macro": float(
            recall_score(
                y_test,
                predictions,
                average="macro",
                zero_division=0
            )
        ),
        "f1_macro": float(
            f1_score(
                y_test,
                predictions,
                average="macro",
                zero_division=0
            )
        )
    }

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1, 2]
    )

    report = classification_report(
        y_test,
        predictions,
        labels=[0, 1, 2],
        target_names=[
            "setosa",
            "versicolor",
            "virginica"
        ],
        output_dict=True,
        zero_division=0
    )

    logger.info("Evaluación finalizada.")
    logger.info("Accuracy: %.4f", metrics["accuracy"])
    logger.info(
        "Precision Macro: %.4f",
        metrics["precision_macro"]
    )
    logger.info(
        "Recall Macro: %.4f",
        metrics["recall_macro"]
    )
    logger.info(
        "F1 Macro: %.4f",
        metrics["f1_macro"]
    )

    return {
        "metrics": metrics,
        "confusion_matrix": matrix.tolist(),
        "classification_report": report
    }


# ============================================================
# 7. PERSISTENCIA DE RESULTADOS
# ============================================================

def save_evaluation(results: dict) -> None:
    """Guarda las métricas y evidencias de evaluación."""

    ARTIFACTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    with METRICS_PATH.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            results["metrics"],
            file,
            indent=4,
            ensure_ascii=False
        )

    with CONFUSION_PATH.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            results["confusion_matrix"],
            file,
            indent=4,
            ensure_ascii=False
        )

    with REPORT_PATH.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            results["classification_report"],
            file,
            indent=4,
            ensure_ascii=False
        )

    logger.info("Métricas guardadas: %s", METRICS_PATH)
    logger.info("Matriz de confusión guardada: %s", CONFUSION_PATH)
    logger.info("Reporte guardado: %s", REPORT_PATH)


# ============================================================
# 8. REGISTRO DE EVALUACIÓN EN MLFLOW
# ============================================================

def register_evaluation(results: dict) -> None:
    """Registra las métricas y evidencias en MLflow."""

    mlflow.set_tracking_uri(
        f"file://{PROJECT_ROOT / 'mlruns'}"
    )

    mlflow.set_experiment(EXPERIMENT_NAME)

    with mlflow.start_run(
        run_name="RandomForest_Independent_Evaluation"
    ):

        mlflow.set_tag(
            "stage",
            "independent_evaluation"
        )

        mlflow.set_tag(
            "dataset",
            "Iris"
        )

        mlflow.set_tag(
            "model_type",
            "RandomForestClassifier"
        )

        mlflow.log_params({
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,
            "test_records": 30
        })

        mlflow.log_metrics(
            results["metrics"]
        )

        mlflow.log_artifact(
            str(METRICS_PATH)
        )

        mlflow.log_artifact(
            str(CONFUSION_PATH)
        )

        mlflow.log_artifact(
            str(REPORT_PATH)
        )

        logger.info(
            "Evaluación registrada correctamente en MLflow."
        )


# ============================================================
# 9. EJECUCIÓN PRINCIPAL
# ============================================================

def main() -> None:

    try:

        logger.info("=" * 60)
        logger.info("INICIANDO EVALUACIÓN INDEPENDIENTE")
        logger.info("=" * 60)

        dataframe = load_data()

        model = load_model()

        X_test, y_test = prepare_test_data(
            dataframe
        )

        results = evaluate_model(
            model,
            X_test,
            y_test
        )

        save_evaluation(results)

        register_evaluation(results)

        logger.info("=" * 60)
        logger.info("EVALUACIÓN FINALIZADA CORRECTAMENTE")
        logger.info("=" * 60)

    except Exception:

        logger.exception(
            "ERROR DURANTE LA EVALUACIÓN"
        )

        raise


if __name__ == "__main__":
    main()
