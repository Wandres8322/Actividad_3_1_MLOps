
"""
============================================================
ACTIVIDAD 3.1 - ECOSISTEMA MLOPS
Módulo: Entrenamiento y trazabilidad del modelo.

Dataset: Iris (Scikit-learn)

Responsabilidades:
1. Carga de datos previamente validados.
2. Separación entrenamiento y prueba.
3. Entrenamiento del modelo Random Forest.
4. Evaluación del modelo.
5. Generación de métricas y matriz de confusión.
6. Persistencia del modelo.
7. Registro de experimentos mediante MLflow.
8. Registro del modelo con firma e input example.

Autor: Proyecto académico - Ciencia de Datos
============================================================
"""

from pathlib import Path
import json
import logging

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd

from mlflow.models import infer_signature

from sklearn.ensemble import RandomForestClassifier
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
    PROJECT_ROOT
    / "data"
    / "processed"
    / "iris_validated.csv"
)

MODEL_DIR = PROJECT_ROOT / "models"
ARTIFACT_DIR = PROJECT_ROOT / "artifacts"
MLFLOW_DIR = PROJECT_ROOT / "mlruns"

MODEL_PATH = MODEL_DIR / "iris_model.joblib"

METRICS_PATH = (
    ARTIFACT_DIR / "training_metrics.json"
)

CONFUSION_PATH = (
    ARTIFACT_DIR / "confusion_matrix.json"
)

REPORT_PATH = (
    ARTIFACT_DIR / "classification_report.json"
)

EXPERIMENT_NAME = "Actividad_3_1_Iris_Classification"

RANDOM_STATE = 42
TEST_SIZE = 0.20


FEATURE_COLUMNS = [
    "sepal length (cm)",
    "sepal width (cm)",
    "petal length (cm)",
    "petal width (cm)"
]

TARGET_COLUMN = "target"


# ============================================================
# 2. CONFIGURACIÓN DEL REGISTRO
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger(__name__)


# ============================================================
# 3. PREPARACIÓN DE DIRECTORIOS
# ============================================================

def create_directories() -> None:
    """Crea los directorios necesarios."""

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    MLFLOW_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("Directorios verificados correctamente.")


# ============================================================
# 4. CARGA Y VALIDACIÓN DE DATOS
# ============================================================

def load_data():
    """Carga el dataset previamente validado."""

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"No se encontró el dataset: {DATA_PATH}. "
            "Ejecute primero training/prepare.py"
        )

    dataframe = pd.read_csv(DATA_PATH)

    if dataframe.empty:
        raise ValueError("El dataset está vacío.")

    expected_columns = FEATURE_COLUMNS + [TARGET_COLUMN]

    if list(dataframe.columns) != expected_columns:
        raise ValueError(
            f"Columnas incorrectas: {list(dataframe.columns)}"
        )

    if dataframe.isnull().sum().sum() > 0:
        raise ValueError(
            "El dataset contiene valores nulos."
        )

    X = dataframe[FEATURE_COLUMNS].copy()
    y = dataframe[TARGET_COLUMN].copy()

    logger.info("Dataset cargado correctamente.")
    logger.info("Registros totales: %s", len(dataframe))
    logger.info("Número de características: %s", X.shape[1])

    return X, y


# ============================================================
# 5. SEPARACIÓN DE DATOS
# ============================================================

def split_data(X, y):
    """Separa los datos en entrenamiento y prueba."""

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    logger.info("Separación de datos finalizada.")
    logger.info("Registros de entrenamiento: %s", len(X_train))
    logger.info("Registros de prueba: %s", len(X_test))

    return X_train, X_test, y_train, y_test


# ============================================================
# 6. CONSTRUCCIÓN DEL MODELO
# ============================================================

def build_model():
    """Construye el clasificador Random Forest."""

    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=RANDOM_STATE,
        class_weight=None,
        n_jobs=-1
    )

    logger.info("Modelo Random Forest construido.")

    return model


# ============================================================
# 7. ENTRENAMIENTO
# ============================================================

def train_model(model, X_train, y_train):
    """Entrena el modelo de clasificación."""

    logger.info("INICIANDO ENTRENAMIENTO DEL MODELO")

    model.fit(X_train, y_train)

    logger.info("Entrenamiento finalizado correctamente.")

    return model


# ============================================================
# 8. EVALUACIÓN DEL MODELO
# ============================================================

def evaluate_model(model, X_test, y_test):
    """Calcula las métricas de evaluación."""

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
    logger.info("F1 Macro: %.4f", metrics["f1_macro"])

    return metrics, matrix, report


# ============================================================
# 9. PERSISTENCIA DE RESULTADOS
# ============================================================

def save_results(model, metrics, matrix, report):
    """Guarda el modelo y los resultados de evaluación."""

    joblib.dump(model, MODEL_PATH)

    with METRICS_PATH.open("w", encoding="utf-8") as file:
        json.dump(
            metrics,
            file,
            indent=4,
            ensure_ascii=False
        )

    with CONFUSION_PATH.open("w", encoding="utf-8") as file:
        json.dump(
            matrix.tolist(),
            file,
            indent=4,
            ensure_ascii=False
        )

    with REPORT_PATH.open("w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )

    logger.info("Modelo guardado: %s", MODEL_PATH)
    logger.info("Métricas guardadas: %s", METRICS_PATH)
    logger.info("Matriz de confusión guardada: %s", CONFUSION_PATH)
    logger.info("Reporte guardado: %s", REPORT_PATH)


# ============================================================
# 10. REGISTRO DE EXPERIMENTOS CON MLFLOW
# ============================================================

def track_experiment(
    model,
    X_train,
    metrics
):
    """Registra parámetros, métricas y modelo en MLflow."""

    mlflow.set_tracking_uri(MLFLOW_DIR.as_uri())

    mlflow.set_experiment(EXPERIMENT_NAME)

    params = {
        "model_type": "RandomForestClassifier",
        "n_estimators": 100,
        "max_depth": "None",
        "min_samples_split": 2,
        "min_samples_leaf": 1,
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "training_records": len(X_train),
        "features": len(FEATURE_COLUMNS)
    }

    with mlflow.start_run(
        run_name="RandomForest_Baseline"
    ) as run:

        logger.info("Iniciando registro del experimento.")

        # Registrar parámetros
        mlflow.log_params(params)

        # Registrar métricas
        mlflow.log_metrics(metrics)

        # Preparar ejemplo de entrada
        input_example = X_train.head(5)

        # Generar predicciones de ejemplo
        output_example = model.predict(input_example)

        # Inferir firma del modelo
        signature = infer_signature(
            input_example,
            output_example
        )

        # Registrar modelo con firma y ejemplo
        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="iris_random_forest",
            signature=signature,
            input_example=input_example
        )

        # Registrar artefactos
        mlflow.log_artifact(str(METRICS_PATH))
        mlflow.log_artifact(str(CONFUSION_PATH))
        mlflow.log_artifact(str(REPORT_PATH))

        logger.info("Experimento registrado correctamente.")
        logger.info("MLflow Run ID: %s", run.info.run_id)

        return run.info.run_id


# ============================================================
# 11. EJECUCIÓN PRINCIPAL
# ============================================================

def main() -> None:
    """Ejecuta el pipeline completo de entrenamiento."""

    try:

        logger.info("=" * 60)
        logger.info("INICIANDO PIPELINE DE ENTRENAMIENTO")
        logger.info("=" * 60)

        # 1. Preparar directorios
        create_directories()

        # 2. Cargar datos
        X, y = load_data()

        # 3. Separar datos
        X_train, X_test, y_train, y_test = split_data(X, y)

        # 4. Construir modelo
        model = build_model()

        # 5. Entrenar
        model = train_model(
            model,
            X_train,
            y_train
        )

        # 6. Evaluar
        metrics, matrix, report = evaluate_model(
            model,
            X_test,
            y_test
        )

        # 7. Guardar resultados
        save_results(
            model,
            metrics,
            matrix,
            report
        )

        # 8. Registrar en MLflow
        run_id = track_experiment(
            model,
            X_train,
            metrics
        )

        logger.info("=" * 60)
        logger.info("PIPELINE DE ENTRENAMIENTO FINALIZADO")
        logger.info("Accuracy: %.4f", metrics["accuracy"])
        logger.info("F1 Macro: %.4f", metrics["f1_macro"])
        logger.info("MLflow Run ID: %s", run_id)
        logger.info("=" * 60)

    except Exception:
        logger.exception(
            "ERROR DURANTE EL ENTRENAMIENTO"
        )
        raise


# ============================================================
# 12. PUNTO DE ENTRADA
# ============================================================

if __name__ == "__main__":
    main()
