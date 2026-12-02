
"""
Actividad 3.1 - Ecosistema MLOps
Módulo: Preparación y validación de datos.

Dataset: Iris (Scikit-learn)

Responsabilidades:
- Adquisición reproducible.
- Lectura del contrato de datos.
- Validación estructural.
- Validación de calidad.
- Análisis de duplicados.
- Análisis de distribución de clases.
- Persistencia de datos.
- Generación de evidencias.
"""

from pathlib import Path
from datetime import datetime, timezone
import json
import logging

import pandas as pd
from sklearn.datasets import load_iris


# ============================================================
# 1. CONFIGURACIÓN GENERAL
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CONTRACT_PATH = PROJECT_ROOT / "configs" / "data_contract.json"

# Configuración de logging
LOG_DIR = PROJECT_ROOT / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(
            LOG_DIR / "data_preparation.log",
            encoding="utf-8"
        )
    ],
    force=True
)

logger = logging.getLogger(__name__)


# ============================================================
# 2. CARGA DEL CONTRATO
# ============================================================

def load_contract() -> dict:
    """Carga el contrato de datos desde un archivo JSON."""

    if not CONTRACT_PATH.exists():
        raise FileNotFoundError(
            f"No se encontró el contrato: {CONTRACT_PATH}"
        )

    with CONTRACT_PATH.open("r", encoding="utf-8") as file:
        contract = json.load(file)

    required_keys = [
        "contract_name",
        "contract_version",
        "expected_records",
        "expected_columns",
        "target_column",
        "features",
        "target",
        "quality_rules",
        "preprocessing",
        "output"
    ]

    missing_keys = [
        key for key in required_keys
        if key not in contract
    ]

    if missing_keys:
        raise ValueError(
            f"Faltan campos obligatorios en el contrato: {missing_keys}"
        )

    logger.info(
        "Contrato cargado: %s | Versión: %s",
        contract["contract_name"],
        contract["contract_version"]
    )

    return contract


# ============================================================
# 3. ADQUISICIÓN DE DATOS
# ============================================================

def acquire_data() -> pd.DataFrame:
    """Adquiere el dataset Iris desde Scikit-learn."""

    dataset = load_iris(as_frame=True)

    dataframe = dataset.frame.copy()

    logger.info("Dataset Iris adquirido correctamente.")
    logger.info("Dimensiones iniciales: %s", dataframe.shape)

    return dataframe


# ============================================================
# 4. VALIDACIÓN ESTRUCTURAL
# ============================================================

def validate_structure(
    dataframe: pd.DataFrame,
    contract: dict
) -> None:
    """Valida columnas, dimensiones y tipos según el contrato."""

    expected_features = list(contract["features"].keys())
    target_column = contract["target_column"]

    expected_columns = expected_features + [target_column]

    quality_rules = contract["quality_rules"]

    if dataframe.empty:
        raise ValueError("El dataset está vacío.")

    # Validar cantidad de columnas
    expected_count = contract["expected_columns"]

    if len(dataframe.columns) != expected_count:
        raise ValueError(
            f"Número de columnas incorrecto. "
            f"Esperadas: {expected_count}. "
            f"Encontradas: {len(dataframe.columns)}."
        )

    # Validar nombres y orden de columnas
    if quality_rules["validate_column_order"]:

        if list(dataframe.columns) != expected_columns:
            raise ValueError(
                f"Columnas u orden incorrectos. "
                f"Esperadas: {expected_columns}. "
                f"Encontradas: {list(dataframe.columns)}."
            )

    else:
        if set(dataframe.columns) != set(expected_columns):
            raise ValueError(
                "Las columnas del dataset no coinciden con el contrato."
            )

    # Validar tipos de datos
    if quality_rules["validate_numeric_types"]:

        for column, rules in contract["features"].items():

            column_type = rules["type"]

            if column_type == "float":
                valid_type = pd.api.types.is_float_dtype(
                    dataframe[column]
                )

            elif column_type == "integer":
                valid_type = pd.api.types.is_integer_dtype(
                    dataframe[column]
                )

            else:
                raise ValueError(
                    f"Tipo no soportado en contrato: {column_type}"
                )

            if not valid_type:
                raise TypeError(
                    f"La columna '{column}' debe ser de tipo "
                    f"{column_type}."
                )

        target_type = contract["target"]["type"]

        if target_type == "integer":
            valid_target_type = pd.api.types.is_integer_dtype(
                dataframe[target_column]
            )

        elif target_type == "float":
            valid_target_type = pd.api.types.is_float_dtype(
                dataframe[target_column]
            )

        else:
            raise ValueError(
                f"Tipo objetivo no soportado: {target_type}"
            )

        if not valid_target_type:
            raise TypeError(
                f"La variable objetivo '{target_column}' "
                f"debe ser de tipo {target_type}."
            )

    logger.info("Validación estructural superada.")


# ============================================================
# 5. VALIDACIÓN DE CALIDAD
# ============================================================

def validate_quality(
    dataframe: pd.DataFrame,
    contract: dict
) -> dict:
    """Ejecuta las reglas de calidad definidas en el contrato."""

    features = contract["features"]
    target_column = contract["target_column"]
    target_rules = contract["target"]
    quality_rules = contract["quality_rules"]

    validation_results = {}

    # --------------------------------------------------------
    # 5.1 Valores nulos
    # --------------------------------------------------------

    null_counts = dataframe.isnull().sum().to_dict()

    total_missing = int(sum(null_counts.values()))

    for column, rules in features.items():

        if not rules["nullable"] and dataframe[column].isnull().any():
            raise ValueError(
                f"La columna '{column}' no permite valores nulos."
            )

    if not target_rules["nullable"]:
        if dataframe[target_column].isnull().any():
            raise ValueError(
                "La variable objetivo no permite valores nulos."
            )

    if not quality_rules["allow_missing_values"] and total_missing > 0:
        raise ValueError(
            f"Se encontraron valores nulos: {null_counts}"
        )

    validation_results["missing_values"] = "PASSED"

    # --------------------------------------------------------
    # 5.2 Registros duplicados
    # --------------------------------------------------------

    duplicate_count = int(dataframe.duplicated().sum())

    if not quality_rules["allow_duplicates"] and duplicate_count > 0:
        raise ValueError(
            f"Se encontraron {duplicate_count} registros duplicados."
        )

    validation_results["duplicates"] = "PASSED"

    # --------------------------------------------------------
    # 5.3 Rangos de características
    # --------------------------------------------------------

    feature_ranges = {}

    if quality_rules["validate_feature_ranges"]:

        for column, rules in features.items():

            minimum = rules["minimum"]
            maximum = rules["maximum"]

            observed_minimum = float(dataframe[column].min())
            observed_maximum = float(dataframe[column].max())

            if observed_minimum < minimum:
                raise ValueError(
                    f"Valores inferiores al mínimo permitido "
                    f"en '{column}'."
                )

            if observed_maximum > maximum:
                raise ValueError(
                    f"Valores superiores al máximo permitido "
                    f"en '{column}'."
                )

            feature_ranges[column] = {
                "minimum": observed_minimum,
                "maximum": observed_maximum,
                "allowed_minimum": minimum,
                "allowed_maximum": maximum
            }

    validation_results["feature_ranges"] = "PASSED"

    # --------------------------------------------------------
    # 5.4 Mediciones positivas
    # --------------------------------------------------------

    if quality_rules["require_positive_measurements"]:

        for column in features:

            if (dataframe[column] <= 0).any():
                raise ValueError(
                    f"Se encontraron mediciones no positivas "
                    f"en '{column}'."
                )

    validation_results["positive_measurements"] = "PASSED"

    # --------------------------------------------------------
    # 5.5 Valores permitidos de la variable objetivo
    # --------------------------------------------------------

    if quality_rules["validate_target_values"]:

        allowed_values = set(target_rules["allowed_values"])

        observed_values = set(
            dataframe[target_column].dropna().unique()
        )

        invalid_values = observed_values - allowed_values

        if invalid_values:
            raise ValueError(
                f"Valores no permitidos en target: {invalid_values}"
            )

    validation_results["target_values"] = "PASSED"

    # --------------------------------------------------------
    # 5.6 Cantidad de registros
    # --------------------------------------------------------

    if quality_rules["validate_record_count"]:

        expected_records = contract["expected_records"]
        actual_records = len(dataframe)

        if actual_records != expected_records:
            raise ValueError(
                f"Cantidad de registros incorrecta. "
                f"Esperados: {expected_records}. "
                f"Encontrados: {actual_records}."
            )

    validation_results["record_count"] = "PASSED"

    # --------------------------------------------------------
    # 5.7 Distribución de clases
    # --------------------------------------------------------

    class_distribution = (
        dataframe[target_column]
        .value_counts()
        .sort_index()
        .to_dict()
    )

    # --------------------------------------------------------
    # 5.8 Construcción del informe
    # --------------------------------------------------------

    report = {
        "contract_name": contract["contract_name"],
        "contract_version": contract["contract_version"],
        "dataset": contract["dataset"],
        "execution_timestamp": datetime.now(
            timezone.utc
        ).isoformat(),

        "total_records": int(len(dataframe)),
        "total_features": len(features),
        "total_columns": int(dataframe.shape[1]),

        "missing_values": {
            key: int(value)
            for key, value in null_counts.items()
        },

        "duplicate_records": duplicate_count,

        "feature_ranges": feature_ranges,

        "class_distribution": {
            str(key): int(value)
            for key, value in class_distribution.items()
        },

        "validation_results": validation_results,
        "quality_validation": "PASSED"
    }

    logger.info("Validación de calidad superada.")
    logger.info("Duplicados identificados: %s", duplicate_count)
    logger.info("Distribución de clases: %s", class_distribution)

    return report


# ============================================================
# 6. PERSISTENCIA DE DATOS Y EVIDENCIAS
# ============================================================

def save_artifacts(
    dataframe: pd.DataFrame,
    report: dict,
    contract: dict
) -> None:
    """Guarda los datasets y el informe de calidad."""

    output_config = contract["output"]
    preprocessing = contract["preprocessing"]

    raw_path = PROJECT_ROOT / output_config["raw_dataset"]
    processed_path = PROJECT_ROOT / output_config["processed_dataset"]
    report_path = PROJECT_ROOT / output_config["quality_report"]

    # Crear directorios necesarios
    for path in [raw_path, processed_path, report_path]:
        path.parent.mkdir(parents=True, exist_ok=True)

    # Conservar dataset original
    if preprocessing["preserve_original_data"]:
        dataframe.to_csv(raw_path, index=False)

    # Aplicar política de eliminación de duplicados
    processed_dataframe = dataframe.copy()

    if preprocessing["remove_duplicates"]:
        processed_dataframe = processed_dataframe.drop_duplicates()

    # Las transformaciones que necesitan parámetros adicionales
    # no deben activarse sin implementar su estrategia.
    if preprocessing["handle_missing_values"]:
        raise NotImplementedError(
            "Debe definirse una estrategia de tratamiento "
            "de valores nulos antes de activarla."
        )

    if preprocessing["scaling"]:
        raise NotImplementedError(
            "Debe definirse un método de escalado antes de activarlo."
        )

    processed_dataframe.to_csv(processed_path, index=False)

    # Actualizar información de persistencia
    report["persistence"] = {
        "raw_dataset": (
            str(raw_path.relative_to(PROJECT_ROOT))
            if preprocessing["preserve_original_data"]
            else None
        ),
        "processed_dataset": str(
            processed_path.relative_to(PROJECT_ROOT)
        ),
        "processed_records": int(len(processed_dataframe)),
        "duplicate_removal_enabled": preprocessing["remove_duplicates"]
    }

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )

    logger.info("Dataset original guardado: %s", raw_path)
    logger.info("Dataset procesado guardado: %s", processed_path)
    logger.info("Informe de calidad guardado: %s", report_path)


# ============================================================
# 7. EJECUCIÓN PRINCIPAL
# ============================================================

def main() -> None:
    """Ejecuta el pipeline completo de preparación."""

    try:

        logger.info("=" * 60)
        logger.info("INICIANDO PIPELINE DE PREPARACIÓN")
        logger.info("=" * 60)

        # Cargar configuración
        contract = load_contract()

        # Adquirir datos
        dataframe = acquire_data()

        # Validar estructura
        validate_structure(dataframe, contract)

        # Validar calidad
        report = validate_quality(dataframe, contract)

        # Guardar datos y evidencias
        save_artifacts(dataframe, report, contract)

        logger.info("=" * 60)
        logger.info("PIPELINE FINALIZADO CORRECTAMENTE")
        logger.info("=" * 60)

    except Exception:
        logger.exception("ERROR DURANTE LA EJECUCIÓN DEL PIPELINE")
        raise


if __name__ == "__main__":
    main()
