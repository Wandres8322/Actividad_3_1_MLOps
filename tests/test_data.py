
"""
Actividad 3.1 - Ecosistema MLOps
Módulo: Pruebas automatizadas de calidad de datos.

Responsabilidades:
- Validar la versión del contrato.
- Verificar estructura del dataset.
- Comprobar cantidad de registros y características.
- Validar valores nulos.
- Verificar tipos de datos.
- Comprobar rangos de medición.
- Validar etiquetas objetivo.
- Analizar distribución de clases.
- Verificar política de duplicados.
"""

from pathlib import Path
import json

import pandas as pd
import pytest


# ============================================================
# 1. CONFIGURACIÓN GENERAL
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CONTRACT_PATH = PROJECT_ROOT / "configs" / "data_contract.json"

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "iris_validated.csv"
)


# ============================================================
# 2. FIXTURES
# ============================================================

@pytest.fixture(scope="module")
def contract():
    """Carga el contrato de datos."""

    with CONTRACT_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


@pytest.fixture(scope="module")
def dataframe():
    """Carga el dataset previamente validado."""

    return pd.read_csv(DATA_PATH)


# ============================================================
# 3. PRUEBAS DEL CONTRATO
# ============================================================

def test_contract_version(contract):
    """Verifica la versión del contrato."""

    assert contract["contract_version"] == "1.1.0"


# ============================================================
# 4. PRUEBAS ESTRUCTURALES
# ============================================================

def test_expected_number_of_features(contract):
    """Comprueba la cantidad de características."""

    assert len(contract["features"]) == 4


def test_dataset_columns(dataframe, contract):
    """Comprueba nombres y orden de las columnas."""

    expected_columns = (
        list(contract["features"].keys())
        + [contract["target_column"]]
    )

    assert list(dataframe.columns) == expected_columns


def test_dataset_not_empty(dataframe):
    """Verifica que el dataset contenga registros."""

    assert not dataframe.empty


def test_expected_record_count(dataframe, contract):
    """Comprueba la cantidad esperada de registros."""

    assert len(dataframe) == contract["expected_records"]


# ============================================================
# 5. PRUEBAS DE CALIDAD
# ============================================================

def test_no_missing_values(dataframe, contract):
    """Verifica la política de valores nulos."""

    allow_missing = contract["quality_rules"][
        "allow_missing_values"
    ]

    if not allow_missing:
        assert dataframe.isnull().sum().sum() == 0


def test_numeric_features(dataframe, contract):
    """Comprueba que las características sean numéricas."""

    for column in contract["features"]:
        assert pd.api.types.is_numeric_dtype(
            dataframe[column]
        )


def test_positive_measurements(dataframe, contract):
    """Verifica que las mediciones sean positivas."""

    require_positive = contract["quality_rules"][
        "require_positive_measurements"
    ]

    if require_positive:
        for column in contract["features"]:
            assert (dataframe[column] > 0).all()


# ============================================================
# 6. PRUEBAS DE VARIABLE OBJETIVO
# ============================================================

def test_valid_target_values(dataframe, contract):
    """Comprueba que las etiquetas estén permitidas."""

    target_column = contract["target_column"]

    allowed_values = set(
        contract["target"]["allowed_values"]
    )

    observed_values = set(
        dataframe[target_column].unique()
    )

    assert observed_values.issubset(allowed_values)


def test_target_distribution(dataframe, contract):
    """Comprueba la distribución de las clases."""

    target_column = contract["target_column"]

    allowed_values = set(
        contract["target"]["allowed_values"]
    )

    observed_values = set(
        dataframe[target_column].unique()
    )

    assert observed_values == allowed_values

    distribution = dataframe[target_column].value_counts()

    for class_value in allowed_values:
        assert distribution[class_value] > 0


# ============================================================
# 7. PRUEBAS DE DUPLICADOS
# ============================================================

def test_duplicate_policy(dataframe, contract):
    """Verifica la política de registros duplicados."""

    allow_duplicates = contract["quality_rules"][
        "allow_duplicates"
    ]

    duplicate_count = int(
        dataframe.duplicated().sum()
    )

    if not allow_duplicates:
        assert duplicate_count == 0
    else:
        assert duplicate_count >= 0

