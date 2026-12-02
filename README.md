# Ecosistema MLOps – Clasificación del Dataset Iris

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python)
![Scikit--learn](https://img.shields.io/badge/Scikit--learn-Machine%20Learning-orange?logo=scikitlearn)
![MLflow](https://img.shields.io/badge/MLflow-Experiment%20Tracking-blue?logo=mlflow)
![Pytest](https://img.shields.io/badge/Tests-Pytest-green?logo=pytest)
![GitHub](https://img.shields.io/badge/Version%20Control-GitHub-black?logo=github)

Implementación de un ecosistema MLOps reproducible para clasificación del dataset Iris, integrando adquisición y validación de datos, entrenamiento de modelos, evaluación independiente, seguimiento de experimentos con MLflow y pruebas automatizadas.

---

## 1. Descripción del proyecto

Este proyecto desarrolla una línea de trabajo reproducible para el ciclo de vida de un modelo de Machine Learning, aplicando principios de MLOps (Machine Learning Operations).

Se utiliza el dataset Iris de Scikit-learn para construir un sistema de clasificación supervisada capaz de identificar tres especies de flores a partir de cuatro características morfológicas.

El ecosistema contempla procesos de:

- Adquisición reproducible de datos.
- Validación estructural y de calidad.
- Definición de contratos de datos.
- Entrenamiento y persistencia del modelo.
- Evaluación mediante métricas de clasificación.
- Seguimiento de experimentos con MLflow.
- Generación de artefactos y reportes.
- Pruebas automatizadas con Pytest.
- Estructuración de componentes para inferencia mediante API.

## 2. Objetivos

### Objetivo general

Implementar un ecosistema MLOps reproducible que permita gestionar, entrenar, evaluar, validar y documentar un modelo de clasificación, garantizando trazabilidad y control sobre los diferentes componentes del ciclo de vida de Machine Learning.

### Objetivos específicos

1. Implementar un proceso automatizado de adquisición y validación de datos.
2. Establecer un contrato de datos para controlar la estructura y calidad del dataset.
3. Desarrollar un pipeline de entrenamiento reproducible.
4. Evaluar el rendimiento del modelo mediante métricas estadísticas.
5. Integrar MLflow para el seguimiento de experimentos y almacenamiento de modelos.
6. Implementar pruebas automatizadas para verificar la integridad de los datos, el modelo y los resultados de evaluación.

## 3. Dataset

**Dataset:** Iris

**Fuente:** Scikit-learn (`sklearn.datasets.load_iris`).

Características:

| Característica | Descripción |
|---|---|
| Registros | 150 |
| Variables predictoras | 4 |
| Variable objetivo | target |
| Clases | 3 |
| Tipo de problema | Clasificación multiclase |

### Variables predictoras

- Sepal length (cm).
- Sepal width (cm).
- Petal length (cm).
- Petal width (cm).

### Clases objetivo

- 0: Setosa.
- 1: Versicolor.
- 2: Virginica.

## 4. Arquitectura del proyecto

El ecosistema se organiza en módulos independientes para facilitar el mantenimiento, la trazabilidad y la reproducibilidad.

```text
Actividad_3_1_MLOps/
│
├── app/
│   ├── __init__.py
│   ├── main.py
│   ├── model_loader.py
│   └── schemas.py
│
├── artifacts/
│   ├── classification_report.json
│   ├── confusion_matrix.json
│   ├── data_quality_report.json
│   ├── evaluation_classification_report.json
│   ├── evaluation_confusion_matrix.json
│   ├── evaluation_metrics.json
│   └── training_metrics.json
│
├── configs/
│   └── data_contract.json
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│
├── tests/
│   ├── __init__.py
│   ├── test_api.py
│   ├── test_data.py
│   ├── test_evaluation.py
│   └── test_model.py
│
├── training/
│   ├── __init__.py
│   ├── prepare.py
│   ├── train.py
│   └── evaluate.py
│
├── .env.example
├── .gitignore
├── README.md
├── requirements.txt
└── requirements-lock.txt
```

### Responsabilidades de los módulos

| Módulo | Responsabilidad |
|---|---|
| `training/prepare.py` | Adquisición y validación de datos |
| `training/train.py` | Entrenamiento y registro del modelo |
| `training/evaluate.py` | Evaluación independiente |
| `configs/` | Contrato y reglas de gobernanza de datos |
| `tests/` | Validación automatizada |
| `app/` | Componentes de inferencia y API |
| `artifacts/` | Reportes, métricas y resultados |

## 5. Tecnologías utilizadas

| Tecnología | Aplicación |
|---|---|
| Python 3.12 | Lenguaje principal |
| Pandas | Manipulación de datos |
| NumPy | Operaciones numéricas |
| Scikit-learn | Entrenamiento y evaluación |
| MLflow | Seguimiento de experimentos |
| Pytest | Pruebas automatizadas |
| Joblib | Persistencia del modelo |
| JSON | Contratos y reportes |
| Git | Control de versiones |
| GitHub | Repositorio y colaboración |

## 6. Instalación y configuración

### 6.1. Clonar el repositorio

```bash
git clone https://github.com/Wandres8322/Actividad_3_1_MLOps.git

cd Actividad_3_1_MLOps
```

### 6.2. Crear entorno virtual

```bash
python3 -m venv .venv
```

Activar el entorno:

```bash
source .venv/bin/activate
```

### 6.3. Instalar dependencias

```bash
pip install -r requirements.txt
```

## 7. Ejecución del ecosistema MLOps

El pipeline se ejecuta mediante módulos independientes.

### Etapa 1. Preparación de datos

```bash
python training/prepare.py
```

Este proceso realiza:

- Adquisición del dataset Iris.
- Validación estructural.
- Verificación de valores nulos.
- Identificación de duplicados.
- Validación de rangos.
- Distribución de clases.
- Generación del informe de calidad.

### Etapa 2. Entrenamiento del modelo

```bash
python training/train.py
```

El proceso contempla:

- Carga de datos validados.
- Separación de entrenamiento y prueba.
- Construcción del pipeline de Machine Learning.
- Entrenamiento del clasificador.
- Evaluación inicial.
- Registro de parámetros y métricas en MLflow.
- Persistencia del modelo entrenado.

### Etapa 3. Evaluación independiente

```bash
python training/evaluate.py
```

Esta etapa permite realizar una evaluación independiente del modelo persistido y generar los respectivos reportes de rendimiento.

### Etapa 4. Pruebas automatizadas

Ejecutar la suite completa:

```bash
python -m pytest -v
```

Las pruebas contemplan:

- Validación del contrato de datos.
- Integridad del dataset.
- Calidad de los registros.
- Persistencia y carga del modelo.
- Predicciones y probabilidades.
- Métricas de evaluación.
- Matriz de confusión.
- Reportes de clasificación.
- Componentes de API.

## 8. Seguimiento de experimentos con MLflow

MLflow permite registrar y consultar los experimentos ejecutados durante el entrenamiento.

Para iniciar la interfaz:

```bash
mlflow ui --backend-store-uri ./mlruns --host 127.0.0.1
```

Abrir en el navegador:

http://127.0.0.1:5000

El seguimiento contempla:

- Parámetros del modelo.
- Métricas de clasificación.
- Identificación de ejecuciones.
- Artefactos generados.
- Persistencia y trazabilidad del modelo.

Los experimentos permiten comparar diferentes ejecuciones y analizar el comportamiento del modelo.

## 9. Resultados experimentales

### Modelo de referencia

Se implementó un clasificador Random Forest (`RandomForestClassifier`) como modelo de referencia.

Configuración documentada en una ejecución:

| Parámetro | Valor |
|---|---:|
| Modelo | RandomForestClassifier |
| Número de estimadores | 100 |
| Random state | 42 |
| Max depth | None |
| Training records | 120 |
| Test size | 0.20 |

### Resultados de evaluación independiente

Una ejecución documentada de `evaluate.py` presentó los siguientes resultados:

| Métrica | Resultado |
|---|---:|
| Accuracy | 0.9000 |
| Precision Macro | 0.9024 |
| Recall Macro | 0.9000 |
| F1 Macro | 0.8997 |

Estos valores corresponden a la evaluación independiente registrada y no deben confundirse con los resultados de entrenamiento.

### Pruebas automatizadas

En la ejecución integral documentada se obtuvieron:

**21 pruebas exitosas.**

Las pruebas se ejecutaron mediante Pytest, verificando los componentes de datos, modelo y evaluación.

## 10. Artefactos generados

El ecosistema genera archivos JSON para conservar los resultados y facilitar su consulta.

| Artefacto | Contenido |
|---|---|
| `data_quality_report.json` | Informe de calidad de datos |
| `training_metrics.json` | Métricas del entrenamiento |
| `classification_report.json` | Reporte de clasificación |
| `confusion_matrix.json` | Matriz de confusión |
| `evaluation_metrics.json` | Métricas de evaluación independiente |
| `evaluation_classification_report.json` | Reporte de clasificación independiente |
| `evaluation_confusion_matrix.json` | Matriz de confusión independiente |

El modelo entrenado se persiste localmente en el directorio `models/`.

## 11. Reproducibilidad y control de versiones

El proyecto utiliza Git y GitHub para gestionar los cambios del código fuente.

Se implementó un archivo `.gitignore` para excluir elementos locales y temporales, entre ellos:

- Entornos virtuales.
- Caché de Python.
- Datos locales.
- Registros de ejecución.
- Base de datos local de MLflow.
- Modelos entrenados localmente.

Los reportes de evaluación y los archivos de configuración incluidos en el repositorio permiten conservar evidencia de los resultados obtenidos.

## 12. Consideraciones técnicas

- La adquisición del dataset se realiza mediante Scikit-learn.
- La preparación, entrenamiento y evaluación se encuentran desacoplados.
- El modelo se almacena localmente mediante Joblib.
- MLflow permite realizar seguimiento de experimentos.
- Pytest permite verificar el funcionamiento de los componentes.
- La reproducibilidad depende de la instalación de las dependencias y de la ejecución ordenada de los módulos.

## 13. Autoría

**Proyecto académico:** Actividad 3.1 – Ecosistema MLOps.

**Línea de trabajo:** Preparación de datos, entrenamiento, evaluación, trazabilidad y automatización de Machine Learning.

**Repositorio:**

https://github.com/Wandres8322/Actividad_3_1_MLOps

---

*Proyecto desarrollado con fines académicos y de aplicación de buenas prácticas de ingeniería de Machine Learning y MLOps.*