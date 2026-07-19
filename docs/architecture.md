# System Architecture

## Overview
This document describes the end-to-end architecture of the Medical Appointment No-Show Prediction system — from raw data ingestion through to a deployed prediction API.

---

## Pipeline Flow

```mermaid
flowchart TD
    A[Raw CSV<br/>110,527 records] --> B[Data Understanding<br/>shape, types, target distribution]
    B --> C[Data Validation<br/>missing values, invalid dates]
    C --> D[EDA<br/>univariate, bivariate, multivariate]
    D --> E[Feature Engineering<br/>8 new features]
    E --> F[Preprocessing<br/>encode + scale]
    F --> G[Train/Test Split<br/>stratified 80/20]
    G --> H[Model Training<br/>multiple algorithms compared]
    H --> I[Hyperparameter Tuning<br/>LightGBM + XGBoost]
    I --> J[Model Evaluation<br/>SHAP + Fairlearn]
    J --> K[MLflow Registry<br/>versioned artifact]
    K --> L[FastAPI Service<br/>/predict endpoint]
    L --> M[Docker Container]
    M --> N[Client Request]

    style A fill:#e3f2fd
    style H fill:#fff3e0
    style K fill:#f3e5f5
    style L fill:#e8f5e9
    style M fill:#e8f5e9
```

---

## Pipeline Stages

| Stage | Notebook | Purpose |
|---|---|---|
| 🔍 Data Understanding | `01_data_understanding.ipynb` | Initial exploration — shape, types, target distribution |
| ✅ Data Validation | `02_data_validation.ipynb` | Identify quality issues — negative age, invalid dates, duplicates |
| 📊 EDA | `03_exploratory_data_analysis.ipynb` | Univariate → bivariate → multivariate analysis |
| 🛠️ Feature Engineering | `04_feature_engineering.ipynb` | 8 new features — scheduling gap, chronic condition count, frequency encoding |
| ⚙️ Preprocessing | `05_data_preprocessing_pipeline.ipynb` | Clean, encode, scale, stratified split |
| 🤖 Model Training | `06_model_training.ipynb` | Multiple classification algorithms were evaluated, with LightGBM and XGBoost selected for hyperparameter tuning using RandomizedSearchCV |
| 📈 Model Evaluation | `07_model_evaluation.ipynb` | Confusion matrix, ROC/PR curves, SHAP, Fairlearn |
| 📝 Experiment Tracking | `08_experiment_tracking.ipynb` | MLflow logging + Model Registry |
| 🚀 Inference | `09_model_inference.ipynb` | End-to-end prediction test |

---

## Serving Architecture

```mermaid
flowchart LR
    subgraph FastAPI App
        A["main.py<br/>Routes"] --> B["schemas.py<br/>Validation"]
        A --> C["predict.py<br/>Prediction Logic"]
    end
    C --> D[("final_model.pkl")]
    C --> E[("preprocessor.pkl")]
    F[Client] -->|POST /predict| A
    A -->|JSON response| F
```

---

## Model Summary

| Property | Value |
|---|---|
| Final Model | LightGBM Classifier |
| Hyperparameter Tuning | RandomizedSearchCV |
| Class Imbalance Strategy | `scale_pos_weight` |
| F1 Score | 0.451 |
| Recall | 0.81 |
| ROC-AUC | 0.737 |

**Top predictive features**: Scheduling gap, SMS × gap interaction, Neighbourhood frequency, Age

---

## Testing & Quality

29 automated tests across 4 files (`test_api.py`, `test_health.py`, `test_predict.py`, `test_model.py`).

Covers:
- API endpoint availability
- Health checks
- Request schema validation
- Prediction correctness
- Model loading
- Response format validation
- Error handling for invalid inputs

---

## Deployment

The prediction service is containerized using Docker and exposed through a FastAPI REST API. The project includes automated testing with pytest and a GitHub Actions workflow for continuous integration.

---

## Tech Stack

`Python` · `LightGBM` · `scikit-learn` · `FastAPI` · `MLflow` · `Docker` · `GitHub Actions` · `SHAP` · `Fairlearn` · `pytest`

---

## Folder Structure

```
Medical-No-Show/
├── app/                     # FastAPI application
│   ├── main.py               # API routes (/, /health, /predict)
│   ├── predict.py            # Prediction logic
│   ├── schemas.py            # Pydantic request/response models
│   └── utils.py
├── artifacts/                 # Trained model, preprocessor, feature names
├── configs/
│   └── config.yaml
├── data/
│   ├── raw/                    # Original dataset
│   └── processed/              # Cleaned, engineered, train/test splits
├── docs/                        # Architecture and API documentation
├── notebooks/                    # Numbered notebooks (01–09)
├── src/
│   └── components/
│       └── data_ingestion.py     # Kaggle dataset download utility
├── tests/                          # Automated test suite (pytest)
├── Dockerfile
├── mlflow.db                        # MLflow tracking database (SQLite)
├── pyproject.toml                    # Project dependencies (managed with uv)
├── uv.lock
├── pytest.ini
├── requirements.txt
├── LICENSE
└── README.md
```