<div align="center">

# 🏥 Medical Appointment No-Show Prediction

### End-to-end ML & MLOps system that predicts whether a patient will miss a scheduled medical appointment

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-REST_API-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![LightGBM](https://img.shields.io/badge/LightGBM-Model-9ACD32?style=flat-square&logo=leaflet&logoColor=white)](https://lightgbm.readthedocs.io/)
[![MLflow](https://img.shields.io/badge/MLflow-Tracking-0194E2?style=flat-square&logo=mlflow&logoColor=white)](https://mlflow.org/)
[![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED?style=flat-square&logo=docker&logoColor=white)](https://www.docker.com/)
[![Pytest](https://img.shields.io/badge/Pytest-29_Tests-0A9EDC?style=flat-square&logo=pytest&logoColor=white)](https://docs.pytest.org/)
[![CI](https://img.shields.io/badge/CI-GitHub_Actions-2088FF?style=flat-square&logo=githubactions&logoColor=white)](.github/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-MIT-yellow?style=flat-square)](LICENSE)

[![Live Demo](https://img.shields.io/badge/🚀_Live_Demo-Render-46E3B7?style=for-the-badge)](https://medical-noshow-prediction.onrender.com)
[![API Docs](https://img.shields.io/badge/📖_API_Docs-Swagger_UI-85EA2D?style=for-the-badge&logo=swagger&logoColor=white)](https://medical-noshow-prediction.onrender.com/docs)

</div>

> **Note:** Hosted on Render's free tier — the service may take 30–60 seconds to wake up after periods of inactivity.

---

## 📋 Table of Contents

- [Project Highlights](#-project-highlights)
- [Model Performance](#-model-performance)
- [System Architecture](#️-system-architecture)
- [Repository Structure](#-repository-structure)
- [Dataset](#-dataset)
- [Pipeline Stages](#️-pipeline-stages)
- [FastAPI REST API](#-fastapi-rest-api)
- [MLflow Experiment Tracking](#-mlflow-experiment-tracking)
- [SHAP Explainability](#-shap-explainability)
- [Quick Start](#-quick-start)
- [Testing](#-testing)
- [Docker](#-docker)
- [CI/CD](#-cicd)
- [Documentation](#-documentation)
- [Tech Stack](#️-tech-stack)
- [Future Improvements](#-future-improvements)
- [Author](#-author)

---

## 🎯 Project Highlights

| | |
|---|---|
| 📊 | 110,527 medical appointment records |
| 🤖 | Tuned LightGBM classifier |
| 📈 | ROC-AUC of **0.737** |
| 🎯 | Recall of **0.814** |
| 🔍 | SHAP explainability |
| 🧪 | MLflow experiment tracking & model registry |
| 🚀 | FastAPI REST API |
| 🐳 | Dockerized deployment |
| ✅ | 29 automated tests |
| 🔄 | GitHub Actions CI/CD |
| ☁️ | Live deployment on Render |

---

## 📈 Model Performance

<div align="center">

| Metric | Score |
|:---|:---:|
| Accuracy | `0.600` |
| Precision | `0.312` |
| **Recall** | **`0.814`** |
| F1 Score | `0.451` |
| **ROC-AUC** | **`0.737`** |

</div>

The final tuned **LightGBM** model prioritizes recall to catch likely no-show patients while maintaining balanced overall performance. Class imbalance (~80% show / ~20% no-show) was handled using `scale_pos_weight`.

---

## 🏗️ System Architecture

```mermaid
flowchart LR
    A[📥 Raw Dataset] --> B[✅ Data Validation]
    B --> C[🔎 EDA]
    C --> D[🛠️ Feature Engineering]
    D --> E[⚙️ Preprocessing]
    E --> F[🤖 Model Training]
    F --> G[📊 Model Evaluation]
    G --> H[🧪 MLflow Tracking]
    H --> I[📦 Model Registry]
    I --> J[🚀 FastAPI]
    J --> K[🐳 Docker]
    K --> L[🔮 Prediction API]

    style A fill:#e1f5fe
    style L fill:#c8e6c9
```

Full breakdown: [`docs/architecture.md`](docs/architecture.md)

---

## 📂 Repository Structure

```text
Medical-No-Show/
├── app/                    # FastAPI application
├── artifacts/              # Trained model, preprocessor
├── configs/                # Configuration files
├── data/                   # Raw and processed datasets
├── docs/                   # Architecture, API docs, screenshots
├── notebooks/               # 01-09, data understanding → inference
├── src/                     # Data ingestion utilities
├── tests/                   # 29 automated tests
├── .github/workflows/       # CI/CD pipeline
├── Dockerfile
├── requirements.txt
├── requirements-docker.txt
├── pyproject.toml
└── README.md
```

---

## 📊 Dataset

| Property | Value |
|---|---|
| Dataset | Medical Appointment No-Show |
| Records | 110,527 |
| Problem Type | Binary Classification |
| Target | `No-show` |

---

## ⚙️ Pipeline Stages

| # | Notebook | Description |
|:---:|---|---|
| 01 | Data Understanding | Initial exploration of raw data |
| 02 | Data Validation | Schema and quality checks |
| 03 | Exploratory Data Analysis | Distributions, correlations, trends |
| 04 | Feature Engineering | Derived and transformed features |
| 05 | Preprocessing Pipeline | Encoding, scaling, imputation |
| 06 | Model Training | LightGBM training & tuning |
| 07 | Model Evaluation | Metrics and validation |
| 08 | MLflow Experiment Tracking | Logging runs and artifacts |
| 09 | Model Inference | End-to-end prediction |

---

## 🚀 FastAPI REST API

| Method | Endpoint | Purpose |
|:---:|---|---|
| `GET` | `/` | API status |
| `GET` | `/health` | Health check |
| `POST` | `/predict` | Predict no-show probability |

📄 Full reference: [`docs/api.md`](docs/api.md)

### Swagger UI

<p align="center">
  <img src="docs/images/swagger-ui.png" width="900" alt="Swagger UI">
</p>

### Prediction Example

<p align="center">
  <img src="docs/images/predict-response.png" width="700" alt="Prediction response example">
</p>

---

## 🧪 MLflow Experiment Tracking

<p align="center">
  <img src="docs/images/mlflow-experiments.png" width="900" alt="MLflow experiment tracking">
</p>

MLflow is used for:

- ✅ Experiment tracking
- ✅ Metric logging
- ✅ Parameter logging
- ✅ Artifact storage
- ✅ Model registry

---

## 📊 SHAP Explainability

<p align="center">
  <img src="docs/images/shap-summary.png" width="850" alt="SHAP summary plot">
</p>

---

## 🚀 Quick Start

```bash
# Clone the repository
git clone https://github.com/21f3001527/medical-noshow-prediction.git
cd medical-noshow-prediction

# Install dependencies
uv sync

# Run the API locally
uv run uvicorn app.main:app --reload
```

Then open:

```text
http://localhost:8000/docs
```

---

## 🧪 Testing

Run the full test suite:

```bash
uv run pytest -v
```

**Coverage includes:**

- API endpoints
- Health endpoint
- Prediction logic
- Model loading
- Request validation

---

## 🐳 Docker

**Build the image:**

```bash
docker build -t medical-noshow-api .
```

**Run the container:**

```bash
docker run -p 8000:8000 medical-noshow-api
```

<p align="center">
  <img src="docs/images/docker-running.png" width="800" alt="Docker container running">
</p>

---

## 🔄 CI/CD

GitHub Actions automatically:

1. ✅ Installs dependencies
2. ✅ Executes the complete Pytest suite
3. ✅ Builds the Docker image
4. ✅ Verifies the application builds successfully

Workflow file: [`.github/workflows/ci.yml`](.github/workflows/ci.yml)

---

## 📚 Documentation

| Doc | Description |
|---|---|
| [`docs/api.md`](docs/api.md) | API reference and usage |
| [`docs/architecture.md`](docs/architecture.md) | System architecture deep dive |

---

## 🛠️ Tech Stack

| Category | Technologies |
|---|---|
| **Language** | Python |
| **Data** | Pandas, NumPy |
| **Visualization** | Matplotlib, Seaborn |
| **Machine Learning** | Scikit-learn, LightGBM |
| **Explainability** | SHAP, Fairlearn |
| **API** | FastAPI |
| **MLOps** | MLflow |
| **Testing** | Pytest |
| **DevOps** | Docker, GitHub Actions, Render |

---

## 🚀 Future Improvements

- [ ] Model monitoring and drift detection
- [ ] Automated retraining pipeline
- [ ] Kubernetes deployment
- [ ] Patient-level no-show history feature
- [ ] Streamlit-based frontend for non-technical users

---

## 👤 Author

<div align="center">

**Rajeev Kumar**

[![GitHub](https://img.shields.io/badge/GitHub-21f3001527-181717?style=flat-square&logo=github&logoColor=white)](https://github.com/21f3001527)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-rajeev245-0A66C2?style=flat-square&logo=linkedin&logoColor=white)](https://linkedin.com/in/rajeev245)

</div>

---

<div align="center">

⭐ **If you found this project useful, consider giving it a star!** ⭐

</div>