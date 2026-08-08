<div align="center">

# 🏥 Medical Appointment No-Show Prediction

### End-to-end ML & MLOps system that predicts whether a patient will miss a scheduled medical appointment

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-REST_API-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![LightGBM](https://img.shields.io/badge/LightGBM-Model-9ACD32?style=flat-square&logo=leaflet&logoColor=white)](https://lightgbm.readthedocs.io/)
[![MLflow](https://img.shields.io/badge/MLflow-Tracking-0194E2?style=flat-square&logo=mlflow&logoColor=white)](https://mlflow.org/)
[![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED?style=flat-square&logo=docker&logoColor=white)](https://www.docker.com/)
[![CI](https://img.shields.io/badge/CI-passing-2088FF?style=flat-square&logo=githubactions&logoColor=white)](.github/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg?style=flat-square)](LICENSE)

[![Live Demo](https://img.shields.io/badge/Live_Demo-Render-46E3B7?style=for-the-badge)](https://medical-noshow-prediction.onrender.com)
[![API Docs](https://img.shields.io/badge/API_Docs-Swagger-85EA2D?style=for-the-badge&logo=swagger&logoColor=white)](https://medical-noshow-prediction.onrender.com/docs)

</div>

> **Note:** Hosted on Render's free tier — the service may take 30–60 seconds to wake up after periods of inactivity.

---

## 📝 Overview

This project develops an end-to-end machine learning system to predict whether a patient will miss a scheduled medical appointment. It covers data validation, feature engineering, model training, experiment tracking with MLflow, explainability using SHAP, deployment with FastAPI and Docker, automated testing with Pytest, and continuous integration with GitHub Actions.

---

## 🚀 Live Demo
![Demo](docs/images/demo.gif)

| | |
|---|---|
| **API** | https://medical-noshow-prediction.onrender.com |
| **Interactive Docs** | https://medical-noshow-prediction.onrender.com/docs |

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
| 🔄 | GitHub Actions CI |
| ☁️ | Live deployment on Render |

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
```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'fontSize': '16px'}}}%%
flowchart TB
    subgraph DATA["📊 Data Pipeline"]
        direction LR
        A[📥 Raw Dataset] --> B[✅ Data Validation]
        B --> C[🔎 EDA]
        C --> D[🛠️ Feature Engineering]
        D --> E[⚙️ Preprocessing]
    end

    subgraph MODEL["🤖 Modeling"]
        direction LR
        F[🤖 Model Training] --> G[📊 Model Evaluation]
        G --> H[🧪 MLflow Tracking]
        H --> I[📦 Model Registry]
    end

    subgraph SERVE["🚀 Serving"]
        direction LR
        J[🚀 FastAPI] --> K[🐳 Docker]
        K --> L[🔮 Prediction API]
    end

    DATA --> MODEL --> SERVE

    classDef dataStyle fill:#e1f5fe,stroke:#0288d1,stroke-width:1.5px,color:#01579b
    classDef modelStyle fill:#fff3e0,stroke:#fb8c00,stroke-width:1.5px,color:#e65100
    classDef serveStyle fill:#e8f5e9,stroke:#43a047,stroke-width:1.5px,color:#1b5e20

    class A,B,C,D,E dataStyle
    class F,G,H,I modelStyle
    class J,K,L serveStyle

    style DATA fill:#f0f9ff,stroke:#0288d1,stroke-width:1px
    style MODEL fill:#fffaf0,stroke:#fb8c00,stroke-width:1px
    style SERVE fill:#f1f8f4,stroke:#43a047,stroke-width:1px
```


Full breakdown: [`docs/architecture.md`](docs/architecture.md)

---

## 📂 Repository Structure

```text
Medical-No-Show/
├── app/                     # FastAPI application
├── artifacts/               # Trained model, preprocessor
├── configs/                 # Configuration files
├── data/                    # Raw and processed datasets
├── docs/                    # Architecture, API docs, screenshots, demo GIF
├── notebooks/                # 01-09, data understanding → inference
├── src/                     # Data ingestion utilities
├── tests/                   # 29 automated tests
├── .github/workflows/       # CI/CD pipeline
├── Dockerfile
├── LICENSE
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

## 🤖 Models Compared

Eight classifiers were trained and benchmarked before selecting the final model. Class imbalance (~80% show / ~20% no-show) was handled via `class_weight="balanced"` for linear/tree models and `scale_pos_weight` for boosting models.

**Baseline comparison (before hyperparameter tuning):**

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC | CV F1 Score |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **LightGBM** ✅ | 0.5996 | 0.3117 | **0.8140** | 0.4508 | **0.7364** | 0.4532 |
| XGBoost | 0.6268 | 0.3189 | 0.7470 | 0.4470 | 0.7320 | 0.4497 |
| Logistic Regression | 0.6361 | 0.3080 | 0.6437 | 0.4166 | 0.6828 | 0.4198 |
| Random Forest | 0.7397 | 0.3655 | 0.3926 | 0.3785 | 0.7229 | 0.3803 |
| Decision Tree | 0.7296 | 0.3310 | 0.3323 | 0.3316 | 0.5814 | 0.3223 |
| Extra Trees | 0.7783 | 0.3963 | 0.1875 | 0.2546 | 0.6963 | 0.2452 |
| Gradient Boosting | 0.7981 | 0.5091 | 0.0063 | 0.0124 | 0.7285 | 0.0117 |

**LightGBM** was selected as the final model — despite a lower raw accuracy, it delivers by far the best **recall (0.814)** and top **ROC-AUC (0.736)**, which matters most for this problem: missing a likely no-show is far costlier than a false alarm. Models like Gradient Boosting and Extra Trees show the opposite failure mode — high accuracy but near-zero recall, meaning they mostly just predict "will show" and miss almost all actual no-shows. LightGBM was then hyperparameter-tuned to reach the final metrics shown below.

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

In healthcare scheduling, failing to identify a likely no-show can waste an appointment slot that another patient could have used. Recall is therefore prioritized over raw accuracy, since the cost of missing a true no-show outweighs the cost of a false alarm.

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

## 🧪 Testing

Run the full test suite:

```bash
uv run pytest -v
```

**29 automated tests covering:**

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

## 🔄 Continuous Integration (CI)

GitHub Actions automatically runs the test suite and builds the Docker image on every push and pull request.

**Deployment:** The application is automatically deployed by Render from the `main` branch.

```text
GitHub
    │
    ▼
GitHub Actions (CI)
    │
    ├── Run Tests
    ├── Build Docker Image
    ▼
Render
    │
    ▼
Live FastAPI Service
```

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
| **Machine Learning** | Scikit-learn, LightGBM, XGBoost |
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