# 🏥 Medical Appointment No-Show Prediction

<p align="center">

![Python](https://img.shields.io/badge/Python-3.12-blue?style=for-the-badge&logo=python)
![FastAPI](https://img.shields.io/badge/FastAPI-REST_API-009688?style=for-the-badge&logo=fastapi)
![LightGBM](https://img.shields.io/badge/LightGBM-Model-success?style=for-the-badge)
![MLflow](https://img.shields.io/badge/MLflow-Experiment_Tracking-0194E2?style=for-the-badge)
![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED?style=for-the-badge&logo=docker)
![Pytest](https://img.shields.io/badge/Pytest-Tested-0A9EDC?style=for-the-badge&logo=pytest)

</p>

---

## 📌 Project Overview

Medical appointment no-shows lead to inefficient scheduling, longer waiting times, and increased healthcare costs.

This project develops an **end-to-end machine learning pipeline** to predict whether a patient is likely to miss a scheduled appointment. The solution covers the complete lifecycle—from data exploration and feature engineering to model deployment through a FastAPI service.

The project also demonstrates production-oriented practices including:

- MLflow Experiment Tracking
- Model Registry
- SHAP Explainability
- REST API development with FastAPI
- Automated testing using Pytest
- Docker containerization

---

# ✨ Key Features

- End-to-end machine learning workflow
- Extensive feature engineering
- Multiple ML algorithms evaluated
- Hyperparameter tuning
- MLflow experiment tracking
- MLflow model registry
- SHAP explainability
- FastAPI REST API
- Dockerized deployment
- Automated unit testing
- Production-ready project structure

---

# 🏗 System Architecture

```mermaid
flowchart TD

A[Raw Dataset]
--> B[Data Validation]
--> C[EDA]
--> D[Feature Engineering]
--> E[Preprocessing]
--> F[Model Training]
--> G[Model Evaluation]
--> H[MLflow Tracking]
--> I[Model Registry]
--> J[FastAPI]
--> K[Docker]
--> L[Prediction API]
```

---

# 📂 Repository Structure

```text
medical-noshow-prediction/

├── app/
├── artifacts/
├── configs/
├── data/
├── docs/
├── notebooks/
├── src/
├── tests/
├── Dockerfile
├── requirements.txt
├── pyproject.toml
└── README.md
```

---

# 📊 Dataset

**Dataset**

Medical Appointment No-Show Dataset

**Records**

110,527

**Target**

No-show prediction

**Problem Type**

Binary Classification

---

# ⚙️ Machine Learning Workflow

The project consists of nine notebooks covering the complete ML lifecycle.

| Notebook | Purpose |
|-----------|----------|
| 01 | Data Understanding |
| 02 | Data Validation |
| 03 | Exploratory Data Analysis |
| 04 | Feature Engineering |
| 05 | Data Preprocessing Pipeline |
| 06 | Model Training |
| 07 | Model Evaluation |
| 08 | Experiment Tracking (MLflow) |
| 09 | Model Inference |

---

# 📈 Model Performance

| Metric | Score |
|---------|-------|
| Accuracy | **0.600** |
| Precision | **0.312** |
| Recall | **0.814** |
| F1 Score | **0.451** |
| ROC-AUC | **0.737** |

The tuned **LightGBM** model was selected as the final model due to its strong recall and balanced overall performance for predicting patient no-shows.

---

# 📊 SHAP Explainability

The SHAP Beeswarm plot highlights the most influential features affecting model predictions.

<p align="center">

<img src="docs/images/shap-summary.png" width="800">

</p>

---

# 🧪 MLflow Experiment Tracking

MLflow is used to manage experiments, compare model runs, log metrics, and register model versions.

<p align="center">

<img src="docs/images/mlflow-experiments.png" width="900">

</p>

Features logged:

- Parameters
- Metrics
- Model artifacts
- Registered model versions

---

# 🚀 FastAPI REST API

The trained model is deployed using FastAPI.

### Available Endpoints

| Method | Endpoint | Description |
|----------|-----------|------------|
| GET | `/` | API status |
| GET | `/health` | Health check |
| POST | `/predict` | Patient prediction |

### Swagger Documentation

<p align="center">

<img src="docs/images/swagger-ui.png" width="900">

</p>

---

# 🔮 Prediction Example

The API returns both the predicted class and its probability.

<p align="center">

<img src="docs/images/predict-response.png" width="700">

</p>

---

# 🧪 Testing

Automated tests are implemented using **Pytest**.

Coverage includes:

- API endpoints
- Health endpoint
- Prediction pipeline
- Model loading

Run tests:

```bash
pytest
```

---

# 🐳 Docker

Build Docker image

```bash
docker build -t medical-noshow-prediction .
```

Run container

```bash
docker run -p 8000:8000 medical-noshow-prediction
```

---

# 📚 Documentation

Additional documentation is available in:

```
docs/
├── api.md
├── architecture.md
└── images/
```

---

# 🛠 Tech Stack

### Machine Learning

- LightGBM
- Scikit-learn
- SHAP

### Data Analysis

- Pandas
- NumPy
- Matplotlib

### Deployment

- FastAPI
- Docker

### MLOps

- MLflow
- Pytest

---

# 🚀 Future Improvements

- GitHub Actions CI/CD
- Google Cloud Run deployment
- Continuous model monitoring
- Model retraining pipeline
- Kubernetes deployment

---

# 📄 License

This project is licensed under the MIT License.

---

## ⭐ Acknowledgements

Developed as an end-to-end machine learning and MLOps project demonstrating data preprocessing, model development, experiment tracking, explainability, API deployment, and production-oriented workflows.