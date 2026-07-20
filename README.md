# 🏥 Medical Appointment No-Show Prediction

```{=html}
<p align="center">
```
![Python](https://img.shields.io/badge/Python-3.12-blue?style=for-the-badge&logo=python)
![FastAPI](https://img.shields.io/badge/FastAPI-REST_API-009688?style=for-the-badge&logo=fastapi)
![LightGBM](https://img.shields.io/badge/LightGBM-Model-success?style=for-the-badge)
![MLflow](https://img.shields.io/badge/MLflow-Experiment_Tracking-0194E2?style=for-the-badge)
![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED?style=for-the-badge&logo=docker)
![Pytest](https://img.shields.io/badge/Pytest-Tested-0A9EDC?style=for-the-badge&logo=pytest)
![CI](https://img.shields.io/badge/CI-GitHub_Actions-2088FF?style=for-the-badge&logo=githubactions)

```{=html}
</p>
```
An end-to-end machine learning and MLOps project for predicting whether
a patient will miss a scheduled medical appointment. The project
demonstrates the complete lifecycle from data exploration to model
deployment using FastAPI, MLflow, Docker, and GitHub Actions.

------------------------------------------------------------------------

# 🎯 Project Highlights

-   📊 110,527 medical appointment records
-   🤖 Tuned LightGBM classifier
-   📈 ROC-AUC: **0.737**
-   🎯 Recall: **0.814**
-   🔍 SHAP explainability
-   🧪 MLflow experiment tracking & model registry
-   🚀 FastAPI REST API
-   🐳 Dockerized deployment
-   ✅ 29 automated tests
-   🔄 GitHub Actions CI

------------------------------------------------------------------------

# 📈 Model Performance

  Metric            Score
  ----------- -----------
  Accuracy      **0.600**
  Precision     **0.312**
  Recall        **0.814**
  F1 Score      **0.451**
  ROC-AUC       **0.737**

The final tuned **LightGBM** model prioritizes recall to identify likely
no-show patients while maintaining balanced overall performance.

------------------------------------------------------------------------

# 🏗️ System Architecture

``` mermaid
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

See: **docs/architecture.md**

------------------------------------------------------------------------

# 📂 Repository Structure

``` text
Medical-No-Show/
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

------------------------------------------------------------------------

# 📊 Dataset

  Property   Value
  ---------- -----------------------------
  Dataset    Medical Appointment No-Show
  Records    110,527
  Problem    Binary Classification
  Target     No-show

------------------------------------------------------------------------

# ⚙️ Pipeline Stages

  Notebook   Description
  ---------- ----------------------------
  01         Data Understanding
  02         Data Validation
  03         Exploratory Data Analysis
  04         Feature Engineering
  05         Preprocessing Pipeline
  06         Model Training
  07         Model Evaluation
  08         MLflow Experiment Tracking
  09         Model Inference

------------------------------------------------------------------------

# 🚀 FastAPI REST API

  Method   Endpoint     Purpose
  -------- ------------ -----------------
  GET      `/`          API Status
  GET      `/health`    Health Check
  POST     `/predict`   Predict No-Show

See **docs/api.md**

### Swagger UI

```{=html}
<p align="center">
```
`<img src="docs/images/swagger-ui.png" width="900">`{=html}
```{=html}
</p>
```
### Prediction Example

```{=html}
<p align="center">
```
`<img src="docs/images/predict-response.png" width="700">`{=html}
```{=html}
</p>
```

------------------------------------------------------------------------

# 🧪 MLflow Experiment Tracking

```{=html}
<p align="center">
```
`<img src="docs/images/mlflow-experiments.png" width="900">`{=html}
```{=html}
</p>
```
MLflow is used for: - Experiment tracking - Metric logging - Parameter
logging - Artifact storage - Model Registry

------------------------------------------------------------------------

# 📊 SHAP Explainability

```{=html}
<p align="center">
```
`<img src="docs/images/shap-summary.png" width="850">`{=html}
```{=html}
</p>
```

------------------------------------------------------------------------

# 🚀 Quick Start

``` bash
git clone https://github.com/21f3001527/medical-noshow-prediction.git
cd medical-noshow-prediction

uv sync

uv run uvicorn app.main:app --reload
```

Open:

``` text
http://localhost:8000/docs
```

------------------------------------------------------------------------

# 🧪 Testing

Run all tests:

``` bash
uv run pytest -v
```

Coverage includes: - API endpoints - Health endpoint - Prediction
logic - Model loading - Request validation

------------------------------------------------------------------------

# 🐳 Docker

Build:

``` bash
docker build -t medical-noshow-api .
```

Run:

``` bash
docker run -p 8000:8000 medical-noshow-api
```

------------------------------------------------------------------------

# 🔄 CI/CD

GitHub Actions automatically:

-   Installs dependencies
-   Executes the complete Pytest suite
-   Builds the Docker image
-   Verifies the application builds successfully

------------------------------------------------------------------------

# 📚 Documentation

-   `docs/api.md`
-   `docs/architecture.md`

------------------------------------------------------------------------

# 🛠️ Tech Stack

  Category           Technologies
  ------------------ ------------------------
  Language           Python
  Data               Pandas, NumPy
  Visualization      Matplotlib, Seaborn
  Machine Learning   Scikit-learn, LightGBM
  Explainability     SHAP, Fairlearn
  API                FastAPI
  MLOps              MLflow
  Testing            Pytest
  DevOps             Docker, GitHub Actions

------------------------------------------------------------------------

# 🚀 Future Improvements

-   Google Cloud Run deployment
-   Model monitoring
-   Automated retraining pipeline
-   Kubernetes deployment
-   CI/CD deployment automation

------------------------------------------------------------------------

# 📄 License

Licensed under the MIT License.

------------------------------------------------------------------------

# 👤 Author

**Rajeev**

-   GitHub: https://github.com/21f3001527
-   LinkedIn: https://linkedin.com/in/rajeev245
