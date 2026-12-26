# Self-Service AI/MLOps Platform

[![CI](https://github.com/Levan1199/ai-mlops-platform/actions/workflows/ci.yml/badge.svg)](https://github.com/Levan1199/ai-mlops-platform/actions/workflows/ci.yml)

Training a machine learning model is only the first step. Someone also has to track its versions, decide which one goes live, and notice when it stops being reliable. This project does all of that from one web portal.

The example model is a random forest I wrote from scratch in PyTorch. It classifies breast tumours using a public dataset. It is a demo, not a medical tool.

![Model registry in the portal, with the risk card for one version open](assets/portal.png)

## What it does

| Step | What happens |
|---|---|
| **Train** | Start a training run from the portal. MLflow records its settings and accuracy. |
| **Review** | Each new version gets a risk card: intended use, limitations, training data and test results. |
| **Promote** | Choose which version serves predictions. Promote an older version to roll back. |
| **Predict** | Get a prediction with class probabilities, each tree's vote and feature importance. |
| **Monitor** | See response times, and whether new inputs differ from the training data (PSI and Kolmogorov-Smirnov tests). |
| **Search** | Find risk cards and documentation by meaning, using text embeddings and pgvector. |

## How it fits together

```mermaid
flowchart LR
    User([Browser]) --> Nginx
    Nginx --> Portal[React portal]
    Nginx --> API[FastAPI]
    API --> SDK[Random forest SDK]
    API --> MLflow[MLflow registry]
    API --> DB[(PostgreSQL + pgvector)]
    MLflow --> DB
```

**Built with:** Python, PyTorch, FastAPI, MLflow, PostgreSQL, pgvector, React, TypeScript, Tailwind CSS, Docker Compose, Nginx, Kubernetes (kind), GitHub Actions

| Folder | Contents |
|---|---|
| `sdk/` | Decision tree and random forest, packaged as a Python SDK |
| `backend/` | FastAPI service: training, predictions, monitoring, risk cards, search |
| `frontend/` | React portal |
| `infra/` | Nginx config and Kubernetes manifests |
| `orchestration/` | Retraining script |

## Engineering highlights

* **Model written from scratch:** decision trees and random forest, packaged as a tested Python SDK.
* **Tests against real services:** CI starts PostgreSQL and MLflow, runs the SDK and API tests, and builds the portal and Docker images.
* **Protected actions:** training, promoting, editing risk cards and rebuilding the search index need an admin key.
* **Smaller API image:** switching to CPU-only PyTorch cut it from 10.1 GB to 2.67 GB (before the search model was added).

## Try it

You need Docker Desktop.

```powershell
git clone https://github.com/Levan1199/ai-mlops-platform.git
cd ai-mlops-platform
cp .env.example .env
```

Replace the placeholder password and admin key in `.env`, then run:

```powershell
docker compose up -d --build
```

The first build takes several minutes. Then open:

* Portal: `http://localhost`
* API docs: `http://localhost/api/docs`
* MLflow: `http://localhost:5000/mlflow`

Enter your admin key in the portal, then train and promote a model.

### Turn on search

Build the search index once, and again after training a model or editing a risk card.

```powershell
$key = "your PLATFORM_ADMIN_KEY"
Invoke-RestMethod -Method Post http://localhost/api/search/reindex -Headers @{"X-API-Key"=$key}
```

### Stop the services

This stops everything and keeps your models and data:

```powershell
docker compose down
```

Do not add `-v` unless you want to delete the database and saved models.

## Current limits

* One small public dataset (114 test samples), so small accuracy differences between versions mean little.
* Runs locally. The Kubernetes setup was tested on a local kind cluster, not in the cloud.
* MLflow has no login, so do not expose this setup to the internet.
* Retraining is started by hand or with a script, not on a schedule.

## Development

Commands are for Windows PowerShell, run from the repo root. In each new terminal, activate the environment first with `.\.venv\Scripts\Activate.ps1`.

### First-time setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e "./sdk[dev]"
pip install -r backend\requirements.txt
```

### Run the tests

PostgreSQL and MLflow must be running.

```powershell
docker compose up -d postgres mlflow
dotenv run -- .venv\Scripts\python.exe -m pytest sdk\tests backend\tests -v
```

* `dotenv run` loads `.env`, because pytest does not read it on its own.
* The API tests train and promote a small model in your local registry.

### Run the API outside Docker

This version reloads when you edit the code.

```powershell
uvicorn app.main:app --reload --app-dir backend --env-file .env
```

This copy runs at `http://127.0.0.1:8000/docs`. The portal keeps using the API in Docker.

### Run the retraining script

The API must be running outside Docker, as above.

```powershell
dotenv run -- .venv\Scripts\python.exe orchestration\retrain_job.py
```

## Kubernetes (local, kind)

### Create the cluster

Build the images with Docker Compose first, then:

```powershell
kind create cluster --name mlops --image kindest/node:v1.34.0
kind load docker-image ai-mlops-platform-api:latest --name mlops
```

### Add the Secret

It is created from `.env` and stored only inside the cluster, never in the repo.

```powershell
kubectl create secret generic platform-secrets --from-env-file=.env
kubectl describe secret platform-secrets   # shows key names and sizes, not values
```

### Deploy and test

```powershell
docker compose stop                       # free memory first
kubectl apply -f infra/k8s/
kubectl get pods -w                       # wait for postgres, mlflow, api: 1/1 Running
kubectl port-forward svc/api 8000:8000    # then open http://localhost:8000/health
```

* The cluster has its own empty database, so train and promote a model before calling `/predict`.
* After rebuilding the API image, run `kind load docker-image ...` again, then `kubectl rollout restart deployment/api`.
* After changing `.env`, delete the Secret with `kubectl delete secret platform-secrets` and create it again.
* After a reboot, run `docker start mlops-control-plane`.
* An autoscaler is defined, but it does not scale in kind because kind has no metrics-server.
