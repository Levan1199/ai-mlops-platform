# AI/MLOps Platform — Quick Start

Short startup guide for local development (Windows PowerShell).

## 1. Prerequisites
* **Docker Desktop** is running.
* **`.env`** exists in the repo root with `POSTGRES_PASSWORD`, `PLATFORM_ADMIN_KEY` and `MLFLOW_TRACKING_URI=http://localhost:5000/mlflow` set.

*(First-time setup only—skip if `.venv` is already created):*
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ./sdk[dev]
pip install -r backend\requirements.txt
```

---

## 2. Start Services (Every Session)

### Step 1 — Start PostgreSQL & MLflow (Docker)
```powershell
docker compose up -d
docker compose ps
```
* MLflow UI: `http://localhost:5000`

### Step 2 — Activate `.venv` & Start FastAPI Backend
```powershell
.\.venv\Scripts\Activate.ps1
uvicorn app.main:app --reload --app-dir backend --env-file .env
```
* Interactive API docs (Swagger): `http://127.0.0.1:8000/docs`
* Health check: `http://127.0.0.1:8000/health`

---

## 3. Common Commands (Second Terminal with `.venv` Active)

```powershell
.\.venv\Scripts\Activate.ps1
```

* **Run all unit & API tests** *(requires PostgreSQL & MLflow running from Step 1)*:
  ```powershell
  dotenv run -- .venv\Scripts\python.exe -m pytest sdk\tests backend\tests -v
  ```
  * `dotenv run` loads `.env` (pytest doesn't read it on its own). `.env` must include `MLFLOW_TRACKING_URI=http://localhost:5000/mlflow`.
  * Use the full `.venv\Scripts\python.exe` path: plain `python` here can pick conda's Python, which has no pytest.
  * `-m pytest` puts the repo root on the import path, so `backend` can be imported.
* **Run the retraining job** *(requires both MLflow & FastAPI running)*:
  ```powershell
  python orchestration\retrain_job.py
  ```
* **Run the 2D breast cancer demo plot:**
  ```powershell
  python sdk\examples\breast_cancer_2d.py
  ```

---

## 4. Stop Services
* **Stop FastAPI:** press `Ctrl + C` in the `uvicorn` terminal.
* **Stop PostgreSQL & MLflow** *(keeps your saved runs & models)*:
  ```powershell
  docker compose down
  ```
  *(Avoid `docker compose down -v` unless you want to wipe the Postgres database and MLflow artifacts.)*

---

## 5. Kubernetes (local, kind)

```powershell
kind create cluster --name mlops --image kindest/node:v1.34.0   # v1.34: Docker here uses cgroup v1
kind load docker-image ai-mlops-platform-api:latest --name mlops
```

**Secret** (passwords): created from `.env`, never stored in a file in the repo. It lives only inside the cluster.
```powershell
kubectl create secret generic platform-secrets --from-env-file=.env
kubectl describe secret platform-secrets   # shows key names + sizes, not values
```
* After changing `.env`: `kubectl delete secret platform-secrets`, then create it again.
* Deleting the cluster (`kind delete cluster --name mlops`) deletes the Secret too.

**Deploy and test**
```powershell
docker compose stop                       # free memory first
kubectl apply -f infra/k8s/
kubectl get pods -w                       # wait for postgres, mlflow, api: 1/1 Running
kubectl port-forward svc/api 8000:8000    # then http://localhost:8000/health
```
* The cluster has its own empty database: train and promote a model before `/predict` (send your admin key as the `X-API-Key` header).
* After rebuilding the API image, run `kind load docker-image ...` again, then `kubectl rollout restart deployment/api`.
* After a reboot: `docker start mlops-control-plane`.
* `kubectl get hpa` shows CPU `<unknown>`: kind has no metrics-server, so it doesn't autoscale locally.
* Terraform (Azure) is not included yet; planned for a later stage.
