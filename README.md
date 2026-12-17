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
