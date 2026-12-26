FROM python:3.12-slim

WORKDIR /app

COPY sdk/ ./sdk/

COPY backend/requirements.txt ./backend/requirements.txt

RUN python -m pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && python -m pip install --no-cache-dir ./sdk \
    && python -m pip install --no-cache-dir -r ./backend/requirements.txt

RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

COPY README.md ./README.md
COPY backend/app ./backend/app

WORKDIR /app/backend

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000",  "--root-path", "/api"]
