import os
from psycopg2.extras import Json
import psycopg2


def get_connection():
    password = os.getenv("POSTGRES_PASSWORD")
    if not password:
        raise RuntimeError("POSTGRES_PASSWORD is missing from the environment.")

    return psycopg2.connect(
        host=os.getenv("POSTGRES_HOST", "127.0.0.1"),
        port=int(os.getenv("POSTGRES_PORT", "5432")),
        dbname=os.getenv("POSTGRES_DB", "mlflow"),
        user=os.getenv("POSTGRES_USER", "mlflow"),
        password=password,
    )


def init_db():
    connection = get_connection()
    try:
        with connection:
            with connection.cursor() as cursor:
                cursor.execute("CREATE SCHEMA IF NOT EXISTS platform")
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS platform.prediction_logs (
                        id BIGSERIAL PRIMARY KEY,
                        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                        model_version TEXT NOT NULL,
                        features JSONB NOT NULL,
                        prediction INTEGER NOT NULL,
                        probabilities JSONB NOT NULL,
                        latency_ms DOUBLE PRECISION NOT NULL
                    )
                """)
                cursor.execute(
                    "ALTER TABLE platform.prediction_logs "
                    "ADD COLUMN IF NOT EXISTS model_name TEXT"
                )
                cursor.execute("""
                CREATE TABLE IF NOT EXISTS platform.feature_baselines (
                        model_name TEXT NOT NULL,
                        model_version TEXT NOT NULL,
                        feature_values JSONB NOT NULL,
                        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                        PRIMARY KEY (model_name, model_version)
                    )
                """)
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS platform.risk_cards (
                        model_name TEXT NOT NULL,
                        model_version TEXT NOT NULL,
                        intended_use TEXT NOT NULL,
                        limitations TEXT NOT NULL,
                        training_data TEXT NOT NULL,
                        metrics JSONB NOT NULL,
                        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                        updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                        PRIMARY KEY (model_name, model_version)
                    )
                """)
    finally:
        connection.close()

def log_prediction(features, result, latency_ms):
    connection = get_connection()
    try:
        with connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    INSERT INTO platform.prediction_logs (
                        model_name,
                        model_version,
                        features,
                        prediction,
                        probabilities,
                        latency_ms
                    )
                    VALUES (%s, %s, %s, %s, %s, %s)
                    """,
                    (
                        result["model_name"],
                        result["model_version"],
                        Json(features),
                        result["prediction"],
                        Json(result["probabilities"]),
                        latency_ms,
                    ),
                )
    finally:
        connection.close()

def save_feature_baseline(model_name, model_version, feature_values):
    connection = get_connection()
    try:
        with connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    INSERT INTO platform.feature_baselines (
                        model_name,
                        model_version,
                        feature_values
                    )
                    VALUES (%s, %s, %s)
                    """,
                    (
                        model_name,
                        str(model_version),
                        Json(feature_values),
                    ),
                )
    finally:
        connection.close()

def save_risk_card(model_name, model_version, intended_use, limitations, training_data, metrics):
    connection = get_connection()
    try:
        with connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    INSERT INTO platform.risk_cards (
                        model_name,
                        model_version,
                        intended_use,
                        limitations,
                        training_data,
                        metrics
                    )
                    VALUES (%s, %s, %s, %s, %s, %s)
                    """,
                    (
                        model_name,
                        str(model_version),
                        intended_use,
                        limitations,
                        training_data,
                        Json(metrics),
                    ),
                )
    finally:
        connection.close()

def get_risk_card(model_name, model_version):
    connection = get_connection()
    try:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT intended_use, limitations, training_data, metrics, created_at, updated_at
                FROM platform.risk_cards
                WHERE model_name = %s AND model_version = %s
                """,
                (model_name, str(model_version)),
            )
            row = cursor.fetchone()

        if row is None:
            return None

        return {
            "model_name": model_name,
            "model_version": str(model_version),
            "intended_use": row[0],
            "limitations": row[1],
            "training_data": row[2],
            "metrics": row[3],
            "created_at": row[4],
            "updated_at": row[5],
        }
    finally:
        connection.close()

def update_risk_card(model_name, model_version, intended_use, limitations):
    connection = get_connection()
    try:
        with connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    UPDATE platform.risk_cards
                    SET intended_use = %s, limitations = %s, updated_at = NOW()
                    WHERE model_name = %s AND model_version = %s
                    """,
                    (intended_use, limitations, model_name, str(model_version)),
                )
                return cursor.rowcount == 1
    finally:
        connection.close()


def get_drift_samples(model_name, model_version, limit=100):
    connection = get_connection()
    try:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT feature_values
                FROM platform.feature_baselines
                WHERE model_name = %s AND model_version = %s
                """,
                (model_name, str(model_version)),
            )
            baseline_row = cursor.fetchone()
            if baseline_row is None:
                return None, []

            cursor.execute(
                """
                SELECT features
                FROM platform.prediction_logs
                WHERE model_name = %s AND model_version = %s
                ORDER BY created_at DESC
                LIMIT %s
                """,
                (model_name, str(model_version), limit)
            )
            prediction_rows = cursor.fetchall()

        recent_features = [row[0] for row in prediction_rows]
        return baseline_row[0], recent_features
    finally:
        connection.close()


def get_latency_samples(model_name, model_version, limit=20):
    connection = get_connection()
    try:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT created_at, latency_ms
                FROM platform.prediction_logs
                WHERE model_name = %s AND model_version = %s
                ORDER BY created_at DESC
                LIMIT %s
                """,
                (model_name, str(model_version), limit),
            )
            rows = cursor.fetchall()

        # The query gets newest first; reverse them for charting left to right.
        return [
            {
                "created_at": created_at.isoformat(),
                "latency_ms": float(latency_ms),
            }
            for created_at, latency_ms in reversed(rows)
        ]
    finally:
        connection.close()