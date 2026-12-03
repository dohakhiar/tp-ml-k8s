"""
Job d'entrainement - Breast Cancer Wisconsin.

Entraine 2 modeles puis les depose dans MinIO sous <bucket>/<MODEL_VERSION>/ :
  - classifier.joblib : maligne ou benigne ?
  - regressor.joblib  : predire "mean area" a partir des 29 autres mesures
  - metrics.json      : metriques + metadonnees (algo, features, date)

Variables d'environnement lues :
  MINIO_ENDPOINT, MINIO_BUCKET, MINIO_ACCESS_KEY, MINIO_SECRET_KEY
  MODEL_VERSION (v1, v2...), ALGO (linear | forest)
"""
import io
import json
import logging
import os
import sys
import time
from datetime import datetime, timezone

import joblib
from minio import Minio
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s [trainer] %(levelname)s %(message)s",
    stream=sys.stdout,
)
log = logging.getLogger("trainer")

MINIO_ENDPOINT = os.getenv("MINIO_ENDPOINT", "minio:9000")
MINIO_BUCKET = os.getenv("MINIO_BUCKET", "models")
MINIO_ACCESS_KEY = os.getenv("MINIO_ACCESS_KEY", "")
MINIO_SECRET_KEY = os.getenv("MINIO_SECRET_KEY", "")
MODEL_VERSION = os.getenv("MODEL_VERSION", "v1")
ALGO = os.getenv("ALGO", "linear").lower()
REG_TARGET = "mean area"
SEED = 42


def build_models(algo: str):
    if algo == "linear":
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
        reg = make_pipeline(StandardScaler(), LinearRegression())
    elif algo == "forest":
        # Foret volontairement "petite" : rapide a entrainer et legere a servir
        clf = RandomForestClassifier(n_estimators=50, max_depth=3, random_state=SEED)
        reg = RandomForestRegressor(n_estimators=50, max_depth=6, random_state=SEED)
    else:
        raise ValueError(f"ALGO inconnu : {algo!r} (attendu : linear | forest)")
    return clf, reg


def train():
    data = load_breast_cancer(as_frame=True)
    X, y = data.data, data.target  # target : 0 = maligne, 1 = benigne
    features = list(X.columns)
    clf, reg = build_models(ALGO)

    # ---- Classification ----
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)
    clf.fit(Xtr, ytr)
    pred = clf.predict(Xte)
    # F1 calcule sur la classe "maligne" (0), la classe qui compte medicalement
    cls_metrics = {
        "accuracy": round(float(accuracy_score(yte, pred)), 4),
        "f1": round(float(f1_score(yte, pred, pos_label=0)), 4),
    }

    # ---- Regression : mean area a partir des 29 autres mesures ----
    reg_features = [f for f in features if f != REG_TARGET]
    Xr, yr = X[reg_features], X[REG_TARGET]
    Xrtr, Xrte, yrtr, yrte = train_test_split(Xr, yr, test_size=0.2, random_state=SEED)
    reg.fit(Xrtr, yrtr)
    rpred = reg.predict(Xrte)
    reg_metrics = {
        "r2": round(float(r2_score(yrte, rpred)), 4),
        "mae": round(float(mean_absolute_error(yrte, rpred)), 2),
    }

    log.info("Version %s - algo %s", MODEL_VERSION, ALGO)
    log.info("Classification : accuracy=%.4f  F1(maligne)=%.4f",
             cls_metrics["accuracy"], cls_metrics["f1"])
    log.info("Regression     : R2=%.4f  MAE=%.2f", reg_metrics["r2"], reg_metrics["mae"])

    metrics = {
        "model_version": MODEL_VERSION,
        "algo": ALGO,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_samples": int(len(X)),
        "classification": {**cls_metrics, "features": features,
                           "classes": {"0": "maligne", "1": "benigne"}},
        "regression": {**reg_metrics, "target": REG_TARGET, "features": reg_features},
    }
    return clf, reg, metrics


def minio_client() -> Minio:
    return Minio(MINIO_ENDPOINT, access_key=MINIO_ACCESS_KEY,
                 secret_key=MINIO_SECRET_KEY, secure=False)


def wait_and_get_bucket(client: Minio, retries: int = 30, delay: float = 2.0):
    """MinIO peut ne pas etre pret : on reessaie avant d'abandonner (le Job relancera)."""
    for attempt in range(1, retries + 1):
        try:
            if not client.bucket_exists(MINIO_BUCKET):
                client.make_bucket(MINIO_BUCKET)
                log.info("Bucket '%s' cree", MINIO_BUCKET)
            return
        except Exception as exc:  # reseau, DNS, identifiants...
            log.warning("MinIO %s injoignable (%d/%d) : %s", MINIO_ENDPOINT, attempt, retries, exc)
            time.sleep(delay)
    raise RuntimeError(f"MinIO {MINIO_ENDPOINT} injoignable apres {retries} essais")


def put_bytes(client: Minio, name: str, payload: bytes, content_type: str):
    client.put_object(MINIO_BUCKET, name, io.BytesIO(payload), len(payload), content_type=content_type)
    log.info("Depose : s3://%s/%s (%d octets)", MINIO_BUCKET, name, len(payload))


def dump_model(model) -> bytes:
    buf = io.BytesIO()
    joblib.dump(model, buf)
    return buf.getvalue()


def main():
    if not MINIO_ACCESS_KEY or not MINIO_SECRET_KEY:
        log.error("MINIO_ACCESS_KEY / MINIO_SECRET_KEY absents : injectez minio-secret (envFrom)")
        sys.exit(1)
    clf, reg, metrics = train()
    client = minio_client()
    wait_and_get_bucket(client)
    prefix = f"{MODEL_VERSION}/"
    put_bytes(client, prefix + "classifier.joblib", dump_model(clf), "application/octet-stream")
    put_bytes(client, prefix + "regressor.joblib", dump_model(reg), "application/octet-stream")
    put_bytes(client, prefix + "metrics.json",
              json.dumps(metrics, indent=2, ensure_ascii=False).encode(), "application/json")
    log.info("Entrainement %s termine avec succes", MODEL_VERSION)


if __name__ == "__main__":
    main()
