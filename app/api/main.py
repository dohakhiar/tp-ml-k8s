"""
bc-api - API FastAPI de prediction "Breast Cancer".

Variables d'environnement lues (aucune n'est ecrite dans l'image, sauf APP_VERSION) :
  APP_VERSION        version de l'image (fixee au build : --build-arg APP_VERSION=...)
  MODEL_VERSION      dossier des modeles dans le bucket (v1, v2...)
  MINIO_ENDPOINT     ex. minio:9000           (ConfigMap ml-config)
  MINIO_BUCKET       ex. models               (ConfigMap ml-config)
  MINIO_ACCESS_KEY   identifiant MinIO         (Secret minio-secret)
  MINIO_SECRET_KEY   mot de passe MinIO        (Secret minio-secret)
  REDIS_HOST         ex. base (nom du Service) (ConfigMap ml-config)
  REDIS_PORT         ex. 6379                  (ConfigMap ml-config)
  CACHE_TTL          duree du cache Redis (s)  (ConfigMap ml-config)
  LOG_LEVEL          INFO, DEBUG...            (ConfigMap ml-config)
  APP_TITLE          titre affiche             (ConfigMap ml-config)
  API_KEY            cle exigee (X-API-Key) pour predire et pour /api/admin (Secret api-secret)
  MODEL_CONFIG_PATH  fichier du seuil, defaut /etc/model-config/model-config.yaml
                     (ConfigMap model-config monte en volume), relu a chaque prediction.

Endpoints :
  GET  /health                     liveness  : le processus repond-il ?
  GET  /ready                      readiness : modeles charges ET Redis joignable ?
  GET  /api/info                   versions, Pod, metriques, seuil
  GET  /api/stats                  compteurs de predictions (Redis)
  GET  /api/examples               un exemple malin et un exemple benin
  POST /api/predict/classification {"features": {...30 mesures...}}
  POST /api/predict/regression     {"features": {...29 mesures...}}
  POST /api/admin/break-health     simule un blocage : /health renvoie 500 (exp. B)
"""
import hashlib
import io
import json
import logging
import os
import socket
import sys
import threading
import time
from typing import Dict, List, Optional, Union

import joblib
import pandas as pd
import redis
import yaml
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import JSONResponse
from minio import Minio
from pydantic import BaseModel

APP_VERSION = os.getenv("APP_VERSION", "dev")
MODEL_VERSION = os.getenv("MODEL_VERSION", "v1")
MINIO_ENDPOINT = os.getenv("MINIO_ENDPOINT", "minio:9000")
MINIO_BUCKET = os.getenv("MINIO_BUCKET", "models")
MINIO_ACCESS_KEY = os.getenv("MINIO_ACCESS_KEY", "")
MINIO_SECRET_KEY = os.getenv("MINIO_SECRET_KEY", "")
REDIS_HOST = os.getenv("REDIS_HOST", "base")
REDIS_PORT = int(os.getenv("REDIS_PORT", "6379"))
CACHE_TTL = int(os.getenv("CACHE_TTL", "60"))
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
APP_TITLE = os.getenv("APP_TITLE", "Breast Cancer API")
API_KEY = os.getenv("API_KEY", "")
MODEL_CONFIG_PATH = os.getenv("MODEL_CONFIG_PATH", "/etc/model-config/model-config.yaml")
POD_NAME = os.getenv("HOSTNAME", socket.gethostname())
DEFAULT_THRESHOLD = 0.5

logging.basicConfig(level=LOG_LEVEL, stream=sys.stdout,
                    format=f"%(asctime)s [bc-api {POD_NAME}] %(levelname)s %(message)s")
log = logging.getLogger("bc-api")

app = FastAPI(title=APP_TITLE, version=APP_VERSION)

# --------------------------------------------------------------------------- etat
state = {
    "classifier": None,
    "regressor": None,
    "metrics": None,
    "models_loaded": False,
    "last_error": None,
    "broken": False,        # exp. B : /health renvoie 500
    "started_at": time.time(),
}

rdb = redis.Redis(host=REDIS_HOST, port=REDIS_PORT, socket_connect_timeout=1,
                  socket_timeout=1, decode_responses=True)


# --------------------------------------------------------------- chargement MinIO
def _download(client: Minio, name: str) -> bytes:
    resp = client.get_object(MINIO_BUCKET, f"{MODEL_VERSION}/{name}")
    try:
        return resp.read()
    finally:
        resp.close()
        resp.release_conn()


def load_models_forever():
    """Thread de fond : tant que les modeles ne sont pas charges, on reessaie.
    Le processus reste vivant (/health = 200) mais n'est pas pret (/ready = 503)."""
    client = Minio(MINIO_ENDPOINT, access_key=MINIO_ACCESS_KEY,
                   secret_key=MINIO_SECRET_KEY, secure=False)
    attempt = 0
    while not state["models_loaded"]:
        attempt += 1
        try:
            clf = joblib.load(io.BytesIO(_download(client, "classifier.joblib")))
            reg = joblib.load(io.BytesIO(_download(client, "regressor.joblib")))
            metrics = json.loads(_download(client, "metrics.json"))
            state.update(classifier=clf, regressor=reg, metrics=metrics,
                         models_loaded=True, last_error=None)
            log.info("Modeles %s charges depuis s3://%s/%s/ (algo=%s)",
                     MODEL_VERSION, MINIO_BUCKET, MODEL_VERSION, metrics.get("algo"))
        except Exception as exc:
            state["last_error"] = f"{type(exc).__name__}: {exc}"
            log.error("Impossible de charger les modeles %s depuis %s (essai %d) : %s",
                      MODEL_VERSION, MINIO_ENDPOINT, attempt, state["last_error"])
            time.sleep(5)


@app.on_event("startup")
def on_startup():
    log.info("Demarrage bc-api %s (modeles %s) - MinIO=%s bucket=%s Redis=%s:%s TTL=%ss LOG_LEVEL=%s",
             APP_VERSION, MODEL_VERSION, MINIO_ENDPOINT, MINIO_BUCKET,
             REDIS_HOST, REDIS_PORT, CACHE_TTL, LOG_LEVEL)
    if not API_KEY:
        log.warning("API_KEY vide : les predictions seront refusees (injectez api-secret)")
    threading.Thread(target=load_models_forever, daemon=True).start()


# ------------------------------------------------------------------- utilitaires
def read_threshold() -> float:
    """Relu a CHAQUE prediction : un changement du ConfigMap monte (sans subPath)
    est donc pris en compte sans redemarrer le Pod."""
    try:
        with open(MODEL_CONFIG_PATH, encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh) or {}
        return float(cfg.get("threshold_malin", DEFAULT_THRESHOLD))
    except FileNotFoundError:
        return DEFAULT_THRESHOLD
    except Exception as exc:
        log.warning("model-config illisible (%s) : seuil par defaut", exc)
        return DEFAULT_THRESHOLD


def require_key(x_api_key: Optional[str]):
    if not API_KEY or x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="X-API-Key invalide ou absente")


def require_models():
    if not state["models_loaded"]:
        raise HTTPException(status_code=503,
                            detail=f"Modeles {MODEL_VERSION} non charges : {state['last_error']}")


def redis_ok() -> bool:
    try:
        return bool(rdb.ping())
    except Exception:
        return False


def to_frame(features: Union[Dict[str, float], List[float]], expected: List[str]) -> pd.DataFrame:
    if isinstance(features, list):
        if len(features) != len(expected):
            raise HTTPException(422, f"{len(expected)} valeurs attendues, {len(features)} recues")
        values = dict(zip(expected, features))
    else:
        missing = [f for f in expected if f not in features]
        if missing:
            raise HTTPException(422, f"Mesures manquantes : {missing}")
        values = {f: features[f] for f in expected}
    return pd.DataFrame([values], columns=expected)


def cache_key(kind: str, frame: pd.DataFrame) -> str:
    raw = json.dumps(frame.iloc[0].round(6).tolist())
    return f"bc:cache:{MODEL_VERSION}:{kind}:" + hashlib.sha1(raw.encode()).hexdigest()


def cached(kind: str, frame: pd.DataFrame, compute):
    """Cache Redis (TTL = CACHE_TTL). On met en cache la valeur brute du modele,
    jamais la decision : le seuil peut ainsi changer a chaud."""
    key = cache_key(kind, frame)
    try:
        hit = rdb.get(key)
        if hit is not None:
            rdb.incr("bc:stats:cache_hits")
            return float(hit), True
    except Exception as exc:
        log.warning("Redis indisponible (cache ignore) : %s", exc)
    value = float(compute())
    try:
        rdb.setex(key, CACHE_TTL, value)
    except Exception:
        pass
    return value, False


def count(kind: str):
    try:
        pipe = rdb.pipeline()
        pipe.incr("bc:stats:total")
        pipe.incr(f"bc:stats:{kind}")
        pipe.incr(f"bc:stats:pod:{POD_NAME}")
        pipe.execute()
    except Exception as exc:
        log.warning("Compteur Redis non mis a jour : %s", exc)


# ------------------------------------------------------------------------ sondes
@app.get("/health")
def health():
    if state["broken"]:
        log.error("/health en panne (break-health)")
        return JSONResponse(status_code=500, content={"status": "broken", "pod": POD_NAME})
    return {"status": "ok", "pod": POD_NAME}


@app.get("/ready")
def ready():
    checks = {"models_loaded": state["models_loaded"], "redis": redis_ok()}
    ok = False  # DEMO B : bug volontaire -> l'API n'est jamais prete (a annuler avec git revert)
    if not ok:
        log.warning("Pas pret : %s", checks)
    return JSONResponse(status_code=200 if ok else 503,
                        content={"ready": ok, **checks, "pod": POD_NAME,
                                 "last_error": state["last_error"]})


# --------------------------------------------------------------------------- API
@app.get("/api/info")
def info():
    m = state["metrics"] or {}
    return {
        "title": APP_TITLE,
        "app_version": APP_VERSION,
        "model_version": MODEL_VERSION,
        "algo": m.get("algo"),
        "pod": POD_NAME,
        "models_loaded": state["models_loaded"],
        "threshold_malin": read_threshold(),
        "metrics": {
            "classification": {k: m.get("classification", {}).get(k) for k in ("accuracy", "f1")},
            "regression": {k: m.get("regression", {}).get(k) for k in ("r2", "mae")},
        } if m else None,
        "trained_at": m.get("trained_at"),
        "uptime_s": int(time.time() - state["started_at"]),
    }


@app.get("/api/stats")
def stats():
    try:
        keys = ("total", "classification", "regression", "cache_hits")
        values = rdb.mget([f"bc:stats:{k}" for k in keys])
        data = {k: int(v or 0) for k, v in zip(keys, values)}
    except Exception as exc:
        raise HTTPException(503, f"Redis {REDIS_HOST}:{REDIS_PORT} indisponible : {exc}")
    return {"served_by": POD_NAME, **data}


@app.get("/api/examples")
def examples():
    """Deux vraies tumeurs du jeu de donnees : une maligne, une benigne."""
    from sklearn.datasets import load_breast_cancer
    df = load_breast_cancer(as_frame=True).frame
    malin = df[df.target == 0].iloc[0].drop("target").round(5).to_dict()
    benin = df[df.target == 1].iloc[0].drop("target").round(5).to_dict()
    return {"malin": malin, "benin": benin}


class PredictIn(BaseModel):
    features: Union[Dict[str, float], List[float]]


@app.post("/api/predict/classification")
def predict_classification(body: PredictIn, x_api_key: Optional[str] = Header(None)):
    require_key(x_api_key)
    require_models()
    feats = state["metrics"]["classification"]["features"]
    frame = to_frame(body.features, feats)
    clf = state["classifier"]
    # classes : 0 = maligne, 1 = benigne -> probabilite de malignite = colonne de la classe 0
    idx = list(clf.classes_).index(0)
    p_malin, hit = cached("cls", frame, lambda: clf.predict_proba(frame)[0][idx])
    threshold = read_threshold()
    label = "maligne" if p_malin >= threshold else "benigne"
    count("classification")
    log.debug("classification p_malin=%.4f seuil=%.2f -> %s (cache=%s)", p_malin, threshold, label, hit)
    return {"prediction": label, "proba_malin": round(p_malin, 4), "threshold_malin": threshold,
            "cached": hit, "model_version": MODEL_VERSION, "app_version": APP_VERSION,
            "pod": POD_NAME}


@app.post("/api/predict/regression")
def predict_regression(body: PredictIn, x_api_key: Optional[str] = Header(None)):
    require_key(x_api_key)
    require_models()
    reg_info = state["metrics"]["regression"]
    frame = to_frame(body.features, reg_info["features"])
    value, hit = cached("reg", frame, lambda: state["regressor"].predict(frame)[0])
    count("regression")
    log.debug("regression mean_area=%.2f (cache=%s)", value, hit)
    return {"target": reg_info["target"], "prediction": round(value, 2), "cached": hit,
            "model_version": MODEL_VERSION, "app_version": APP_VERSION, "pod": POD_NAME}


@app.post("/api/admin/break-health")
def break_health(x_api_key: Optional[str] = Header(None)):
    require_key(x_api_key)
    state["broken"] = True
    log.error("break-health recu : /health va repondre 500 jusqu'au redemarrage du conteneur")
    return {"broken": True, "pod": POD_NAME}
