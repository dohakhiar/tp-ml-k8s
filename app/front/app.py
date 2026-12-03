"""
bc-front - interface Streamlit.

Variables d'environnement :
  API_URL    URL INTERNE de l'API (nom du Service) : http://bc-api:8000
  APP_TITLE  titre (ConfigMap ml-config, cle APP_TITLE)
  API_KEY    cle d'API (Secret api-secret)
"""
import os

import pandas as pd
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://bc-api:8000").rstrip("/")
APP_TITLE = os.getenv("APP_TITLE", "Breast Cancer")
API_KEY = os.getenv("API_KEY", "")
HEADERS = {"X-API-Key": API_KEY}
TIMEOUT = 5

st.set_page_config(page_title=APP_TITLE, page_icon="🩺", layout="wide")
st.title(APP_TITLE)
st.caption("Jeu de donnees Breast Cancer Wisconsin - 569 tumeurs, 30 mesures")


def get(path):
    r = requests.get(f"{API_URL}{path}", timeout=TIMEOUT)
    r.raise_for_status()
    return r.json()


def post(path, payload):
    r = requests.post(f"{API_URL}{path}", json=payload, headers=HEADERS, timeout=TIMEOUT)
    if r.status_code >= 400:
        raise RuntimeError(f"HTTP {r.status_code} : {r.text}")
    return r.json()


# ------------------------------------------------------------------ barre laterale
with st.sidebar:
    st.header("Modele en service")
    try:
        info = get("/api/info")
        st.metric("Version de l'API", info["app_version"])
        st.metric("Version des modeles", f'{info["model_version"]} ({info.get("algo")})')
        st.write(f'Pod : `{info["pod"]}`')
        st.write(f'Seuil de malignite : **{info["threshold_malin"]}**')
        if info.get("metrics"):
            c, r = info["metrics"]["classification"], info["metrics"]["regression"]
            st.subheader("Metriques (jeu de test)")
            st.write(f'Accuracy : **{c["accuracy"]}** — F1 : **{c["f1"]}**')
            st.write(f'R² : **{r["r2"]}** — MAE : **{r["mae"]}**')
    except Exception as exc:
        st.error(f"API injoignable ({API_URL}) : {exc}")
        info = None
    st.divider()
    try:
        s = get("/api/stats")
        st.subheader("Compteurs (Redis)")
        st.write(f'Total : **{s["total"]}** — classif : {s["classification"]} — '
                 f'regression : {s["regression"]} — cache : {s["cache_hits"]}')
        st.caption(f'servi par {s["served_by"]}')
    except Exception:
        st.warning("Statistiques indisponibles")


@st.cache_data(ttl=300)
def load_examples():
    return get("/api/examples")


try:
    examples = load_examples()
except Exception as exc:
    st.error(f"Impossible de recuperer les exemples : {exc}")
    st.stop()

tab_cls, tab_reg = st.tabs(["Classification (maligne / benigne)", "Regression (mean area)"])

# ------------------------------------------------------------------ classification
with tab_cls:
    choice = st.radio("Exemple de depart", ["malin", "benin"], horizontal=True, key="cls_ex")
    df = pd.DataFrame({"mesure": list(examples[choice].keys()),
                       "valeur": list(examples[choice].values())})
    edited = st.data_editor(df, hide_index=True, disabled=["mesure"],
                            use_container_width=True, height=420, key=f"cls_{choice}")
    if st.button("Predire", type="primary", key="btn_cls"):
        feats = dict(zip(edited["mesure"], edited["valeur"].astype(float)))
        try:
            res = post("/api/predict/classification", {"features": feats})
            p = res["proba_malin"]
            if res["prediction"] == "maligne":
                st.error(f"Tumeur predite **MALIGNE** — P(maligne) = {p:.3f}")
            else:
                st.success(f"Tumeur predite **BENIGNE** — P(maligne) = {p:.3f}")
            st.progress(min(max(p, 0.0), 1.0), text=f"seuil = {res['threshold_malin']}")
            st.caption(f"modeles {res['model_version']} — API {res['app_version']} — "
                       f"Pod {res['pod']} — cache : {res['cached']}")
        except Exception as exc:
            st.error(str(exc))

# ---------------------------------------------------------------------- regression
with tab_reg:
    choice_r = st.radio("Exemple de depart", ["malin", "benin"], horizontal=True, key="reg_ex")
    ex = {k: v for k, v in examples[choice_r].items() if k != "mean area"}
    st.write(f'Valeur reelle de *mean area* pour cet exemple : '
             f'**{examples[choice_r]["mean area"]}**')
    df_r = pd.DataFrame({"mesure": list(ex.keys()), "valeur": list(ex.values())})
    edited_r = st.data_editor(df_r, hide_index=True, disabled=["mesure"],
                              use_container_width=True, height=420, key=f"reg_{choice_r}")
    if st.button("Predire la surface", type="primary", key="btn_reg"):
        feats = dict(zip(edited_r["mesure"], edited_r["valeur"].astype(float)))
        try:
            res = post("/api/predict/regression", {"features": feats})
            st.info(f"mean area predite : **{res['prediction']}**")
            st.caption(f"modeles {res['model_version']} — API {res['app_version']} — "
                       f"Pod {res['pod']} — cache : {res['cached']}")
        except Exception as exc:
            st.error(str(exc))
