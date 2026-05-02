
import joblib
import pandas as pd
import streamlit as st
from pathlib import Path

st.set_page_config(page_title="Guselkumab - Calculadora predictiva", layout="centered")

MODELS_DIR = Path(__file__).resolve().parent / "models_guselkumab"
FEATURES = ["SEXO_BIN","EDAD","IMC","PASI_BASAL","ARTRITIS","N_BIO_PREV"]

def load(week: int, suffix: str):
    return joblib.load(MODELS_DIR / f"gus_wk{week}_{suffix}.joblib")

@st.cache_resource
def get_models():
    return {
        16: {"pasi90": load(16,"pasi90"), "le4": load(16,"le4"), "le2_cond": load(16,"le2_cond")},
        24: {"pasi90": load(24,"pasi90"), "le4": load(24,"le4"), "le2_cond": load(24,"le2_cond")},
    }

def predict(ms, X):
    p90 = float(ms["pasi90"].predict_proba(X)[0,1])
    ple4 = float(ms["le4"].predict_proba(X)[0,1])
    ple2c = float(ms["le2_cond"].predict_proba(X)[0,1])
    ple2 = ple4 * ple2c  # chained probability
    return p90, ple4, ple2c, ple2

st.title("Calculadora predictiva (Guselkumab)")
st.caption("Predicción a semana 16 y 24: PASI90, PASI≤4 y PASI≤2 condicionado a PASI≤4 (red neuronal + calibración).")

models = get_models()

with st.form("form"):
    c1, c2 = st.columns(2)
    with c1:
        sexo = st.selectbox("Sexo", ["Mujer", "Hombre"])
        edad = st.number_input("Edad (años)", 0.0, 120.0, 45.0, 1.0)
        imc = st.number_input("IMC", 10.0, 70.0, 27.0, 0.1)
    with c2:
        pasi = st.number_input("PASI basal", 0.0, 60.0, 18.0, 0.1)
        artritis = st.selectbox("Artritis psoriásica", ["No", "Sí"])
        nprev = st.number_input("Nº biológicos previos", 0.0, 20.0, 0.0, 1.0)
    ok = st.form_submit_button("Calcular")

if ok:
    X = pd.DataFrame([{
        "SEXO_BIN": 1 if sexo=="Mujer" else 0,   # en tu Excel: Mujer=1, Hombre=0
        "EDAD": float(edad),
        "IMC": float(imc),
        "PASI_BASAL": float(pasi),
        "ARTRITIS": 1 if artritis=="Sí" else 0,
        "N_BIO_PREV": float(nprev),
    }], columns=FEATURES)

    st.subheader("Resultados")
    for wk in [16, 24]:
        p90, ple4, ple2c, ple2 = predict(models[wk], X)
        st.markdown(f"### Semana {wk}")
        st.metric("P(PASI90)", f"{p90*100:.1f}%")
        st.metric("P(PASI ≤ 4)", f"{ple4*100:.1f}%")
        st.metric("P(PASI ≤ 2) (aprox.)", f"{ple2*100:.1f}%")
        st.divider()

st.caption("P(PASI≤2) se estima como P(PASI≤4)×P(PASI≤2 | PASI≤4).")
