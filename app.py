import json
import joblib
import pandas as pd
import streamlit as st
from fc_cf_engine import default_rules, run_forward_chaining

st.set_page_config(
    page_title="Kelayakan Air Sumur Kendari (ML + FC-CF)",
    layout="wide",
)

KENDARI_PRESETS = {
    "Input Manual": None,
    "Wowawanggu - Sumur 1 (RT 13 RW 04)": {
        "ph": 7.0, "Hardness": 93.81, "Solids": 8.39, "Chloramines": 7.13,
        "Sulfate": 333.07, "Conductivity": 421.88, "Organic_carbon": 14.22,
        "Trihalomethanes": 66.62, "Turbidity": 3.2, "fe_mg_l": 1.306,
        "coliform_mpn": 55.33, "ecoli_mpn": 0.79,
    },
    "Wowawanggu - Sumur 2 (RT 09 RW 03)": {
        "ph": 7.0, "Hardness": 159.48, "Solids": 8.52, "Chloramines": 7.13,
        "Sulfate": 333.07, "Conductivity": 421.88, "Organic_carbon": 14.22,
        "Trihalomethanes": 66.62, "Turbidity": 3.7, "fe_mg_l": 1.746,
        "coliform_mpn": 65.35, "ecoli_mpn": 1.37,
    },
    "Wowawanggu - Sumur 3 (RT 01 RW 01)": {
        "ph": 7.0, "Hardness": 113.42, "Solids": 8.49, "Chloramines": 7.13,
        "Sulfate": 333.07, "Conductivity": 421.88, "Organic_carbon": 14.22,
        "Trihalomethanes": 66.62, "Turbidity": 3.4, "fe_mg_l": 1.371,
        "coliform_mpn": 49.69, "ecoli_mpn": 1.09,
    },
    "Wowawanggu - Sumur 4 (RT 06 RW 02)": {
        "ph": 6.0, "Hardness": 90.36, "Solids": 8.48, "Chloramines": 7.13,
        "Sulfate": 333.07, "Conductivity": 421.88, "Organic_carbon": 14.22,
        "Trihalomethanes": 66.62, "Turbidity": 3.3, "fe_mg_l": 1.482,
        "coliform_mpn": 42.33, "ecoli_mpn": 0.98,
    },
    "Wowawanggu - Sumur 5 (RT 15 RW 05)": {
        "ph": 7.0, "Hardness": 146.51, "Solids": 8.52, "Chloramines": 7.13,
        "Sulfate": 333.07, "Conductivity": 421.88, "Organic_carbon": 14.22,
        "Trihalomethanes": 66.62, "Turbidity": 3.9, "fe_mg_l": 1.816,
        "coliform_mpn": 96.42, "ecoli_mpn": 1.28,
    },
}


@st.cache_resource
def load_artifacts():
    lgbm = joblib.load("artifacts/lgbm_model.joblib")
    ridge = joblib.load("artifacts/ridge_model.joblib")
    with open("artifacts/metrics.json", "r", encoding="utf-8") as f:
        metrics = json.load(f)
    return lgbm, ridge, metrics


st.markdown(
    """
    <div style="background-color:#E0F2FE; border-left:6px solid #0369A1; padding:14px 18px; border-radius:8px; margin-bottom:8px;">
        <div style="font-size:28px; font-weight:800; color:#0F172A; line-height:1.25;">
            Klasifikasi Kelayakan Air Sumur Permukiman Kendari &amp; Rekomendasi Pengolahan
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)
st.caption(
    "Integrasi LightGBM, Ridge Classifier, dan Forward Chaining + Certainty Factor (FC–CF). "
    "Data sumur Wowawanggu merupakan data sekunder rujukan (Izzah, 2018)."
)

try:
    lgbm_model, ridge_model, metrics_data = load_artifacts()
except FileNotFoundError:
    st.error("File di folder artifacts/ belum ada. Jalankan `python train_model.py` dulu di terminal.")
    st.stop()

tab1, tab2, tab3 = st.tabs(["Simulasi & Rekomendasi", "Evaluasi Model ML", "Etika & Data"])

with tab1:
    st.sidebar.header("Preset & Pengaturan CF")
    preset_choice = st.sidebar.selectbox("Pilih Skenario / Sumur Kendari", list(KENDARI_PRESETS.keys()))
    preset = KENDARI_PRESETS[preset_choice] or {}

    cf_overrides = {}
    for r in default_rules():
        cf_overrides[r.rule_id] = st.sidebar.slider(
            f"{r.rule_id}: {r.conclusion_key}",
            min_value=0.10,
            max_value=0.99,
            value=float(r.cf_rule),
            step=0.01,
        )
        
    c1, c2, c3 = st.columns(3)
with c1:
    ph = st.number_input("pH", 0.0, 14.0, float(preset.get("ph", 7.0)), step=0.1)
    hardness = st.number_input("Hardness (mg/L)", 0.0, 600.0, float(preset.get("Hardness", 150.0)), step=1.0)
    solids = st.number_input("Solids / TDS (mg/L)", 0.0, 70000.0, float(preset.get("Solids", 500.0)), step=10.0)
    chloramines = st.number_input("Chloramines (mg/L)", 0.0, 20.0, float(preset.get("Chloramines", 7.0)), step=0.1)

with c2:
    sulfate = st.number_input("Sulfate (mg/L)", 0.0, 600.0, float(preset.get("Sulfate", 250.0)), step=1.0)
    conductivity = st.number_input("Conductivity (µS/cm)", 0.0, 1000.0, float(preset.get("Conductivity", 400.0)), step=5.0)
    organic_carbon = st.number_input("Organic Carbon (ppm)", 0.0, 40.0, float(preset.get("Organic_carbon", 14.0)), step=0.5)
    trihalomethanes = st.number_input("Trihalomethanes (µg/L)", 0.0, 150.0, float(preset.get("Trihalomethanes", 60.0)), step=1.0)

with c3:
    turbidity = st.number_input("Turbidity (NTU)", 0.0, 20.0, float(preset.get("Turbidity", 3.5)), step=0.1)
    fe_mg_l = st.number_input("Besi / Fe (mg/L) [Kendari]", 0.0, 10.0, float(preset.get("fe_mg_l", 0.3)), step=0.05)
    coliform_mpn = st.number_input("Total Coliform (/100 mL) [Kendari]", 0.0, 500.0, float(preset.get("coliform_mpn", 0.0)), step=1.0)
    ecoli_mpn = st.number_input("E. coli (/100 mL) [Kendari]", 0.0, 100.0, float(preset.get("ecoli_mpn", 0.0)), step=0.1)

    model_utama = st.radio("Model ML yang dihubungkan ke FC–CF", ["LightGBM", "Ridge Classifier"], horizontal=True)

    ml_df = pd.DataFrame([{
        "ph": ph,
        "Hardness": hardness,
        "Solids": solids,
        "Chloramines": chloramines,
        "Sulfate": sulfate,
        "Conductivity": conductivity,
        "Organic_carbon": organic_carbon,
        "Trihalomethanes": trihalomethanes,
        "Turbidity": turbidity,
    }])

    pred_lgbm = int(lgbm_model.predict(ml_df)[0])
    pred_ridge = int(ridge_model.predict(ml_df)[0])
    active_pred = pred_lgbm if model_utama == "LightGBM" else pred_ridge

    m1, m2 = st.columns(2)
    with m1:
        with st.container(border=True):
            st.caption("Prediksi LightGBM")
            st.markdown(f"**{'Layak (1)' if pred_lgbm == 1 else 'Tidak Layak (0)'}**")

    with m2:
        with st.container(border=True):
            st.caption("Prediksi Ridge Classifier")
            st.markdown(f"**{'Layak (1)' if pred_ridge == 1 else 'Tidak Layak (0)'}**")

    facts = {
        "ml_potable": active_pred,
        "ph": ph,
        "Turbidity": turbidity,
        "Hardness": hardness,
        "fe_mg_l": fe_mg_l,
        "coliform_mpn": coliform_mpn,
        "ecoli_mpn": ecoli_mpn,
    }

    conclusions, trace = run_forward_chaining(facts, cf_overrides=cf_overrides)

    st.subheader("Rekomendasi Forward Chaining & Certainty Factor")
    if conclusions:
        for topic, info in sorted(conclusions.items(), key=lambda x: x[1]["cf"], reverse=True):
            st.info(
                f"**{topic}** — **CF Gabungan: {info['cf']:.2f}** (Aturan: {', '.join(info['rules'])})\n\n"
                f"{info['recommendation']}"
            )
    else:
        st.warning("Tidak ada aturan yang terpicu.")

    with st.expander("Jejak Langkah Forward Chaining"):
        for line in trace:
            st.write(f"- {line}")

with tab2:
    st.subheader("Hasil Evaluasi Model (5-Fold CV & Test Set)")
    rows = []
    for m_name, v in metrics_data.items():
        rows.append({
            "Model": m_name,
            "CV Acc": v["cv_accuracy"],
            "CV Prec": v["cv_precision"],
            "CV Rec": v["cv_recall"],
            "CV F1": v["cv_f1"],
            "Test Acc": v["test_accuracy"],
            "Test Prec": v["test_precision"],
            "Test Rec": v["test_recall"],
            "Test F1": v["test_f1"],
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True)
    for m_name, v in metrics_data.items():
        st.write(f"**Confusion Matrix ({m_name})** `[[TN, FP], [FN, TP]]`: `{v['confusion_matrix']}`")

with tab3:
    st.subheader("Etika, Privasi Data, Risiko & SDGs")
    st.markdown(
        "- **Privasi (UU PDP):** Tidak memuat data pribadi atau data medis warga.\n"
        "- **Sumber Data:** Dataset latih publik `water_potability.csv`; data 5 sumur Wowawanggu (Kendari) merujuk pada publikasi Izzah (2018) sebagai data sekunder.\n"
        "- **Risiko Salah Prediksi:** Hasil sistem bersifat pendukung keputusan awal dan tidak menggantikan uji laboratorium resmi.\n"
        "- **SDGs:** Mendukung **SDG 6 (Air Bersih dan Sanitasi Layak)**."
    )
