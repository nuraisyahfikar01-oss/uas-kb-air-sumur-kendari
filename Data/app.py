import json
import joblib
import pandas as pd
import streamlit as st
from fc_cf_engine import default_rules, run_forward_chaining

st.set_page_config(
    page_title="Kelayakan Air Sumur Kendari (ML + FC-CF)",
    layout="wide",
)

# Preset data anonim (tanpa RT/RW & koordinat) merujuk studi kasus 5 sumur Wowawanggu (Izzah, 2018)
# Nilai parameter di luar pengukuran lapangan diisi nilai bawaan standar agar ML & FC-CF tetap berjalan
PRESETS = {
    "Input Manual": {
        "ph": 7.0,
        "Hardness": 150.0,
        "Solids": 500.0,
        "Chloramines": 7.0,
        "Sulfate": 250.0,
        "Conductivity": 400.0,
        "Organic_carbon": 14.0,
        "Trihalomethanes": 60.0,
        "Turbidity": 3.5,
        "fe_mg_l": 0.3,
        "coliform_mpn": 0.0,
        "ecoli_mpn": 0.0,
    },
    "Wowawanggu - Sumur 1": {
        "ph": 7.0,
        "Hardness": 120.0,
        "Solids": 8.5,
        "Chloramines": 7.0,
        "Sulfate": 250.0,
        "Conductivity": 400.0,
        "Organic_carbon": 14.0,
        "Trihalomethanes": 60.0,
        "Turbidity": 3.5,
        "fe_mg_l": 1.306,
        "coliform_mpn": 55.33,
        "ecoli_mpn": 0.79,
    },
    "Wowawanggu - Sumur 2": {
        "ph": 7.0,
        "Hardness": 120.0,
        "Solids": 8.5,
        "Chloramines": 7.0,
        "Sulfate": 250.0,
        "Conductivity": 400.0,
        "Organic_carbon": 14.0,
        "Trihalomethanes": 60.0,
        "Turbidity": 3.5,
        "fe_mg_l": 1.746,
        "coliform_mpn": 65.35,
        "ecoli_mpn": 1.37,
    },
    "Wowawanggu - Sumur 3": {
        "ph": 7.0,
        "Hardness": 120.0,
        "Solids": 8.5,
        "Chloramines": 7.0,
        "Sulfate": 250.0,
        "Conductivity": 400.0,
        "Organic_carbon": 14.0,
        "Trihalomethanes": 60.0,
        "Turbidity": 3.5,
        "fe_mg_l": 1.371,
        "coliform_mpn": 49.69,
        "ecoli_mpn": 1.09,
    },
    "Wowawanggu - Sumur 4": {
        "ph": 6.0,
        "Hardness": 120.0,
        "Solids": 8.5,
        "Chloramines": 7.0,
        "Sulfate": 250.0,
        "Conductivity": 400.0,
        "Organic_carbon": 14.0,
        "Trihalomethanes": 60.0,
        "Turbidity": 3.5,
        "fe_mg_l": 1.482,
        "coliform_mpn": 42.33,
        "ecoli_mpn": 0.98,
    },
    "Wowawanggu - Sumur 5": {
        "ph": 7.0,
        "Hardness": 120.0,
        "Solids": 8.5,
        "Chloramines": 7.0,
        "Sulfate": 250.0,
        "Conductivity": 400.0,
        "Organic_carbon": 14.0,
        "Trihalomethanes": 60.0,
        "Turbidity": 3.5,
        "fe_mg_l": 1.816,
        "coliform_mpn": 96.42,
        "ecoli_mpn": 1.28,
    },
}

FIELD_KEYS = [
    "ph",
    "Hardness",
    "Solids",
    "Chloramines",
    "Sulfate",
    "Conductivity",
    "Organic_carbon",
    "Trihalomethanes",
    "Turbidity",
    "fe_mg_l",
    "coliform_mpn",
    "ecoli_mpn",
]


def _init_inputs(preset_name: str = "Input Manual"):
    data = PRESETS[preset_name]
    for k in FIELD_KEYS:
        st.session_state[f"inp_{k}"] = float(data[k])


def _on_preset_change():
    _init_inputs(st.session_state["preset_selector"])


if "inp_ph" not in st.session_state:
    _init_inputs("Input Manual")


@st.cache_resource
def load_artifacts():
    lgbm = joblib.load("artifacts/lgbm_model.joblib")
    ridge = joblib.load("artifacts/ridge_model.joblib")
    with open("artifacts/metrics.json", "r", encoding="utf-8") as f:
        metrics = json.load(f)
    return lgbm, ridge, metrics


st.title("Klasifikasi Kelayakan Air Sumur Permukiman Kendari & Rekomendasi Pengolahan")
st.caption(
    "Integrasi LightGBM, Ridge Classifier, dan Forward Chaining + Certainty Factor (FC–CF). "
    "Masukkan parameter air sumur Anda. Hasil bersifat skrining awal dan tidak menggantikan uji laboratorium."
)

try:
    lgbm_model, ridge_model, metrics_data = load_artifacts()
except FileNotFoundError:
    st.error("File di folder artifacts/ belum ada. Jalankan `python train_model.py` dulu di terminal.")
    st.stop()

tab1, tab2, tab3 = st.tabs(["Simulasi & Rekomendasi", "Evaluasi Model ML", "Etika & Data"])

with tab1:
    st.sidebar.header("Preset & Pengaturan CF")
    st.sidebar.selectbox(
        "Pilih Skenario / Sumur Kendari",
        options=list(PRESETS.keys()),
        key="preset_selector",
        on_change=_on_preset_change,
    )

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
        ph = st.number_input("pH", 0.0, 14.0, step=0.1, key="inp_ph")
        hardness = st.number_input("Hardness (mg/L)", 0.0, 600.0, step=1.0, key="inp_Hardness")
        solids = st.number_input("Solids / TDS (mg/L)", 0.0, 70000.0, step=10.0, key="inp_Solids")
        st.caption(
            "Model dilatih pada dataset publik dengan nilai Solids yang jauh lebih besar daripada TDS air minum umumnya. "
            "Untuk nilai di luar skala itu, prediksi model kurang andal; aturan FC–CF tetap berlaku."
        )
        chloramines = st.number_input("Chloramines (mg/L)", 0.0, 20.0, step=0.1, key="inp_Chloramines")

    with c2:
        sulfate = st.number_input("Sulfate (mg/L)", 0.0, 600.0, step=1.0, key="inp_Sulfate")
        conductivity = st.number_input("Conductivity (µS/cm)", 0.0, 1000.0, step=5.0, key="inp_Conductivity")
        organic_carbon = st.number_input("Organic Carbon (ppm)", 0.0, 40.0, step=0.5, key="inp_Organic_carbon")
        trihalomethanes = st.number_input("Trihalomethanes (µg/L)", 0.0, 150.0, step=1.0, key="inp_Trihalomethanes")

    with c3:
        turbidity = st.number_input("Turbidity (NTU)", 0.0, 20.0, step=0.1, key="inp_Turbidity")
        fe_mg_l = st.number_input("Besi / Fe (mg/L)", 0.0, 10.0, step=0.05, key="inp_fe_mg_l")
        coliform_mpn = st.number_input("Total Coliform (/100 mL)", 0.0, 500.0, step=1.0, key="inp_coliform_mpn")
        ecoli_mpn = st.number_input("E. coli (/100 mL)", 0.0, 100.0, step=0.1, key="inp_ecoli_mpn")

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

    st.markdown(
        """
        <style>
        .pred-card {
            border: 1px solid #d0d7de;
            border-radius: 10px;
            padding: 14px 16px;
            background-color: #f8fafc;
        }
        .pred-label {
            font-size: 0.9rem;
            color: #475569;
            margin-bottom: 6px;
        }
        .pred-value {
            font-size: 1.35rem;
            font-weight: 700;
            color: #0f172a;
            line-height: 1.3;
            word-wrap: break-word;
            overflow-wrap: anywhere;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    label_lgbm = "Layak (1)" if pred_lgbm == 1 else "Tidak Layak (0)"
    label_ridge = "Layak (1)" if pred_ridge == 1 else "Tidak Layak (0)"

    m1, m2 = st.columns(2)
    with m1:
        st.markdown(
            f"""
            <div class="pred-card">
                <div class="pred-label">Prediksi LightGBM</div>
                <div class="pred-value">{label_lgbm}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with m2:
        st.markdown(
            f"""
            <div class="pred-card">
                <div class="pred-label">Prediksi Ridge Classifier</div>
                <div class="pred-value">{label_ridge}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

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
        "- **Sumber Data:** Dataset latih publik `water_potability.csv`; data lapangan sekunder dari lima sumur bor Wowawanggu, Kendari, dirujuk pada Izzah (2018) untuk studi kasus di paper.\n"
        "- **Risiko Salah Prediksi:** Hasil sistem bersifat pendukung keputusan awal dan tidak menggantikan uji laboratorium resmi.\n"
        "- **SDGs:** Mendukung **SDG 6 (Air Bersih dan Sanitasi Layak)**."
    )
