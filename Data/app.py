import warnings
warnings.filterwarnings("ignore", category=UserWarning)

import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeClassifier
import lightgbm as lgb

st.set_page_config(
    page_title="Analisis Kelayakan Air (ML + Forward Chaining & CF)",
    layout="wide"
)

CF_RULES_DEFAULT = {
    "R1": 0.65,
    "R2": 0.60,
    "R3": 0.55,
    "R4": 0.50,
    "R5": 0.45,
    "R6": 0.55,
    "R7": 0.50,
    "R8": 0.40,
}
CF_THRESHOLD_DEFAULT = 0.20

FITUR_COLS = [
    "ph", "Hardness", "Solids", "Chloramines", "Sulfate",
    "Conductivity", "Organic_carbon", "Trihalomethanes", "Turbidity"
]


@st.cache_resource
def latih_model(csv_path: str = "water_potability.csv"):
    df = pd.read_csv(csv_path)
    X = df[FITUR_COLS]
    y = df["Potability"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    prep_lgbm = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])
    prep_ridge = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    pipe_lgbm = Pipeline([
        ("prep", prep_lgbm),
        ("model", lgb.LGBMClassifier(random_state=42, verbose=-1))
    ])
    pipe_ridge = Pipeline([
        ("prep", prep_ridge),
        ("model", RidgeClassifier(random_state=42))
    ])

    pipe_lgbm.fit(X_train, y_train)
    pipe_ridge.fit(X_train, y_train)
    return pipe_lgbm, pipe_ridge, X_test


def combine_cf(cf1: float, cf2: float) -> float:
    if cf1 >= 0 and cf2 >= 0:
        return cf1 + cf2 * (1.0 - cf1)
    if cf1 < 0 and cf2 < 0:
        return cf1 + cf2 * (1.0 + cf1)
    denom = 1.0 - min(abs(cf1), abs(cf2))
    return (cf1 + cf2) / denom if denom != 0 else 0.0


def forward_chaining_cf(
    row: dict,
    pred_lgbm: int,
    pred_ridge: int,
    cf_rules: dict = CF_RULES_DEFAULT,
    threshold: float = CF_THRESHOLD_DEFAULT,
) -> dict:
    facts = set()
    fired_rules = []
    trace = []
    cf_values = []

    ph = row.get("ph")
    sulfate = row.get("Sulfate")
    thm = row.get("Trihalomethanes")
    solids = row.get("Solids")
    turb = row.get("Turbidity")
    chlor = row.get("Chloramines")

    if pd.notna(ph) and (ph < 6.5 or ph > 8.5):
        facts.add("ph_abnormal")
        cf_val = -abs(cf_rules["R1"])
        cf_values.append(cf_val)
        fired_rules.append("R1")
        trace.append(f"R1 aktif: pH={ph:.2f} di luar 6.5–8.5 -> CF={cf_val:+.2f}")

    if pd.notna(sulfate) and sulfate > 250.0:
        facts.add("sulfate_high")
        cf_val = -abs(cf_rules["R2"])
        cf_values.append(cf_val)
        fired_rules.append("R2")
        trace.append(f"R2 aktif: Sulfate={sulfate:.2f} > 250 -> CF={cf_val:+.2f}")

    if pd.notna(thm) and thm > 80.0:
        facts.add("thm_high")
        cf_val = -abs(cf_rules["R3"])
        cf_values.append(cf_val)
        fired_rules.append("R3")
        trace.append(f"R3 aktif: Trihalomethanes={thm:.2f} > 80 -> CF={cf_val:+.2f}")

    if pd.notna(solids) and solids > 500.0:
        facts.add("solids_high")
        cf_val = -abs(cf_rules["R4"])
        cf_values.append(cf_val)
        fired_rules.append("R4")
        trace.append(f"R4 aktif: Solids={solids:.2f} > 500 -> CF={cf_val:+.2f}")

    if (pd.notna(turb) and turb > 5.0) or (pd.notna(chlor) and chlor > 4.0):
        facts.add("turb_or_chlor_high")
        cf_val = -abs(cf_rules["R5"])
        cf_values.append(cf_val)
        fired_rules.append("R5")
        trace.append(
            f"R5 aktif: Turbidity={turb:.2f}, Chloramines={chlor:.2f} -> CF={cf_val:+.2f}"
        )

    risk_facts = {"ph_abnormal", "sulfate_high", "thm_high", "solids_high", "turb_or_chlor_high"}
    if len(facts & risk_facts) >= 2:
        facts.add("multi_parameter_risk")
        cf_val = -abs(cf_rules["R6"])
        cf_values.append(cf_val)
        fired_rules.append("R6")
        trace.append(f"R6 (Forward Chaining): >=2 risiko parameter -> CF={cf_val:+.2f}")

    if len(facts & risk_facts) == 0:
        facts.add("core_params_normal")
        cf_val = abs(cf_rules["R7"])
        cf_values.append(cf_val)
        fired_rules.append("R7")
        trace.append(f"R7 aktif: parameter utama aman -> CF={cf_val:+.2f}")

    if pred_lgbm == 1 and pred_ridge == 1:
        cf_val = abs(cf_rules["R8"])
        cf_values.append(cf_val)
        fired_rules.append("R8")
        trace.append(f"R8 (Integrasi ML): LightGBM=1 & Ridge=1 -> CF={cf_val:+.2f}")
    elif pred_lgbm == 0 and pred_ridge == 0:
        cf_val = -abs(cf_rules["R8"])
        cf_values.append(cf_val)
        fired_rules.append("R8")
        trace.append(f"R8 (Integrasi ML): LightGBM=0 & Ridge=0 -> CF={cf_val:+.2f}")
    else:
        cf_val = -0.5 * abs(cf_rules["R8"])
        cf_values.append(cf_val)
        fired_rules.append("R8")
        trace.append(
            f"R8 (Integrasi ML): perbedaan LightGBM={pred_lgbm} vs Ridge={pred_ridge} -> CF={cf_val:+.2f}"
        )

    cf_total = 0.0
    if cf_values:
        cf_total = cf_values[0]
        for nxt in cf_values[1:]:
            cf_total = combine_cf(cf_total, nxt)

    pred_rule = 1 if cf_total >= threshold else 0
    return {
        "cf_score": round(cf_total, 4),
        "pred_rule": pred_rule,
        "rules_fired": ", ".join(fired_rules),
        "trace": trace,
    }


st.title("Sistem Analisis Kelayakan Air (ML + Forward Chaining & CF)")
st.caption("Perbandingan LightGBM, Ridge Classifier, dan penalaran aturan berbasis Forward Chaining + Certainty Factor.")

try:
    pipe_lgbm, pipe_ridge, X_test = latih_model("water_potability.csv")
except FileNotFoundError:
    st.error("File `water_potability.csv` tidak ditemukan di direktori kerja. Letakkan file tersebut di folder yang sama dengan `app.py`.")
    st.stop()

presets = {
    "Air Cenderung Aman (Contoh Uji)": {
        "ph": 7.20, "Hardness": 180.0, "Solids": 320.0,
        "Chloramines": 2.50, "Sulfate": 150.0, "Conductivity": 410.0,
        "Organic_carbon": 11.0, "Trihalomethanes": 45.0, "Turbidity": 2.80,
    },
    "pH & Sulfat Tinggi (Risiko Tinggi)": {
        "ph": 5.40, "Hardness": 240.0, "Solids": 22000.0,
        "Chloramines": 7.20, "Sulfate": 380.0, "Conductivity": 560.0,
        "Organic_carbon": 16.5, "Trihalomethanes": 95.0, "Turbidity": 5.60,
    },
}

with st.sidebar:
    st.header("Preset & Parameter Aturan")
    preset_pilihan = st.selectbox("Preset Kasus Uji", list(presets.keys()))
    with st.expander("Pengaturan Bobot & Ambang CF"):
        cf_threshold = st.slider("Ambang Keputusan CF", -0.80, 0.80, CF_THRESHOLD_DEFAULT, 0.05)
        cf_r1 = st.slider("Bobot CF R1 (pH di luar 6.5–8.5)", 0.0, 0.95, CF_RULES_DEFAULT["R1"], 0.05)
        cf_r2 = st.slider("Bobot CF R2 (Sulfate > 250)", 0.0, 0.95, CF_RULES_DEFAULT["R2"], 0.05)
        cf_r8 = st.slider("Bobot CF R8 (Integrasi ML)", 0.0, 0.95, CF_RULES_DEFAULT["R8"], 0.05)

p = presets[preset_pilihan]
col1, col2 = st.columns(2)
with col1:
    ph = st.number_input("pH", value=float(p["ph"]), step=0.1)
    Hardness = st.number_input("Hardness", value=float(p["Hardness"]), step=1.0)
    Solids = st.number_input("Solids (TDS)", value=float(p["Solids"]), step=10.0)
    Chloramines = st.number_input("Chloramines", value=float(p["Chloramines"]), step=0.1)
    Sulfate = st.number_input("Sulfate", value=float(p["Sulfate"]), step=1.0)
with col2:
    Conductivity = st.number_input("Conductivity", value=float(p["Conductivity"]), step=1.0)
    Organic_carbon = st.number_input("Organic_carbon", value=float(p["Organic_carbon"]), step=0.5)
    Trihalomethanes = st.number_input("Trihalomethanes", value=float(p["Trihalomethanes"]), step=1.0)
    Turbidity = st.number_input("Turbidity", value=float(p["Turbidity"]), step=0.1)

if st.button("Analisis Kelayakan Air", type="primary"):
    row_dict = {
        "ph": float(ph), "Hardness": float(Hardness), "Solids": float(Solids),
        "Chloramines": float(Chloramines), "Sulfate": float(Sulfate),
        "Conductivity": float(Conductivity), "Organic_carbon": float(Organic_carbon),
        "Trihalomethanes": float(Trihalomethanes), "Turbidity": float(Turbidity),
    }
    X_input = pd.DataFrame([row_dict], columns=FITUR_COLS)

    pred_lgbm = int(pipe_lgbm.predict(X_input)[0])
    pred_ridge = int(pipe_ridge.predict(X_input)[0])

    rules_custom = dict(CF_RULES_DEFAULT)
    rules_custom["R1"] = float(cf_r1)
    rules_custom["R2"] = float(cf_r2)
    rules_custom["R8"] = float(cf_r8)

    fc = forward_chaining_cf(row_dict, pred_lgbm, pred_ridge, rules_custom, float(cf_threshold))
    label_map = {1: "LAYAK KONSUMSI (1)", 0: "TIDAK LAYAK KONSUMSI (0)"}

    res_l, res_r = st.columns(2)
    with res_l:
        st.subheader("Hasil Machine Learning")
        st.write(f"- **LightGBM:** {label_map[pred_lgbm]}")
        st.write(f"- **Ridge Classifier:** {label_map[pred_ridge]}")
    with res_r:
        st.subheader("Hasil AI Klasik (Forward Chaining + CF)")
        st.write(f"- **Keputusan Aturan:** {label_map[fc['pred_rule']]}")
        st.write(f"- **Skor CF Gabungan:** `{fc['cf_score']}` (Ambang: `{cf_threshold:.2f}`)")
        st.write(f"- **Aturan Aktif:** `{fc['rules_fired'] or '-'}`")
        for step in fc["trace"]:
            st.write(f"  - {step}")

    st.subheader("Catatan Risiko & Etika")
    st.info(
        "Risiko salah prediksi (terutama *false positive* kelayakan) dapat berdampak pada kesehatan jika ada "
        "cemaran di luar fitur dataset (seperti mikrobiologi atau logam berat). Gunakan hasil sistem sebagai "
        "skrining awal, bukan pengganti uji laboratorium resmi, serta jaga anonimitas data bila memakai sampel lapangan."
    )