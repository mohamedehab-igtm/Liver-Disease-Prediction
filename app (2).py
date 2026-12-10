from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).parent / "models" / "best_model.joblib"

# (column name used when the model was trained, label, min, max, default, step)
FEATURES = [
    ("Total Bilirubin", "Total Bilirubin (mg/dL)", 0.0, 80.0, 1.0, 0.1),
    ("Direct Bilirubin", "Direct Bilirubin (mg/dL)", 0.0, 25.0, 0.3, 0.1),
    ("Alkphos Alkaline Phosphotase", "Alkaline Phosphatase (IU/L)", 20.0, 2500.0, 208.0, 1.0),
    ("Sgpt Alamine Aminotransferase", "SGPT / ALT (IU/L)", 1.0, 2500.0, 35.0, 1.0),
    ("Sgot Aspartate Aminotransferase", "SGOT / AST (IU/L)", 1.0, 5000.0, 42.0, 1.0),
    ("Total Protiens", "Total Proteins (g/dL)", 1.0, 12.0, 6.6, 0.1),
    ("ALB Albumin", "Albumin (g/dL)", 0.5, 7.0, 3.1, 0.1),
    ("A/G Ratio Albumin and Globulin Ratio", "Albumin / Globulin Ratio", 0.1, 4.0, 0.93, 0.01),
]


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


def build_input(values):
    """Build a one-row DataFrame with the exact column names the model was trained on."""
    return pd.DataFrame([values], columns=[f[0] for f in FEATURES])


def predict(model, row):
    """Return (label, probability_of_liver_disease). Class 1 = disease present."""
    proba = float(model.predict_proba(row)[0][list(model.classes_).index(1)])
    label = int(model.predict(row)[0])
    return label, proba


def main():
    st.set_page_config(page_title="Liver Disease Prediction", layout="centered")
    st.title("Liver Disease Prediction")
    st.write("Enter the patient's lab values and press **Predict**.")

    try:
        model = load_model()
    except Exception as exc:
        st.error(f"Could not load the model file at {MODEL_PATH}: {exc}")
        st.stop()

    with st.form("patient_form"):
        left, right = st.columns(2)
        values = []
        for i, (_, label, lo, hi, default, step) in enumerate(FEATURES):
            column = left if i % 2 == 0 else right
            values.append(
                column.number_input(label, min_value=lo, max_value=hi, value=default, step=step)
            )
        submitted = st.form_submit_button("Predict")

    if submitted:
        label, proba = predict(model, build_input(values))
        if label == 1:
            st.error(f"Liver disease is likely. Estimated probability: {proba:.1%}")
        else:
            st.success(f"Liver disease is not likely. Estimated probability of disease: {proba:.1%}")
        st.progress(min(max(proba, 0.0), 1.0))

    st.caption(
        "Educational demo only. This is not a medical diagnosis. "
        "Please consult a qualified doctor for any health concern."
    )


main()
