from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).parent
# Works whether the model is in the repo root or inside a "models" folder
MODEL_CANDIDATES = [BASE_DIR / "best_model.joblib", BASE_DIR / "models" / "best_model.joblib"]

STETHOSCOPE = "\U0001FA7A"

TEXT = {
    "ar": {
        "page_title": "\u0641\u062d\u0635 \u0645\u0628\u062f\u0626\u064a \u0644\u0644\u0643\u0628\u062f",
        "title": "\u0641\u062d\u0635 \u0645\u0628\u062f\u0626\u064a \u0644\u0623\u0645\u0631\u0627\u0636 \u0627\u0644\u0643\u0628\u062f",
        "intro": "\u0627\u0643\u062a\u0628 \u0646\u062a\u0627\u064a\u062c \u062a\u062d\u0627\u0644\u064a\u0644 \u0627\u0644\u062f\u0645 \u0628\u062a\u0627\u0639\u062a\u0643 \u0648\u0627\u0636\u063a\u0637 \u0627\u0641\u062d\u0635 \u0639\u0634\u0627\u0646 \u062a\u0634\u0648\u0641 \u062a\u0642\u062f\u064a\u0631 \u0645\u0628\u062f\u0626\u064a.",
        "warning": "\u062f\u064a \u0623\u062f\u0627\u0629 \u062a\u0648\u0639\u064a\u0629 \u0641\u0642\u0637 \u0648\u0644\u064a\u0633\u062a \u062a\u0634\u062e\u064a\u0635\u0627\u064b \u0637\u0628\u064a\u0627\u064b\u060c \u0648\u0645\u0634 \u0628\u062f\u064a\u0644\u0629 \u0639\u0646 \u0627\u0644\u062f\u0643\u062a\u0648\u0631. \u0644\u0648 \u0639\u0646\u062f\u0643 \u0623\u0639\u0631\u0627\u0636 (\u0627\u0635\u0641\u0631\u0627\u0631 \u0641\u064a \u0627\u0644\u0639\u064a\u0646 \u0623\u0648 \u0627\u0644\u062c\u0644\u062f\u060c \u0623\u0644\u0645 \u0623\u0648 \u0627\u0646\u062a\u0641\u0627\u062e \u0641\u064a \u0627\u0644\u0628\u0637\u0646\u060c \u0625\u0631\u0647\u0627\u0642 \u0645\u0633\u062a\u0645\u0631) \u0623\u0648 \u062a\u062d\u0627\u0644\u064a\u0644\u0643 \u062e\u0627\u0631\u062c \u0627\u0644\u0645\u062f\u0649 \u0627\u0644\u0637\u0628\u064a\u0639\u064a\u060c \u0631\u0627\u062c\u0639 \u0637\u0628\u064a\u0628.",
        "button": "\u0627\u0641\u062d\u0635",
        "high": "\u0627\u0644\u0646\u062a\u064a\u062c\u0629: \u0627\u062d\u062a\u0645\u0627\u0644 \u0648\u062c\u0648\u062f \u0645\u0634\u0643\u0644\u0629 \u0641\u064a \u0627\u0644\u0643\u0628\u062f \u0645\u0631\u062a\u0641\u0639 ({p}). \u062f\u0647 \u062a\u0642\u062f\u064a\u0631 \u0645\u0628\u062f\u0626\u064a \u0628\u0633\u060c \u0631\u0627\u062c\u0639 \u062f\u0643\u062a\u0648\u0631 \u0648\u0623\u0639\u0645\u0644 \u0627\u0644\u062a\u062d\u0627\u0644\u064a\u0644 \u0648\u0627\u0644\u0641\u062d\u0648\u0635\u0627\u062a \u0627\u0644\u0644\u0627\u0632\u0645\u0629.",
        "low": "\u0627\u0644\u0646\u062a\u064a\u062c\u0629: \u0627\u062d\u062a\u0645\u0627\u0644 \u0648\u062c\u0648\u062f \u0645\u0634\u0643\u0644\u0629 \u0641\u064a \u0627\u0644\u0643\u0628\u062f \u0645\u0646\u062e\u0641\u0636 ({p}). \u062f\u0647 \u062a\u0642\u062f\u064a\u0631 \u0645\u0628\u062f\u0626\u064a \u0628\u0633\u060c \u0648\u0644\u0648 \u0639\u0646\u062f\u0643 \u0623\u0639\u0631\u0627\u0636 \u0631\u0627\u062c\u0639 \u062f\u0643\u062a\u0648\u0631.",
        "bad_direct": "\u0627\u0644\u0628\u064a\u0644\u064a\u0631\u0648\u0628\u064a\u0646 \u0627\u0644\u0645\u0628\u0627\u0634\u0631 \u0645\u064a\u0646\u0641\u0639\u0634 \u064a\u0628\u0642\u0649 \u0623\u0643\u0628\u0631 \u0645\u0646 \u0627\u0644\u0628\u064a\u0644\u064a\u0631\u0648\u0628\u064a\u0646 \u0627\u0644\u0643\u0644\u064a. \u0631\u0627\u062c\u0639 \u0627\u0644\u0642\u064a\u0645 \u0627\u0644\u0644\u064a \u0643\u062a\u0628\u062a\u0647\u0627.",
        "bad_albumin": "\u0627\u0644\u0623\u0644\u0628\u0648\u0645\u064a\u0646 \u0645\u064a\u0646\u0641\u0639\u0634 \u064a\u0628\u0642\u0649 \u0623\u0643\u0628\u0631 \u0645\u0646 \u0627\u0644\u0628\u0631\u0648\u062a\u064a\u0646 \u0627\u0644\u0643\u0644\u064a. \u0631\u0627\u062c\u0639 \u0627\u0644\u0642\u064a\u0645 \u0627\u0644\u0644\u064a \u0643\u062a\u0628\u062a\u0647\u0627.",
        "load_error": "\u062d\u0635\u0644\u062a \u0645\u0634\u0643\u0644\u0629 \u0641\u064a \u062a\u062d\u0645\u064a\u0644 \u0645\u0644\u0641 \u0627\u0644\u0645\u0648\u062f\u064a\u0644",
        "lab_note": "\u0627\u0644\u0645\u062f\u0649 \u0627\u0644\u0637\u0628\u064a\u0639\u064a \u0628\u064a\u062e\u062a\u0644\u0641 \u0645\u0646 \u0645\u0639\u0645\u0644 \u0644\u0645\u0639\u0645\u0644.",
    },
    "en": {
        "page_title": "Liver Disease Screening",
        "title": "Preliminary Liver Disease Screening",
        "intro": "Enter your blood test results and press Check to see a preliminary estimate.",
        "warning": "This is an awareness tool only, not a medical diagnosis, and it does not replace a doctor. If you have symptoms (yellowing of the eyes or skin, abdominal pain or swelling, persistent fatigue) or your results are outside the normal range, please see a doctor.",
        "button": "Check",
        "high": "Result: the chance of a liver problem is high ({p}). This is only a preliminary estimate. Please see a doctor for proper tests and examination.",
        "low": "Result: the chance of a liver problem is low ({p}). This is only a preliminary estimate. If you have symptoms, please see a doctor.",
        "bad_direct": "Direct bilirubin cannot be higher than total bilirubin. Please check the values you entered.",
        "bad_albumin": "Albumin cannot be higher than total proteins. Please check the values you entered.",
        "load_error": "Could not load the model file",
        "lab_note": "Normal ranges vary between labs.",
    },
}

# (column name used when training, label, min, max, default, step, help text per language)
FEATURES = [
    ("Total Bilirubin", "Total Bilirubin (mg/dL)", 0.0, 80.0, 1.0, 0.1, {"ar": "\u0635\u0628\u063a\u0629 \u0628\u062a\u062a\u0643\u0648\u0646 \u0645\u0646 \u062a\u0643\u0633\u064a\u0631 \u0643\u0631\u0627\u062a \u0627\u0644\u062f\u0645\u060c \u0648\u0628\u062a\u0632\u064a\u062f \u0645\u0639 \u0627\u0635\u0641\u0631\u0627\u0631 \u0627\u0644\u0639\u064a\u0646 \u0648\u0627\u0644\u062c\u0644\u062f. \u0627\u0644\u0637\u0628\u064a\u0639\u064a \u062a\u0642\u0631\u064a\u0628\u0627\u064b: 0.1 - 1.2", "en": "A pigment from the breakdown of red blood cells; it rises with yellowing of the eyes and skin. Approximate normal: 0.1 - 1.2"}),
    ("Direct Bilirubin", "Direct Bilirubin (mg/dL)", 0.0, 25.0, 0.3, 0.1, {"ar": "\u0627\u0644\u062c\u0632\u0621 \u0645\u0646 \u0627\u0644\u0628\u064a\u0644\u064a\u0631\u0648\u0628\u064a\u0646 \u0627\u0644\u0644\u064a \u0639\u062f\u0651\u0649 \u0639\u0644\u0649 \u0627\u0644\u0643\u0628\u062f. \u0627\u0644\u0637\u0628\u064a\u0639\u064a \u062a\u0642\u0631\u064a\u0628\u0627\u064b: \u0644\u062d\u062f 0.3", "en": "The part of bilirubin that has passed through the liver. Approximate normal: up to 0.3"}),
    ("Alkphos Alkaline Phosphotase", "Alkaline Phosphatase (IU/L)", 20.0, 2500.0, 208.0, 1.0, {"ar": "\u0625\u0646\u0632\u064a\u0645 \u0645\u0648\u062c\u0648\u062f \u0641\u064a \u0627\u0644\u0643\u0628\u062f \u0648\u0627\u0644\u0639\u0638\u0627\u0645. \u0627\u0644\u0637\u0628\u064a\u0639\u064a \u062a\u0642\u0631\u064a\u0628\u0627\u064b: 44 - 147", "en": "An enzyme found in the liver and bones. Approximate normal: 44 - 147"}),
    ("Sgpt Alamine Aminotransferase", "ALT / SGPT (IU/L)", 1.0, 2500.0, 35.0, 1.0, {"ar": "\u0625\u0646\u0632\u064a\u0645 \u0643\u0628\u062f\u064a \u0628\u064a\u0632\u064a\u062f \u0644\u0645\u0627 \u062e\u0644\u0627\u064a\u0627 \u0627\u0644\u0643\u0628\u062f \u062a\u062a\u0623\u0630\u0649. \u0627\u0644\u0637\u0628\u064a\u0639\u064a \u062a\u0642\u0631\u064a\u0628\u0627\u064b: 7 - 56", "en": "A liver enzyme that rises when liver cells are damaged. Approximate normal: 7 - 56"}),
    ("Sgot Aspartate Aminotransferase", "AST / SGOT (IU/L)", 1.0, 5000.0, 42.0, 1.0, {"ar": "\u0625\u0646\u0632\u064a\u0645 \u0645\u0648\u062c\u0648\u062f \u0641\u064a \u0627\u0644\u0643\u0628\u062f \u0648\u0627\u0644\u0639\u0636\u0644\u0627\u062a. \u0627\u0644\u0637\u0628\u064a\u0639\u064a \u062a\u0642\u0631\u064a\u0628\u0627\u064b: 10 - 40", "en": "An enzyme found in the liver and muscles. Approximate normal: 10 - 40"}),
    ("Total Protiens", "Total Proteins (g/dL)", 1.0, 12.0, 6.6, 0.1, {"ar": "\u0625\u062c\u0645\u0627\u0644\u064a \u0627\u0644\u0628\u0631\u0648\u062a\u064a\u0646\u0627\u062a \u0641\u064a \u0627\u0644\u062f\u0645. \u0627\u0644\u0637\u0628\u064a\u0639\u064a \u062a\u0642\u0631\u064a\u0628\u0627\u064b: 6.0 - 8.3", "en": "Total protein in the blood. Approximate normal: 6.0 - 8.3"}),
    ("ALB Albumin", "Albumin (g/dL)", 0.5, 7.0, 3.1, 0.1, {"ar": "\u0628\u0631\u0648\u062a\u064a\u0646 \u0628\u064a\u0635\u0646\u0639\u0647 \u0627\u0644\u0643\u0628\u062f. \u0627\u0644\u0637\u0628\u064a\u0639\u064a \u062a\u0642\u0631\u064a\u0628\u0627\u064b: 3.5 - 5.0", "en": "A protein made by the liver. Approximate normal: 3.5 - 5.0"}),
    ("A/G Ratio Albumin and Globulin Ratio", "Albumin / Globulin Ratio", 0.1, 4.0, 0.93, 0.01, {"ar": "\u0627\u0644\u0646\u0633\u0628\u0629 \u0628\u064a\u0646 \u0627\u0644\u0623\u0644\u0628\u0648\u0645\u064a\u0646 \u0648\u0627\u0644\u062c\u0644\u0648\u0628\u064a\u0648\u0644\u064a\u0646. \u0627\u0644\u0637\u0628\u064a\u0639\u064a \u062a\u0642\u0631\u064a\u0628\u0627\u064b: 1.1 - 2.5", "en": "The ratio between albumin and globulin. Approximate normal: 1.1 - 2.5"}),
]

BASE_CSS = """
<style>
div[data-testid="stFormSubmitButton"] button { width: 100%; }
</style>
"""

RTL_CSS = """
<style>
h1, .stMarkdown p, div[data-testid="stAlert"] { direction: rtl; text-align: right; }
</style>
"""


def find_model_path():
    for path in MODEL_CANDIDATES:
        if path.exists():
            return path
    return MODEL_CANDIDATES[0]


@st.cache_resource
def load_model():
    return joblib.load(find_model_path())


def build_input(values):
    """Build a one-row DataFrame with the exact column names the model was trained on."""
    return pd.DataFrame([values], columns=[f[0] for f in FEATURES])


def predict(model, row):
    """Return (label, probability_of_liver_disease). Class 1 = disease present."""
    proba = float(model.predict_proba(row)[0][list(model.classes_).index(1)])
    label = int(model.predict(row)[0])
    return label, proba


def check_values(values, t):
    """Return a list of messages for values that cannot be right together."""
    problems = []
    total_bil, direct_bil = values[0], values[1]
    total_protein, albumin = values[5], values[6]
    if direct_bil > total_bil:
        problems.append(t["bad_direct"])
    if albumin > total_protein:
        problems.append(t["bad_albumin"])
    return problems


def main():
    # The language choice is already in session_state on every rerun after the first
    current = st.session_state.get("lang", "ar")
    st.set_page_config(
        page_title=TEXT[current]["page_title"], page_icon=STETHOSCOPE, layout="centered"
    )
    st.markdown(BASE_CSS, unsafe_allow_html=True)

    lang = st.radio(
        "language",
        ["ar", "en"],
        format_func=lambda code: "\u0627\u0644\u0639\u0631\u0628\u064a\u0629" if code == "ar" else "English",
        horizontal=True,
        label_visibility="collapsed",
        key="lang",
    )
    t = TEXT[lang]
    if lang == "ar":
        st.markdown(RTL_CSS, unsafe_allow_html=True)

    st.title(STETHOSCOPE + " " + t["title"])
    st.write(t["intro"])
    st.warning(t["warning"])

    try:
        model = load_model()
    except Exception as exc:
        st.error(f"{t['load_error']}: {exc}")
        st.stop()

    with st.form("patient_form"):
        left, right = st.columns(2)
        values = []
        for i, (_, label, lo, hi, default, step, help_texts) in enumerate(FEATURES):
            column = left if i % 2 == 0 else right
            values.append(
                column.number_input(
                    label,
                    min_value=lo,
                    max_value=hi,
                    value=default,
                    step=step,
                    help=help_texts[lang] + " " + t["lab_note"],
                    key=f"feature_{i}",
                )
            )
        submitted = st.form_submit_button(t["button"], type="primary")

    if submitted:
        problems = check_values(values, t)
        if problems:
            for message in problems:
                st.error(message)
        else:
            label, proba = predict(model, build_input(values))
            pct = f"{proba:.0%}"
            if label == 1:
                st.error(t["high"].format(p=pct))
            else:
                st.success(t["low"].format(p=pct))
            st.progress(min(max(proba, 0.0), 1.0))


main()
