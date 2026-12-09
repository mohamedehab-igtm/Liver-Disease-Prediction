from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="فحص مبدئي للكبد", page_icon="🩺", layout="centered")

MODEL_PATH = Path(__file__).parent / "models" / "best_model.joblib"


@st.cache_resource
def load_model():
    bundle = joblib.load(MODEL_PATH)
    return bundle["model"], bundle["features"]


# (المفتاح، الاسم، أقل قيمة، أكبر قيمة، القيمة الافتراضية، الخطوة، المدى الطبيعي)
FIELDS = [
    ("total_bilirubin", "Total Bilirubin (mg/dL)", 0.0, 80.0, 0.8, 0.1, "0.1 - 1.2"),
    ("direct_bilirubin", "Direct Bilirubin (mg/dL)", 0.0, 30.0, 0.2, 0.1, "0 - 0.3"),
    ("alk_phos", "Alkaline Phosphatase (IU/L)", 10.0, 3000.0, 100.0, 1.0, "44 - 147"),
    ("alt_sgpt", "ALT / SGPT (IU/L)", 1.0, 5000.0, 30.0, 1.0, "7 - 56"),
    ("ast_sgot", "AST / SGOT (IU/L)", 1.0, 5000.0, 30.0, 1.0, "10 - 40"),
    ("total_proteins", "Total Proteins (g/dL)", 2.0, 10.0, 7.0, 0.1, "6.0 - 8.3"),
    ("albumin", "Albumin (g/dL)", 0.5, 6.5, 4.0, 0.1, "3.5 - 5.0"),
    ("ag_ratio", "Albumin / Globulin Ratio", 0.1, 3.5, 1.2, 0.05, "1.1 - 2.5"),
]

st.title("🩺 فحص مبدئي لأمراض الكبد")
st.write("اكتب نتايج تحاليل الدم بتاعتك واضغط **افحص** عشان تشوف تقدير مبدئي.")

st.warning(
    "⚠️ دي أداة توعية فقط وليست تشخيصاً طبياً، ومش بديلة عن الدكتور. "
    "لو عندك أعراض (اصفرار في العين أو الجلد، ألم أو انتفاخ في البطن، إرهاق مستمر) "
    "أو تحاليلك خارج المدى الطبيعي، راجع طبيب."
)

if not MODEL_PATH.exists():
    st.error("ملف الموديل مش موجود. شغّل train_model.py الأول.")
    st.stop()

model, features = load_model()

values = {}
cols = st.columns(2)
for i, (key, label, lo, hi, default, step, normal) in enumerate(FIELDS):
    with cols[i % 2]:
        values[key] = st.number_input(
            label, min_value=lo, max_value=hi, value=default, step=step,
            help=f"المدى الطبيعي التقريبي: {normal}",
        )

if st.button("افحص", type="primary", use_container_width=True):
    row = pd.DataFrame([values])[features]
    p = float(model.predict_proba(row)[0, 1])

    st.subheader(f"نسبة الخطورة المقدّرة: {p:.0%}")
    st.progress(min(max(p, 0.0), 1.0))

    if p < 0.35:
        st.success("🟢 خطورة منخفضة. ده مش معناه إنك سليم 100%، لو عندك أعراض راجع دكتور.")
    elif p < 0.65:
        st.warning("🟡 خطورة متوسطة. يفضّل تعرض تحاليلك على دكتور.")
    else:
        st.error("🔴 خطورة عالية. راجع دكتور في أقرب وقت.")

    out_of_range = []
    for key, label, _lo, _hi, _default, _step, normal in FIELDS:
        low, high = (float(x) for x in normal.split(" - "))
        if not (low <= values[key] <= high):
            out_of_range.append(label)
    if out_of_range:
        st.info("تحاليل خارج المدى الطبيعي التقريبي: " + "، ".join(out_of_range))

st.caption("البيانات اللي بتكتبها بتتعالج في الجلسة بس ومش بتتخزن.")
