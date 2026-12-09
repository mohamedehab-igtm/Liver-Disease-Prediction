"""
تدريب موديل الكبد وحفظه في models/best_model.joblib

نفس خطوات الـ notebooks بتاعتك (EDA.ipynb) مع تعديلين مهمين:
  1) إزالة التكرار بعد ما بنشيل Age و Gender (لأن صفوف كتير بتبقى متطابقة بعدها).
  2) الـ imputer والـ scaler جوه الـ Pipeline عشان نفس المعالجة تتطبق في التطبيق.

التشغيل:
    python train_model.py --data Liver.csv
"""
import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# أسماء الأعمدة بعد التنضيف في EDA -> أسماء قصيرة بنستخدمها في التطبيق
RENAME = {
    "Total Bilirubin": "total_bilirubin",
    "Direct Bilirubin": "direct_bilirubin",
    "Alkphos Alkaline Phosphotase": "alk_phos",
    "Sgpt Alamine Aminotransferase": "alt_sgpt",
    "Sgot Aspartate Aminotransferase": "ast_sgot",
    "Total Protiens": "total_proteins",
    "ALB Albumin": "albumin",
    "A/G Ratio Albumin and Globulin Ratio": "ag_ratio",
}
FEATURES = list(RENAME.values())


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="latin1")
    df.columns = df.columns.str.replace("\xa0", "", regex=False).str.strip()
    df = df.rename(columns=RENAME)
    # 1 = مريض ، 2 = سليم  ->  1 = مريض ، 0 = سليم (زي EDA)
    df["Result"] = df["Result"].map({1: 1, 2: 0})
    df = df[FEATURES + ["Result"]]
    return df


def main(data_path: str, out_dir: str) -> None:
    df = load_data(data_path)
    print(f"الصفوف الأصلية: {len(df)}")

    # الداتا دي فيها تكرار كتير. بعد ما شلنا Age و Gender لازم نشيل التكرار تاني،
    # وإلا نفس الصف ممكن يبقى في train و test (تسريب بيانات) والنتيجة تطلع مبالغ فيها.
    df = df.drop_duplicates()
    print(f"بعد إزالة التكرار: {len(df)}")

    # نفس التحاليل بس النتيجة مختلفة؟ ده تعارض في الداتا
    conflicts = df.duplicated(subset=FEATURES, keep=False).sum()
    print(f"صفوف متطابقة في التحاليل ونتيجتها مختلفة: {conflicts}")
    df = df.drop_duplicates(subset=FEATURES, keep="first")

    X, y = df[FEATURES], df["Result"]
    print("توزيع النتيجة:\n", y.value_counts().to_string())

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    candidates = {
        "Random Forest": RandomForestClassifier(
            n_estimators=300, class_weight="balanced", n_jobs=-1, random_state=42
        ),
        "Logistic Regression": LogisticRegression(
            class_weight="balanced", max_iter=1000
        ),
    }

    best_name, best_pipe, best_auc = None, None, -1.0
    for name, clf in candidates.items():
        pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", clf),
        ])
        pipe.fit(X_train, y_train)
        proba = pipe.predict_proba(X_test)[:, 1]
        pred = (proba >= 0.5).astype(int)
        auc = roc_auc_score(y_test, proba)
        print(
            f"\n{name}: acc={accuracy_score(y_test, pred):.3f} "
            f"precision={precision_score(y_test, pred):.3f} "
            f"recall={recall_score(y_test, pred):.3f} "
            f"f1={f1_score(y_test, pred):.3f} auc={auc:.3f}"
        )
        if auc > best_auc:
            best_name, best_pipe, best_auc = name, pipe, auc

    print(f"\nالموديل المختار: {best_name} (ROC-AUC = {best_auc:.3f})")

    # نعيد التدريب على كل الداتا قبل الحفظ
    best_pipe.fit(X, y)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": best_pipe, "features": FEATURES, "name": best_name},
                out / "best_model.joblib")
    print(f"تم الحفظ في {out / 'best_model.joblib'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="Liver.csv")
    ap.add_argument("--out", default="models")
    args = ap.parse_args()
    main(args.data, args.out)
