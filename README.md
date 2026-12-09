# فحص الكبد (Streamlit)

## تشغيل على جهازك
```
pip install -r requirements.txt
python train_model.py --data Liver.csv     # بيعمل models/best_model.joblib
streamlit run app.py
```

## نشر أونلاين (Streamlit Community Cloud)
1. ارفع الفولدر ده كله على GitHub (لازم `models/best_model.joblib` يكون فيه، ومعاه Liver.csv مش لازم).
2. ادخل share.streamlit.io، سجّل بحساب GitHub، دوس Create app.
3. اختار الـ repository واكتب `app.py` كـ Main file ودوس Deploy.

ملحوظة: نسخة scikit-learn في requirements.txt لازم تطابق النسخة اللي دربت بيها الموديل.
