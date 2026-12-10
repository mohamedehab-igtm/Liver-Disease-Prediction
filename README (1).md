# Liver Disease Prediction

A small Streamlit web app that predicts whether a patient is likely to have liver disease from 8 blood test values. The model is a Random Forest classifier.

## Dataset

Indian Liver Patient records from Kaggle:
https://www.kaggle.com/datasets/abhi8923shriv/liver-disease-patient-dataset/data

Target: 1 = liver disease present, 0 = liver disease not present.

## Input features

- Total Bilirubin
- Direct Bilirubin
- Alkaline Phosphatase
- SGPT (ALT)
- SGOT (AST)
- Total Proteins
- Albumin
- Albumin / Globulin Ratio

## Model

Six classifiers were compared (Logistic Regression, Decision Tree, Random Forest, KNN, Naive Bayes, SVM). Random Forest scored highest and is the model saved in `models/best_model.joblib`.

| Evaluation | Accuracy |
|---|---|
| Original train/test split | 99.7% |
| After removing duplicate rows, then re-splitting | about 92.6% |

The dataset contains many duplicated rows (only about 2,400 unique ones), so many test rows also appear in the training set. This inflates the first number. The second number is a more realistic estimate.

## Project structure

```
app.py                      Streamlit application
requirements.txt            Python dependencies
models/best_model.joblib    Trained Random Forest model
```

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy

Push this repository to GitHub, then create a new app on Streamlit Community Cloud (https://share.streamlit.io) and set `app.py` as the main file.

## Disclaimer

This project is for educational purposes only. It is not a medical device and must not be used for diagnosis. Always consult a qualified doctor.
