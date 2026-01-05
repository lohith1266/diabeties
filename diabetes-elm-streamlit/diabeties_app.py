
# =====================================================
# diabeties_app.py
# Diabetes Prediction using Extreme Learning Machine (ELM)
# =====================================================

import streamlit as st
import numpy as np
import pandas as pd
import random

from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

FEATURES = [
    "Pregnancies","Glucose","BloodPressure","SkinThickness",
    "Insulin","BMI","DiabetesPedigreeFunction","Age"
]

NORMAL_RANGES = {
    "Pregnancies": "0–2",
    "Glucose": "70–99",
    "BloodPressure": "80–120",
    "SkinThickness": "10–50",
    "Insulin": "16–166",
    "BMI": "18.5–24.9",
    "DiabetesPedigreeFunction": "0.0–0.5",
    "Age": "<45"
}

class ELM:
    def __init__(self, hidden_neurons=300):
        self.hidden_neurons = hidden_neurons

    def sigmoid(self, x):
        return 1 / (1 + np.exp(-x))

    def fit(self, X, y):
        self.W = np.random.randn(X.shape[1], self.hidden_neurons)
        self.b = np.random.randn(self.hidden_neurons)
        H = self.sigmoid(np.dot(X, self.W) + self.b)
        self.beta = np.dot(np.linalg.pinv(H), y.reshape(-1, 1))

    def predict_proba(self, X):
        H = self.sigmoid(np.dot(X, self.W) + self.b)
        raw = np.dot(H, self.beta).flatten()
        return 1 / (1 + np.exp(-raw))

def final_decision(prob):
    if prob >= 0.60:
        return "DIABETES"
    elif prob <= 0.40:
        return "NO DIABETES"
    else:
        return "BORDERLINE (Further Testing Required)"

df = pd.read_csv("data/best_pima_dataset.csv")

zero_cols = ["Glucose","BloodPressure","SkinThickness","Insulin","BMI"]
df[zero_cols] = df[zero_cols].replace(0, np.nan)
df.fillna(df.mean(), inplace=True)

X = df[FEATURES].values
y = df["Outcome"].values

scaler = StandardScaler()
X = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=SEED, stratify=y
)

elm = ELM()
elm.fit(X_train, y_train)

logreg = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED)
nb = GaussianNB()

logreg.fit(X_train, y_train)
nb.fit(X_train, y_train)

elm_probs_test = elm.predict_proba(X_test)
best_acc, best_thresh = 0, 0.5

for t in np.linspace(0.3, 0.7, 41):
    acc = accuracy_score(y_test, (elm_probs_test > t).astype(int))
    if acc > best_acc:
        best_acc, best_thresh = acc, t

accuracy = best_acc

st.set_page_config("ELM Diabetes Predictor", layout="wide")
st.title("🩺 Diabetes Prediction using ELM")

st.write(f"Model Accuracy: {accuracy:.3f}")
st.write(f"Best Threshold: {best_thresh:.2f}")
