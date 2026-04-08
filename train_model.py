# file: train_model.py

import pandas as pd
import numpy as np
import pickle

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from lightgbm import LGBMClassifier

from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
    roc_curve
)

# -------------------------
# Load Dataset
# -------------------------

df = pd.read_csv("dataset.csv")

if "Unnamed: 0" in df.columns:
    df.drop("Unnamed: 0", axis=1, inplace=True)

df.fillna("Unknown", inplace=True)

# -------------------------
# Create Target Variable
# -------------------------

df["Risk"] = (df["Credit amount"] > 4000).astype(int)

# -------------------------
# Encode Categorical Columns
# -------------------------

categorical_cols = [
    "Sex",
    "Housing",
    "Saving accounts",
    "Checking account",
    "Purpose"
]

encoders = {}

for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le

# -------------------------
# Split Features & Target
# -------------------------

X = df.drop(["Risk", "Credit amount"], axis=1)
y = df["Risk"]

# -------------------------
# Train Test Split
# -------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# -------------------------
# Logistic Regression Model
# -------------------------

log_model = LogisticRegression(max_iter=2000)

log_model.fit(X_train, y_train)

log_pred = log_model.predict(X_test)

log_probs = log_model.predict_proba(X_test)[:, 1]

print("\nLogistic Regression Results")

print("Accuracy:", accuracy_score(y_test, log_pred))

print("ROC-AUC:", roc_auc_score(y_test, log_probs))

# -------------------------
# LightGBM Model
# -------------------------

lgb_model = LGBMClassifier(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=5,
    random_state=42
)

lgb_model.fit(X_train, y_train)

lgb_pred = lgb_model.predict(X_test)

lgb_probs = lgb_model.predict_proba(X_test)[:, 1]

print("\nLightGBM Results")

print("Accuracy:", accuracy_score(y_test, lgb_pred))

print("ROC-AUC:", roc_auc_score(y_test, lgb_probs))

print("\nClassification Report\n")

print(classification_report(y_test, lgb_pred))

# -------------------------
# Save Model + Encoders
# -------------------------

pickle.dump(
    {
        "model": lgb_model,
        "encoders": encoders,
        "features": X.columns.tolist()
    },
    open("model.pkl", "wb")
)

print("\nModel and encoders saved as model.pkl")

# -------------------------
# Confusion Matrix
# -------------------------

cm = confusion_matrix(y_test, lgb_pred)

plt.figure(figsize=(6, 4))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.show()

# -------------------------
# ROC Curve
# -------------------------

fpr, tpr, thresholds = roc_curve(y_test, lgb_probs)

plt.figure()

plt.plot(fpr, tpr, label=f"ROC Curve (AUC = {roc_auc_score(y_test, lgb_probs):.2f})")
plt.plot([0, 1], [0, 1], '--')

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")

plt.title("ROC Curve")

plt.legend()

plt.show()

# -------------------------
# Feature Importance
# -------------------------

importance = lgb_model.feature_importances_

feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": importance
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

plt.figure(figsize=(8, 5))

sns.barplot(
    x="Importance",
    y="Feature",
    data=feature_importance
)

plt.title("Feature Importance")

plt.show()