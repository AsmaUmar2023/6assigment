# -*- coding: utf-8 -*-
"""
Spam Email Classification using Logistic Regression
Dataset: UCI Spambase
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
)
import matplotlib.pyplot as plt
import seaborn as sns


url = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "spambase/spambase.data"
)
column_names = [f"feature_{i}" for i in range(57)] + ["label"]

try:
    data = pd.read_csv(url, header=None, names=column_names)
except Exception as e:
    print(f"Error loading dataset: {e}")

    import os
    if os.path.exists("spambase.data"):
        data = pd.read_csv("spambase.data", header=None, names=column_names)
    else:
        raise

print("First 5 rows of the dataset:")
print(data.head())
print("\nLabel distribution:")
print(data['label'].value_counts())

X = data.drop("label", axis=1)
y = data["label"]


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print("\nTraining and Testing sizes:")
print("X_train:", X_train.shape, "X_test:", X_test.shape)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = LogisticRegression(max_iter=2000)
model.fit(X_train_scaled, y_train)


y_pred = model.predict(X_test_scaled)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

print("\nModel Performance Metrics:")
print("Accuracy:", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1-score:", round(f1, 4))

labels = ["Not Spam", "Spam"]
print("\nConfusion Matrix:")
print(" " * 12 + f"{labels[0]:>8}{labels[1]:>8}")
for i, row in enumerate(cm):
    print(f"{labels[i]:>10}  {row[0]:>8} {row[1]:>8}")


plt.figure(figsize=(6, 5))
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues",
    xticklabels=labels, yticklabels=labels
)
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Confusion Matrix Heatmap")
plt.savefig("confusion_matrix.png")
plt.show() 
print("\nHeatmap saved as 'confusion_matrix.png'.")
input()
