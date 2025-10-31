"""
evaluate.py
------------
Loads the trained model, evaluates its performance, and plots a confusion matrix.
"""
import sys
sys.path.append("D:\\PythonPackages")


import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, accuracy_score
from tensorflow.keras.models import load_model
from data_preprocessing import load_data
import os

DATA_PATH = "dataset"
MODEL_PATH = os.path.join("models", "speech_emotion_model.h5")
RESULTS_PATH = os.path.join("results")

X_train, X_test, y_train, y_test, le = load_data(DATA_PATH)
model = load_model(MODEL_PATH)

X_test = np.expand_dims(X_test, -1)
y_pred = np.argmax(model.predict(X_test), axis=1)

acc = accuracy_score(y_test, y_pred)
print(f"Test Accuracy: {acc * 100:.2f}%")

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=le.classes_, yticklabels=le.classes_)
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig(os.path.join(RESULTS_PATH, "confusion_matrix.png"))
plt.show()
