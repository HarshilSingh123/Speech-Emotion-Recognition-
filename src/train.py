"""
train.py
--------
Loads data, builds the CNN model, trains it, and saves the trained model.
"""
import sys
sys.path.append("D:\\PythonPackages")

import numpy as np
import matplotlib.pyplot as plt
import os
from data_preprocessing import load_data
from model import build_cnn

# Paths
DATA_PATH = "dataset"
MODEL_PATH = os.path.join("models", "speech_emotion_model.h5")
RESULTS_PATH = os.path.join("results")

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

print("Loading dataset...")
X_train, X_test, y_train, y_test, le = load_data(DATA_PATH)
print(f"Training samples: {X_train.shape[0]}, Testing samples: {X_test.shape[0]}")

# Reshape for CNN input
X_train = np.expand_dims(X_train, -1)
X_test = np.expand_dims(X_test, -1)

# Build and train model
model = build_cnn((40, 1), len(np.unique(y_train)))

print("Training model...")
history = model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=40,
    batch_size=32
)

# Save model
model.save(MODEL_PATH)
print(f"Model saved at: {MODEL_PATH}")

# Save accuracy plot
plt.figure(figsize=(8, 4))
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Model Accuracy Over Epochs')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.savefig(os.path.join(RESULTS_PATH, "accuracy_plot.png"))
plt.show()

# Save loss plot
plt.figure(figsize=(8, 4))
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Model Loss Over Epochs')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.savefig(os.path.join(RESULTS_PATH, "loss_plot.png"))
plt.show()
