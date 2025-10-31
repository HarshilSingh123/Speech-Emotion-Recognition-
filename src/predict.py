"""
predict.py
-----------
Loads the trained model and predicts the emotion for a given audio sample.
"""

import os
import sys
import numpy as np
import librosa
from tensorflow.keras.models import load_model
from data_preprocessing import extract_features

# Add your Python packages path if needed (for Windows environments)
sys.path.append("D:\\PythonPackages")

# Paths
MODEL_PATH = "models/speech_emotion_model.h5"
SAMPLES_DIR = "samples"

# Emotion labels (based on your model’s label order)
emotion_list = [
    'neutral', 'calm', 'happy', 'sad', 'angry', 'fearful', 'disgust', 'surprised'
]

def predict_emotion(file_path):
    """Predict the emotion from a given audio file."""
    print(f"\n🎵 Analyzing: {file_path}")

    # Load the model
    if not os.path.exists(MODEL_PATH):
        print("❌ Error: Trained model not found. Please train the model first.")
        return

    model = load_model(MODEL_PATH)

    # Extract features
    feature = extract_features(file_path)
    if feature is None:
        print("❌ Error: Could not extract features from file.")
        return

    # Prepare input shape for model
    feature = np.expand_dims(feature, axis=0)
    feature = np.expand_dims(feature, axis=-1)

    # Predict
    prediction = model.predict(feature)
    predicted_label = np.argmax(prediction)
    predicted_emotion = emotion_list[predicted_label]

    print(f"✅ Predicted Emotion: {predicted_emotion.capitalize()} 🎶")
    return predicted_emotion


if __name__ == "__main__":
    # Check if samples folder exists
    if not os.path.exists(SAMPLES_DIR):
        print("❌ No 'samples' folder found. Please create one and add .wav files.")
        sys.exit()

    # List all available .wav files
    wav_files = [f for f in os.listdir(SAMPLES_DIR) if f.endswith(".wav")]

    if not wav_files:
        print("⚠️ No audio files found in the 'samples' folder. Please add a .wav file.")
        sys.exit()

    # Display available files
    print("\n🎧 Available audio files:")
    for i, file in enumerate(wav_files):
        print(f"{i + 1}. {file}")

    # Let user choose a file
    choice = input("\nEnter the number of the file you want to test: ")
    try:
        choice = int(choice) - 1
        if choice < 0 or choice >= len(wav_files):
            print("❌ Invalid choice. Exiting.")
            sys.exit()
    except ValueError:
        print("❌ Invalid input. Please enter a number.")
        sys.exit()

    # Run prediction
    selected_file = os.path.join(SAMPLES_DIR, wav_files[choice])
    predict_emotion(selected_file)
