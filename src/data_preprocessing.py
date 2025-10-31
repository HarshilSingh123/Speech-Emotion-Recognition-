"""
data_preprocessing.py
---------------------
Handles dataset loading, MFCC feature extraction, label encoding, and data splitting.
"""
import sys
sys.path.append("D:\\PythonPackages")

import os
import numpy as np
import librosa
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


def extract_features(file_path, duration=3, offset=0.5, n_mfcc=40):
    """
    Extract MFCC features from an audio file.

    Args:
        file_path (str): Path to the audio file.
        duration (float): Length of the audio to load (in seconds).
        offset (float): Offset to skip the first few seconds (in seconds).
        n_mfcc (int): Number of MFCC features to extract.

    Returns:
        np.ndarray: Array of MFCC features averaged over time.
    """
    try:
        audio, sr = librosa.load(file_path, duration=duration, offset=offset)
        mfccs = np.mean(librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc).T, axis=0)
        return mfccs
    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return None


def load_data(data_path):
    """
    Loads audio data from RAVDESS dataset, extracts MFCC features, and encodes labels.

    Args:
        data_path (str): Path to the dataset directory.

    Returns:
        Tuple: Train/test splits and the label encoder.
    """
    emotion_labels = {
        '01': 'neutral', '02': 'calm', '03': 'happy', '04': 'sad',
        '05': 'angry', '06': 'fearful', '07': 'disgust', '08': 'surprised'
    }

    features, labels = [], []

    for root, _, files in os.walk(data_path):
        for file in files:
            if file.endswith(".wav"):
                file_path = os.path.join(root, file)
                emotion_code = file.split("-")[2]
                emotion = emotion_labels.get(emotion_code)
                feature = extract_features(file_path)
                if feature is not None:
                    features.append(feature)
                    labels.append(emotion)

    X = np.array(features)
    y = np.array(labels)

    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )

    return X_train, X_test, y_train, y_test, le
