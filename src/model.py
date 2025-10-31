"""
model.py
--------
Defines and compiles the Convolutional Neural Network (CNN) model.
"""
import sys
sys.path.append("D:\\PythonPackages")


from tensorflow.keras import models, layers


def build_cnn(input_shape, num_classes):
    """
    Builds and compiles a 1D CNN model for speech emotion recognition.

    Args:
        input_shape (tuple): Shape of input features (e.g., (40, 1)).
        num_classes (int): Number of emotion categories.

    Returns:
        model (tf.keras.Model): Compiled CNN model.
    """
    model = models.Sequential([
        layers.Conv1D(128, 5, activation='relu', input_shape=input_shape),
        layers.Conv1D(128, 5, activation='relu'),
        layers.Dropout(0.3),
        layers.MaxPooling1D(pool_size=2),

        layers.Conv1D(64, 5, activation='relu'),
        layers.Conv1D(64, 5, activation='relu'),
        layers.Dropout(0.3),
        layers.MaxPooling1D(pool_size=2),

        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation='softmax')
    ])

    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    return model
