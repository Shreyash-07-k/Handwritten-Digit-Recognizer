import tensorflow as tf

print("TensorFlow Version:", tf.__version__)

from tensorflow.keras.datasets import mnist

print("Loading MNIST Dataset...")

(X_train, y_train), (X_test, y_test) = mnist.load_data()

print("Dataset Loaded Successfully!")

print("Training Images:", X_train.shape)
print("Testing Images:", X_test.shape)