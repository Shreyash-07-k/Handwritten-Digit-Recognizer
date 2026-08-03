import numpy as np
from tensorflow.keras.models import load_model
from preprocess import preprocess_image

# Load trained model
model = load_model("model/digit_model.keras")

# Image path
image_path = "images/test.png"

# Preprocess image
image = preprocess_image(image_path)

# Predict
prediction = model.predict(image)

digit = np.argmax(prediction)
confidence = np.max(prediction) * 100

print(f"\nPredicted Digit : {digit}")
print(f"Confidence      : {confidence:.2f}%")