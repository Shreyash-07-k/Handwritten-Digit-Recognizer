import cv2
import numpy as np

def preprocess_image(image_path):

    # Read image
    img = cv2.imread(image_path)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Blur
    blur = cv2.GaussianBlur(gray, (5,5), 0)

    # Binary inverse + Otsu
    thresh = cv2.threshold(
        blur,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )[1]

    # Find contours
    contours, _ = cv2.findContours(
        thresh,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if len(contours) == 0:
        raise Exception("No digit found!")

    # Largest contour
    c = max(contours, key=cv2.contourArea)

    x, y, w, h = cv2.boundingRect(c)

    digit = thresh[y:y+h, x:x+w]

    # Add padding
    digit = cv2.copyMakeBorder(
        digit,
        20,
        20,
        20,
        20,
        cv2.BORDER_CONSTANT,
        value=0
    )

    # Resize
    digit = cv2.resize(digit, (28,28))

    # Save processed image
    cv2.imwrite("processed.png", digit)

    digit = digit.astype("float32") / 255.0

    digit = digit.reshape(1,28,28,1)

    return digit