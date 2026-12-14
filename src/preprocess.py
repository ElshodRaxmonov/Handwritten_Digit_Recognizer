
import cv2
import numpy as np


def preprocess_digit(canvas):

    # Find pixels belonging to the digit
    coords = cv2.findNonZero(canvas)

    if coords is None:
        return None

    # Find bounding rectangle
    x, y, w, h = cv2.boundingRect(coords)

    # Crop digit
    digit = canvas[y:y+h, x:x+w]

    # Resize while preserving aspect ratio
    if w > h:
        new_w = 20
        new_h = max(1, int(h * 20 / w))
    else:
        new_h = 20
        new_w = max(1, int(w * 20 / h))

    resized = cv2.resize(
        digit,
        (new_w, new_h),
        interpolation=cv2.INTER_AREA
    )

    # Place digit in center of 28x28 image
    result = np.zeros((28, 28), dtype=np.uint8)

    x_offset = (28 - new_w) // 2
    y_offset = (28 - new_h) // 2

    result[
        y_offset:y_offset+new_h,
        x_offset:x_offset+new_w
    ] = resized

    # Normalize and flatten for Logistic Regression
    result = result.astype(np.float32) / 255.0

    return result.reshape(1, 784)
