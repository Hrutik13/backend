import numpy as np
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

def preprocess_image(image):
    # Resize image
    image = image.resize((224, 224))

    # Convert to numpy array
    image = np.array(image)

    # If image has alpha channel (RGBA), remove it
    if image.shape[-1] == 4:
        image = image[:, :, :3]

    # MobileNetV2 preprocessing
    image = preprocess_input(image)

    # Add batch dimension
    image = np.expand_dims(image, axis=0)

    return image
