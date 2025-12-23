from fastapi import FastAPI, File, UploadFile
import tensorflow as tf
import numpy as np
from PIL import Image
import io

from utils.image_utils import preprocess_image
from disease_info import disease_data

app = FastAPI(title="Tomato Plant Disease Detection API")

# ✅ SAFE MODEL LOAD
model = tf.keras.models.load_model(
    "model/tomato_model.h5",
    compile=False
)

# Load labels
with open("labels.txt", "r") as f:
    CLASS_NAMES = [line.strip() for line in f.readlines()]

@app.get("/")
def root():
    return {
        "status": "running",
        "classes": CLASS_NAMES
    }

@app.post("/predict")
async def predict(image: UploadFile = File(...)):
    contents = await image.read()
    img = Image.open(io.BytesIO(contents)).convert("RGB")

    processed_img = preprocess_image(img)
    prediction = model.predict(processed_img)

    index = int(np.argmax(prediction))
    confidence = float(prediction[0][index])

    disease = CLASS_NAMES[index]
    info = disease_data.get(disease, {})

    return {
        "disease": disease,
        "confidence": round(confidence, 4),
        "cause": info.get("cause", "N/A"),
        "antibiotics": info.get("antibiotics", []),
        "control_measures": info.get("control", [])
    }
