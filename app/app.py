"""
Wheat Disease Detection — FastAPI Backend
==========================================
Endpoints:
  POST /predict          → disease class + confidence + probabilities
  POST /treatment        → Groq AI treatment suggestion
  GET  /confusion-matrix → serves confusion matrix image
  GET  /                 → serves index.html
"""

import os
import io
import json
import base64
import logging
import numpy as np
from pathlib import Path
from dotenv import load_dotenv

# ✅ Load .env before anything else
load_dotenv()

import uvicorn
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from PIL import Image

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import EfficientNetB3
from tensorflow.keras.applications.efficientnet import preprocess_input
from groq import Groq

logging.getLogger('tensorflow').setLevel(logging.ERROR)
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# ─────────────────────────────────────────────
#  CONFIG
# ─────────────────────────────────────────────
MODEL_DIR    = r"D:\wheat_disease_detection\models"
RESULT_DIR   = r"D:\wheat_disease_detection\results"
WEIGHTS_PATH = os.path.join(MODEL_DIR, 'final_weights.h5')
CM_PATH      = os.path.join(RESULT_DIR, 'confusion_matrix.png')
FRONTEND_DIR = r"D:\wheat_disease_detection\app"

IMG_SIZE        = (224, 224)
NUM_CLASSES     = 5
UNFREEZE_LAYERS = 50
CLASSES         = ['brown_rust', 'healthy', 'loose_smut', 'septoria', 'yellow_rust']

# ✅ API key from .env only — never hardcoded
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
if not GROQ_API_KEY:
    print("  ⚠ WARNING: GROQ_API_KEY not found in .env file")

# ─────────────────────────────────────────────
#  GPU
# ─────────────────────────────────────────────
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    print(f"\n  GPU ready : {[g.name for g in gpus]}")
else:
    print("\n  Running on CPU")

# ─────────────────────────────────────────────
#  BUILD MODEL
# ─────────────────────────────────────────────
def build_model():
    base = EfficientNetB3(
        weights='imagenet',
        include_top=False,
        input_shape=(*IMG_SIZE, 3)
    )
    base.trainable = True
    for layer in base.layers[:-UNFREEZE_LAYERS]:
        layer.trainable = False

    inputs  = keras.Input(shape=(*IMG_SIZE, 3))
    x       = layers.RandomFlip("horizontal")(inputs)
    x       = layers.RandomRotation(0.15)(x)
    x       = layers.RandomZoom(0.1)(x)
    x       = layers.RandomTranslation(0.1, 0.1)(x)
    x       = layers.RandomContrast(0.1)(x)
    x       = base(x, training=False)
    x       = layers.GlobalAveragePooling2D()(x)
    x       = layers.BatchNormalization()(x)
    x       = layers.Dense(256, activation='relu',
                           kernel_regularizer=keras.regularizers.l2(1e-4))(x)
    x       = layers.Dropout(0.5)(x)
    outputs = layers.Dense(NUM_CLASSES, activation='softmax', dtype='float32')(x)

    model = Model(inputs, outputs)
    model.compile(
        optimizer=keras.optimizers.Adam(),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    return model

print("\n  Loading model weights...")
model = build_model()
model.load_weights(WEIGHTS_PATH)
print("  Model ready ✓\n")

# ─────────────────────────────────────────────
#  GROQ CLIENT
# ─────────────────────────────────────────────
groq_client = Groq(api_key=GROQ_API_KEY)

# ─────────────────────────────────────────────
#  GROQ VISION — Verify wheat image
# ─────────────────────────────────────────────
def verify_wheat_image(image_b64: str) -> dict:
    """
    Uses Groq vision to verify the image is a wheat leaf.
    Returns: { "is_valid": bool, "reason": str }
    """
    try:
        response = groq_client.chat.completions.create(
            model="meta-llama/llama-4-scout-17b-16e-instruct",
            messages=[{
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{image_b64}"
                        }
                    },
                    {
                        "type": "text",
                        "text": """Analyze this image carefully.

Determine if this image shows a wheat plant leaf or wheat crop that could be:
- Healthy wheat
- Wheat with Brown Rust (Puccinia triticina)
- Wheat with Yellow Rust (Puccinia striiformis)
- Wheat with Loose Smut (Ustilago tritici)
- Wheat with Septoria blight

Reply ONLY in this exact JSON format with no extra text:
{"is_valid": true, "reason": "wheat leaf detected"}
or
{"is_valid": false, "reason": "brief explanation of what the image actually shows"}

Be strict — if it is not clearly a wheat plant image, return is_valid: false."""
                    }
                ]
            }],
            max_tokens=100,
            temperature=0.1,
        )

        raw = response.choices[0].message.content.strip()

        # Strip markdown fences if present
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        raw = raw.strip()

        result = json.loads(raw)
        return {
            "is_valid": bool(result.get("is_valid", False)),
            "reason":   str(result.get("reason", "Unknown"))
        }

    except json.JSONDecodeError:
        return {"is_valid": False, "reason": "Could not verify image content"}
    except Exception as e:
        print(f"  [WARN] Groq vision verification failed: {e}")
        # Allow through if vision API fails — don't break the app
        return {"is_valid": True, "reason": "Verification skipped due to API error"}

# ─────────────────────────────────────────────
#  FASTAPI APP
# ─────────────────────────────────────────────
app = FastAPI(title="Wheat Disease Detection API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─────────────────────────────────────────────
#  SERVE FRONTEND
# ─────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
async def root():
    html_path = os.path.join(FRONTEND_DIR, "index.html")
    with open(html_path, "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read())

# ─────────────────────────────────────────────
#  PREDICT ENDPOINT
# ─────────────────────────────────────────────
@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")

    try:
        contents = await file.read()
        image    = Image.open(io.BytesIO(contents)).convert("RGB")
        image    = image.resize(IMG_SIZE, Image.LANCZOS)

        # Encode to base64 for Groq vision
        buffered = io.BytesIO()
        image.save(buffered, format="JPEG", quality=85)
        img_b64 = base64.b64encode(buffered.getvalue()).decode("utf-8")

        # STEP 1 — Verify with Groq vision
        print("  [INFO] Verifying image with Groq vision...")
        verification = verify_wheat_image(img_b64)
        print(f"  [INFO] Verification: {verification}")

        if not verification["is_valid"]:
            return JSONResponse({
                "rejected"        : True,
                "rejection_reason": verification["reason"],
                "message"         : "This does not appear to be a wheat leaf image. Please upload a clear photo of a wheat plant."
            })

        # STEP 2 — Run TF model prediction
        print("  [INFO] Running model prediction...")
        img_arr = np.array(image, dtype=np.float32)
        img_arr = preprocess_input(img_arr[np.newaxis, ...])

        preds      = model(img_arr, training=False).numpy()[0]
        pred_idx   = int(np.argmax(preds))
        pred_class = CLASSES[pred_idx]
        confidence = float(preds[pred_idx]) * 100

        probabilities = {
            CLASSES[i]: round(float(preds[i]) * 100, 2)
            for i in range(NUM_CLASSES)
        }

        return JSONResponse({
            "rejected"        : False,
            "predicted_class" : pred_class,
            "confidence"      : round(confidence, 2),
            "probabilities"   : probabilities,
            "image_b64"       : img_b64,
            "is_healthy"      : pred_class == "healthy"
        })

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# ─────────────────────────────────────────────
#  CONFUSION MATRIX ENDPOINT
# ─────────────────────────────────────────────
@app.get("/confusion-matrix")
async def get_confusion_matrix():
    if not os.path.exists(CM_PATH):
        raise HTTPException(
            status_code=404,
            detail="Confusion matrix not found. Run evaluate.py first."
        )
    return FileResponse(CM_PATH, media_type="image/png")

# ─────────────────────────────────────────────
#  TREATMENT ENDPOINT
# ─────────────────────────────────────────────
class TreatmentRequest(BaseModel):
    disease: str
    confidence: float

@app.post("/treatment")
async def get_treatment(req: TreatmentRequest):
    if req.disease == "healthy":
        return JSONResponse({
            "treatment": (
                "Your wheat crop appears **healthy** with no visible disease symptoms detected. "
                "Continue your current crop management practices:\n\n"
                "• Maintain regular irrigation schedules\n"
                "• Apply balanced NPK fertilizers as per soil test recommendations\n"
                "• Monitor weekly for early signs of pest or disease\n"
                "• Ensure proper field drainage to prevent waterlogging\n"
                "• Keep surrounding weeds cleared to reduce disease vectors"
            )
        })

    try:
        prompt = f"""You are an expert agricultural scientist specializing in wheat diseases.

A wheat crop has been diagnosed with: **{req.disease.replace('_', ' ').title()}**
Detection confidence: {req.confidence:.1f}%

Provide a comprehensive treatment and management guide with these sections:

1. **Disease Overview** – Brief description of the disease and its impact
2. **Immediate Actions** – What the farmer should do right now
3. **Chemical Treatment** – Specific fungicides/pesticides with dosage
4. **Organic/Biological Treatment** – Natural alternatives
5. **Preventive Measures** – How to prevent recurrence next season
6. **Expected Recovery** – Timeline and what to expect

Keep language simple, practical, and farmer-friendly. Use bullet points for actions."""

        response = groq_client.chat.completions.create(
            model       = "llama-3.3-70b-versatile",
            messages    = [{"role": "user", "content": prompt}],
            max_tokens  = 800,
            temperature = 0.4,
        )

        return JSONResponse({"treatment": response.choices[0].message.content})

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Groq API error: {str(e)}")

# ─────────────────────────────────────────────
#  RUN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("  Starting Wheat Disease Detection API...")
    print("  Open http://localhost:8000 in your browser\n")
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=False)