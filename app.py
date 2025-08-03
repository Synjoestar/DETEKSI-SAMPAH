from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import tensorflow as tf
import numpy as np
from PIL import Image
import io

app = FastAPI()

# Biar bisa diakses dari frontend Laravel / luar
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Boleh diatur lebih ketat nanti
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model once saat server start
model = tf.keras.layers.TFSMLayer("saved_model", call_endpoint="serving_default")

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        img = Image.open(io.BytesIO(contents)).convert("RGB")
        img = img.resize((224, 224))
        img_array = np.array(img, dtype=np.float32) / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        # Inference
        input_tensor = tf.convert_to_tensor(img_array)
        output = infer(input_tensor)
        prediction = list(output.values())[0].numpy()

        if prediction[0][0] < 0.5:
            label = "Organik"
            confidence = 1 - prediction[0][0]
        else:
            label = "Anorganik"
            confidence = prediction[0][0]

        return JSONResponse({
            "label": label,
            "confidence": round(float(confidence), 4)
        })

    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})

# Uvicorn run command biar jalan di Hugging Face Spaces (port 7860)
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=7860)
