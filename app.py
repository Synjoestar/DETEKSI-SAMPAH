from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
import tensorflow as tf
import numpy as np
from PIL import Image
import uvicorn
import io

app = FastAPI()

# Load model dari folder SavedModel
model = tf.keras.layers.TFSMLayer("saved_model", call_endpoint="serving_default")

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        # Baca dan proses gambar
        contents = await file.read()
        img = Image.open(io.BytesIO(contents)).convert("RGB")
        img = img.resize((224, 224))
        img_array = np.array(img, dtype=np.float32) / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        # Prediksi
        input_tensor = tf.convert_to_tensor(img_array)
        output = model(input_tensor)  # GANTI infer -> model
        prediction = list(output.values())[0].numpy()

        # Cek jenis output
        if prediction.shape[-1] == 1:
            # Model binary (sigmoid)
            score = prediction[0][0]
            label = "Organik" if score < 0.5 else "Anorganik"
            confidence = 1 - score if label == "Organik" else score
        else:
            # Model multi-class (softmax)
            class_names = ["Anorganik", "Organik"]
            label_index = np.argmax(prediction[0])
            label = class_names[label_index]
            confidence = prediction[0][label_index]

        return JSONResponse({
            "label": label,
            "confidence": round(float(confidence), 4)
        })

    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860)
