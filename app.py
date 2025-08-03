from fastapi import FastAPI, UploadFile
import tensorflow as tf
import numpy as np
from PIL import Image
import uvicorn

app = FastAPI()

model = tf.keras.layers.TFSMLayer("saved_model", call_endpoint="serving_default")

@app.post("/predict")
async def predict(file: UploadFile):
    img = Image.open(file.file).convert("RGB").resize((224, 224))
    img_array = np.array(img, dtype=np.float32) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    output_dict = model(img_array, training=False)
    prediction = list(output_dict.values())[0].numpy()[0]

    class_names = ["Anorganik", "Organik"]  # Ganti sesuai urutan label model kamu
    label_index = int(np.argmax(prediction))
    confidence = float(np.max(prediction))

    return {
        "label": class_names[label_index],
        "confidence": confidence,
        "raw_prediction": prediction.tolist()
    }


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860)