import io
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

VOC_CLASSES = [
    "__background__", "aeroplane", "bicycle", "bird", "boat", "bottle",
    "bus", "car", "cat", "chair", "cow", "diningtable", "dog", "horse",
    "motorbike", "person", "pottedplant", "sheep", "sofa", "train", "tvmonitor"
]

session = ort.InferenceSession("ssdlite_voc.onnx", providers=["CPUExecutionProvider"])
input_name = session.get_inputs()[0].name

@app.get("/")
def health():
    return {"status": "online"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB").resize((320, 320))
    
    # Convert to CHW float32 tensor in [0, 1]
    img_np = np.array(image, dtype=np.float32) / 255.0
    img_np = np.transpose(img_np, (2, 0, 1))  # (3, 320, 320)

    boxes, labels, scores = session.run(None, {input_name: img_np})

    detections = []
    for box, label, score in zip(boxes, labels, scores):
        if float(score) >= 0.4:
            idx = int(label)
            name = VOC_CLASSES[idx] if idx < len(VOC_CLASSES) else str(idx)
            detections.append({
                "label": name,
                "confidence": round(float(score), 3),
                "box": [round(float(x), 1) for x in box]
            })

    return {"detections": detections}
