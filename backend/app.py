import io
import torch
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from torchvision.models.detection import ssdlite320_mobilenet_v3_large
from torchvision.transforms import functional as F

app = FastAPI()

# Allow your Cloudflare Pages website to talk to this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# 1. Match this to the number of classes you trained on (VOC = 20 classes + 1 background = 21)
NUM_CLASSES = 21
VOC_CLASSES = [
    "__background__", "aeroplane", "bicycle", "bird", "boat", "bottle",
    "bus", "car", "cat", "chair", "cow", "diningtable", "dog", "horse",
    "motorbike", "person", "pottedplant", "sheep", "sofa", "train", "tvmonitor"
]

# 2. Rebuild the model architecture and load your weights
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = ssdlite320_mobilenet_v3_large(weights=None, num_classes=NUM_CLASSES)

checkpoint = torch.load("best_ssdlite_voc.pth", map_location=device, weights_only=True)
# Handles both raw state_dict and dict checkpoints
state_dict = checkpoint["model_state_dict"] if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint else checkpoint
model.load_state_dict(state_dict)
model.to(device)
model.eval()

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    tensor = F.to_tensor(image).to(device)

    with torch.no_grad():
        outputs = model([tensor])[0]

    detections = []
    for box, label, score in zip(outputs["boxes"], outputs["labels"], outputs["scores"]):
        if score.item() >= 0.4:  # Confidence threshold
            idx = label.item()
            name = VOC_CLASSES[idx] if idx < len(VOC_CLASSES) else str(idx)
            detections.append({
                "label": name,
                "confidence": round(score.item(), 3),
                "box": [round(x, 1) for x in box.tolist()]
            })

    return {"detections": detections}
