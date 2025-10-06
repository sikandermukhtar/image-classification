from fastapi import FastAPI, UploadFile, File
from PIL import Image
import torch
import torchvision.transforms as transforms
from io import BytesIO

app = FastAPI()

# ---------- Load model ----------
from model import NeuralNet  # if you define it in model.py

model = NeuralNet()
model.load_state_dict(torch.load("trained_cifarnet.pth", map_location="cpu"))
model.eval()

# ---------- Transforms ----------
transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

CLASSES = ['airplane','automobile','bird','cat','deer','dog','frog','horse','ship','truck']

@app.get("/")
def index():
    return {"message": "Running..."}

@app.post("/predict/")
async def predict(file: UploadFile = File(...)):
    image = Image.open(BytesIO(await file.read())).convert('RGB')
    img_t = transform(image).unsqueeze(0)

    with torch.no_grad():
        outputs = model(img_t)
        _, predicted = torch.max(outputs, 1)
        label = CLASSES[predicted.item()]
    return {"class": label}
