from fastapi import FastAPI, UploadFile, File, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
import numpy as np
from PIL import Image
from io import BytesIO
import requests
import base64

app = FastAPI(title="Potato Health Detection API")

templates = Jinja2Templates(directory="templates")

CLASS_NAME = ["EARLYBLIGHT", "LATEBLIGHT", "HEALTHY"]
TF_SERVING_URL = "http://localhost:8501/v1/models"

def preprocess_image(data):
    img = Image.open(BytesIO(data)).convert("RGB")
    img = img.resize((256, 256))
    img_array = np.array(img) / 255.0
    return img_array.tolist()

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request, "result": None})

@app.post("/", response_class=HTMLResponse)
async def predict(request: Request, file: UploadFile = File(...), model_type: str = "production"):
    bytes_data = await file.read()
    image = preprocess_image(bytes_data)

    # Send to TF Serving
    url = f"{TF_SERVING_URL}/{model_type}:predict"
    response = requests.post(url, json={"instances": [image]})

    if response.status_code != 200:
        return templates.TemplateResponse("index.html", {"request": request, "result": {"error": response.text}})

    preds = response.json()["predictions"][0]
    results = [{"class": CLASS_NAME[i], "confidence": float(preds[i])} for i in range(len(CLASS_NAME))]
    
    # Convert image to base64 to display in HTML
    encoded_image = base64.b64encode(bytes_data).decode("utf-8")
    img_data = f"data:image/jpeg;base64,{encoded_image}"

    return templates.TemplateResponse("index.html", {"request": request, "result": results, "image": img_data})
