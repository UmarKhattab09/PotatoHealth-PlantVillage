# Potato Health Detection Project

This project implements a **Potato Leaf Disease Detection** system using **TensorFlow**, **FastAPI**, and **TensorFlow Serving**.  
Users can upload potato leaf images via a web interface or API and get predictions for three classes:

- `EARLYBLIGHT`  
- `LATEBLIGHT`  
- `HEALTHY`  

The project uses **two separate models** for production and beta testing, served with **TensorFlow Serving** and accessible via a simple FastAPI interface.

---
### Dataset
https://www.kaggle.com/datasets/arjuntejaswi/plant-village




---

## Features

- Upload images via web interface or API  
- View uploaded image and predictions  
- Display confidence scores for all classes  
- Select between `production` and `beta` models  
- Dockerized for easy deployment  

---

## 1️⃣ Prerequisites

- Python 3.10+  
- Docker  
- FastAPI dependencies:

```bash
pip install fastapi uvicorn pillow numpy requests jinja2


