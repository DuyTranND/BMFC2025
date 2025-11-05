# 🚗 Lane & Sign Detection System

A production-ready video analytics system that combines **lane segmentation** and **traffic sign detection** using deep learning.  
It provides a **FastAPI backend** for scalable REST inference and a **Gradio UI** for visual testing and demonstration.

<p align="center">
    <img src="pipeline__.png" alt="Pipeline" width="85%"><br> 
    <em>Camera/Video → frames → UMobileViT lane segmentation & YOLO sign detection → annotated video → Gradio UI</em>
</p>

---

## ✨ Features

- **Dual AI Pipelines**  
  Run lane segmentation and traffic sign/object detection simultaneously.

- **FastAPI Backend**  
  RESTful API with endpoints for frame/video inference, returning annotated outputs.

- **Gradio Frontend**  
  Lightweight web interface for real-time video upload and visual results.

- **UMobileViT + YOLO**  
  Combines UMobileViT for lane segmentation and YOLO for sign detection.

- **Configurable Thresholds & Overlays**  
  Adjust transparency, detection confidence, and lane overlay settings.

---

## 🧠 Detected Elements

### Lane Segmentation
- Lane markings
- Drivable area
- Lane center point

### Sign & Object Detection
- Traffic signs (stop, speed limit, etc.)
- Cars, trucks, pedestrians, and other obstacles

---

## 📁 Project Structure

```

lane-sign-detection/
├── pyproject.toml          # Project dependencies and metadata
├── README.md               # This file
└── src/
├── main.py             # FastAPI application (API routes)
├── processing.py       # Core inference and post-processing logic
├── app_gradio.py       # Gradio web interface
├── models/
│   ├── lane_det/       # UMobileViT lane segmentation model
│   └── sign_det/       # YOLO detection model
└── utils/              # Utility functions (drawing, encoding, etc.)

````

---

## 🚀 Usage

### 1. Start the FastAPI Backend

```bash
uvicorn src.main:app --reload --port 8000
```

API runs at: [http://127.0.0.1:8000](http://127.0.0.1:8000)

* **Swagger Docs**: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
* **Health Check**: [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health)

---

### 2. Start the Gradio Frontend

```bash
python src/app_gradio.py
```

Access at: [http://127.0.0.1:7860](http://127.0.0.1:7860)

---

## 🧩 Model Weights

Download your trained models and place them in the `models/` folder:

```
models/
├── lane_det/
│   └── last.pth
└── sign_det/
    └── best.pt
```

You can swap these with your own models (YOLOv8/YOLOv11, ONNX, TensorRT, etc.)
Update the model paths in `src/processing.py` accordingly.

---

## 📄 License

MIT License © 2025
See [LICENSE](LICENSE) for details.

```
