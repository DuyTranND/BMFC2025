# 🚗 Lane & Sign Detection System

A production-ready Lane & Sign Detection system with a Gradio UI. Supports lane segmentation, traffic sign detection, image upload, live webcam, and video file processing.

<p align="center">
    <img src="docs/pipeline.png" alt="Pipeline" width="85%"><br> 
    <em>Camera/Video → frames → UMobileViT lane segmentation & YOLO sign detection → annotated video → Gradio UI</em>
</p>

---
## Demo
[▶ Watch the demo on YouTube](https://youtu.be/4GnE7bSopQA)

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

BMFC2025/
├── data/                         
├── docs/
│   └── pipeline.png              # Pipeline diagram
├── models/                       # Models weights
│   ├── best.onnx                 # Checkpoint for sign model
│   └── best.pth                  # Checkpoint for lane model
├── src/
│   ├── models/                   # Code modules (not weight files)
│   ├── lane_seg/                 # UMobileViT lane segmentation code
│   └── sign_det/                 # YOLO sign detection code
├── .gitignore
├── main.py                       # Entry point to launch the app
├── README.md
└── requirements.txt              # Python dependencies


````

---

## 🚀 Usage

### 1. Start the Lane & Sign Detection System

```bash
python main.py
```

Access at: [http://127.0.0.1:7860](http://127.0.0.1:7860)

---

## 🧩 Model Weights

Download your trained models and place them in the `models/` folder:

```
models/
├── best.onnx
└── best.pt
```

You can swap these with your own models (YOLOv8/YOLOv11, ONNX, TensorRT, etc.)
Update the model paths in `src/processing.py` accordingly.

---

## 📄 License

MIT License © 2025

```
