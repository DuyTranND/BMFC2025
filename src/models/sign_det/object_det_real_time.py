import numpy as np 
import cv2 
import torch 
from ultralytics import YOLO
import gradio as gr
import time

class SignProcessing:
    def __init__(self, model): 
        self.model = model 
        self.fps = 0
        self.frame_count = 0
        self.start_time = time.time()

    def sign_process(self, frame):
        results = self.model.predict(frame)
        detections = []
        
        for result in results:
            boxes = result.boxes
            if boxes is not None and len(boxes) > 0:
                for box in boxes:
                    x1, y1, x2, y2 = box.xyxy[0]
                    conf = box.conf[0]
                    cls = box.cls[0]
                    if conf > 0.55:
                        x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))
                        conf = float(conf)
                        cls = int(cls)
                        detections.append((x1, y1, x2, y2, conf, cls))
        
        return detections if detections else None

    def process_frame(self, frame):
        """Process a single frame and return annotated frame"""
        if frame is None:
            return None
        
        # Create a writable copy of the frame
        frame = frame.copy()
        
        # Get detections
        detections = self.sign_process(frame)
        
        # Draw bounding boxes and labels for ALL detections
        if detections is not None:
            for (x1, y1, x2, y2, conf, cls) in detections:
                label = f"{self.model.names[cls]} {conf:.2f}"
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                cv2.putText(frame, label, (x1, y1 - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
        
        # Calculate FPS
        self.frame_count += 1
        if self.frame_count % 10 == 0:
            end_time = time.time()
            self.fps = self.frame_count / (end_time - self.start_time)
            self.start_time = end_time
            self.frame_count = 0
        
        # Display FPS on the frame
        cv2.putText(frame, f"FPS: {int(self.fps)}", (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        return frame


# Initialize model and processor
print("Loading YOLO model...")
onnx_model = YOLO("./models/best.onnx", task='detect')
sign_processor = SignProcessing(onnx_model)
print("Model loaded successfully!")

# Create Gradio interface
demo = gr.Interface(
    fn=sign_processor.process_frame,
    inputs=gr.Image(sources=["webcam"], streaming=True),
    outputs=gr.Image(streaming=True),
    live=True,
    title="🚦 Real-Time Sign Detection",
    description="Detect traffic signs in real-time using your webcam. The model will automatically process the video stream.",
    flagging_mode="never"
)

if __name__ == "__main__":
    demo.launch(
        share=False,
        server_name="0.0.0.0",
        server_port=7860
    )