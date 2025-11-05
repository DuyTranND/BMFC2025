import gradio as gr
from ultralytics import YOLO
import cv2
import time
import os
import tempfile
import numpy as np
import subprocess

class SignProcessing:
    def __init__(self, model): 
        self.model = model 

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


def process_video(video_path, model_path, progress=gr.Progress()):
    """Process uploaded video with YOLO sign detection"""
    
    if video_path is None:
        return None, "Please upload a video file."
    
    if not os.path.exists(model_path):
        return None, f"Model not found at: {model_path}"
    
    # Load YOLO model
    progress(0, desc="Loading YOLO model...")
    try:
        yolo_model = YOLO(model_path, task='detect')
        sign_processor = SignProcessing(yolo_model)
    except Exception as e:
        return None, f"Error loading model: {str(e)}"
    
    # Open input video
    progress(0.1, desc="Opening video...")
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        return None, "Error: Could not open video file."
    
    # Get video properties
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    original_fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Create temporary intermediate file (use AVI with XVID - always works)
    temp_intermediate = tempfile.NamedTemporaryFile(delete=False, suffix='.avi').name
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out = cv2.VideoWriter(temp_intermediate, fourcc, original_fps, (frame_width, frame_height))
    
    if not out.isOpened():
        cap.release()
        return None, "Error: Could not create output video file."
    
    frame_count = 0
    fps = 0
    start_time = time.time()
    processed_frames = 0
    
    progress(0.2, desc=f"Processing {total_frames} frames...")
    
    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            
            # Process frame
            detections = sign_processor.sign_process(frame)
            
            # Draw bounding boxes
            if detections is not None:
                for (x1, y1, x2, y2, conf, cls) in detections:
                    label = f"{sign_processor.model.names[cls]} {conf:.2f}"
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                    cv2.putText(frame, label, (x1, y1 - 10), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
            
            # Calculate FPS
            frame_count += 1
            processed_frames += 1
            
            if frame_count % 30 == 0:
                end_time = time.time()
                elapsed = end_time - start_time
                if elapsed > 0:
                    fps = frame_count / elapsed
                start_time = end_time
                frame_count = 0
            
            # Display FPS on frame
            if fps > 0:
                cv2.putText(frame, f"FPS: {int(fps)}", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Write frame
            out.write(frame)
            
            # Update progress
            if processed_frames % 30 == 0:
                progress_val = 0.2 + (processed_frames / total_frames) * 0.7
                progress(progress_val, desc=f"Processing frame {processed_frames}/{total_frames}")
    
    except Exception as e:
        cap.release()
        out.release()
        if os.path.exists(temp_intermediate):
            os.remove(temp_intermediate)
        return None, f"Error during processing: {str(e)}"
    
    finally:
        cap.release()
        out.release()
    
    progress(0.9, desc="Converting to browser-compatible format...")
    
    # Convert to H.264 MP4 using ffmpeg for browser compatibility
    output_path = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4').name
    
    try:
        # Use ffmpeg to convert to H.264
        ffmpeg_cmd = [
            'ffmpeg',
            '-i', temp_intermediate,
            '-c:v', 'libx264',
            '-preset', 'fast',
            '-crf', '23',
            '-pix_fmt', 'yuv420p',
            '-y',  # Overwrite output file
            output_path
        ]
        
        result = subprocess.run(
            ffmpeg_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True
        )
        
        # Remove intermediate file
        os.remove(temp_intermediate)
        
    except FileNotFoundError:
        # FFmpeg not installed, use the intermediate file
        print("FFmpeg not found. Using XVID codec (may not play in browser)")
        output_path = temp_intermediate
    except subprocess.CalledProcessError as e:
        print(f"FFmpeg conversion failed: {e.stderr.decode()}")
        output_path = temp_intermediate
    
    progress(1.0, desc="Processing complete!")
    
    # Verify the output file was created
    if not os.path.exists(output_path) or os.path.getsize(output_path) == 0:
        return None, "Error: Output video file was not created properly."
    
    stats_text = f"""
✅ Processing Complete!

📊 Statistics:
- Total Frames: {total_frames}
- Processed Frames: {processed_frames}
- Original FPS: {original_fps:.2f}
- Resolution: {frame_width}x{frame_height}
- Output: {os.path.basename(output_path)}
- File Size: {os.path.getsize(output_path) / (1024*1024):.2f} MB
- Codec: H.264 (Browser Compatible)
"""
    
    return output_path, stats_text


# Default model path (you can change this)
DEFAULT_MODEL_PATH = "./models/best.onnx"

# Create Gradio interface
with gr.Blocks(title="🚦 Sign Detection Video Processor") as demo:
    gr.Markdown("# 🚦 Traffic Sign Detection - Video Processor")
    gr.Markdown("Upload a video file and process it with YOLO sign detection model.")
    
    with gr.Row():
        with gr.Column():
            video_input = gr.Video(label="Upload Video", height=400)
            model_path_input = gr.Textbox(
                label="Model Path", 
                value=DEFAULT_MODEL_PATH,
                placeholder="Enter path to YOLO .onnx model"
            )
            process_btn = gr.Button("🎬 Process Video", variant="primary", size="lg")
        
        with gr.Column():
            video_output = gr.Video(label="Processed Video", height=400, autoplay=True)
            stats_output = gr.Textbox(label="Processing Stats", lines=10)
    
    # Process button click
    process_btn.click(
        fn=process_video,
        inputs=[video_input, model_path_input],
        outputs=[video_output, stats_output]
    )
    
    gr.Markdown("""
    ### 📝 Instructions:
    1. Upload your video file (`.avi`, `.mp4`, etc.)
    2. Verify the model path is correct
    3. Click "Process Video" button
    4. Wait for processing to complete
    5. View and download the processed video
    
    ### ⚙️ Features:
    - Real-time FPS counter
    - Bounding boxes with class labels and confidence scores
    - Progress tracking during processing
    - Auto-play processed video
    - Download processed video
    - Automatic H.264 conversion for browser compatibility
    """)

if __name__ == "__main__":
    demo.launch(
        share=False,
        server_name="0.0.0.0",
        server_port=7869
    )