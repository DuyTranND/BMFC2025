import sys
import os

# === Add src/ and Lane_UMobileViT/ to Python path ===
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(BASE_DIR, "src")
LANE_MODEL_DIR = os.path.join(SRC_DIR, "models", "lane_seg", "Lane_UMobileViT")
sys.path.extend([SRC_DIR, LANE_MODEL_DIR])

# === Now import modules ===
import gradio as gr
from src.models.lane_seg.Lane_UMobileViT.model.umobilevit import umobilevit
from ultralytics import YOLO
import numpy as np
import torch
import cv2
import time
import tempfile
import subprocess



class LaneProcessing:
    """Lane detection and segmentation processor using UMobileViT"""
    
    def __init__(self, model): 
        self.__model = model

    def load_lane_model(self, weight_path, head, model_kwargs, color):
        """Load lane detection model weights"""
        self._weight_path = weight_path
        self.head = head 
        self.model_kwargs = model_kwargs
        self.color = color 
        self.__model = umobilevit(head=head, **model_kwargs)
        self.__weights = torch.load(weight_path, weights_only=True)
        self.__model.load_state_dict(self.__weights["model_state_dict"])
        self.__model.eval()  # Set to evaluation mode
    
    def contour_collect(self, output, frame):
        """Extract and process contours from segmentation output"""
        class_contours = []

        for i in range(1, 3):
            mask = np.zeros((320, 640), dtype=np.uint8)
            frame[output == i] = self.color[i-1]
            mask[output == i] = 255

            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            frame_contour = np.zeros((320, 640, 3), dtype=np.uint8)
            frame_contour = cv2.fillPoly(frame_contour, contours, (255, 255, 255))
            frame_contour = cv2.morphologyEx(frame_contour, cv2.MORPH_OPEN, 
                                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
            frame_contour = cv2.morphologyEx(frame_contour, cv2.MORPH_CLOSE, 
                                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))

            gray_contour = cv2.cvtColor(frame_contour, cv2.COLOR_BGR2GRAY)
            _, contour_thresh = cv2.threshold(gray_contour, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            contours, _ = cv2.findContours(contour_thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            class_contours.append(contours)

        return class_contours, frame
    
    def find_moment(self, contour):
        """Calculate centroid of contour"""
        M = cv2.moments(contour)
        if M["m00"] != 0:
            cX = int(M["m10"] / M["m00"])
            cY = int(M["m01"] / M["m00"])
            return (cX, cY)
        return None

    def find_center_point(self, contours, _center, bias_y):
        """Calculate lane center point from contours"""
        line_center = -1
        
        if len(contours[0]) >= 2:
            line_contours = sorted(contours[0], key=cv2.contourArea)

            line_1 = line_contours[-1]
            min_x1, _ = min(line_1[:, 0].tolist())
            max_x1, _ = max(line_1[:, 0].tolist())
            moment_1 = self.find_moment(line_1)
            
            line_2 = line_contours[-2]
            min_x2, _ = min(line_2[:, 0].tolist())
            max_x2, _ = max(line_2[:, 0].tolist())
            moment_2 = self.find_moment(line_2)

            if moment_1 and moment_2:
                cX_1, _ = moment_1
                cX_2, _ = moment_2

                if min_x1 < min_x2:
                    if min_x1 < _center and max_x2 > _center:
                        line_center = (cX_1 + cX_2) / 2
                else:
                    if max_x1 > _center and min_x2 < _center:
                        line_center = (cX_1 + cX_2) / 2

                if len(contours[1]) > 0:
                    lane_contour = max(contours[1], key=cv2.contourArea)
                    epsilon = 0.001 * cv2.arcLength(lane_contour, True)
                    lane_contour = cv2.approxPolyDP(lane_contour, epsilon, True)

                    lane_moment = self.find_moment(lane_contour)
                    if lane_moment:
                        lane_center_x, lane_center_y = lane_moment
                        if line_center != -1:
                            center = (int((line_center + lane_center_x) / 2), lane_center_y)
                        else:
                            center = (lane_center_x, lane_center_y)
                        return center
        
        return (_center, bias_y)

    def process_lane(self, frame):
        """Process a single frame for lane detection"""
        image_origin = cv2.resize(frame, (640, 320))
        frame_tensor = image_origin.copy() / 255.0
        frame_tensor = torch.tensor(frame_tensor, dtype=torch.float32)
        frame_tensor = frame_tensor.permute(2, 0, 1).unsqueeze(0)

        with torch.no_grad():
            output = self.__model.forward(frame_tensor.to("cuda"))
            output = output.squeeze(0)
            output = torch.argmax(output, 0)
            output = output.detach().cpu().numpy()

        contours, frame_out = self.contour_collect(output, image_origin)
        center_point = self.find_center_point(contours, 320, 160)

        return center_point, frame_out


class SignProcessing:
    """Sign and object detection processor using YOLO"""
    
    def __init__(self, model): 
        self.model = model 

    def sign_process(self, frame, conf_threshold=0.55):
        """Detect signs and objects in frame"""
        results = self.model.predict(frame, verbose=False)
        detections = []
        
        for result in results:
            boxes = result.boxes
            if boxes is not None and len(boxes) > 0:
                for box in boxes:
                    x1, y1, x2, y2 = box.xyxy[0]
                    conf = box.conf[0]
                    cls = box.cls[0]
                    if conf > conf_threshold:
                        x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))
                        conf = float(conf)
                        cls = int(cls)
                        detections.append((x1, y1, x2, y2, conf, cls))
        
        return detections if detections else None


def process_video_combined(video_path, lane_weight_path, sign_model_path, 
                          lane_alpha=0.5, conf_threshold=0.55, progress=gr.Progress()):
    """
    Process video with both lane detection and sign detection
    
    Args:
        video_path: Path to input video
        lane_weight_path: Path to lane detection model weights
        sign_model_path: Path to YOLO sign detection model
        lane_alpha: Transparency for lane overlay (0-1)
        conf_threshold: Confidence threshold for sign detection (0-1)
        progress: Gradio progress tracker
    """
    
    # Validation
    if video_path is None:
        return None, "❌ Please upload a video file."
    
    if not os.path.exists(lane_weight_path):
        return None, f"❌ Lane model not found at: {lane_weight_path}"
    
    if not os.path.exists(sign_model_path):
        return None, f"❌ Sign model not found at: {sign_model_path}"
    
    # Load Lane Detection Model
    progress(0, desc="Loading lane detection model...")
    try:
        BACKBONE_CONFIGS = {
            "in_channels": 3,
            "d_model": 64,
            "expansion_factor": 3,
            "patch_size": (2, 2),
            "dropout_p": 0.1,
            "norm_num_groups": 1,   
            "bias": True, 
            "num_transformer_block": 2,
            "initializer": "he_uniform",
            "dtype": None
        }
        
        model_kwargs = {
            "out_channels": 3,
            "alpha": 0.25,
            "device": "cuda",
            **BACKBONE_CONFIGS
        }
        
        color = [(255, 0, 0), (0, 255, 255)]  # Blue for lines, Yellow for lanes
        
        lane_model = umobilevit()
        lane_processor = LaneProcessing(lane_model)
        lane_processor.load_lane_model(lane_weight_path, "single", model_kwargs, color)
        print("✓ Lane detection model loaded")
    except Exception as e:
        return None, f"❌ Error loading lane model: {str(e)}"
    
    # Load Sign Detection Model
    progress(0.05, desc="Loading sign detection model...")
    try:
        yolo_model = YOLO(sign_model_path, task='detect')
        sign_processor = SignProcessing(yolo_model)
        print("✓ Sign detection model loaded")
    except Exception as e:
        return None, f"❌ Error loading sign model: {str(e)}"
    
    # Open video
    progress(0.1, desc="Opening video...")
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        return None, "❌ Could not open video file."
    
    # Get video properties
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    original_fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"Video properties: {frame_width}x{frame_height} @ {original_fps}fps, {total_frames} frames")
    
    # Create temporary intermediate file
    temp_intermediate = tempfile.NamedTemporaryFile(delete=False, suffix='.avi').name
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out = cv2.VideoWriter(temp_intermediate, fourcc, original_fps, (frame_width, frame_height))
    
    if not out.isOpened():
        cap.release()
        return None, "❌ Could not create output video file."
    
    # Processing variables
    frame_count = 0
    fps = 0
    start_time = time.time()
    processed_frames = 0
    total_detections = 0
    
    progress(0.15, desc=f"Processing {total_frames} frames with both models...")
    
    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            
            # ========== LANE DETECTION ==========
            lane_center, lane_frame = lane_processor.process_lane(frame)
            
            # Resize lane output to original resolution
            lane_frame_resized = cv2.resize(lane_frame, (frame_width, frame_height))
            
            # Blend lane detection with original frame
            combined_frame = cv2.addWeighted(frame, 1 - lane_alpha, lane_frame_resized, lane_alpha, 0)
            
            # Draw lane center point (scaled to original resolution)
            scale_x = frame_width / 640
            scale_y = frame_height / 320
            center_scaled = (int(lane_center[0] * scale_x), int(lane_center[1] * scale_y))
            
            # Draw center point with outline for visibility
            cv2.circle(combined_frame, center_scaled, 10, (0, 255, 0), -1)
            cv2.circle(combined_frame, center_scaled, 12, (255, 255, 255), 2)
            
            # ========== SIGN DETECTION ==========
            sign_detections = sign_processor.sign_process(combined_frame, conf_threshold)
            
            # Draw bounding boxes
            num_detections = 0
            if sign_detections is not None:
                num_detections = len(sign_detections)
                total_detections += num_detections
                
                for (x1, y1, x2, y2, conf, cls) in sign_detections:
                    label = f"{sign_processor.model.names[cls]} {conf:.2f}"
                    
                    # Draw bounding box with thicker lines
                    cv2.rectangle(combined_frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
                    
                    # Draw label background
                    label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                    cv2.rectangle(combined_frame, (x1, y1 - label_size[1] - 10), 
                                (x1 + label_size[0], y1), (0, 0, 255), -1)
                    
                    # Draw label text
                    cv2.putText(combined_frame, label, (x1, y1 - 5), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # ========== CALCULATE FPS ==========
            frame_count += 1
            processed_frames += 1
            
            if frame_count % 30 == 0:
                end_time = time.time()
                elapsed = end_time - start_time
                if elapsed > 0:
                    fps = frame_count / elapsed
                start_time = end_time
                frame_count = 0
            
            # ========== DRAW INFORMATION OVERLAY ==========
            # Create semi-transparent overlay for info panel
            overlay = combined_frame.copy()
            cv2.rectangle(overlay, (5, 5), (350, 125), (0, 0, 0), -1)
            combined_frame = cv2.addWeighted(combined_frame, 0.7, overlay, 0.3, 0)
            
            # Display information
            y_offset = 30
            if fps > 0:
                cv2.putText(combined_frame, f"FPS: {int(fps)}", (15, y_offset), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            y_offset += 30
            cv2.putText(combined_frame, f"Frame: {processed_frames}/{total_frames}", (15, y_offset), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            y_offset += 25
            cv2.putText(combined_frame, f"Lane Center: ({lane_center[0]}, {lane_center[1]})", 
                       (15, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            y_offset += 25
            cv2.putText(combined_frame, f"Objects Detected: {num_detections}", 
                       (15, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Write frame
            out.write(combined_frame)
            
            # Update progress
            if processed_frames % 30 == 0:
                progress_val = 0.15 + (processed_frames / total_frames) * 0.75
                progress(progress_val, desc=f"Processing frame {processed_frames}/{total_frames}")
    
    except Exception as e:
        cap.release()
        out.release()
        if os.path.exists(temp_intermediate):
            os.remove(temp_intermediate)
        return None, f"❌ Error during processing: {str(e)}"
    
    finally:
        cap.release()
        out.release()
    
    progress(0.9, desc="Converting to browser-compatible format...")
    
    # Convert to H.264 MP4 for browser compatibility
    output_path = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4').name
    
    try:
        ffmpeg_cmd = [
            'ffmpeg', '-i', temp_intermediate,
            '-c:v', 'libx264', '-preset', 'medium',
            '-crf', '23', '-pix_fmt', 'yuv420p',
            '-y', output_path
        ]
        
        subprocess.run(ffmpeg_cmd, stdout=subprocess.PIPE, 
                      stderr=subprocess.PIPE, check=True)
        os.remove(temp_intermediate)
        print("✓ Video converted to H.264")
    except FileNotFoundError:
        print("⚠️ FFmpeg not installed. Using XVID codec.")
        output_path = temp_intermediate
    except subprocess.CalledProcessError as e:
        print(f"⚠️ FFmpeg conversion failed: {e.stderr.decode()}")
        output_path = temp_intermediate
    
    progress(1.0, desc="✅ Processing complete!")
    
    # Verify output
    if not os.path.exists(output_path) or os.path.getsize(output_path) == 0:
        return None, "❌ Could not create output video file."
    
    # Generate statistics
    avg_detections = total_detections / processed_frames if processed_frames > 0 else 0
    
    stats_text = f"""
✅ Processing Complete!

📊 Video Statistics:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
📹 Input:
  • Total Frames: {total_frames}
  • Processed Frames: {processed_frames}
  • Original FPS: {original_fps:.2f}
  • Resolution: {frame_width}x{frame_height}

📦 Output:
  • File: {os.path.basename(output_path)}
  • Size: {os.path.getsize(output_path) / (1024*1024):.2f} MB
  • Codec: H.264 (Browser Compatible)

🎯 Detection Results:
  • Total Objects Detected: {total_detections}
  • Average per Frame: {avg_detections:.2f}

🛣️ Lane Detection:
  • Model: UMobileViT
  • Blue: Lane lines
  • Yellow: Lane area
  • Green dot: Lane center

🚦 Object Detection:
  • Model: YOLO
  • Red boxes: Detected objects
  • Confidence threshold: {conf_threshold:.2f}
"""
    
    return output_path, stats_text


# Default paths - UPDATE THESE TO YOUR PATHS
DEFAULT_LANE_WEIGHT = r"/mnt/e/BMFC2025/bfmc-2025-object-detection/src/models/lane_det/Lane_UMobileViT/weights/bfmc/scale_0.25/2025_03_06_18_17/last.pth"
DEFAULT_SIGN_MODEL = r"/mnt/e/BMFC2025/bfmc-2025-object-detection/src/models/sign_det/weights/25v8/best.onnx"


# Create Gradio Interface
with gr.Blocks(title="🚗 Lane & Sign Detection", theme=gr.themes.Soft()) as demo:
    
    gr.Markdown("""
    # 🚗 Combined Lane Detection + Object Detection
    ### Process videos with simultaneous lane segmentation and sign/object detection
    """)
    
    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### 📤 Input")
            
            video_input = gr.Video(
                label="Upload Video",
                height=300
            )
            
            with gr.Accordion("🔧 Model Configuration", open=True):
                lane_weight_input = gr.Textbox(
                    label="Lane Model Weights (.pth)", 
                    value=DEFAULT_LANE_WEIGHT,
                    placeholder="Path to lane detection model weights"
                )
                
                sign_model_input = gr.Textbox(
                    label="Sign Detection Model (.onnx)", 
                    value=DEFAULT_SIGN_MODEL,
                    placeholder="Path to YOLO model"
                )
            
            with gr.Accordion("⚙️ Processing Parameters", open=False):
                lane_alpha_slider = gr.Slider(
                    minimum=0.0,
                    maximum=1.0,
                    value=0.5,
                    step=0.1,
                    label="Lane Overlay Transparency",
                    info="Higher = more visible lanes"
                )
                
                conf_threshold_slider = gr.Slider(
                    minimum=0.0,
                    maximum=1.0,
                    value=0.55,
                    step=0.05,
                    label="Detection Confidence Threshold",
                    info="Lower = more detections (may include false positives)"
                )
            
            process_btn = gr.Button(
                "🎬 Process Video",
                variant="primary",
                size="lg"
            )
        
        with gr.Column(scale=1):
            gr.Markdown("### 📥 Output")
            
            video_output = gr.Video(
                label="Processed Video",
                height=300,
                autoplay=True
            )
            
            stats_output = gr.Textbox(
                label="Processing Statistics",
                lines=20,
                max_lines=25
            )
    
    # Event handler
    process_btn.click(
        fn=process_video_combined,
        inputs=[
            video_input,
            lane_weight_input,
            sign_model_input,
            lane_alpha_slider,
            conf_threshold_slider
        ],
        outputs=[video_output, stats_output]
    )
    
    # Documentation
    with gr.Accordion("📖 Documentation", open=False):
        gr.Markdown("""
        ## How to Use
        
        ### 1. Upload Video
        - Supported formats: `.mp4`, `.avi`, `.mov`, `.mkv`
        - Recommended: 720p or 1080p resolution
        
        ### 2. Configure Models
        - **Lane Model**: Path to UMobileViT `.pth` weights file
        - **Sign Model**: Path to YOLO `.onnx` model file
        - Ensure both paths are correct before processing
        
        ### 3. Adjust Parameters (Optional)
        - **Lane Overlay Transparency**: How visible the lane overlay is (0 = invisible, 1 = fully visible)
        - **Confidence Threshold**: Minimum confidence for object detection (higher = fewer but more accurate detections)
        
        ### 4. Process
        - Click "Process Video" button
        - Wait for processing (may take several minutes for long videos)
        - View and download the result
        
        ## Output Features
        
        ### Lane Detection
        - 🔵 **Blue overlay**: Lane lines
        - 🟡 **Yellow overlay**: Lane area  
        - 🟢 **Green dot**: Calculated lane center point
        
        ### Object Detection
        - 🔴 **Red bounding boxes**: Detected objects (signs, cars, etc.)
        - **Labels**: Object class and confidence score
        
        ### Information Panel
        - Top-left corner shows:
          - Real-time FPS
          - Current frame / Total frames
          - Lane center coordinates
          - Number of objects detected in current frame
        
        ## System Requirements
        
        ### Hardware
        - **GPU**: NVIDIA GPU with CUDA support (required)
        - **VRAM**: Minimum 6GB recommended
        - **RAM**: Minimum 8GB
        
        ### Software
        - Python 3.8+
        - PyTorch with CUDA
        - FFmpeg (for video conversion)
        - CUDA Toolkit
        
        ## Installation
```bash
        # Install FFmpeg
        sudo apt-get update && sudo apt-get install ffmpeg
        
        # Verify FFmpeg installation
        ffmpeg -version
        
        # Verify CUDA
        nvidia-smi
```
        
        ## Troubleshooting
        
        ### Video not displaying in browser
        - **Cause**: FFmpeg not installed or codec incompatibility
        - **Solution**: Install FFmpeg or download the video file directly
        
        ### Out of memory error
        - **Cause**: Insufficient GPU memory
        - **Solution**: Process shorter videos or reduce video resolution
        
        ### Slow processing
        - **Cause**: CPU fallback (CUDA not available)
        - **Solution**: Ensure CUDA is properly installed and GPU is available
        
        ### Model not found error
        - **Cause**: Incorrect model paths
        - **Solution**: Verify both model paths exist and are accessible
        
        ## Performance Tips
        
        - **Shorter videos**: Process faster and easier to debug
        - **Lower resolution**: Faster processing (resize input video before upload)
        - **Adjust thresholds**: Lower confidence = more detections but slower
        - **GPU usage**: Ensure no other GPU-intensive processes are running
        
        ## Notes
        
        - Processing time depends on video length and resolution
        - Both models run on each frame (GPU-intensive)
        - Output video maintains original resolution
        - Lane detection is resized internally to 640x320 for model compatibility
        """)
    
    gr.Markdown("""
    ---
    ### 💡 Tips
    - Start with a short test video (5-10 seconds) to verify everything works
    - Adjust lane transparency based on video lighting conditions
    - Lower confidence threshold if missing detections, raise if too many false positives
    - Download the processed video for best quality viewing
    """)


if __name__ == "__main__":
    print("=" * 60)
    print("🚗 Starting Combined Lane & Sign Detection Server")
    print("=" * 60)
    print()
    print("⚙️ Configuration:")
    print(f"   Lane Model: {DEFAULT_LANE_WEIGHT}")
    print(f"   Sign Model: {DEFAULT_SIGN_MODEL}")
    print()
    print("🌐 Server will start on: http://0.0.0.0:7860")
    print("   Access locally at: http://localhost:7860")
    print()
    print("📝 Make sure:")
    print("   ✓ CUDA is available")
    print("   ✓ Model paths are correct")
    print("   ✓ FFmpeg is installed")
    print()
    print("=" * 60)
    
    demo.launch(
        share=False,
        server_name="0.0.0.0",
        server_port=7878,
        show_error=True
    )