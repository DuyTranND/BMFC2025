import gradio as gr
from model.umobilevit import umobilevit
import numpy as np
import torch
import cv2
import time
import os
import tempfile
import subprocess

class LaneProcessing():

    def __init__(self, model): 
        self.__model = model

    def load_lane_model(self, weight_path, head, model_kwargs, color):

        self._weight_path = weight_path
        self.head = head 
        self.model_kwargs = model_kwargs
        self.color = color 
        self.__model = umobilevit(head=head, **model_kwargs)
        self.__weights = torch.load(weight_path, weights_only=True)

        # Load model params 
        self.__model.load_state_dict(self.__weights["model_state_dict"])
    
    def contour_collect(self, output, frame):

        class_contours = []

        # Color lane and line
        for i in range(1, 3):

            mask = np.zeros((320, 640), dtype=np.uint8)

            ## Adjust area where contour occurs // where class is segmented
            frame[output==i] = self.color[i-1]

            # Apply mask 
            mask[output==i] = 255

            ## Find contour according to mask 
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            # Create an contour area 
            frame_contour = np.zeros((320, 640, 3), dtype=np.uint8)

            # Smoothen the contour
            frame_contour = cv2.fillPoly(frame_contour, contours, (255,255,255))
            frame_contour = cv2.morphologyEx(frame_contour, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
            frame_contour = cv2.morphologyEx(frame_contour, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))

            frame_contour = frame_contour.astype(np.uint8)

            # Convert to grayscale
            gray_contour = cv2.cvtColor(frame_contour, cv2.COLOR_BGR2GRAY)

            # Apply thresholding to get a binary image
            _, contour_thresh = cv2.threshold(gray_contour, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

            # Find contours 
            contours, _ = cv2.findContours(contour_thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            class_contours.append(contours)

        return class_contours, frame
    
    def find_moment(self, contour):
         # Calculate the moments of the contour 
        M = cv2.moments(contour)
            
        # Check if the contour has area (to avoid division by zero)
        if M["m00"] != 0:
            cX = int(M["m10"] / M["m00"])
            cY = int(M["m01"] / M["m00"])

            return (cX, cY)

    def find_center_point(self, contours, _center, bias_y):
        line_center = -1        
        # Choose max contours for line
        if len(contours[0]) >= 2:

            line_contours = sorted(contours[0], key=cv2.contourArea)

            # Process Line 1 
            line_1 = line_contours[-1]
            min_x1, _ = min(line_1[:, 0].tolist())
            max_x1, _ = max(line_1[:, 0].tolist())
            (cX_1, _) = self.find_moment(line_1)
            
            # Process Line 2
            line_2 = line_contours[-2]
            min_x2, _ = min(line_2[:, 0].tolist())
            max_x2, _ = max(line_2[:, 0].tolist())
            (cX_2, _) = self.find_moment(line_2)

            # x2 right x1 left:
            if min_x1 < min_x2:
                if min_x1 < _center and max_x2 > _center:
                    line_center = (cX_1 + cX_2) / 2

            # x2 left x1 right:
            else:
                if max_x1 > _center and min_x2 < _center:
                    line_center = (cX_1 + cX_2) / 2

            lane_contours = contours[1]

            lane_contour = max(lane_contours, key=cv2.contourArea)
            
            epsilon = 0.001 * cv2.arcLength(lane_contour, True)
            lane_contour = cv2.approxPolyDP(lane_contour, epsilon, True)

            # Find middle point
            (lane_center_x, lane_center_y) = self.find_moment(lane_contour)
            if (lane_center_x, lane_center_y) is not None: 
                if line_center != -1: 
                    center = (int((line_center + lane_center_x) / 2), lane_center_y)
                else: 
                    center = (lane_center_x, lane_center_y)
            else: 
                center = (_center, bias_y)
                
        elif len(contours[0]) == 1:

            # Cross Check with Lane Contour
            _lane_contour = max(contours[1], key=cv2.contourArea)
            min_x_lane, _ = min(_lane_contour[:, 0].tolist())
            max_x_lane, _ = max(_lane_contour[:, 0].tolist())
            cX_lane, cY_lane = self.find_moment(_lane_contour)

            # Extract Line Contour
            _line_contour = contours[0][-1]
            min_x_line, _ = min(_line_contour[:, 0].tolist())
            max_x_line, _ = max(_line_contour[:, 0].tolist())
            cX_line, cY_line = self.find_moment(_line_contour)

            # Left line case
            if cX_line < cX_lane: 
                print('left_line', cX_lane, cX_line, min_x_lane, max_x_lane, min_x_line, max_x_line)
                if max_x_lane >= (cX_lane + (cX_lane - cX_line)):
                    print('True_Left')
            else:
                print('right_line', cX_lane, cX_line, min_x_lane, max_x_lane, min_x_line, max_x_line)
                if min_x_lane <= (cX_lane - (cX_line - cX_lane)):
                    print('True_right') 
            
            center = (_center, bias_y)

        else:
            center = (_center, bias_y)

        return center
        

    def process_lane(self, frame): 

        # Process the frame 
        image_origin = cv2.resize(frame, (640, 320))
        frame = image_origin.copy() / 255
        frame = torch.tensor(frame, dtype=torch.float32)
        frame = frame.permute(2, 0, 1)
        frame = frame.unsqueeze(0)

        # Process with model 
        output = self.__model.forward(frame.to("cuda"))
        output = output.squeeze(0)
        output = torch.argmax(output, 0)
        output = output.detach().cpu().numpy()

        contours, frame = self.contour_collect(output, image_origin)

        ## Process Center Point 
        _center = 320 
        bias_y = 160
        center_point = self.find_center_point(contours, _center, bias_y)

        return center_point, frame


def process_video(video_path, weight_path, progress=gr.Progress()):
    """Process uploaded video with lane detection"""
    
    if video_path is None:
        return None, "❌ Please upload a video file."
    
    if not os.path.exists(weight_path):
        return None, f"❌ Model not found at: {weight_path}"
    
    # Model configuration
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
    
    head = "single"
    OUT_CHANNELS = 3
    
    model_kwargs = {
        "out_channels": OUT_CHANNELS,
        "alpha": 0.25,
        "device": "cuda",
        **BACKBONE_CONFIGS
    }
    
    color = [
        (255, 0, 0),      # Blue for lines
        (0, 255, 255)     # Yellow for lanes
    ]
    
    # Load model
    progress(0, desc="Loading model...")
    try:
        model = umobilevit()
        lane_processor = LaneProcessing(model)
        lane_processor.load_lane_model(weight_path, head, model_kwargs, color)
    except Exception as e:
        return None, f"❌ Error loading model: {str(e)}"
    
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
    
    # Create temporary intermediate file
    temp_intermediate = tempfile.NamedTemporaryFile(delete=False, suffix='.avi').name
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out = cv2.VideoWriter(temp_intermediate, fourcc, original_fps, (640, 320))
    
    if not out.isOpened():
        cap.release()
        return None, "❌ Could not create output video file."
    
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
            
            # Process frame with lane detection
            middle_point, output_frame = lane_processor.process_lane(frame)
            middle_point = list(middle_point)
            
            # Draw center point
            cv2.circle(output_frame, (middle_point[0], middle_point[1]), 5, (0, 255, 0), -1)
            cv2.circle(output_frame, (middle_point[0], middle_point[1]), 8, (255, 255, 255), 2)
            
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
            
            # Display FPS
            if fps > 0:
                cv2.putText(output_frame, f"FPS: {int(fps)}", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Display center coordinates
            cv2.putText(output_frame, f"Center: ({middle_point[0]}, {middle_point[1]})", 
                       (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
            
            # Write frame
            out.write(output_frame)
            
            # Update progress
            if processed_frames % 30 == 0:
                progress_val = 0.2 + (processed_frames / total_frames) * 0.7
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
    
    # Convert to H.264 MP4 using ffmpeg
    output_path = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4').name
    
    try:
        ffmpeg_cmd = [
            'ffmpeg',
            '-i', temp_intermediate,
            '-c:v', 'libx264',
            '-preset', 'fast',
            '-crf', '23',
            '-pix_fmt', 'yuv420p',
            '-y',
            output_path
        ]
        
        result = subprocess.run(
            ffmpeg_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True
        )
        
        os.remove(temp_intermediate)
        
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
    
    stats_text = f"""
✅ Processing Complete!

📊 Statistics:
- Total Frames: {total_frames}
- Processed Frames: {processed_frames}
- Original FPS: {original_fps:.2f}
- Output Resolution: 640x320
- Output File: {os.path.basename(output_path)}
- File Size: {os.path.getsize(output_path) / (1024*1024):.2f} MB
- Codec: H.264 (Browser Compatible)

🎯 Legend:
- Green dot: Lane center point
- Blue color: Lane lines
- Yellow color: Lane area
"""
    
    return output_path, stats_text


# Default paths
DEFAULT_WEIGHT_PATH = r"/mnt/e/BMFC2025/bfmc-2025-object-detection/src/models/lane_det/Lane_UMobileViT/weights/bfmc/scale_0.25/2025_03_06_18_17/last.pth"

# Create Gradio interface
with gr.Blocks(title="🛣️ Lane Detection Video Processor", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🛣️ Lane Detection - Video Processor")
    gr.Markdown("Upload a video file and process it with UMobileViT lane detection model.")
    
    with gr.Row():
        with gr.Column():
            video_input = gr.Video(label="📹 Upload Video", height=400)
            
            weight_path_input = gr.Textbox(
                label="📂 Model Weights Path", 
                value=DEFAULT_WEIGHT_PATH,
                placeholder="Enter path to .pth weights file"
            )
            
            process_btn = gr.Button("🎬 Process Video", variant="primary", size="lg")
        
        with gr.Column():
            video_output = gr.Video(label="📺 Processed Video", height=400, autoplay=True)
            stats_output = gr.Textbox(label="📊 Processing Statistics", lines=15)
    
    # Process button click
    process_btn.click(
        fn=process_video,
        inputs=[video_input, weight_path_input],
        outputs=[video_output, stats_output]
    )
    
if __name__ == "__main__":
    demo.launch(
        share=False,
        server_name="0.0.0.0",
        server_port=7860
    )