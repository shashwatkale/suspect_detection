"""Streamlit frontend for Suspect Detection AI."""
import streamlit as st
import requests
import base64
import cv2
import numpy as np
import json
import os
from datetime import datetime
from typing import List, Optional
import time
from PIL import Image
import io
import tempfile

# Page config
st.set_page_config(
    page_title="Suspect Detection AI",
    page_icon="🔍",
    layout="wide"
)

# Configuration
API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")
FRAME_RATE = st.sidebar.slider("Frame Rate (fps)", 1, 30, 5)
DETECTOR_CONF_THRESHOLD = st.sidebar.slider("Detection Confidence", 0.1, 1.0, 0.3)
CONSECUTIVE_FRAMES_REQUIRED = st.sidebar.slider("Consecutive Frames Required", 1, 10, 3)

# Matcher keywords
default_keywords = "weapon,gun,knife,sword,rifle,pistol,handgun,blade,firearm,revolver,shotgun,assault,machete,dagger,axe,bomb,explosive,grenade,ammunition,bullet,violence,attack,threat,robbery,burglary,theft,murder,killing,blood,fight,assault,criminal,suspect,danger,emergency,police,arrest,crime,illegal,drugs,narcotics,cocaine,heroin,marijuana,cannabis,syringe,needle,mask,balaclava,crowbar,lockpick,breaking,vandalism,arson,fire,smoke,destruction,potential_weapon,potential_long_weapon,baseball bat,person_detected,armed,holding,pointing,aiming,shooting,brandishing,threatening"
MATCHER_KEYWORDS = st.sidebar.text_area(
    "Suspicious Keywords (comma-separated)", 
    value=default_keywords,
    height=100
).split(",")

# Mode selection
detection_mode = st.sidebar.selectbox(
    "Detection Mode",
    ["Backend API", "Local Edge (Placeholder)"]
)

def encode_image(image: np.ndarray) -> str:
    """Encode image to base64 with compression."""
    # Compress image for faster upload
    encode_params = [cv2.IMWRITE_JPEG_QUALITY, 70]  # Lower quality for speed
    _, buffer = cv2.imencode('.jpg', image, encode_params)
    img_base64 = base64.b64encode(buffer).decode('utf-8')
    return img_base64

def call_api(endpoint: str, data: dict = None, method: str = "GET"):
    """Call backend API."""
    try:
        url = f"{API_BASE_URL}{endpoint}"
        if method == "GET":
            response = requests.get(url, params=data)
        else:
            response = requests.post(url, json=data)
        
        if response.status_code == 200:
            return response.json()
        else:
            st.error(f"API Error: {response.status_code} - {response.text}")
            return None
    except Exception as e:
        st.error(f"Connection Error: {str(e)}")
        return None

def analyze_frame_local(image: np.ndarray) -> dict:
    """Placeholder for local edge detection."""
    # TODO: Implement TFLite/ONNX local inference
    return {
        "flagged": False,
        "confidence_score": 0.0,
        "caption": "Local detection not implemented",
        "matched_keywords": [],
        "detections": [],
        "event_id": None
    }

def draw_detections(image: np.ndarray, detections: List[dict]) -> np.ndarray:
    """Draw bounding boxes on image."""
    result_image = image.copy()
    
    for detection in detections:
        bbox = detection.get("bbox", [])
        if len(bbox) == 4:
            x1, y1, x2, y2 = [int(coord) for coord in bbox]
            confidence = detection.get("confidence", 0.0)
            class_name = detection.get("class_name", "unknown")
            
            # Draw bounding box
            color = (0, 255, 0) if confidence > 0.7 else (0, 255, 255)
            cv2.rectangle(result_image, (x1, y1), (x2, y2), color, 2)
            
            # Draw label
            label = f"{class_name}: {confidence:.2f}"
            cv2.putText(result_image, label, (x1, y1 - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    
    return result_image

def main():
    """Main Streamlit application."""
    st.title("🔍 Suspect Detection AI")
    st.markdown("Real-time suspicious object detection system")
    
    # Health check
    health = call_api("/health")
    if health:
        st.success(f"✅ Backend Status: {health['status']}")
    else:
        st.error("❌ Backend not available")
    
    # Main interface
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.header("📹 Live Detection")
        
        # Input options
        input_method = st.radio("Choose input method:", ["📷 Camera", "📁 Upload Image", "🎬 Upload Video"])
        
        image_to_process = None
        
        if input_method == "📷 Camera":
            camera_input = st.camera_input("Take a photo")
            if camera_input is not None:
                image_to_process = Image.open(camera_input)
        
        elif input_method == "📁 Upload Image":
            uploaded_image = st.file_uploader("Choose an image", type=['jpg', 'jpeg', 'png', 'bmp'])
            if uploaded_image is not None:
                image_to_process = Image.open(uploaded_image)
        
        elif input_method == "🎬 Upload Video":
            uploaded_video = st.file_uploader("Choose a video", type=['mp4', 'avi', 'mov', 'mkv'])
            if uploaded_video is not None:
                with st.spinner("Loading video..."):
                    # Use temporary file
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp_file:
                        tmp_file.write(uploaded_video.read())
                        temp_path = tmp_file.name
                    
                    # Extract frames quickly
                    cap = cv2.VideoCapture(temp_path)
                    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                    fps = cap.get(cv2.CAP_PROP_FPS)
                    
                    st.write(f"Video: {frame_count} frames, {fps:.1f} FPS")
                    
                    # Skip frames for faster preview
                    skip_frames = max(1, frame_count // 100)  # Max 100 preview frames
                    frame_options = list(range(0, frame_count, skip_frames))
                    
                    frame_number = st.selectbox("Select frame", frame_options, 
                                              format_func=lambda x: f"Frame {x} ({x/fps:.1f}s)")
                    
                    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
                    ret, frame = cap.read()
                    if ret:
                        # Resize for faster processing
                        height, width = frame.shape[:2]
                        if width > 640:
                            scale = 640 / width
                            new_width, new_height = 640, int(height * scale)
                            frame = cv2.resize(frame, (new_width, new_height))
                        
                        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        image_to_process = Image.fromarray(frame_rgb)
                    
                    cap.release()
                    os.unlink(temp_path)
        
        # Process image if available
        if image_to_process is not None:
            image_array = np.array(image_to_process)
            image_bgr = cv2.cvtColor(image_array, cv2.COLOR_RGB2BGR)
            
            # Encode for API
            encoded_image = encode_image(image_bgr)
            
            # Analyze frame
            if detection_mode == "Backend API":
                analysis_data = {
                    "frame_data": encoded_image,
                    "timestamp": datetime.now().isoformat()
                }
                result = call_api("/api/stream-frame", analysis_data, "POST")
            else:
                result = analyze_frame_local(image_bgr)
            
            if result:
                # Draw detections
                if result.get("detections"):
                    image_with_boxes = draw_detections(image_bgr, result["detections"])
                    image_with_boxes_rgb = cv2.cvtColor(image_with_boxes, cv2.COLOR_BGR2RGB)
                    st.image(image_with_boxes_rgb, caption="Detection Results")
                else:
                    st.image(image_array, caption="No detections")
                
                # Show results
                if result["flagged"]:
                    st.error(f"🚨 SUSPICIOUS CONTENT DETECTED!")
                    st.write(f"**Confidence:** {result['confidence_score']:.2f}")
                    st.write(f"**Caption:** {result['caption']}")
                    st.write(f"**Matched Keywords:** {', '.join(result['matched_keywords'])}")
                    if result.get("event_id"):
                        st.write(f"**Event ID:** {result['event_id']}")
                else:
                    st.success("✅ No suspicious content detected")
                    st.write(f"**Caption:** {result['caption']}")
        
        # Video batch processing
        st.markdown("---")
        st.subheader("🎬 Batch Video Processing")
        
        batch_video = st.file_uploader("Upload video for batch processing", type=['mp4', 'avi', 'mov', 'mkv'], key="batch")
        if batch_video is not None:
            # Processing options
            col_a, col_b = st.columns(2)
            with col_a:
                skip_seconds = st.slider("Process every N seconds", 1, 10, 3)
            with col_b:
                max_frames = st.slider("Max frames to process", 10, 200, 50)
            
            if st.button("🚀 Fast Process"):
                with st.spinner("Processing video..."):
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp_file:
                        tmp_file.write(batch_video.read())
                        temp_path = tmp_file.name
                    
                    cap = cv2.VideoCapture(temp_path)
                    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                    fps = cap.get(cv2.CAP_PROP_FPS)
                    
                    # Calculate frame skip
                    frame_skip = int(fps * skip_seconds)
                    frames_to_process = min(max_frames, frame_count // frame_skip)
                    
                    progress_bar = st.progress(0)
                    flagged_frames = []
                    
                    for i, frame_idx in enumerate(range(0, frame_count, frame_skip)):
                        if i >= frames_to_process:
                            break
                            
                        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                        ret, frame = cap.read()
                        if ret:
                            # Resize for speed
                            height, width = frame.shape[:2]
                            if width > 480:
                                scale = 480 / width
                                new_width, new_height = 480, int(height * scale)
                                frame = cv2.resize(frame, (new_width, new_height))
                            
                            encoded_frame = encode_image(frame)
                            result = call_api("/api/stream-frame", {
                                "frame_data": encoded_frame,
                                "timestamp": datetime.now().isoformat()
                            }, "POST")
                            
                            if result and result["flagged"]:
                                flagged_frames.append((frame_idx, result))
                        
                        progress_bar.progress((i + 1) / frames_to_process)
                    
                    cap.release()
                    os.unlink(temp_path)
                    
                    st.success(f"✅ Processed {frames_to_process} frames in {frames_to_process * skip_seconds:.1f}s of video")
                    st.info(f"🚨 Found {len(flagged_frames)} suspicious frames")
    
    with col2:
        st.header("🚨 Flagged Events")
        
        # Fetch flagged events
        flagged_events = call_api("/api/flagged", {"limit": 10})
        
        if flagged_events:
            for event in flagged_events:
                with st.expander(f"Event {event['id']} - {event['timestamp'][:19]}"):
                    st.write(f"**Confidence:** {event['confidence_score']:.2f}")
                    st.write(f"**Caption:** {event['caption']}")
                    st.write(f"**Keywords:** {', '.join(event['matched_keywords'])}")
                    st.write(f"**Acknowledged:** {'✅' if event['acknowledged'] else '❌'}")
                    
                    # Acknowledge button
                    if not event['acknowledged']:
                        if st.button(f"Acknowledge Event {event['id']}", key=f"ack_{event['id']}"):
                            ack_result = call_api(f"/api/acknowledge/{event['id']}", method="POST")
                            if ack_result:
                                st.success("Event acknowledged!")
                                st.experimental_rerun()
        else:
            st.info("No flagged events found")
        
        # Configuration panel
        st.markdown("---")
        st.subheader("⚙️ Configuration")
        st.write(f"**Detection Mode:** {detection_mode}")
        st.write(f"**Frame Rate:** {FRAME_RATE} fps")
        st.write(f"**Confidence Threshold:** {DETECTOR_CONF_THRESHOLD}")
        st.write(f"**Consecutive Frames:** {CONSECUTIVE_FRAMES_REQUIRED}")
        st.write(f"**Keywords:** {len(MATCHER_KEYWORDS)} configured")

if __name__ == "__main__":
    main()