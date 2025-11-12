"""Demo script to send test frames to the API."""
import requests
import base64
import json
import cv2
import numpy as np
from datetime import datetime
import argparse
import os

def create_demo_image_with_text(text: str, size: tuple = (640, 480)) -> np.ndarray:
    """Create a demo image with text overlay."""
    # Create blank image
    image = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    image.fill(50)  # Dark gray background
    
    # Add text
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 1.5
    color = (255, 255, 255)  # White text
    thickness = 2
    
    # Calculate text size and position
    text_size = cv2.getTextSize(text, font, font_scale, thickness)[0]
    text_x = (size[0] - text_size[0]) // 2
    text_y = (size[1] + text_size[1]) // 2
    
    cv2.putText(image, text, (text_x, text_y), font, font_scale, color, thickness)
    
    return image

def encode_image(image: np.ndarray) -> str:
    """Encode image to base64."""
    _, buffer = cv2.imencode('.jpg', image)
    img_base64 = base64.b64encode(buffer).decode('utf-8')
    return img_base64

def send_frame(api_url: str, frame_data: str, timestamp: str = None):
    """Send frame to API endpoint."""
    data = {
        "frame_data": frame_data,
        "timestamp": timestamp or datetime.now().isoformat()
    }
    
    try:
        response = requests.post(f"{api_url}/api/stream-frame", json=data)
        
        if response.status_code == 200:
            result = response.json()
            print(f"✅ Frame analyzed successfully!")
            print(f"   Flagged: {result['flagged']}")
            print(f"   Confidence: {result['confidence_score']:.3f}")
            print(f"   Caption: {result['caption']}")
            print(f"   Keywords: {result['matched_keywords']}")
            if result.get('event_id'):
                print(f"   Event ID: {result['event_id']}")
            return result
        else:
            print(f"❌ API Error: {response.status_code}")
            print(f"   Response: {response.text}")
            return None
            
    except Exception as e:
        print(f"❌ Connection Error: {str(e)}")
        return None

def main():
    """Main demo function."""
    parser = argparse.ArgumentParser(description="Send demo frames to Suspect Detection API")
    parser.add_argument("--api-url", default="http://localhost:8000", help="API base URL")
    parser.add_argument("--image-path", help="Path to image file to send")
    parser.add_argument("--demo-text", help="Text to create demo image with")
    parser.add_argument("--trigger-flag", action="store_true", help="Send suspicious content to trigger flag")
    
    args = parser.parse_args()
    
    print(f"🔍 Suspect Detection AI - Demo Script")
    print(f"API URL: {args.api_url}")
    
    # Check API health
    try:
        health_response = requests.get(f"{args.api_url}/health")
        if health_response.status_code == 200:
            print("✅ API is healthy")
        else:
            print("❌ API health check failed")
            return
    except Exception as e:
        print(f"❌ Cannot connect to API: {e}")
        return
    
    # Prepare image
    if args.image_path and os.path.exists(args.image_path):
        # Load image from file
        image = cv2.imread(args.image_path)
        if image is None:
            print(f"❌ Failed to load image: {args.image_path}")
            return
        print(f"📁 Loaded image from: {args.image_path}")
        
    elif args.demo_text:
        # Create demo image with custom text
        image = create_demo_image_with_text(args.demo_text)
        print(f"🎨 Created demo image with text: '{args.demo_text}'")
        
    elif args.trigger_flag:
        # Create suspicious demo image
        suspicious_text = "Person holding a gun and knife"
        image = create_demo_image_with_text(suspicious_text)
        print(f"🚨 Created suspicious demo image: '{suspicious_text}'")
        
    else:
        # Default demo image
        default_text = "Normal scene with person walking"
        image = create_demo_image_with_text(default_text)
        print(f"📷 Created default demo image: '{default_text}'")
    
    # Encode and send
    encoded_image = encode_image(image)
    print(f"📤 Sending frame to API...")
    
    result = send_frame(args.api_url, encoded_image)
    
    if result and result['flagged']:
        print(f"\n🚨 ALERT: Suspicious content detected!")
        print(f"   This frame has been flagged and saved to the database.")
        print(f"   Check the Streamlit UI to review flagged events.")

if __name__ == "__main__":
    main()