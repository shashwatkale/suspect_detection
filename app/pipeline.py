"""Detection pipeline orchestrating all components."""
import cv2
import numpy as np
import base64
import json
import os
from datetime import datetime
from typing import Tuple, Optional
from PIL import Image
from io import BytesIO

from app.detector import ObjectDetector
from app.captioner import ImageCaptioner
from app.matcher import SuspiciousMatcher
from app.schemas import FrameAnalysisResponse, DetectionResult
from app.config import config

class DetectionPipeline:
    """Main detection pipeline."""
    
    def __init__(self):
        """Initialize pipeline components."""
        self.detector = ObjectDetector()
        self.captioner = ImageCaptioner()
        self.matcher = SuspiciousMatcher()
        
        # Ensure flags directory exists
        os.makedirs(config.FLAGS_DIR, exist_ok=True)
    
    def decode_frame(self, frame_data: str) -> np.ndarray:
        """
        Decode base64 frame data to numpy array.
        
        Args:
            frame_data: Base64 encoded image
            
        Returns:
            Decoded image as numpy array
        """
        try:
            # Remove data URL prefix if present
            if ',' in frame_data:
                frame_data = frame_data.split(',')[1]
            
            # Decode base64
            image_bytes = base64.b64decode(frame_data)
            
            # Convert to PIL Image then to numpy array
            pil_image = Image.open(BytesIO(image_bytes))
            image_array = np.array(pil_image)
            
            # Convert RGB to BGR for OpenCV
            if len(image_array.shape) == 3 and image_array.shape[2] == 3:
                image_array = cv2.cvtColor(image_array, cv2.COLOR_RGB2BGR)
            
            return image_array
            
        except Exception as e:
            raise ValueError(f"Failed to decode frame: {e}")
    
    def save_thumbnail(self, image: np.ndarray, event_id: int) -> str:
        """
        Save thumbnail of flagged frame.
        
        Args:
            image: Input image
            event_id: Event ID for filename
            
        Returns:
            Path to saved thumbnail
        """
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"flag_{event_id}_{timestamp}.jpg"
            filepath = os.path.join(config.FLAGS_DIR, filename)
            
            # Resize image for thumbnail
            height, width = image.shape[:2]
            if width > 300:
                scale = 300 / width
                new_width = 300
                new_height = int(height * scale)
                image = cv2.resize(image, (new_width, new_height))
            
            cv2.imwrite(filepath, image)
            return filepath
            
        except Exception as e:
            print(f"Failed to save thumbnail: {e}")
            return ""
    
    def analyze_frame(self, frame_data: str, timestamp: Optional[datetime] = None) -> FrameAnalysisResponse:
        """
        Analyze a single frame for suspicious content.
        
        Args:
            frame_data: Base64 encoded frame
            timestamp: Frame timestamp
            
        Returns:
            Analysis results
        """
        try:
            # Decode frame
            image = self.decode_frame(frame_data)
            
            # Run object detection
            detections = self.detector.detect(image)
            
            # Generate caption
            caption = self.captioner.generate_caption(image)
            
            # Check for suspicious content
            detection_classes = [det.class_name for det in detections]
            
            # Match keywords in both caption and detections
            caption_match = self.matcher.match_keywords(caption)
            detection_match = self.matcher.match_detections(detection_classes)
            
            # Combine results
            is_flagged = caption_match[0] or detection_match[0]
            all_matched_keywords = list(set(caption_match[1] + detection_match[1]))
            max_confidence = max(caption_match[2], detection_match[2])
            
            response = FrameAnalysisResponse(
                flagged=is_flagged,
                confidence_score=max_confidence,
                caption=caption,
                matched_keywords=all_matched_keywords,
                detections=detections
            )
            
            return response
            
        except Exception as e:
            print(f"Pipeline analysis error: {e}")
            return FrameAnalysisResponse(
                flagged=False,
                confidence_score=0.0,
                caption="Analysis failed",
                matched_keywords=[],
                detections=[]
            )
    
    def process_batch(self, frames: list) -> list:
        """
        Process multiple frames in batch.
        
        Args:
            frames: List of base64 encoded frames
            
        Returns:
            List of analysis results
        """
        results = []
        for frame_data in frames:
            result = self.analyze_frame(frame_data)
            results.append(result)
        return results