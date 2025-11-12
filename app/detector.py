"""Object detection using YOLOv8."""
import cv2
import numpy as np
from typing import List, Tuple
import cv2
import numpy as np
from ultralytics import YOLO
from app.config import config
from app.schemas import DetectionResult

class ObjectDetector:
    """YOLOv8-based object detector."""
    
    def __init__(self):
        """Initialize the detector."""
        # TODO: Download YOLOv8 model on first run
        self.model = YOLO(config.YOLO_MODEL)
        self.confidence_threshold = config.DETECTOR_CONF_THRESHOLD
    
    def detect(self, image: np.ndarray) -> List[DetectionResult]:
        """
        Detect objects in an image.
        
        Args:
            image: Input image as numpy array
            
        Returns:
            List of detection results
        """
        try:
            results = self.model(image, conf=self.confidence_threshold)
            detections = []
            
            for result in results:
                if result.boxes is not None:
                    for box in result.boxes:
                        # Extract bounding box coordinates
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        confidence = float(box.conf[0].cpu().numpy())
                        class_id = int(box.cls[0].cpu().numpy())
                        class_name = self.model.names[class_id]
                        
                        # Map potential weapon objects to weapon categories
                        weapon_mappings = {
                            'baseball bat': 'weapon',
                            'tennis racket': 'potential_weapon',
                            'umbrella': 'potential_weapon',
                            'bottle': 'potential_weapon',
                            'knife': 'weapon',
                            'scissors': 'weapon',
                            'person': 'person_detected'  # Important for context
                        }
                        
                        # Check if detected object could be a weapon
                        mapped_name = weapon_mappings.get(class_name, class_name)
                        
                        detection = DetectionResult(
                            bbox=[float(x1), float(y1), float(x2), float(y2)],
                            confidence=confidence,
                            class_name=mapped_name
                        )
                        detections.append(detection)
            
            # Add additional weapon detection for long objects that might be rifles
            self._detect_potential_weapons(image, detections)
            
            return detections
            
        except Exception as e:
            print(f"Detection error: {e}")
            return []
    
    def _detect_potential_weapons(self, image: np.ndarray, detections: List[DetectionResult]):
        """Detect potential weapons based on shape analysis."""
        try:
            # Convert to grayscale for edge detection
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 50, 150)
            
            # Find contours
            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            for contour in contours:
                # Get bounding rectangle
                x, y, w, h = cv2.boundingRect(contour)
                
                # Check for long, thin objects (potential rifles/shotguns)
                aspect_ratio = w / h if h > 0 else 0
                area = cv2.contourArea(contour)
                
                # Criteria for potential long weapons
                if (aspect_ratio > 3 and area > 1000) or (aspect_ratio < 0.3 and w > 100 and area > 1000):
                    detection = DetectionResult(
                        bbox=[float(x), float(y), float(x + w), float(y + h)],
                        confidence=0.4,  # Lower confidence for shape-based detection
                        class_name="potential_long_weapon"
                    )
                    detections.append(detection)
                    
        except Exception as e:
            print(f"Shape detection error: {e}")
    
    def draw_detections(self, image: np.ndarray, detections: List[DetectionResult]) -> np.ndarray:
        """
        Draw bounding boxes on image.
        
        Args:
            image: Input image
            detections: List of detections
            
        Returns:
            Image with drawn bounding boxes
        """
        result_image = image.copy()
        
        for detection in detections:
            x1, y1, x2, y2 = [int(coord) for coord in detection.bbox]
            
            # Draw bounding box
            cv2.rectangle(result_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Draw label
            label = f"{detection.class_name}: {detection.confidence:.2f}"
            cv2.putText(result_image, label, (x1, y1 - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        return result_image