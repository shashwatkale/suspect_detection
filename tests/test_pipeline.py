"""Tests for the detection pipeline."""
import pytest
import numpy as np
import base64
import cv2
from unittest.mock import Mock, patch
from app.pipeline import DetectionPipeline
from app.schemas import DetectionResult

class TestDetectionPipeline:
    """Test cases for DetectionPipeline."""
    
    def setup_method(self):
        """Set up test fixtures."""
        # Mock the heavy components to avoid model loading in tests
        with patch('app.pipeline.ObjectDetector'), \
             patch('app.pipeline.ImageCaptioner'), \
             patch('app.pipeline.SuspiciousMatcher'):
            self.pipeline = DetectionPipeline()
    
    def create_test_image(self) -> np.ndarray:
        """Create a test image."""
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        image.fill(128)  # Gray image
        return image
    
    def encode_test_image(self, image: np.ndarray) -> str:
        """Encode test image to base64."""
        _, buffer = cv2.imencode('.jpg', image)
        return base64.b64encode(buffer).decode('utf-8')
    
    def test_decode_frame_success(self):
        """Test successful frame decoding."""
        test_image = self.create_test_image()
        encoded = self.encode_test_image(test_image)
        
        decoded = self.pipeline.decode_frame(encoded)
        
        assert isinstance(decoded, np.ndarray)
        assert decoded.shape[2] == 3  # BGR format
    
    def test_decode_frame_with_data_url(self):
        """Test decoding frame with data URL prefix."""
        test_image = self.create_test_image()
        encoded = self.encode_test_image(test_image)
        data_url = f"data:image/jpeg;base64,{encoded}"
        
        decoded = self.pipeline.decode_frame(data_url)
        
        assert isinstance(decoded, np.ndarray)
        assert decoded.shape[2] == 3
    
    def test_decode_frame_invalid_data(self):
        """Test decoding with invalid base64 data."""
        invalid_data = "invalid_base64_data"
        
        with pytest.raises(ValueError, match="Failed to decode frame"):
            self.pipeline.decode_frame(invalid_data)
    
    @patch('cv2.imwrite')
    @patch('os.path.join')
    def test_save_thumbnail(self, mock_join, mock_imwrite):
        """Test thumbnail saving."""
        mock_join.return_value = "test_path.jpg"
        mock_imwrite.return_value = True
        
        test_image = self.create_test_image()
        result_path = self.pipeline.save_thumbnail(test_image, 123)
        
        assert result_path == "test_path.jpg"
        mock_imwrite.assert_called_once()
    
    def test_analyze_frame_mock_components(self):
        """Test frame analysis with mocked components."""
        # Mock the detector
        mock_detection = DetectionResult(
            bbox=[10, 10, 50, 50],
            confidence=0.9,
            class_name="person"
        )
        self.pipeline.detector.detect = Mock(return_value=[mock_detection])
        
        # Mock the captioner
        self.pipeline.captioner.generate_caption = Mock(return_value="A person in the image")
        
        # Mock the matcher
        self.pipeline.matcher.match_keywords = Mock(return_value=(False, [], 0.0))
        self.pipeline.matcher.match_detections = Mock(return_value=(False, [], 0.0))
        
        # Test
        test_image = self.create_test_image()
        encoded = self.encode_test_image(test_image)
        
        result = self.pipeline.analyze_frame(encoded)
        
        assert result.flagged is False
        assert result.caption == "A person in the image"
        assert len(result.detections) == 1
        assert result.detections[0].class_name == "person"
    
    def test_analyze_frame_flagged_content(self):
        """Test frame analysis with flagged content."""
        # Mock components to return suspicious results
        self.pipeline.detector.detect = Mock(return_value=[])
        self.pipeline.captioner.generate_caption = Mock(return_value="Person with a gun")
        self.pipeline.matcher.match_keywords = Mock(return_value=(True, ["gun"], 0.95))
        self.pipeline.matcher.match_detections = Mock(return_value=(False, [], 0.0))
        
        test_image = self.create_test_image()
        encoded = self.encode_test_image(test_image)
        
        result = self.pipeline.analyze_frame(encoded)
        
        assert result.flagged is True
        assert result.confidence_score == 0.95
        assert "gun" in result.matched_keywords