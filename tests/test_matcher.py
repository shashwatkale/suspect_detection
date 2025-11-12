"""Tests for the suspicious content matcher."""
import pytest
from app.matcher import SuspiciousMatcher

class TestSuspiciousMatcher:
    """Test cases for SuspiciousMatcher."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.keywords = ["weapon", "gun", "knife", "sword", "rifle"]
        self.matcher = SuspiciousMatcher(keywords=self.keywords, fuzzy_threshold=80)
    
    def test_exact_keyword_match(self):
        """Test exact keyword matching."""
        text = "Person holding a gun in the street"
        is_suspicious, matched, confidence = self.matcher.match_keywords(text)
        
        assert is_suspicious is True
        assert "gun" in matched
        assert confidence == 1.0
    
    def test_case_insensitive_match(self):
        """Test case insensitive matching."""
        text = "PERSON WITH A KNIFE"
        is_suspicious, matched, confidence = self.matcher.match_keywords(text)
        
        assert is_suspicious is True
        assert "knife" in matched
        assert confidence == 1.0
    
    def test_fuzzy_match(self):
        """Test fuzzy keyword matching."""
        text = "Person with a knive"  # Misspelled "knife"
        is_suspicious, matched, confidence = self.matcher.match_keywords(text)
        
        assert is_suspicious is True
        assert "knife" in matched
        assert confidence > 0.8
    
    def test_no_match(self):
        """Test when no suspicious keywords are found."""
        text = "Person walking in the park with a dog"
        is_suspicious, matched, confidence = self.matcher.match_keywords(text)
        
        assert is_suspicious is False
        assert len(matched) == 0
        assert confidence == 0.0
    
    def test_multiple_keywords(self):
        """Test matching multiple keywords."""
        text = "Armed person with gun and knife"
        is_suspicious, matched, confidence = self.matcher.match_keywords(text)
        
        assert is_suspicious is True
        assert "gun" in matched
        assert "knife" in matched
        assert confidence == 1.0
    
    def test_detection_matching(self):
        """Test matching in detection class names."""
        detections = ["person", "gun", "car"]
        is_suspicious, matched, confidence = self.matcher.match_detections(detections)
        
        assert is_suspicious is True
        assert "gun" in matched
        assert confidence == 1.0
    
    def test_empty_input(self):
        """Test with empty input."""
        is_suspicious, matched, confidence = self.matcher.match_keywords("")
        
        assert is_suspicious is False
        assert len(matched) == 0
        assert confidence == 0.0
    
    def test_update_keywords(self):
        """Test updating keyword list."""
        new_keywords = ["bomb", "explosive", "grenade"]
        self.matcher.update_keywords(new_keywords)
        
        text = "Person with a bomb"
        is_suspicious, matched, confidence = self.matcher.match_keywords(text)
        
        assert is_suspicious is True
        assert "bomb" in matched