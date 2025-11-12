"""Keyword matching for suspicious content detection."""
import re
from typing import List, Tuple
from fuzzywuzzy import fuzz
from app.config import config

class SuspiciousMatcher:
    """Fuzzy keyword matcher for suspicious content."""
    
    def __init__(self, keywords: List[str] = None, fuzzy_threshold: int = 70):
        """
        Initialize the matcher.
        
        Args:
            keywords: List of suspicious keywords
            fuzzy_threshold: Minimum fuzzy match score (0-100)
        """
        self.keywords = keywords or config.get_matcher_keywords()
        self.fuzzy_threshold = fuzzy_threshold
    
    def match_keywords(self, text: str) -> Tuple[bool, List[str], float]:
        """
        Match suspicious keywords in text.
        
        Args:
            text: Input text to analyze
            
        Returns:
            Tuple of (is_suspicious, matched_keywords, max_confidence)
        """
        if not text:
            return False, [], 0.0
        
        text_lower = text.lower()
        matched_keywords = []
        max_confidence = 0.0
        
        for keyword in self.keywords:
            keyword_lower = keyword.lower()
            
            # Exact substring match
            if keyword_lower in text_lower:
                matched_keywords.append(keyword)
                max_confidence = max(max_confidence, 1.0)
                continue
            
            # Partial word matching (for compound words)
            if len(keyword_lower) > 3:
                for i in range(len(text_lower) - len(keyword_lower) + 1):
                    substring = text_lower[i:i + len(keyword_lower)]
                    if fuzz.ratio(keyword_lower, substring) >= 85:
                        matched_keywords.append(keyword)
                        max_confidence = max(max_confidence, 0.9)
                        break
            
            # Fuzzy matching for each word in text
            words = re.findall(r'\b\w+\b', text_lower)
            for word in words:
                fuzzy_score = fuzz.ratio(keyword_lower, word)
                if fuzzy_score >= self.fuzzy_threshold:
                    matched_keywords.append(keyword)
                    confidence = fuzzy_score / 100.0
                    max_confidence = max(max_confidence, confidence)
                    break
                
                # Also check partial ratio for better matching
                partial_score = fuzz.partial_ratio(keyword_lower, word)
                if partial_score >= 85:
                    matched_keywords.append(keyword)
                    confidence = partial_score / 100.0 * 0.8  # Slightly lower confidence
                    max_confidence = max(max_confidence, confidence)
                    break
        
        is_suspicious = len(matched_keywords) > 0
        return is_suspicious, list(set(matched_keywords)), max_confidence
    
    def match_detections(self, detections: List[str]) -> Tuple[bool, List[str], float]:
        """
        Match suspicious keywords in detection class names.
        
        Args:
            detections: List of detected object class names
            
        Returns:
            Tuple of (is_suspicious, matched_keywords, max_confidence)
        """
        if not detections:
            return False, [], 0.0
        
        all_matched = []
        max_conf = 0.0
        
        # Direct weapon detection
        weapon_classes = ['weapon', 'potential_weapon', 'potential_long_weapon']
        for detection in detections:
            if detection in weapon_classes:
                all_matched.append(detection)
                max_conf = max(max_conf, 0.9)
        
        # Regular keyword matching
        for detection in detections:
            is_match, matched, conf = self.match_keywords(detection)
            if is_match:
                all_matched.extend(matched)
                max_conf = max(max_conf, conf)
        
        return len(all_matched) > 0, list(set(all_matched)), max_conf
    
    def update_keywords(self, new_keywords: List[str]):
        """Update the keyword list."""
        self.keywords = [kw.strip().lower() for kw in new_keywords if kw.strip()]