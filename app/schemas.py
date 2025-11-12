"""Pydantic schemas for API requests and responses."""
from pydantic import BaseModel
from datetime import datetime
from typing import List, Optional

class DetectionResult(BaseModel):
    """Schema for detection results."""
    bbox: List[float]  # [x1, y1, x2, y2]
    confidence: float
    class_name: str

class FrameAnalysisRequest(BaseModel):
    """Schema for frame analysis request."""
    frame_data: str  # Base64 encoded image
    timestamp: Optional[datetime] = None

class FrameAnalysisResponse(BaseModel):
    """Schema for frame analysis response."""
    flagged: bool
    confidence_score: float
    caption: str
    matched_keywords: List[str]
    detections: List[DetectionResult]
    event_id: Optional[int] = None

class FlaggedEventResponse(BaseModel):
    """Schema for flagged event response."""
    id: int
    timestamp: datetime
    confidence_score: float
    caption: str
    matched_keywords: List[str]
    thumbnail_path: Optional[str]
    acknowledged: bool
    
    class Config:
        from_attributes = True

class HealthResponse(BaseModel):
    """Schema for health check response."""
    status: str
    timestamp: datetime
    version: str = "1.0.0"