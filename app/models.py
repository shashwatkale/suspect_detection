"""Database models for Suspect Detection AI."""
from sqlalchemy import Column, Integer, String, DateTime, Float, Text, Boolean
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.sql import func
from datetime import datetime

Base = declarative_base()

class FlaggedEvent(Base):
    """Model for storing flagged detection events."""
    
    __tablename__ = "flagged_events"
    
    id = Column(Integer, primary_key=True, index=True)
    timestamp = Column(DateTime, default=func.now(), nullable=False)
    confidence_score = Column(Float, nullable=False)
    caption = Column(Text, nullable=False)
    matched_keywords = Column(String(500), nullable=False)  # JSON string
    thumbnail_path = Column(String(255), nullable=True)
    acknowledged = Column(Boolean, default=False)
    created_at = Column(DateTime, default=func.now())
    
    def __repr__(self):
        return f"<FlaggedEvent(id={self.id}, timestamp={self.timestamp}, keywords={self.matched_keywords})>"